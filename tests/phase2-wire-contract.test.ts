import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
import { PerceptionRouter } from '../src/perception/index.ts'
import {
  ManiSkillRobotEnv,
  matchesPreemptAck,
  matchesRecoveryAck,
  matchesTerminalReceipt,
  normalizeEvaluateResult,
  normalizeHighResSnapshot,
  normalizeResetResponse,
  websocketControlUrl,
} from '../src/transport/robot-env.ts'
import type { Goal, GoalAck, TelemetryFrame } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'

test('ManiSkill reset forwards a fixed seed and omits it for unseeded runs', async (t) => {
  const requests: Record<string, unknown>[] = []
  t.mock.method(globalThis, 'fetch', async (_url: string, init: RequestInit) => {
    requests.push(JSON.parse(String(init.body)))
    return Response.json({ episodeId: 'episode-seed-test' })
  })
  const env = new ManiSkillRobotEnv()
  await env.reset('TwoRobotStackCube-v1', undefined, 0)
  await env.reset('TwoRobotStackCube-v1')
  assert.equal(requests[0]?.seed, 0)
  assert.equal(Object.hasOwn(requests[1]!, 'seed'), false)
  await env.close()
})

function pythonWireEnvelopes() {
  const output = execFileSync('python3', ['-c', "import runpy; runpy.run_path('pc_server/tests/wire_contract_cli.py')"], { encoding: 'utf8' })
  return JSON.parse(output) as {
    reset: Record<string, unknown>
    goalAck: Record<string, unknown>
    opcodeAck: Record<string, unknown>
    telemetry: TelemetryFrame
    receipt: Record<string, unknown>
    completionTelemetry: TelemetryFrame
    pong: Record<string, unknown>
    snapshot: Record<string, unknown>
    evaluate: Record<string, unknown>
  }
}

test('dual-arm action receipts match only the requested arm', () => {
  const action = { episodeId: 'E1', epoch: 1, goalId: 'G1', id: 1, armId: 'right' } as Parameters<typeof matchesTerminalReceipt>[0]
  const receipt = { type: 'receipt', status: 'COMPLETED', episodeId: 'E1', epoch: 1, goalId: 'G1', id: 1 }
  assert.equal(matchesTerminalReceipt(action, receipt), false)
  assert.equal(matchesTerminalReceipt(action, { ...receipt, armId: 'left' }), false)
  assert.equal(matchesTerminalReceipt(action, { ...receipt, armId: 'right' }), true)
})

test('PC ActionExecutor envelopes cross the Mac telemetry, receipt, scheduler, ping and auth handlers', async () => {
  const wire = pythonWireEnvelopes()
  const env = new ManiSkillRobotEnv('http://127.0.0.1:8000', 'wire-secret')
  const perception = new PerceptionRouter('sensors')
  const received: TelemetryFrame[] = []
  env.subscribeTelemetry((frame) => received.push(frame))
  env.receiveWireMessage(wire.telemetry)
  assert.equal(env.latestTelemetry?.epoch, 1)
  assert.equal(env.latestTelemetry?.goalId, 'wire-goal')
  assert.equal(env.latestTelemetry?.sensor.holdState, 'OPEN')
  assert.equal(typeof env.latestTelemetry?.mosaicJpegB64, 'string')
  const reset = normalizeResetResponse(wire.reset)
  assert.equal(reset.observation?.goalId, 'wire-goal')
  assert.equal(reset.clock?.mode, 'paused')
  const snapshot = normalizeHighResSnapshot(wire.snapshot)
  assert.equal(snapshot.type, 'snapshot')
  assert.deepEqual(snapshot.baseRgb, [[[1, 2, 3]]])
  assert.deepEqual(snapshot.wristRgb, [[[4, 5, 6]]])
  assert.deepEqual(snapshot.sideRgb, [[[7, 8, 9]]])
  assert.equal(normalizeEvaluateResult(wire.evaluate).success, true)
  assert.ok(perception.route(wire.telemetry))
  assert.equal(received.length, 1)

  const goal: Goal = {
    goalId: 'wire-goal',
    epoch: 1,
    kind: 'INSPECT',
    objective: 'Inspect the current robot pose.',
    visualAnchor: 'the robot end effector',
    constraints: {},
    successCriteria: 'A fresh frame was observed.',
    abortConditions: [],
    timeoutMs: 1000,
  }
  const goals = new GoalQueue(wire.telemetry.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(wire.goalAck as unknown as GoalAck)
  const model: Pick<Model, 'chatStream'> = {
    async chatStream(_messages, { onDelta }) {
      onDelta('wait\n')
      return { usage: {}, provider: 'offline-wire-fixture', totalMs: 0 }
    },
  }
  const scheduler = new DecisionScheduler({ goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env })
  await scheduler.onTelemetry(wire.telemetry)
  await scheduler.idle()
  assert.equal(scheduler.latestFrame?.episodeId, wire.telemetry.episodeId)
  assert.equal(scheduler.latestFrame?.epoch, 1)
  scheduler.stop()

  const action = {
    type: 'opcode' as const,
    episodeId: wire.receipt.episodeId as string,
    epoch: wire.receipt.epoch as number,
    goalId: wire.receipt.goalId as string,
    batchId: 'wire-batch',
    id: 7,
    observationId: wire.receipt.actionObservationId as number,
    validForMs: 900,
    dependsOn: [],
    op: 'home',
    args: [],
  }
  const terminalWait = env.waitForWireMessage((message) => matchesTerminalReceipt(action, message))
  env.receiveWireMessage(wire.opcodeAck)
  env.receiveWireMessage(wire.receipt)
  const receipt = await terminalWait
  assert.equal(receipt.status, 'COMPLETED')
  assert.equal(receipt.actionObservationId, action.observationId)
  assert.equal(receipt.completionObservationId, wire.completionTelemetry.observationId)

  const pongWait = env.waitForWireMessage((message) => message.type === 'pong')
  env.receiveWireMessage(wire.pong)
  assert.equal((await pongWait).type, 'pong')
  assert.equal(new URL(websocketControlUrl('http://127.0.0.1:8000', 'wire-secret')).searchParams.get('token'), 'wire-secret')
})

test('ManiSkill WS handler correlates recovery and preempt acknowledgements by all IDs', async () => {
  const env = new ManiSkillRobotEnv()
  const sent: string[] = []
  const fakeSocket = { readyState: WebSocket.OPEN, send: (data: string) => sent.push(data) } as unknown as WebSocket
  ;(env as unknown as { socket?: WebSocket }).socket = fakeSocket
  const reflexEvents: string[] = []
  env.onReflexEvent((event) => reflexEvents.push(event.code))
  env.receiveWireMessage({ type: 'reflex_event', episodeId: 'episode-2', epoch: 4, goalId: 'goal-9', code: 'COLLISION_ESTOP', severity: 'CRITICAL', locked: true, lockId: 'lock-8' })
  assert.deepEqual(reflexEvents, ['COLLISION_ESTOP'])

  const recoveryWait = env.waitForWireMessage((message) => matchesRecoveryAck('episode-2', 'recovery-4', 'lock-8', message))
  env.receiveWireMessage({ type: 'recovery_ack', episodeId: 'episode-1', requestId: 'recovery-4', lockId: 'lock-8', approved: true, locked: false })
  env.receiveWireMessage({ type: 'recovery_ack', episodeId: 'episode-2', requestId: 'recovery-4', lockId: 'wrong', approved: true, locked: false })
  env.receiveWireMessage({ type: 'recovery_ack', episodeId: 'episode-2', requestId: 'recovery-4', lockId: 'lock-8', approved: true, locked: false })
  assert.equal((await recoveryWait).episodeId, 'episode-2')

  const requestRecovery = env.requestRecovery('episode-2', 'recovery-5', 'lock-9')
  await Promise.resolve()
  assert.deepEqual(JSON.parse(sent.at(-1)!), { type: 'request_recovery', episodeId: 'episode-2', requestId: 'recovery-5', lockId: 'lock-9' })
  env.receiveWireMessage({ type: 'recovery_ack', episodeId: 'episode-2', requestId: 'recovery-5', lockId: 'lock-9', approved: false, locked: true })
  assert.equal((await requestRecovery).requestId, 'recovery-5')

  const preemptReq = { episodeId: 'episode-2', epoch: 4, goalId: 'goal-9', batchId: 'batch-3' }
  const preemptWait = env.waitForWireMessage((message) => matchesPreemptAck(preemptReq, 'preempt-11', message))
  env.receiveWireMessage({ type: 'preempt_ack', requestId: 'preempt-11', episodeId: 'episode-2', epoch: 3, goalId: 'goal-9', batchId: 'batch-3', cancelled: true })
  env.receiveWireMessage({ type: 'preempt_ack', requestId: 'preempt-11', episodeId: 'episode-2', epoch: 4, goalId: 'goal-9', batchId: 'batch-3', cancelled: true })
  assert.equal((await preemptWait).cancelled, true)

  const requestPreempt = env.preempt(preemptReq)
  await Promise.resolve()
  const preemptEnvelope = JSON.parse(sent.at(-1)!)
  assert.equal(preemptEnvelope.type, 'preempt')
  assert.equal(preemptEnvelope.episodeId, 'episode-2')
  assert.equal(preemptEnvelope.epoch, 4)
  assert.equal(preemptEnvelope.goalId, 'goal-9')
  assert.equal(preemptEnvelope.batchId, 'batch-3')
  env.receiveWireMessage({ type: 'preempt_ack', requestId: preemptEnvelope.requestId, episodeId: 'episode-2', epoch: 4, goalId: 'goal-9', batchId: 'batch-3', cancelled: true })
  assert.equal((await requestPreempt).cancelled, true)
})
