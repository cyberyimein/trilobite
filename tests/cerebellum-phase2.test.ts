import test from 'node:test'
import './phase2-wire-contract.test.ts'
import assert from 'node:assert/strict'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
import { PerceptionRouter } from '../src/perception/index.ts'
import { MockRobotEnv } from '../src/transport/robot-env.ts'
import type { Goal, TelemetryFrame } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'

class ScriptModel implements Pick<Model, 'chatStream'> {
  calls = 0
  onCall?: (call: number) => void
  goalBriefs: string[] = []

  constructor(private outputs: string[]) {}

  async chatStream(messages: Parameters<Model['chatStream']>[0], { onDelta }: Parameters<Model['chatStream']>[1]) {
    this.calls++
    this.onCall?.(this.calls)
    this.goalBriefs.push(String(messages[1]?.content))
    const output = this.outputs.shift() ?? 'wait\n'
    for (let i = 0; i < output.length; i += 7) onDelta(output.slice(i, i + 7))
    return { usage: { prompt_tokens: 100, prompt_tokens_details: { cached_tokens: 25 } }, provider: 'mock', totalMs: 1 }
  }
}

const makeGoal = (goalId = 'G1', checks?: Goal['successChecks']): Goal => ({
  goalId,
  epoch: 1,
  kind: 'GRASP',
  objective: 'Pick up the red cube and lift it clear of the table.',
  visualAnchor: 'red cube between the gripper fingers',
  relevantFacts: ['The red cube is fragile.'],
  constraints: { maxStepCm: 8, holdProfile: 'normal' },
  successCriteria: 'The cube is held and the gripper is at least 11 cm high.',
  successChecks: checks,
  abortConditions: [],
  timeoutMs: 10_000,
})

function frame(episodeId: string, observationId = 1, goalId = 'G1'): TelemetryFrame {
  return {
    episodeId,
    epoch: 1,
    goalId,
    observationId,
    captureMonoMs: observationId * 500,
    sensor: {
      eePosCm: [0, 0, 10],
      eeRpyDeg: [0, 0, 0],
      eeVelCmS: [0, 0, 0],
      holdState: 'OPEN',
      holdProfile: 'off',
      depthGridCm: [10, 10, 10, 10, 10, 10, 10, 10, 10],
      centerDepthCm: 10,
      objReliefCm: 0,
      contactState: 'FREE',
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      wsWarn: 'none',
      minJointMargin: 'J4:28deg',
      motionState: 'IDLE',
      signals: ['stationary'],
    },
    mosaicJpegB64: 'ZmFrZQ==',
  }
}

test('offline closed loop dispatches align, descend, hold, then lift and auto-verifies', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal('G1', [
    { field: 'holdState', op: 'eq', value: 'HOLDING' },
    { field: 'zCm', op: 'gte', value: 11 },
  ])
  const nextGoal = makeGoal('G2')
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal, nextGoal], 1)
  const ack = await env.syncGoal(goal, goals.goalSeq)
  assert.equal(goals.markGoalAck(ack), true)

  const model = new ScriptModel([
    'The red cube is centered under the gripper.\nalign_pixel 128 128\n',
    'The gripper is above the cube.\ndescend -2 2.5\n',
    'The cube is between the fingers.\ngrip hold normal\n',
    'The cube is held below the table edge.\nmove_delta 0 0 3\n',
    'The verified cube remains held.\nwait\n',
  ])
  const perception = new PerceptionRouter('sensors')
  const cerebellum = new Cerebellum(model)
  const scheduler = new DecisionScheduler({ goals, perception, cerebellum, env })
  let callsAtClosing = -1
  env.subscribeTelemetry((telemetry) => {
    if (telemetry.sensor.holdState === 'CLOSING') callsAtClosing = model.calls
  })
  const slipFrame = env.setHoldState('SLIP_COMPENSATING')
  await scheduler.onTelemetry(slipFrame)
  assert.equal(model.calls, 0)
  const openFrame = env.setHoldState('OPEN')
  await scheduler.onTelemetry(openFrame)
  await scheduler.idle()

  assert.equal(callsAtClosing, 3, JSON.stringify({ callsAtClosing, calls: model.calls, actions: env.submittedActions, goal: goals.activeGoal, latest: env.latestTelemetry }))
  assert.deepEqual(env.submittedActions.map((action) => `${action.op} ${action.args.join(' ')}`), [
    'align_pixel 128 128',
    'descend -2 2.5',
    'grip hold normal',
    'move_delta 0 0 3',
  ])
  assert.equal(model.calls, 5, 'only the next Goal required a model call after automatic verification')
  assert.equal(goals.activeGoal?.goalId, 'G2')
  assert.ok(goals.lastVerifiedObservationId! < env.latestTelemetry!.observationId)
  assert.deepEqual(model.goalBriefs.map((brief) => (brief.match(/"goalId":"(G\d)"/) ?? [])[1]), ['G1', 'G1', 'G1', 'G1', 'G2'])
  assert.equal(cerebellum.conversation.length, 4, 'Goal switching cleared the previous micro-epoch')
  scheduler.stop()
})

test('stale receipt and delayed pre-action observation cannot advance a goal', async () => {
  class StaleReceiptEnv extends MockRobotEnv {
    override async submitOpcode(action: Parameters<MockRobotEnv['submitOpcode']>[0]) {
      const result = await super.submitOpcode(action)
      const telemetry = this.setHoldState('HOLDING')
      return { receipt: { ...result.receipt, status: 'STALE' as const }, telemetry }
    }
  }
  const env = new StaleReceiptEnv()
  const reset = await env.reset()
  const goal = makeGoal('G1', [{ field: 'holdState', op: 'eq', value: 'HOLDING' }])
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  const ack = await env.syncGoal(goal, goals.goalSeq)
  goals.markGoalAck(ack)
  const beforeAction = env.latestTelemetry!
  const model = new ScriptModel(['home\n', 'wait\n'])
  const scheduler = new DecisionScheduler({ goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.equal(goals.activeGoal?.goalId, 'G1')
  assert.equal(scheduler.lastActionObservationId, beforeAction.observationId)

  await scheduler.onTelemetry({ ...beforeAction, sensor: { ...beforeAction.sensor, holdState: 'HOLDING' } })
  assert.equal(goals.activeGoal?.goalId, 'G1', 'a delayed pre-action frame was ignored')
  scheduler.stop()
})

test('expired action receipt cannot auto-advance a Goal', async () => {
  class ExpiredReceiptEnv extends MockRobotEnv {
    override async submitOpcode(action: Parameters<MockRobotEnv['submitOpcode']>[0]) {
      const result = await super.submitOpcode(action)
      return {
        ...result,
        receipt: {
          ...result.receipt,
          startedMonoMs: (result.receipt.actionCaptureMonoMs ?? 0) + action.validForMs + 1,
        },
      }
    }
  }
  const env = new ExpiredReceiptEnv()
  const reset = await env.reset()
  const goal = makeGoal('G1', [{ field: 'holdState', op: 'eq', value: 'HOLDING' }])
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const model = new ScriptModel(['grip hold normal\n', 'wait\n'])
  const scheduler = new DecisionScheduler({ goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.equal(goals.activeGoal?.goalId, 'G1')
  scheduler.stop()
})

test('goal micro-epoch keeps eight frames, compacts after eight, and resets on a goal switch', async () => {
  const model = new ScriptModel(Array.from({ length: 12 }, () => 'wait\n'))
  const cerebellum = new Cerebellum(model)
  const goal = makeGoal()
  for (let id = 1; id <= 8; id++) await cerebellum.run(goal, frame('E1', id))
  assert.equal(cerebellum.conversation.length, 18)
  const fixedPrefix = cerebellum.conversation.slice(0, 2)
  await cerebellum.run(goal, frame('E1', 9))
  assert.equal(cerebellum.conversation.length, 10)
  assert.deepEqual(cerebellum.conversation.slice(0, 2), fixedPrefix)
  assert.equal(JSON.stringify(cerebellum.conversation).split('data:image/jpeg').length - 1, 2)

  await cerebellum.run(makeGoal('G2'), frame('E1', 10, 'G2'))
  assert.equal(cerebellum.conversation.length, 4)
  assert.match(String(cerebellum.conversation[1].content), /G2/)
})

test('default and opcodeOnly modes share the strict robot opcode parser', async () => {
  const goal = makeGoal()
  const defaultMode = new Cerebellum(new ScriptModel(['The cube is centered.\nmove_delta 1 0 0\n']))
  const opcodeOnly = new Cerebellum(new ScriptModel(['move_delta 1 0 0\n']), { opcodeOnly: true })
  const defaultTurn = await defaultMode.run(goal, frame('E1'))
  const opcodeTurn = await opcodeOnly.run(goal, frame('E1'))
  assert.deepEqual(defaultTurn.actions, [{ op: 'move_delta', args: [1, 0, 0] }])
  assert.deepEqual(opcodeTurn.actions, defaultTurn.actions)
  assert.equal(defaultTurn.observationMissing, false)
  assert.equal(opcodeTurn.observationMissing, true)
  assert.notEqual(defaultMode.conversation[0].content, opcodeOnly.conversation[0].content)
})

test('perception rejects delayed frames, samples keyframes, and filters oracle channels', () => {
  const source = { ...frame('E1'), rawSummary: { slipRate: 0.4 }, oracle: { isGrasping: true }, isGrasping: true }
  const sensors = new PerceptionRouter('sensors', 20, 10_000, 500)
  const first = sensors.route(source)!
  assert.equal(first.rawSummary, undefined)
  assert.equal(first.oracle, undefined)
  assert.equal(first.isGrasping, undefined)
  assert.equal(sensors.route({ ...source, observationId: 1, captureMonoMs: 600 }), undefined)
  sensors.route({ ...source, observationId: 2, captureMonoMs: 700 })
  assert.equal(sensors.keyframes.length, 1, 'frames less than 500 ms apart are not sampled')
  sensors.route({ ...source, observationId: 3, captureMonoMs: 1100 })
  assert.equal(sensors.keyframes.length, 2)
  assert.match(sensors.format({ ...source, observationId: 3, captureMonoMs: 1100 }), /\[SENSOR_PACKET #3/)

  const oracle = new PerceptionRouter('oracle')
  const privileged = oracle.route(source)!
  assert.equal(privileged.rawSummary?.slipRate, 0.4)
  assert.equal(privileged.oracle?.isGrasping, true)

  const vision = new PerceptionRouter('vision')
  const visual = vision.route(source)!
  assert.equal(visual.sensor.holdState, 'unknown')
  assert.equal(visual.sensor.centerDepthCm, 'unknown')
})

test('wait is state gated and empty-grasp exhaustion escalates grip_empty', async () => {
  const env = new MockRobotEnv({ graspSucceeds: false })
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const alerts: string[] = []
  const model = new ScriptModel(['wait\n', 'grip hold normal\n', 'grip hold normal\n', 'home\n'])
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(model),
    env,
    onAlert: (reason) => alerts.push(reason),
  })
  const initial = env.latestTelemetry!
  await scheduler.onTelemetry(initial)
  env.sampleTelemetry()
  await scheduler.idle()
  assert.equal(model.calls, 1, 'wait does not call the model again for an unchanged state')

  env.setHoldState('HOLDING')
  await scheduler.idle()
  assert.equal(model.calls, 3)
  assert.ok(alerts.includes('grip_empty'))
  assert.equal(env.submittedActions.length, 2)
  scheduler.stop()
})

test('no-action streak invokes the P1 escalation callback', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const escalations: string[] = []
  const model = new ScriptModel(['The cube is visible.\n', 'The gripper is clear.\n', 'The target remains in view.\n'])
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(model),
    env,
    onP1Escalation: (reason) => escalations.push(reason),
  })
  let latest = env.latestTelemetry!
  await scheduler.onTelemetry(latest)
  for (let i = 0; i < 2; i++) {
    latest = { ...latest, observationId: latest.observationId + 1, captureMonoMs: latest.captureMonoMs + 500 }
    await scheduler.onTelemetry(latest)
  }
  assert.equal(model.calls, 3)
  assert.deepEqual(escalations, ['no_action'])
  scheduler.stop()
})

test('done on a visual-only Goal invokes verification after action completion', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal('visual-goal', undefined)
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const verified: string[] = []
  const model = new ScriptModel(['home\ndone\n'])
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(model),
    env,
    onVisualVerify: (_goal, observed) => verified.push(`${observed.episodeId}:${observed.observationId}`),
  })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.deepEqual(verified, [`${reset.episodeId}:${env.latestTelemetry!.observationId}`])
  assert.equal(model.calls, 1)
  scheduler.stop()
})

test('critical reflex event freezes dispatch and invokes escalation callback', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const critical: string[] = []
  const model = new ScriptModel(['home\n'])
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(model),
    env,
    onCriticalReflex: (event) => critical.push(event.code),
  })
  const event = env.triggerCollision()
  assert.deepEqual(critical, [event.code])
  await scheduler.onTelemetry(env.latestTelemetry!)
  assert.equal(model.calls, 0)

  const ack = await env.requestRecovery(reset.episodeId, 'recover-1', event.lockId ?? '')
  assert.equal(ack.episodeId, reset.episodeId)
  assert.equal(ack.requestId, 'recover-1')
  scheduler.stop()
})

test('preempt forwards the active goal envelope through MockRobotEnv', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  await env.preempt({ episodeId: reset.episodeId, epoch: goal.epoch, goalId: goal.goalId, batchId: 'batch-1', reason: 'replacement' })
  assert.deepEqual(env.preemptHistory.at(-1), {
    episodeId: reset.episodeId,
    epoch: goal.epoch,
    goalId: goal.goalId,
    batchId: 'batch-1',
    reason: 'replacement',
  })
})

test('scheduler preempts the old Goal before syncing its replacement', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const original = makeGoal('G1')
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([original], 1)
  goals.markGoalAck(await env.syncGoal(original, goals.goalSeq))
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(new ScriptModel([])),
    env,
  })
  const next = makeGoal('G2')
  assert.equal(await scheduler.replaceGoals([next], 2), true)
  assert.equal(env.preemptHistory[0].goalId, 'G1')
  assert.equal(env.preemptHistory[0].epoch, 1)
  assert.equal(goals.activeGoal?.goalId, 'G2')
  assert.equal(goals.goalAcked, true)
  scheduler.stop()
})

class DelayedFirstModel implements Pick<Model, 'chatStream'> {
  calls = 0
  signal?: AbortSignal
  releaseFirst: () => void = () => undefined
  private markStarted: () => void = () => undefined
  readonly firstStarted = new Promise<void>((resolve) => {
    this.markStarted = resolve
  })

  async chatStream(_messages: Parameters<Model['chatStream']>[0], { signal, onDelta }: Parameters<Model['chatStream']>[1]) {
    this.calls++
    if (this.calls === 1) {
      this.signal = signal
      this.markStarted()
      await new Promise<void>((resolve) => {
        this.releaseFirst = resolve
      })
      onDelta('home\n')
    } else {
      onDelta('wait\n')
    }
    return { usage: {}, provider: 'delayed', totalMs: 1 }
  }
}

test('replacement aborts an in-flight Cerebellum call and discards stale actions', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const original = makeGoal('G1')
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([original], 1)
  goals.markGoalAck(await env.syncGoal(original, goals.goalSeq))
  const model = new DelayedFirstModel()
  const scheduler = new DecisionScheduler({ goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env })

  const initialFlight = scheduler.onTelemetry(env.latestTelemetry!)
  await model.firstStarted
  const replacement = scheduler.replaceGoals([makeGoal('G2')], 2)
  assert.equal(model.signal?.aborted, true)
  await replacement
  model.releaseFirst()
  await initialFlight
  await scheduler.idle()

  assert.equal(goals.epoch, 2)
  assert.equal(goals.activeGoal?.goalId, 'G2')
  assert.equal(env.submittedActions.length, 0)
  scheduler.stop()
})

test('critical reflex aborts an in-flight Cerebellum call and discards its actions', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal('G1')
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const model = new DelayedFirstModel()
  const scheduler = new DecisionScheduler({ goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env })

  const initialFlight = scheduler.onTelemetry(env.latestTelemetry!)
  await model.firstStarted
  env.triggerCollision()
  assert.equal(model.signal?.aborted, true)
  model.releaseFirst()
  await initialFlight
  await scheduler.idle()

  assert.equal(env.submittedActions.length, 0)
  scheduler.stop()
})

test('Cerebellum streaming overlap submits the first opcode before the SSE stream finishes', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal('G1')
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))

  let releaseStream!: () => void
  const streamHold = new Promise<void>((resolve) => { releaseStream = resolve })
  let submittedDuringStream = false
  let streamFinished = false
  const originalSubmit = env.submitOpcode.bind(env)
  env.submitOpcode = async (action) => {
    if (!streamFinished) submittedDuringStream = true
    return originalSubmit(action)
  }

  let calls = 0
  const streamingModel: Pick<Model, 'chatStream'> = {
    async chatStream(_messages, { onDelta }) {
      calls++
      if (calls === 1) {
        onDelta('Approaching the cube.\nmove_delta 1 0 0\n')
        await streamHold
        streamFinished = true
        return { usage: { prompt_tokens: 50 }, provider: 'mock', totalMs: 5 }
      }
      onDelta('wait\n')
      return { usage: { prompt_tokens: 50 }, provider: 'mock', totalMs: 1 }
    },
  }

  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(streamingModel),
    env,
  })
  const flight = scheduler.onTelemetry(env.latestTelemetry!)
  await new Promise((resolve) => setTimeout(resolve, 15))
  assert.equal(submittedDuringStream, true, 'first opcode should submit while SSE stream is still open')
  releaseStream()
  await flight
  await scheduler.idle()
  assert.equal(env.submittedActions.length, 1)
  scheduler.stop()
})

test('perception sensors mode preserves non-privileged physical rawSummary while stripping privileged fields', () => {
  const sensors = new PerceptionRouter('sensors')
  const routed = sensors.route({
    ...frame('E1', 1),
    rawSummary: { contactForceN: 2.3, gripForceN: 4.1, slipRate: 0.7, isGrasping: true },
  })!
  assert.deepEqual(routed.rawSummary, { contactForceN: 2.3, gripForceN: 4.1 })
  assert.equal(sensors.format(routed).includes('contactForceN'), false, 'Cerebellum sensor packet must not expose rawSummary')
})

test('a failed second depth query clears the previous measurement', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const submit = env.submitOpcode.bind(env)
  env.submitOpcode = async (action) => {
    const result = await submit(action)
    if (action.args[0] === 140) {
      result.receipt.status = 'FAILED'
      delete result.receipt.measurement
    }
    return result
  }
  const model = new ScriptModel(['measure_pixel 128 128\n', 'measure_pixel 140 140\n', 'wait\n'])
  const scheduler = new DecisionScheduler({
    goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(model), env,
  })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.equal(env.submittedActions.length, 2)
  assert.equal(scheduler.latestMeasurement, undefined)
  scheduler.stop()
})

test('failed action receipt feedback is delivered to Cerebellum in LAST_ACTION', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goal = makeGoal()
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([goal], 1)
  goals.markGoalAck(await env.syncGoal(goal, goals.goalSeq))
  const submit = env.submitOpcode.bind(env)
  env.submitOpcode = async (action) => {
    const result = await submit(action)
    result.receipt.status = 'FAILED'
    result.receipt.note = 'position_not_reached'
    return result
  }
  const seenPrompts: string[] = []
  const baseModel = new ScriptModel(['move_delta 2 0 0 0.2\n', 'wait\n'])
  const spyModel: Pick<Model, 'chatStream'> = {
    async chatStream(messages, opts) {
      const last = messages.at(-1)?.content
      const text = Array.isArray(last) ? last.find((p) => p.type === 'text')?.text ?? '' : String(last ?? '')
      seenPrompts.push(text)
      return baseModel.chatStream(messages, opts)
    },
  }
  const scheduler = new DecisionScheduler({
    goals, perception: new PerceptionRouter('sensors'), cerebellum: new Cerebellum(spyModel), env,
  })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.equal(seenPrompts.length, 2)
  assert.match(seenPrompts[1], /LAST_ACTION: move_delta 2 0 0 0\.2 -> FAILED \(position_not_reached\)/)
  scheduler.stop()
})

test('stationary INSPECT goal with successChecks advances on done and escalates if checks fail', async () => {
  // 1) Passing stationary checks advance immediately on done with 0 actions.
  const envPass = new MockRobotEnv()
  const resetPass = await envPass.reset()
  const inspectPass: Goal = {
    ...makeGoal('G-inspect-pass', [{ field: 'zCm', op: 'gte', value: 10 }]),
    kind: 'INSPECT',
  }
  const goalsPass = new GoalQueue(resetPass.episodeId)
  goalsPass.replaceAll([inspectPass], 1)
  goalsPass.markGoalAck(await envPass.syncGoal(inspectPass, goalsPass.goalSeq))
  let completed = false
  const schedulerPass = new DecisionScheduler({
    goals: goalsPass,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(new ScriptModel(['done\n'])),
    env: envPass,
    onPlanCompleted: () => { completed = true },
  })
  await schedulerPass.onTelemetry(envPass.latestTelemetry!)
  await schedulerPass.idle()
  assert.equal(completed, true)
  assert.equal(goalsPass.activeGoal, undefined)
  schedulerPass.stop()

  // 2) Failing stationary checks count toward no_action escalation instead of spinning forever.
  const envFail = new MockRobotEnv()
  const resetFail = await envFail.reset()
  const inspectFail: Goal = {
    ...makeGoal('G-inspect-fail', [{ field: 'holdState', op: 'eq', value: 'HOLDING' }]),
    kind: 'INSPECT',
  }
  const goalsFail = new GoalQueue(resetFail.episodeId)
  goalsFail.replaceAll([inspectFail], 1)
  goalsFail.markGoalAck(await envFail.syncGoal(inspectFail, goalsFail.goalSeq))
  const escalations: string[] = []
  const schedulerFail = new DecisionScheduler({
    goals: goalsFail,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(new ScriptModel(['done\n', 'done\n', 'done\n'])),
    env: envFail,
    p1Threshold: 2,
    onP1Escalation: (reason) => escalations.push(reason),
  })
  const baseFrame = envFail.latestTelemetry!
  await schedulerFail.onTelemetry(baseFrame)
  await schedulerFail.idle()
  await schedulerFail.onTelemetry({ ...baseFrame, observationId: baseFrame.observationId + 1, captureMonoMs: baseFrame.captureMonoMs + 500 })
  await schedulerFail.idle()
  assert.deepEqual(escalations, ['no_action'])
  schedulerFail.stop()
})

test('pre-satisfied HOLDING successCheck does not auto-advance on measure_pixel or partial move without explicit done', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  // Put MockRobotEnv into HOLDING state before starting the TRANSPORT/orient goal
  env.setHoldState('HOLDING')
  const orientGoal: Goal = {
    ...makeGoal('G-orient', [{ field: 'holdState', op: 'eq', value: 'HOLDING' }]),
    kind: 'TRANSPORT',
    objective: 'Reorient the held peg vertically.',
  }
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([orientGoal], 1)
  goals.markGoalAck(await env.syncGoal(orientGoal, goals.goalSeq))
  const submittedOps: string[] = []
  let completedAtOpCount = -1
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(new ScriptModel([
      'In the base view, the peg appears horizontal.\nmeasure_pixel base 128 128\n',
      'In the base view, the peg still appears horizontal.\nmove_delta 0 0 1\n',
      'In the base view, the peg now appears vertical after reorientation.\norient 90 0 90\ndone\n',
    ])),
    env,
    onActionCompleted: (action) => { submittedOps.push(action.op) },
    onPlanCompleted: () => { completedAtOpCount = submittedOps.length },
  })
  await scheduler.onTelemetry(env.latestTelemetry!)
  await scheduler.idle()
  assert.deepEqual(submittedOps, ['measure_pixel', 'move_delta', 'orient'])
  assert.equal(completedAtOpCount, 3, 'must only complete after orient + explicit done, not after measure_pixel or partial move_delta')
  assert.equal(goals.activeGoal, undefined)
  scheduler.stop()
})

test('RUA-05: late submitOpcode receipt after goal replacement does not pollute new goal state or escalate', async () => {
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const g1 = makeGoal('G1', [{ field: 'zCm', op: 'gte', value: 30 }])
  const g2 = makeGoal('G2', [{ field: 'zCm', op: 'gte', value: 30 }])
  const goals = new GoalQueue(reset.episodeId)
  goals.replaceAll([g1], 1)
  goals.markGoalAck(await env.syncGoal(g1, goals.goalSeq))

  let releaseG1Submit!: (value: Awaited<ReturnType<MockRobotEnv['submitOpcode']>>) => void
  let g1Submitted!: () => void
  const g1SubmittedPromise = new Promise<void>((resolve) => { g1Submitted = resolve })
  const origSubmit = env.submitOpcode.bind(env)
  env.submitOpcode = async (action) => {
    if (action.goalId === 'G1') {
      const res = await origSubmit(action)
      g1Submitted()
      return await new Promise((resolve) => {
        releaseG1Submit = resolve
        // Save res in closure so caller can resolve with it
        ;(releaseG1Submit as unknown as { payload?: unknown }).payload = res
      })
    }
    return origSubmit(action)
  }

  const completedGoalIds: string[] = []
  const escalations: string[] = []
  const cerebellumPrompts: string[] = []
  const cerebellumModel: Model = {
    async chat() { return { content: 'wait\n' } },
    async chatStream(messages, { onDelta }) {
      const last = messages.at(-1)?.content
      const text = Array.isArray(last) ? last.filter((p) => p.type === 'text').map((p) => p.text).join('\n') : String(last ?? '')
      cerebellumPrompts.push(text)
      if (cerebellumPrompts.length === 1) {
        onDelta('Measuring target under G1.\nmeasure_pixel 128 128\n')
      } else {
        onDelta('Observing under G2.\nwait\n')
      }
      return {}
    },
  }

  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum(cerebellumModel),
    env,
    onActionCompleted: (action, _receipt, _before, _after, meta) => {
      if (!meta?.stale) completedGoalIds.push(action.goalId)
    },
    onP1Escalation: (reason) => escalations.push(reason),
  })

  // Start G1 dispatch; pause inside submitOpcode
  const g1Flight = scheduler.onTelemetry(env.latestTelemetry!)
  await g1SubmittedPromise

  // Replace G1 with G2 (epoch 2) while G1's submitOpcode is still in-flight
  const replaced = await scheduler.replaceGoals([g2], 2)
  assert.equal(replaced, true)
  assert.equal(goals.epoch, 2)
  assert.equal(goals.activeGoal?.goalId, 'G2')

  // Now release G1's late receipt
  const latePayload = (releaseG1Submit as unknown as { payload: Awaited<ReturnType<MockRobotEnv['submitOpcode']>> }).payload
  releaseG1Submit(latePayload)
  await g1Flight
  await scheduler.idle()

  // Late G1 receipt must NOT be reported as an active completion for G2, nor overwrite G2's measurement/LAST_ACTION
  assert.deepEqual(completedGoalIds, [], 'late G1 receipt must be marked stale and not pollute active goal callbacks')
  assert.deepEqual(escalations, [])
  const internal = scheduler as unknown as { lastAction?: { goalId?: string }; lastMeasurement?: unknown }
  assert.equal(internal.lastAction, undefined, 'late G1 receipt must not overwrite cleared G2 lastAction')
  assert.equal(internal.lastMeasurement, undefined, 'late G1 receipt must not overwrite cleared G2 lastMeasurement')
  scheduler.stop()
})
