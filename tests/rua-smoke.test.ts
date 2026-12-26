import test from 'node:test'
import assert from 'node:assert/strict'
import { Brain } from '../src/brain/agent.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
import { PerceptionRouter } from '../src/perception/index.ts'
import { ManiSkillRobotEnv, MockRobotEnv, type RobotEnv } from '../src/transport/robot-env.ts'
import { RuaAgent } from '../src/runtime/rua-agent.ts'
import { Trace } from '../src/observability/trace.ts'
import type { Goal, GoalKind, ReflexEvent, TelemetryFrame } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'
import { WakeManager, type WakeBundle, type WakeEvent } from '../src/runtime/wake-manager.ts'

function makeGoal(
  goalId: string,
  kind: GoalKind,
  holdProfile: NonNullable<Goal['constraints']['holdProfile']> = 'normal',
): Omit<Goal, 'epoch'> {
  return {
    goalId,
    kind,
    objective: 'Complete the ' + kind.toLowerCase() + ' stage safely.',
    visualAnchor: 'The object and the robot gripper.',
    relevantFacts: [],
    approachHint: 'any',
    constraints: { maxStepCm: 8, speedScale: 0.6, holdProfile, keepLevel: true },
    successCriteria: 'The stage is visually complete.',
    abortConditions: ['The object becomes occluded.'],
    timeoutMs: 5000,
  }
}

function response(queue_op: string, goals: object[] = [], extra: Record<string, unknown> = {}) {
  return JSON.stringify({ diagnosis: 'The current state and next action are understood.', queue_op, request_recovery: false, goals, ...extra })
}

function scriptedBrain(responses: string[]): Model {
  let index = 0
  return {
    async chat() {
      const content = responses[Math.min(index, responses.length - 1)]
      index++
      return { content }
    },
    async chatStream(_messages, { onDelta }) {
      onDelta('done\n')
      return {}
    },
  }
}

function deterministicCerebellum(onFirst?: () => void): Pick<Model, 'chatStream'> {
  let first = true
  return {
    async chatStream(_messages, { onDelta }) {
      if (first) {
        first = false
        onFirst?.()
      }
      onDelta('done\n')
      return {}
    },
  }
}

test('MINOR reflex telemetry does not request a Brain wake', () => {
  const agent = new RuaAgent({
    env: new MockRobotEnv(),
    brainModel: scriptedBrain([response('TASK_DONE')]),
    cerebellumModel: deterministicCerebellum(),
  })
  const internal = agent as unknown as {
    handleReflexEvent(event: ReflexEvent): void
    requestWake(event: WakeEvent): void
  }
  const wakeRequests: WakeEvent[] = []
  internal.requestWake = (event) => { wakeRequests.push(event) }
  const baseEvent = {
    episodeId: 'episode-reflex-test',
    epoch: 1,
    goalId: 'goal-reflex-test',
    code: 'SLIP_COMPENSATING',
    locked: false,
  }

  internal.handleReflexEvent({ ...baseEvent, severity: 'MINOR' })
  assert.equal(wakeRequests.length, 0)

  internal.handleReflexEvent({ ...baseEvent, code: 'GRIP_LOST', severity: 'CRITICAL', locked: true })
  assert.equal(wakeRequests.length, 1)
  assert.equal(wakeRequests[0].code, 'GRIP_LOST')
  assert.equal(wakeRequests[0].priority, 'P0')
})

class SuccessMockRobotEnv extends MockRobotEnv {
  async evaluate() {
    return { success: true, score: 1, terminated: true, truncated: false }
  }
}

test('happy path runs ALIGN, GRASP, TRANSPORT, then evaluates TASK_DONE', async () => {
  const env = new SuccessMockRobotEnv()
  const events: Record<string, unknown>[] = []
  const plan = response('REPLACE_ALL', [
    makeGoal('G1', 'ALIGN'),
    makeGoal('G2', 'GRASP'),
    makeGoal('G3', 'TRANSPORT'),
  ])
  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain([plan, response('TASK_DONE')]),
    cerebellumModel: deterministicCerebellum(),
    trace: new Trace(undefined, '', (event) => events.push(event)),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const result = await agent.run('Pick up the cube and place it on the target.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.equal(result.evaluation?.success, true)
  assert.equal(result.epoch, 1)
  assert.ok(result.wakes >= 2)
  assert.equal(env.submittedActions.length, 0)
  const brainOutput = events.find((event) => event.event === 'brain_plan')
  assert.equal(brainOutput?.output, plan)
  const cerebellumOutput = events.find((event) => event.event === 'cerebellum_output')
  assert.equal(cerebellumOutput?.output, 'done\n')
  assert.equal(cerebellumOutput?.goalId, 'G1')
  assert.equal(typeof cerebellumOutput?.observationId, 'number')
})

test('GRIP_LOST freezes execution, approved recovery installs a new epoch and commits facts', async () => {
  const env = new SuccessMockRobotEnv({ recoveryApproved: true })
  let brainIndex = 0
  const brain = scriptedBrain([
    response('REPLACE_ALL', [makeGoal('G1', 'GRASP')]),
    response('REPLACE_ALL', [makeGoal('G2', 'GRASP', 'firm')], {
      request_recovery: true,
      facts_patch: ['cube_physics: slippery -> use firm'],
      diagnosis: 'The cube shifted during grasping; firm hold is required.',
    }),
    response('TASK_DONE'),
  ])
  const wrappedBrain: Model = {
    async chat(...args) {
      brainIndex++
      return brain.chat(...args)
    },
    async chatStream(_messages, { onDelta }) {
      onDelta('done\n')
      return {}
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel: wrappedBrain,
    cerebellumModel: deterministicCerebellum(() => { env.triggerCollision('GRIP_LOST') }),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const result = await agent.run('Pick up the cube and place it on the target.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.equal(result.evaluation?.success, true)
  assert.ok(result.epoch >= 2)
  assert.equal(result.facts.includes('cube_physics: slippery -> use firm'), true)
  assert.ok(brainIndex >= 3)
  assert.ok(agent.brain.brainMessages.some((message) => JSON.stringify(message.content).includes('GRIP_LOST')))
})

test('an approval for a DISCONNECTED lock cannot clear a WATCHDOG_STOP lock; recovery then succeeds', async () => {
  class ReentryRobotEnv extends SuccessMockRobotEnv {
    recoveryCalls: Array<{ requestId: string; lockId: string }> = []

    async requestRecovery(episodeId: string, requestId: string, lockId: string) {
      this.recoveryCalls.push({ requestId, lockId })
      if (this.recoveryCalls.length === 1) {
        const oldApproval = await super.requestRecovery(episodeId, requestId, lockId)
        this.triggerCollision('WATCHDOG_STOP')
        return oldApproval
      }
      return super.requestRecovery(episodeId, requestId, lockId)
    }
  }

  const env = new ReentryRobotEnv({ recoveryApproved: true })
  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain([
      response('REPLACE_ALL', [makeGoal('G1', 'RECOVER')]),
      response('REPLACE_ALL', [makeGoal('G2', 'RECOVER')], {
        request_recovery: true,
        facts_patch: ['stale_approval: must not be committed'],
      }),
      response('REPLACE_ALL', [makeGoal('G3', 'RECOVER')], {
        request_recovery: true,
        facts_patch: ['watchdog_lock: recovered after l2 approval'],
      }),
      response('TASK_DONE'),
    ]),
    cerebellumModel: deterministicCerebellum(() => { env.triggerCollision('DISCONNECTED') }),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const result = await agent.run('Recover the grasp and place the cube safely.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.equal(result.evaluation?.success, true)
  assert.equal(env.recoveryCalls.length, 2)
  assert.notEqual(env.recoveryCalls[0].lockId, env.recoveryCalls[1].lockId)
  assert.equal(result.facts.includes('stale_approval: must not be committed'), false)
  assert.equal(result.facts.includes('watchdog_lock: recovered after l2 approval'), true)
})

test('P0 during preempt prevents a stale replacement goal from entering GoalQueue', async () => {
  class PreemptRaceEnv extends MockRobotEnv {
    onPreempt?: () => void

    async preempt(request: Parameters<MockRobotEnv['preempt']>[0]) {
      this.onPreempt?.()
      return super.preempt(request)
    }
  }

  const env = new PreemptRaceEnv()
  const reset = await env.reset('PickCube-v1')
  const goals = new GoalQueue(reset.episodeId)
  assert.equal(goals.replaceAll([{ ...makeGoal('current-goal', 'ALIGN'), epoch: 0 }], 1), true)
  const ack = await env.syncGoal(goals.activeGoal!, goals.goalSeq)
  goals.markGoalAck(ack)
  const scheduler = new DecisionScheduler({
    goals,
    perception: new PerceptionRouter('sensors'),
    cerebellum: new Cerebellum({ async chatStream() { return {} } }),
    env,
  })
  let current = true
  let criticalWake: Promise<unknown> | undefined
  const wakeManager = new WakeManager({
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    onFreeze: () => { current = false },
    buildBundle: (events) => ({ episodeId: reset.episodeId, epoch: goals.epoch, events }),
    onWake: () => undefined,
  })
  env.onPreempt = () => {
    criticalWake = wakeManager.emit({ code: 'COLLISION_ESTOP', lockId: 'lock-preempt' })
  }

  const accepted = await scheduler.replaceGoals([{ ...makeGoal('stale-goal', 'GRASP'), epoch: 1 }], 2, () => current)
  await criticalWake
  assert.equal(accepted, false)
  assert.equal(goals.activeGoal?.goalId, 'current-goal')
  assert.equal(goals.pending.some((goal) => goal.goalId === 'stale-goal'), false)
  assert.equal(goals.epoch, 1)
  scheduler.stop()
  wakeManager.abort()
})

test('P0 during goal_ack discards the stale Goal and its facts patch', async () => {
  class SyncRaceEnv extends SuccessMockRobotEnv {
    private injected = false

    async syncGoal(goal: Goal, goalSeq: number) {
      const ack = await super.syncGoal(goal, goalSeq)
      if (goal.goalId === 'stale-goal' && !this.injected) {
        this.injected = true
        this.triggerCollision('COLLISION_ESTOP')
      }
      return ack
    }
  }

  const env = new SyncRaceEnv()
  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain([
      response('REPLACE_ALL', [makeGoal('stale-goal', 'ALIGN')], {
        facts_patch: ['stale_plan: must not persist'],
      }),
      response('TASK_FAIL', [], { fail_reason: 'The critical lock could not be recovered.' }),
    ]),
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 1000,
  })
  const result = await agent.run('Align with the cube.', 'PickCube-v1')
  assert.equal(result.status, 'failed')
  assert.equal(result.facts.includes('stale_plan: must not persist'), false)
  assert.equal(agent.goals.activeGoal, undefined)
  assert.equal(agent.goals.pending.length, 0)
  assert.equal(agent.brain.brainMessages.length, 2)
})

test('timeout stops scheduler and WakeManager before evaluation starts', async () => {
  class TerminalProbeEnv extends MockRobotEnv {
    agent?: RuaAgent
    stateAtEvaluation?: { schedulerStopped: boolean; wakeManagerStopped: boolean }

    async evaluate() {
      this.stateAtEvaluation = {
        schedulerStopped: this.agent?.scheduler?.isStopped ?? false,
        wakeManagerStopped: this.agent?.wakeManager?.isStopped ?? false,
      }
      return { success: false, score: 0 }
    }
  }

  const env = new TerminalProbeEnv()
  const pendingBrain: Model = {
    async chat(_messages, _tools, signal) {
      return await new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () => reject(new Error('Brain request aborted.')), { once: true })
      })
    },
    async chatStream() { return {} },
  }
  const agent = new RuaAgent({
    env,
    brainModel: pendingBrain,
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 15,
    terminalTimeoutMs: 50,
  })
  env.agent = agent
  const result = await agent.run('Wait until the episode is stopped.', 'PickCube-v1')
  assert.equal(result.status, 'failed')
  assert.equal(result.reason, 'run_timeout')
  assert.deepEqual(env.stateAtEvaluation, { schedulerStopped: true, wakeManagerStopped: true })
})

test('RobotEnv close clears heartbeat, listeners, pending waiters, and the WebSocket', async () => {
  const env = new ManiSkillRobotEnv('http://127.0.0.1:8000')
  type EnvInternals = {
    heartbeat?: ReturnType<typeof setInterval>
    listeners: Set<(frame: never) => void>
    reflexListeners: Set<(event: never) => void>
    waiters: Set<unknown>
    socket?: WebSocket
  }
  const internal = env as unknown as EnvInternals
  let heartbeatTicked = false
  internal.heartbeat = setInterval(() => { heartbeatTicked = true }, 5)
  env.subscribeTelemetry(() => undefined)
  env.onReflexEvent(() => undefined)
  const pendingWaiter = env.waitForWireMessage(() => false, 30_000)
  const pendingRejection = assert.rejects(pendingWaiter, /closed/i)
  let closeCalls = 0
  internal.socket = {
    readyState: 1,
    close() { closeCalls++ },
  } as unknown as WebSocket

  env.close()
  await env.close()
  await pendingRejection
  await new Promise((resolve) => setTimeout(resolve, 15))
  assert.equal(internal.heartbeat, undefined)
  assert.equal(internal.listeners.size, 0)
  assert.equal(internal.reflexListeners.size, 0)
  assert.equal(internal.waiters.size, 0)
  assert.equal(internal.socket, undefined)
  assert.equal(closeCalls, 1)
  assert.equal(heartbeatTicked, false)

  const mock = new MockRobotEnv()
  await mock.reset()
  let telemetryCount = 0
  mock.subscribeTelemetry(() => telemetryCount++)
  mock.close()
  mock.sampleTelemetry()
  assert.equal(telemetryCount, 0)
})

test('Brain history stays append-only through six wakes and compacts after the threshold with persisted facts', async () => {
  let turn = 0
  const brain = new Brain({
    async chat() {
      turn++
      return {
        content: response('TASK_DONE', [], {
          facts_patch: ['milestone: completed stage ' + turn],
        }),
      }
    },
  })
  brain.reset('Move each item into the marked tray.', { episodeId: 'E-memory', task: 'StackCube-v1' })
  const fixedPrefix = JSON.stringify(brain.brainMessages.slice(0, 2))
  for (let index = 1; index <= 6; index++) {
    const frame = {
      episodeId: 'E-memory',
      epoch: 0,
      goalId: '',
      observationId: index,
      captureMonoMs: index * 500,
      sensor: { holdState: 'OPEN' as const },
      mosaicJpegB64: 'aGVsbG8=',
      rawSummary: { slipRate: 0 },
    }
    const turnResult = await brain.plan({ episodeId: 'E-memory', epoch: 0, events: [{ code: 'PLAN_COMPLETED' }], causalKeyframes: [frame] })
    brain.commitTurn(turnResult.rawText, turnResult.factsPatch)
  }
  assert.equal(JSON.stringify(brain.brainMessages.slice(0, 2)), fixedPrefix)
  assert.equal(brain.epoch, 0)
  const firstSix = brain.brainMessages.slice()
  const seventhFrame = {
    episodeId: 'E-memory',
    epoch: 0,
    goalId: '',
    observationId: 7,
    captureMonoMs: 3500,
    sensor: { holdState: 'OPEN' as const },
    mosaicJpegB64: 'aGVsbG8=',
    rawSummary: { slipRate: 0 },
  }
  const finalTurn = await brain.plan({ episodeId: 'E-memory', epoch: 0, events: [{ code: 'PLAN_COMPLETED' }], causalKeyframes: [seventhFrame] } satisfies WakeBundle)
  brain.commitTurn(finalTurn.rawText, finalTurn.factsPatch)
  assert.equal(JSON.stringify(brain.brainMessages.slice(0, 2)), fixedPrefix)
  assert.ok(brain.brainMessages.length < firstSix.length + 2)
  assert.equal(brain.epoch, 1)
  const memoryEntry = brain.brainMessages.find((message) =>
    message.role === 'user' && typeof message.content === 'string' && message.content.startsWith('[EPISODE_MEMORY]'),
  )
  assert.ok(memoryEntry)
  assert.equal(typeof memoryEntry?.content === 'string' && memoryEntry.content.includes('milestone: completed stage 6'), true)
})

test('LOOKAHEAD_REQUEST triggers P2 Brain APPEND on the last remaining goal without pausing Cerebellum', async () => {
  const env = new SuccessMockRobotEnv()
  const wakeEventsSeen: string[][] = []
  let brainCall = 0
  const responses = [
    response('REPLACE_ALL', [makeGoal('G1', 'ALIGN'), makeGoal('G2', 'GRASP')]),
    response('APPEND', [makeGoal('G3', 'TRANSPORT')]),
    response('TASK_DONE'),
  ]
  const brainModel: Model = {
    async chat(messages) {
      const last = messages.at(-1)
      const text = typeof last?.content === 'string'
        ? last.content
        : Array.isArray(last?.content)
          ? last.content.filter((p) => p.type === 'text').map((p) => p.text).join('\n')
          : ''
      const matches = [...text.matchAll(/"code":"([A-Z_]+)"/g)].map((m) => m[1])
      wakeEventsSeen.push(matches)
      const content = responses[Math.min(brainCall, responses.length - 1)]
      brainCall++
      return { content }
    },
    async chatStream(_messages, { onDelta }) {
      onDelta('done\n')
      return {}
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const result = await agent.run('Align, grasp, and transport the cube.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.equal(result.evaluation?.success, true)
  assert.equal(result.epoch, 1, 'P2 lookahead APPEND must not bump epoch or preempt Cerebellum')
  assert.ok(wakeEventsSeen.some((codes) => codes.includes('LOOKAHEAD_REQUEST')), JSON.stringify(wakeEventsSeen))
})

test('recovery denial retries bounded times instead of immediately failing the episode', async () => {
  class DenyOnceEnv extends SuccessMockRobotEnv {
    recoveryAttempts = 0

    override async requestRecovery(episodeId: string, requestId: string, lockId: string) {
      this.recoveryAttempts++
      if (this.recoveryAttempts === 1) {
        return { type: 'recovery_ack' as const, episodeId, requestId, lockId, approved: false, locked: true, reason: 'residual_motion' }
      }
      return super.requestRecovery(episodeId, requestId, lockId)
    }
  }

  const env = new DenyOnceEnv({ recoveryApproved: true })
  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain([
      response('REPLACE_ALL', [makeGoal('G1', 'GRASP')]),
      response('REPLACE_ALL', [makeGoal('G2', 'GRASP', 'firm')], { request_recovery: true }),
      response('REPLACE_ALL', [makeGoal('G3', 'GRASP', 'firm')], { request_recovery: true, facts_patch: ['retry: recovered on attempt 2'] }),
      response('TASK_DONE'),
    ]),
    cerebellumModel: deterministicCerebellum(() => { env.triggerCollision('GRIP_LOST') }),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    recoveryRetryDelayMs: 5,
    maxRecoveryDenials: 3,
    timeoutMs: 3000,
  })
  const result = await agent.run('Recover after a transient recovery denial.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.equal(env.recoveryAttempts, 2)
  assert.equal(result.facts.includes('retry: recovered on attempt 2'), true)
})

test('recordSensor deduplicates stationary identical telemetry frames while keeping keyframes on state or image change', () => {
  const savedFrames: string[] = []
  const fakeTrace = {
    frame(_img: unknown, text: string) { savedFrames.push(text) },
    robotSensor() {},
  }
  const agent = new RuaAgent({
    env: new MockRobotEnv(),
    brainModel: scriptedBrain([response('TASK_DONE')]),
    cerebellumModel: deterministicCerebellum(),
    trace: fakeTrace as never,
  })
  const internal = agent as unknown as { recordSensor(frame: Record<string, unknown>): void }
  const base = {
    episodeId: 'E-dedup',
    epoch: 1,
    goalId: 'G1',
    physicsStep: 10,
    captureMonoMs: 1000,
    sensor: { holdState: 'OPEN', contactState: 'FREE', reflexLocked: false },
    mosaicJpegB64: Buffer.from('same-jpeg-bytes').toString('base64'),
  }
  internal.recordSensor({ ...base, observationId: 1 })
  internal.recordSensor({ ...base, observationId: 2 })
  internal.recordSensor({ ...base, observationId: 3 })
  assert.equal(savedFrames.length, 1, 'identical stationary frames must be deduplicated')

  internal.recordSensor({ ...base, observationId: 4, physicsStep: 15 })
  assert.equal(savedFrames.length, 2, 'physicsStep change must save a keyframe')

  internal.recordSensor({ ...base, observationId: 5, physicsStep: 15, sensor: { ...base.sensor, holdState: 'HOLDING' } })
  assert.equal(savedFrames.length, 3, 'holdState change must save a keyframe')

  internal.recordSensor({ ...base, observationId: 6, physicsStep: 15, sensor: { ...base.sensor, holdState: 'HOLDING' }, mosaicJpegB64: Buffer.from('new-jpeg-bytes').toString('base64') })
  assert.equal(savedFrames.length, 4, 'image buffer change must save a keyframe')
})

test('run timeout aborts a hung reset and vision mode filters causalKeyframes', async () => {
  let resetAborted = false
  class HungResetEnv extends MockRobotEnv {
    override async reset(_task?: string, signal?: AbortSignal) {
      return await new Promise<never>((_resolve, reject) => {
        signal?.addEventListener('abort', () => {
          resetAborted = true
          reject(new Error('Reset aborted.'))
        }, { once: true })
      })
    }
  }
  const agent = new RuaAgent({
    env: new HungResetEnv(),
    brainModel: scriptedBrain([response('TASK_DONE')]),
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 20,
    terminalTimeoutMs: 30,
    evaluationTimeoutMs: 30,
  })
  const result = await agent.run('Test hung reset timeout.', 'PickCube-v1')
  assert.equal(result.status, 'failed')
  assert.equal(result.reason, 'run_timeout')
  assert.equal(resetAborted, true)

  const vision = new PerceptionRouter('vision')
  vision.route({
    episodeId: 'E-vis',
    epoch: 1,
    goalId: 'G1',
    observationId: 1,
    captureMonoMs: 500,
    sensor: { holdState: 'HOLDING', centerDepthCm: 12.5 },
    rawSummary: { contactForceN: 5.0 },
  })
  assert.equal(vision.causalKeyframes.length, 1)
  assert.equal(vision.causalKeyframes[0].sensor.holdState, 'unknown')
  assert.equal(vision.causalKeyframes[0].rawSummary, undefined)
  assert.equal(vision.causalKeyframes[0].sensor.spatialMemory, 'unknown')
})

test('Brain spatial_memory_patch syncs to environment and appears in Cerebellum SENSOR_PACKET', async () => {
  const env = new MockRobotEnv()
  const seenCerebellumPackets: string[] = []
  const brain = scriptedBrain([
    JSON.stringify({
      diagnosis: 'Recording measured green cube anchor and planning alignment.',
      facts_patch: ['target: green_cube recorded'],
      spatial_memory_patch: {
        upsert: [{ id: 'green_cube', posCm: [9.6, 1.6, 4.0], source: 'base_rgbd', radiusCm: 2.0, attached: false }],
      },
      queue_op: 'REPLACE_ALL',
      request_recovery: false,
      goals: [
        {
          goalId: 'G-smem-1',
          kind: 'INSPECT',
          objective: 'Confirm shared spatial memory visibility.',
          visualAnchor: 'green cube',
          constraints: { maxStepCm: 5, speedScale: 0.5 },
          successCriteria: 'Target confirmed.',
          successChecks: [{ field: 'zCm', op: 'gte', value: 5 }],
          abortConditions: [],
          timeoutMs: 5000,
        },
      ],
    }),
    response('TASK_DONE'),
  ])
  const cerebellum = {
    async chatStream(messages: Parameters<Model['chatStream']>[0], { onDelta }: Parameters<Model['chatStream']>[1]) {
      const last = messages.at(-1)?.content
      const text = Array.isArray(last) ? last.find((p) => p.type === 'text')?.text ?? '' : String(last ?? '')
      seenCerebellumPackets.push(text)
      onDelta('Green cube anchor is available in spatial memory.\ndone\n')
      return { usage: { prompt_tokens: 50, completion_tokens: 10 } }
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel: brain,
    cerebellumModel: cerebellum,
    timeoutMs: 5000,
  })
  const result = await agent.run('Verify shared spatial memory.', 'StackCube-v1')
  assert.equal(result.status, 'done')
  assert.ok(seenCerebellumPackets.length >= 1)
  assert.match(seenCerebellumPackets[0], /SPATIAL_MEMORY: green_cube: pos=\(9\.6, 1\.6, 4\)cm state=VISIBLE src=base_rgbd/)
})

test('Brain strips bulky duplicate spatialMemory and localHeightmap from historical causalKeyframes', async () => {
  const { Brain } = await import('../src/brain/agent.ts')
  let capturedPrompt = ''
  const brain = new Brain({
    async chat(messages) {
      const last = messages.at(-1)?.content
      capturedPrompt = Array.isArray(last)
        ? last.filter((p) => p.type === 'text').map((p) => p.text).join('\n')
        : String(last ?? '')
      return { content: response('TASK_DONE') }
    },
  })
  brain.reset('Check keyframe compaction.', { episodeId: 'E-kf' })
  const sharedSensor = {
    eePosCm: [1, 2, 10] as [number, number, number],
    holdState: 'HOLDING' as const,
    spatialMemory: [{ id: 'green_cube', posCm: [9, 1, 4] as [number, number, number], state: 'VISIBLE' as const, source: 'base_rgbd', lastSeenObsId: 5, uncertaintyCm: 0.25 }],
    localHeightmap: { size: 7, cellCm: 1.5, originBaseCm: [1, 2] as [number, number], gridCm: [[0]] },
  }
  await brain.plan({
    episodeId: 'E-kf',
    epoch: 1,
    events: [{ code: 'PLAN_COMPLETED', priority: 'P2' }],
    latestSensor: sharedSensor,
    causalKeyframes: [
      { episodeId: 'E-kf', epoch: 1, goalId: 'G1', observationId: 4, captureMonoMs: 1000, sensor: sharedSensor },
      { episodeId: 'E-kf', epoch: 1, goalId: 'G1', observationId: 5, captureMonoMs: 1500, sensor: sharedSensor },
    ],
  })
  const kfLines = capturedPrompt.split('\n').filter((line) => line.startsWith('Causal keyframe #'))
  assert.equal(kfLines.length, 2)
  for (const line of kfLines) {
    assert.equal(line.includes('spatialMemory'), false, 'causal keyframe should omit duplicate spatialMemory')
    assert.equal(line.includes('localHeightmap'), false, 'causal keyframe should omit duplicate localHeightmap')
    assert.equal(line.includes('HOLDING'), true, 'causal keyframe should retain core causal sensor state')
  }
  assert.equal(capturedPrompt.includes('"spatialMemory"'), true, 'latestSensor must still include full spatialMemory')
})

test('Brain EXPLORE session runs HD measure + motion, returns, summarizes, and resumes planning', async () => {
  const env = new MockRobotEnv()
  const brainReplies = [
    // 1) Initial wake -> request EXPLORE
    JSON.stringify({
      diagnosis: 'Hole feature is unclear at 256x256; start HD explore.',
      queue_op: 'EXPLORE',
      explore_objective: 'Inspect candidate hole in 512x512 HD.',
      request_recovery: false,
      goals: [],
    }),
    // 2) Explore step 1 -> measure_pixel in 512x512
    JSON.stringify({ thought: 'Measure hole rim', op: 'measure_pixel', args: ['base', 260, 220] }),
    // 3) Explore step 2 -> bounded non-contact move
    JSON.stringify({ thought: 'Shift slightly for side angle', op: 'move_delta', args: [2, 0, 0] }),
    // 4) Explore step 3 -> end explore and return
    JSON.stringify({ thought: 'Enough evidence collected', end: true, reason: 'evidence_collected' }),
    // 5) REVIEWING -> verified explore_summary + spatial_memory_patch
    JSON.stringify({
      observations: [{ object: 'hole_rim', measurementId: 1 }],
      inferences: ['Confirmed hole rim in 512x512 HD.'],
      facts_patch: ['hole_status: verified via EXPLORE'],
      spatial_memory_patch: {
        upsert: [{ id: 'hole_rim', posCm: [0.04, 0.36, 4.0], source: 'base_rgbd' }],
      },
    }),
    // 6) Post-explore wake -> sees exploreSummaries & completes
    response('TASK_DONE'),
  ]
  const seenBrainPrompts: string[] = []
  const brain = {
    async chat(messages: Parameters<Model['chat']>[0]) {
      const last = messages.at(-1)?.content
      const text = Array.isArray(last)
        ? last.filter((p) => p.type === 'text').map((p) => p.text).join('\n')
        : String(last ?? '')
      seenBrainPrompts.push(text)
      return { content: brainReplies.shift() ?? response('TASK_DONE') }
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel: brain,
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 5000,
  })
  const result = await agent.run('Inspect and insert peg.', 'PegInsertionSide-v1')
  assert.equal(result.status, 'done')
  assert.ok(result.facts.some((f) => f.includes('hole_status: verified via EXPLORE')))
  // Final wake prompt must include the persisted exploreSummaries
  const finalWakePrompt = seenBrainPrompts.at(-1) ?? ''
  assert.equal(finalWakePrompt.includes('exploreSummaries'), true)
  assert.equal(finalWakePrompt.includes('hole_rim'), true)
})

test('Brain validator rejects lift goal missing zCm successCheck and repairs automatically', async () => {
  const { Brain } = await import('../src/brain/agent.ts')
  let calls = 0
  const brain = new Brain({
    async chat() {
      calls++
      if (calls === 1) {
        return {
          content: JSON.stringify({
            diagnosis: 'Grasp and lift peg.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [{
              goalId: 'G-lift-bad',
              kind: 'GRASP',
              objective: 'Grasp the peg and lift it clear of the table.',
              visualAnchor: 'peg center',
              constraints: { maxStepCm: 5, speedScale: 0.5, holdProfile: 'normal' },
              successCriteria: 'Peg is held and lifted clear of the table.',
              successChecks: [{ field: 'holdState', op: 'eq', value: 'HOLDING' }],
              abortConditions: [],
              timeoutMs: 300,
            }],
          }),
        }
      }
      return {
        content: JSON.stringify({
          diagnosis: 'Grasp and lift peg with zCm check.',
          queue_op: 'REPLACE_ALL',
          request_recovery: false,
          goals: [{
            goalId: 'G-lift-ok',
            kind: 'GRASP',
            objective: 'Grasp the peg and lift it clear of the table.',
            visualAnchor: 'peg center',
            constraints: { maxStepCm: 5, speedScale: 0.5, holdProfile: 'normal' },
            successCriteria: 'Peg is held and lifted clear of the table.',
            successChecks: [
              { field: 'holdState', op: 'eq', value: 'HOLDING' },
              { field: 'zCm', op: 'gte', value: 10 },
            ],
            abortConditions: [],
            timeoutMs: 10000,
          }],
        }),
      }
    },
  })
  brain.reset('Test lift check consistency.', { episodeId: 'E-lift' })
  const turn = await brain.plan({ episodeId: 'E-lift', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] })
  assert.equal(calls, 2, 'validator should trigger repair when lift goal lacks zCm check')
  assert.equal(turn.plan.goals[0].goalId, 'G-lift-ok')
  assert.equal(turn.plan.goals[0].successChecks?.length, 2)
})

test('non-GRASP hold-preserving lift goal is allowed and Brain validation failure retries instead of aborting', async () => {
  let calls = 0
  const env = new MockRobotEnv()
  const brain = {
    async chat() {
      calls++
      // First 3 calls fail schema validation (initial + 2 repairs) -> should trigger BRAIN_REPLAN_RETRY, not immediate fail
      if (calls <= 3) {
        return { content: '{"diagnosis":"bad","queue_op":"REPLACE_ALL","request_recovery":false,"goals":[]}' }
      }
      // 4th call returns a TRANSPORT goal mentioning raise/clear with holdState==HOLDING (no zCm required)
      if (calls === 4) {
        return {
          content: JSON.stringify({
            diagnosis: 'Raise held peg slightly to clear sightline.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [{
              goalId: 'G-clear-view',
              kind: 'TRANSPORT',
              objective: 'Raise the held peg to clear the box sightline.',
              visualAnchor: 'box face',
              constraints: { maxStepCm: 5, speedScale: 0.5, holdProfile: 'normal' },
              successCriteria: 'Held peg raised clear of sightline.',
              successChecks: [{ field: 'holdState', op: 'eq', value: 'HOLDING' }],
              abortConditions: [],
              timeoutMs: 300,
            }],
          }),
        }
      }
      return { content: response('TASK_DONE') }
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel: brain,
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 5000,
  })
  const result = await agent.run('Retry after invalid Brain JSON.', 'PegInsertionSide-v1')
  assert.equal(result.status, 'done')
  assert.ok(calls >= 5)
})

test('Brain can request VIEW_BASE_DEPTH on demand and vision mode blocks it cleanly', async () => {
  const seenPrompts: string[] = []
  let depthRequested = 0
  class DepthTrackingEnv extends MockRobotEnv {
    override async highResSnapshot(signal?: AbortSignal, options?: { includeBaseDepth?: boolean }) {
      if (options?.includeBaseDepth) depthRequested++
      const snap = await super.highResSnapshot(signal, options)
      if (options?.includeBaseDepth) {
        return { ...snap, baseHeightRgb: Buffer.from('fake-height-jpeg').toString('base64') }
      }
      return snap
    }
  }
  const env = new DepthTrackingEnv()
  let calls = 0
  const brain = {
    async chat(messages: Array<{ role: string; content: unknown }>) {
      calls++
      const last = messages.at(-1)
      seenPrompts.push(typeof last?.content === 'string' ? last.content : JSON.stringify(last?.content))
      if (calls === 1) {
        return {
          content: JSON.stringify({
            diagnosis: 'Need fixed base height map to verify 3D uprightness.',
            queue_op: 'VIEW_BASE_DEPTH',
            request_recovery: false,
            goals: [],
          }),
        }
      }
      return { content: response('TASK_DONE') }
    },
  }
  const agent = new RuaAgent({
    env,
    brainModel: brain,
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 5000,
  })
  const result = await agent.run('Verify upright peg with base depth.', 'LiftPegUpright-v1')
  assert.equal(result.status, 'done')
  assert.equal(depthRequested, 1)
  assert.match(seenPrompts[1] ?? '', /BASE_DEPTH_READY/)
  assert.match(seenPrompts[1] ?? '', /fixed base-camera height map Z/)

  // Vision mode must refuse VIEW_BASE_DEPTH without requesting depth
  let visionDepthRequested = 0
  let visionCalls = 0
  const visionSeen: string[] = []
  const visionEnv = new DepthTrackingEnv()
  const origSnap = visionEnv.highResSnapshot.bind(visionEnv)
  visionEnv.highResSnapshot = async (signal?: AbortSignal, options?: { includeBaseDepth?: boolean }) => {
    if (options?.includeBaseDepth) visionDepthRequested++
    return origSnap(signal, options)
  }
  const visionAgent = new RuaAgent({
    env: visionEnv,
    observationMode: 'vision',
    brainModel: {
      async chat(messages: Array<{ role: string; content: unknown }>) {
        visionCalls++
        const last = messages.at(-1)
        visionSeen.push(typeof last?.content === 'string' ? last.content : JSON.stringify(last?.content))
        if (visionCalls === 1) {
          return {
            content: JSON.stringify({
              diagnosis: 'Try requesting depth in vision mode.',
              queue_op: 'VIEW_BASE_DEPTH',
              request_recovery: false,
              goals: [],
            }),
          }
        }
        return { content: response('TASK_DONE') }
      },
    },
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 5000,
  })
  const visionResult = await visionAgent.run('Vision mode check.', 'LiftPegUpright-v1')
  assert.equal(visionResult.status, 'done')
  assert.equal(visionDepthRequested, 0)
  assert.match(visionSeen[1] ?? '', /BASE_DEPTH_UNAVAILABLE/)

  // Brain can also set constraints.includeBaseDepth: true on a Goal (and invalid non-boolean is rejected)
  const { Brain } = await import('../src/brain/agent.ts')
  let planCalls = 0
  const b = new Brain({
    async chat() {
      planCalls++
      return {
        content: JSON.stringify({
          diagnosis: 'Enable 3-tile base depth view for Cerebellum during uprighting.',
          queue_op: 'REPLACE_ALL',
          request_recovery: false,
          goals: [{
            goalId: 'G-depth-tile',
            kind: 'PLACE',
            objective: 'Place upright using live base height tile.',
            visualAnchor: 'peg',
            constraints: { maxStepCm: 5, speedScale: 0.5, holdProfile: 'normal', keepLevel: false, includeBaseDepth: planCalls === 1 ? ('yes' as unknown as boolean) : true },
            successCriteria: 'Placed upright.',
            abortConditions: [],
            timeoutMs: 10000,
          }],
        }),
      }
    },
  })
  b.reset('Test includeBaseDepth constraint.', { episodeId: 'E-bd' })
  const turn = await b.plan({ episodeId: 'E-bd', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] })
  assert.equal(planCalls, 2)
  assert.equal(turn.plan.goals[0].constraints.includeBaseDepth, true)
})

test('RUA-02: exploreAction transport error reconciles PC explore state before resuming normal dispatch', async () => {
  // Case 1: exploreAction throws lost-receipt error, but PC is still EXPLORING.
  // Mac must query health(), call exploreEnd() + fallback exploreSummary(), and ONLY THEN resume normal dispatch.
  const env = new MockRobotEnv()
  let endCalls = 0
  let summaryCalls = 0
  let rejectedNormalDuringExplore = 0
  const origAction = env.exploreAction.bind(env)
  const origEnd = env.exploreEnd.bind(env)
  const origSummary = env.exploreSummary.bind(env)
  const origSubmit = env.submitOpcode.bind(env)

  env.exploreAction = async (req) => {
    await origAction(req) // PC executed it, then response was lost!
    throw new Error('WebSocket closed before explore_action_ack')
  }
  env.exploreEnd = async (req) => {
    endCalls++
    return origEnd(req)
  }
  env.exploreSummary = async (payload) => {
    summaryCalls++
    return origSummary(payload)
  }
  env.submitOpcode = async (action) => {
    const h = await env.health()
    if (h.exploreState && h.exploreState !== 'NORMAL') {
      rejectedNormalDuringExplore++
    }
    return origSubmit(action)
  }

  const brainReplies = [
    JSON.stringify({
      diagnosis: 'Start explore.',
      queue_op: 'EXPLORE',
      explore_objective: 'Check target',
      request_recovery: false,
      goals: [],
    }),
    JSON.stringify({ thought: 'Shift arm', op: 'move_delta', args: [2, 0, 0] }),
    response('TASK_DONE'),
  ]
  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain(brainReplies),
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 5000,
    coalesceMs: { P0: 0, P1: 10, P2: 10 },
  })
  const result = await agent.run('Test explore disconnect reconciliation.', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.ok(endCalls >= 1, 'Mac must call exploreEnd to release PC explore session after exploreAction error')
  assert.ok(summaryCalls >= 1, 'Mac must submit fallback exploreSummary to transition PC from REVIEWING to NORMAL')
  assert.equal(rejectedNormalDuringExplore, 0, 'Mac must never dispatch normal opcodes while PC explore is still active')
  const finalHealth = await env.health()
  assert.equal(finalHealth.exploreState, 'NORMAL')

  // Case 2: exploreAction throws AND PC health() is unreachable -> Mac must NOT call resumeFromExplore()
  const env2 = new MockRobotEnv()
  const origAction2 = env2.exploreAction.bind(env2)
  env2.exploreAction = async (req) => {
    await origAction2(req)
    throw new Error('Link lost during exploreAction')
  }
  env2.health = async () => {
    throw new Error('PC unreachable')
  }
  const agent2 = new RuaAgent({
    env: env2,
    brainModel: scriptedBrain([
      JSON.stringify({
        diagnosis: 'Start explore.',
        queue_op: 'EXPLORE',
        explore_objective: 'Check target',
        request_recovery: false,
        goals: [],
      }),
      JSON.stringify({ thought: 'Shift arm', op: 'move_delta', args: [2, 0, 0] }),
      response('TASK_DONE'),
    ]),
    cerebellumModel: deterministicCerebellum(),
    timeoutMs: 1500,
    coalesceMs: { P0: 0, P1: 10, P2: 10 },
  })
  let resumeCalls = 0
  const origRun = agent2.run.bind(agent2)
  // Observe scheduler.resumeFromExplore via prototype spy for this test instance
  const { DecisionScheduler } = await import('../src/runtime/decision-scheduler.ts')
  const origResume = DecisionScheduler.prototype.resumeFromExplore
  DecisionScheduler.prototype.resumeFromExplore = function (...args) {
    resumeCalls++
    return origResume.apply(this, args)
  }
  try {
    await origRun('Test unreachable PC during explore.', 'PickCube-v1')
  } finally {
    DecisionScheduler.prototype.resumeFromExplore = origResume
  }
  assert.equal(resumeCalls, 0, 'Mac must NOT resumeFromExplore when PC explore release cannot be confirmed')
})

test('D2 backbone: RuaAgent routes dual-arm goals to isolated left/right Cerebellums and tags trace spans with armId', async () => {
  const env = new MockRobotEnv()
  const origReset = env.reset.bind(env)
  const origSync = env.syncGoal.bind(env)
  const origSubmit = env.submitOpcode.bind(env)
  const syncedArms: Array<string | undefined> = []
  const submittedArms: Array<string | undefined> = []

  env.reset = async (task?: string) => {
    const res = await origReset(task)
    return { ...res, arms: ['left', 'right'] }
  }
  env.syncGoal = async (goal, seq) => {
    syncedArms.push(goal.armId)
    return origSync(goal, seq)
  }
  env.submitOpcode = async (action) => {
    submittedArms.push(action.armId)
    return origSubmit(action)
  }

  const tracedEvents: Array<Record<string, unknown>> = []
  const { Trace } = await import('../src/observability/trace.ts')
  const trace = new Trace(undefined, 'dual-arm-smoke', (ev) => tracedEvents.push(ev))

  const brainReplies = [
    JSON.stringify({
      diagnosis: 'Assign right arm then left arm in turn-taking order.',
      queue_op: 'REPLACE_ALL',
      request_recovery: false,
      goals: [
        {
          goalId: 'G_RIGHT',
          armId: 'right',
          kind: 'ALIGN',
          objective: 'Move right arm over green cube.',
          visualAnchor: 'green cube',
          constraints: { maxStepCm: 6, speedScale: 0.5, includeBaseDepth: false },
          successCriteria: 'Aligned.',
          abortConditions: [],
          timeoutMs: 10_000,
        },
        {
          goalId: 'G_LEFT',
          armId: 'left',
          kind: 'ALIGN',
          objective: 'Move left arm over blue cube.',
          visualAnchor: 'blue cube',
          constraints: { maxStepCm: 6, speedScale: 0.5, includeBaseDepth: true },
          successCriteria: 'Aligned.',
          abortConditions: [],
          timeoutMs: 10_000,
        },
      ],
    }),
    response('TASK_DONE'),
  ]

  const cerebellumModel: Model = {
    async chat() { return { content: 'done\n' } },
    async chatStream(_messages, { onDelta }) {
      onDelta('Moving arm slightly.\nmove_delta 1 0 0\ndone\n')
      return {}
    },
  }

  const agent = new RuaAgent({
    env,
    brainModel: scriptedBrain([
      response('REPLACE_ALL', [makeGoal('G_MISSING_ARM', 'ALIGN')]),
      ...brainReplies,
    ]),
    cerebellumModel,
    trace,
    timeoutMs: 5000,
    coalesceMs: { P0: 0, P1: 10, P2: 10 },
  })
  const result = await agent.run('Stack cubes with two arms.', 'TwoRobotStackCube-v1')
  assert.equal(result.status, 'done')
  assert.deepEqual(syncedArms, ['right', 'left'])
  assert.deepEqual(submittedArms, ['right', 'left'])
  const cerebStarts = tracedEvents.filter((e) => e.event === 'inference_start' && e.layer === 'cerebellum')
  assert.deepEqual(cerebStarts.map((e) => e.armId), ['right', 'left'])
})

test('D1.5 stateful dual-arm isolation: independent arm poses, hold states, worldRevision receipts, and armId trace logs', async () => {
  type ArmSt = {
    pos: [number, number, number]
    holdState: 'OPEN' | 'HOLDING'
    holdProfile: 'off' | 'firm'
  }
  const armStates: Record<'left' | 'right', ArmSt> = {
    left: { pos: [-4, -12, 18], holdState: 'OPEN', holdProfile: 'off' },
    right: { pos: [4, 12, 18], holdState: 'OPEN', holdProfile: 'off' },
  }
  let activeArm: 'left' | 'right' = 'left'
  let episodeId = 'dual-stateful-ep1'
  let obsId = 0
  let epoch = 0
  let goalId = ''
  let worldRevision = 0
  const obsArmById = new Map<number, 'left' | 'right'>()
  const listeners = new Set<(frame: TelemetryFrame) => void>()
  let latest: TelemetryFrame | undefined

  const makeFrame = (): TelemetryFrame => {
    obsId++
    obsArmById.set(obsId, activeArm)
    const cur = armStates[activeArm]
    const armsSnapshot = {
      left: {
        armId: 'left' as const,
        agentUid: 'mock-left',
        tcpWorldCm: [...armStates.left.pos] as [number, number, number],
        gripWidthCm: armStates.left.holdState === 'HOLDING' ? 4.0 : 8.0,
        grasped: armStates.left.holdState === 'HOLDING',
        holdState: armStates.left.holdState,
        holdProfile: armStates.left.holdProfile,
        locked: false,
        sensorValid: true,
      },
      right: {
        armId: 'right' as const,
        agentUid: 'mock-right',
        tcpWorldCm: [...armStates.right.pos] as [number, number, number],
        gripWidthCm: armStates.right.holdState === 'HOLDING' ? 4.0 : 8.0,
        grasped: armStates.right.holdState === 'HOLDING',
        holdState: armStates.right.holdState,
        holdProfile: armStates.right.holdProfile,
        locked: false,
        sensorValid: true,
      },
    }
    latest = {
      episodeId,
      armId: activeArm,
      worldRevision,
      arms: armsSnapshot,
      epoch,
      goalId,
      observationId: obsId,
      captureMonoMs: obsId * 100,
      physicsStep: obsId * 5,
      sensor: {
        eePosCm: [...cur.pos],
        eeRpyDeg: [180, 0, activeArm === 'left' ? 90 : -90],
        eeVelCmS: [0, 0, 0],
        holdState: cur.holdState,
        holdProfile: cur.holdProfile,
        gripWidthCm: cur.holdState === 'HOLDING' ? 4.0 : 8.0,
        contactState: 'FREE',
        contactForceN: 0,
        contactDir: 'none',
        contactSurface: 'none',
        activeReflexes: [],
        wsWarn: 'none',
        minJointMargin: 30,
        motionState: 'IDLE',
        reflexLocked: false,
        signals: [],
        activeArmId: activeArm,
        arms: armsSnapshot,
      },
    }
    return latest
  }

  const dualEnv: RobotEnv = {
    get latestTelemetry() { return latest },
    async reset(task?: string) {
      armStates.left = { pos: [-4, -12, 18], holdState: 'OPEN', holdProfile: 'off' }
      armStates.right = { pos: [4, 12, 18], holdState: 'OPEN', holdProfile: 'off' }
      activeArm = 'left'
      worldRevision = 0
      const observation = makeFrame()
      return { episodeId, task: task ?? 'TwoRobotStackCube-v1', arms: ['left', 'right'], observation }
    },
    async syncGoal(goal, goalSeq) {
      if (goal.armId !== 'left' && goal.armId !== 'right') {
        return { episodeId, epoch: goal.epoch, goalSeq, goalId: goal.goalId, locked: false, status: 'FAILED', note: 'missing_or_invalid_arm_id' }
      }
      activeArm = goal.armId
      epoch = goal.epoch
      goalId = goal.goalId
      makeFrame()
      return { episodeId, armId: activeArm, epoch, goalSeq, goalId, locked: false }
    },
    async submitOpcode(action) {
      const obsArm = obsArmById.get(action.observationId)
      if (action.armId !== activeArm || obsArm !== activeArm) {
        const telemetry = makeFrame()
        return {
          receipt: {
            episodeId, armId: action.armId, worldRevision, epoch: action.epoch, goalId: action.goalId,
            id: action.id, status: 'STALE', note: 'observation_arm_mismatch',
          },
          telemetry,
        }
      }
      const st = armStates[activeArm]
      if (action.op === 'move_delta') {
        const [dx, dy, dz] = action.args as number[]
        st.pos = [st.pos[0] + dx, st.pos[1] + dy, st.pos[2] + dz]
        worldRevision++
      } else if (action.op === 'grip' && action.args[0] === 'hold') {
        st.holdState = 'HOLDING'
        st.holdProfile = 'firm'
        worldRevision++
      }
      const telemetry = makeFrame()
      return {
        receipt: {
          episodeId,
          armId: activeArm,
          worldRevision,
          epoch: action.epoch,
          goalId: action.goalId,
          id: action.id,
          status: 'COMPLETED',
          note: st.holdState === 'HOLDING' && action.op === 'grip' ? 'HOLDING' : 'COMPLETED',
          completionObservationId: telemetry.observationId,
          completedMonoMs: telemetry.captureMonoMs,
        },
        telemetry,
      }
    },
    subscribeTelemetry(listener) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    async requestRecovery(_ep, requestId, lockId) {
      return { episodeId, requestId, lockId, approved: true, locked: false }
    },
    async preempt(req) {
      return { ...req, cancelled: true }
    },
    async highResSnapshot() {
      return { type: 'snapshot', observation: latest }
    },
    async evaluate() {
      return { success: true, score: 1 }
    },
    async health() {
      return { healthy: true, episodeId, activeArmId: activeArm, worldRevision }
    },
    close() {},
  }

  const tracedEvents: Array<Record<string, unknown>> = []
  const { Trace } = await import('../src/observability/trace.ts')
  const trace = new Trace(undefined, 'dual-arm-d15', (ev) => tracedEvents.push(ev))

  const cerebellumModel: Model = {
    async chat() { return { content: 'done\n' } },
    async chatStream(messages, { onDelta }) {
      const userMsgs = messages
        .filter((m) => m.role === 'user')
        .map((m) => (typeof m.content === 'string' ? m.content : JSON.stringify(m.content)))
      const goalBrief = userMsgs[0] ?? ''
      const latestSensor = userMsgs.at(-1) ?? ''
      if (goalBrief.includes('G_L_HOLD')) {
        if (latestSensor.includes('GRIP: state=HOLDING')) {
          onDelta('Left arm holding verified.\ndone\n')
        } else {
          onDelta('Grasping with left arm.\ngrip hold firm\ndone\n')
        }
      } else if (goalBrief.includes('G_R_SHIFT')) {
        if (latestSensor.includes('pos=(6, 12, 18)cm')) {
          onDelta('Right arm shifted.\ndone\n')
        } else {
          onDelta('Moving right arm.\nmove_delta 2 0 0\ndone\n')
        }
      } else {
        onDelta('Verified.\ndone\n')
      }
      return {}
    },
  }

  const brainReplies = [
    JSON.stringify({
      diagnosis: 'Left arm grasps first, then right arm shifts independently.',
      queue_op: 'REPLACE_ALL',
      request_recovery: false,
      goals: [
        {
          goalId: 'G_L_HOLD',
          armId: 'left',
          kind: 'GRASP',
          objective: 'Grasp object with left arm.',
          visualAnchor: 'blue cube',
          constraints: { maxStepCm: 6, speedScale: 0.5, holdProfile: 'firm' },
          successCriteria: 'Left arm holding.',
          successChecks: [{ field: 'holdState', op: 'eq', value: 'HOLDING' }],
          abortConditions: [],
          timeoutMs: 10_000,
        },
        {
          goalId: 'G_R_SHIFT',
          armId: 'right',
          kind: 'ALIGN',
          objective: 'Shift right arm by +2 cm in X.',
          visualAnchor: 'green cube',
          constraints: { maxStepCm: 6, speedScale: 0.5 },
          successCriteria: 'Right arm moved.',
          abortConditions: [],
          timeoutMs: 10_000,
        },
      ],
    }),
    response('TASK_DONE'),
  ]

  const agent = new RuaAgent({
    env: dualEnv,
    brainModel: scriptedBrain(brainReplies),
    cerebellumModel,
    trace,
    timeoutMs: 5000,
    coalesceMs: { P0: 0, P1: 10, P2: 10 },
  })
  const result = await agent.run('Coordinate both arms.', 'TwoRobotStackCube-v1')
  assert.equal(
    result.status,
    'done',
    `Unexpected result=${JSON.stringify(result)} events=${JSON.stringify(tracedEvents.map((e) => ({ ev: e.event, armId: e.armId, op: e.op, status: e.status, note: e.note, reason: e.reason, goalId: e.goalId })))}`,
  )
  // Left arm stayed HOLDING at its original pose while right arm moved +2 cm in X
  assert.equal(armStates.left.holdState, 'HOLDING')
  assert.equal(armStates.left.holdProfile, 'firm')
  assert.deepEqual(armStates.left.pos, [-4, -12, 18])
  assert.equal(armStates.right.holdState, 'OPEN')
  assert.deepEqual(armStates.right.pos, [6, 12, 18])
  // Observability: robot_sensor and robot_action events carry armId and worldRevision
  const actionLogs = tracedEvents.filter((e) => e.event === 'robot_action')
  assert.deepEqual(actionLogs.map((e) => e.armId), ['left', 'right'])
  assert.deepEqual(actionLogs.map((e) => e.worldRevision), [1, 2])
  const sensorLogs = tracedEvents.filter((e) => e.event === 'robot_sensor')
  assert.ok(sensorLogs.some((e) => e.armId === 'left'))
  assert.ok(sensorLogs.some((e) => e.armId === 'right'))
})
