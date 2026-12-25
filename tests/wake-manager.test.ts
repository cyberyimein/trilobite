import test from 'node:test'
import assert from 'node:assert/strict'
import { Brain } from '../src/brain/agent.ts'
import { DeterministicDetector, WakeManager, type WakeBundle } from '../src/runtime/wake-manager.ts'
import type { Goal } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'

const newerPlan = JSON.stringify({
  diagnosis: 'The latest lock event requires a fresh goal.',
  facts_patch: ['recovery_state: current lock observed'],
  queue_op: 'REPLACE_ALL',
  request_recovery: false,
  goals: [modelGoal('new-goal')],
})
const bundle = (): WakeBundle => ({ episodeId: 'E1', epoch: 0, events: [] })
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

function goal(goalId: string, timeoutMs = 100) : Goal {
  return {
    goalId,
    epoch: 0,
    kind: 'ALIGN',
    objective: 'Align with the object.',
    visualAnchor: 'The object beside the wrist crosshair.',
    constraints: {},
    successCriteria: 'The object is aligned.',
    abortConditions: [],
    timeoutMs,
  }
}

function modelGoal(goalId: string) {
  const { epoch: _epoch, ...candidate } = goal(goalId, 1000)
  return candidate
}

test('duplicate alerts inside the coalesce window make one wake with a deduplicated event summary', async () => {
  const observed: WakeBundle[] = []
  let wakeCalls = 0
  const manager = new WakeManager({
    coalesceMs: { P0: 2, P1: 15, P2: 2 },
    buildBundle: (events) => ({ ...bundle(), events }),
    onWake: (wake) => {
      wakeCalls++
      observed.push(wake)
    },
  })
  const first = manager.emit({ code: 'ALERT_SOFT', detail: 'Target is occluded.' })
  await wait(2)
  const second = manager.emit({ code: 'ALERT_SOFT', detail: 'Target is occluded.' })
  const third = manager.emit({ code: 'ALERT_SOFT', detail: 'A nearby object moved.' })
  await Promise.all([first, second, third])
  assert.equal(wakeCalls, 1)
  assert.equal(observed[0].events.length, 1)
  assert.equal(observed[0].events[0].code, 'ALERT_SOFT')
  assert.equal(observed[0].events[0].detail, 'Target is occluded. | A nearby object moved.')
})

test('P0 immediately aborts an in-flight lower-priority wake and preempts it', async () => {
  let started = false
  let aborted = false
  const order: string[] = []
  let markStarted!: () => void
  const startedPromise = new Promise<void>((resolve) => { markStarted = resolve })
  const manager = new WakeManager({
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    onFreeze: () => order.push('freeze'),
    buildBundle: (events) => ({ ...bundle(), events }),
    onWake: async (wake, context) => {
      const code = wake.events[0].code
      order.push('wake:' + code)
      if (code === 'PLAN_COMPLETED') {
        started = true
        markStarted()
        await new Promise<void>((resolve) => {
          context.signal.addEventListener('abort', () => {
            aborted = true
            resolve()
          }, { once: true })
        })
      }
    },
  })
  const low = manager.emit({ code: 'PLAN_COMPLETED' })
  await startedPromise
  assert.equal(started, true)
  const critical = manager.emit({ code: 'COLLISION_ESTOP', lockId: 'l1' })
  await Promise.all([low, critical])
  assert.equal(aborted, true)
  assert.equal(order[0], 'wake:PLAN_COMPLETED')
  assert.equal(order[1], 'freeze')
  assert.equal(order.includes('wake:COLLISION_ESTOP'), true)
})

test('deterministic detector fires timeout, progress stall, oscillation, and syntax streak events', () => {
  const events: string[] = []
  const detector = new DeterministicDetector((event) => events.push(event.code))
  detector.setActiveGoal(goal('G-timeout', 100), 10)
  assert.equal(detector.checkGoalTimeout(111), true)

  const stall = new DeterministicDetector((event) => events.push(event.code))
  for (let move = 0; move < 4; move++) stall.recordSpatialMove([0, 0, 0], [0.1, 0, 0], 0)
  assert.equal(events.includes('PROGRESS_STALL'), true)

  const oscillation = new DeterministicDetector((event) => events.push(event.code))
  const path: Array<[[number, number, number], [number, number, number]]> = [
    [[0, 0, 0], [1.1, 0, 0]],
    [[1.1, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [1.1, 0, 0]],
    [[1.1, 0, 0], [0, 0, 0]],
  ]
  for (const [from, to] of path) oscillation.recordSpatialMove(from, to, 1)
  assert.equal(events.includes('OSCILLATION_LOOP'), true)

  const squareEvents: string[] = []
  const square = new DeterministicDetector((event) => squareEvents.push(event.code))
  const squarePath: Array<[[number, number, number], [number, number, number]]> = [
    [[0, 0, 0], [1.1, 0, 0]],
    [[1.1, 0, 0], [1.1, 1.1, 0]],
    [[1.1, 1.1, 0], [0, 1.1, 0]],
    [[0, 1.1, 0], [0, 0, 0]],
  ]
  for (const [from, to] of squarePath) square.recordSpatialMove(from, to, 1)
  assert.equal(squareEvents.includes('OSCILLATION_LOOP'), false)

  const syntax = new DeterministicDetector((event) => events.push(event.code))
  syntax.recordCerebellumResult({ parseFailure: true })
  syntax.recordCerebellumResult({ noAction: true })
  assert.equal(syntax.recordCerebellumResult({ parseFailure: true }), true)
  assert.equal(events.includes('GOAL_TIMEOUT'), true)
  assert.equal(events.includes('SYNTAX_FAIL_STREAK'), true)
})

test('stale Brain response does not write facts or append its assistant response', async () => {
  const stalePlan = JSON.stringify({
    diagnosis: 'A stale response.',
    facts_patch: ['cube_physics: stale fact'],
    queue_op: 'REPLACE_ALL',
    request_recovery: false,
    goals: [modelGoal('old-goal')],
  })
  let calls = 0
  let releaseFirst!: () => void
  let markStarted!: () => void
  const started = new Promise<void>((resolve) => { markStarted = resolve })
  const model: Pick<Model, 'chat'> = {
    async chat() {
      calls++
      if (calls === 1) {
        markStarted()
        return await new Promise((resolve) => {
          releaseFirst = () => resolve({ content: stalePlan })
        })
      }
      return { content: newerPlan }
    },
  }
  const brain = new Brain(model)
  brain.reset('Pick up the cube.', { episodeId: 'E1', task: 'PickCube-v1', observationMode: 'sensors' })
  let activePlan: string[] = []
  const manager = new WakeManager({
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    buildBundle: (events) => ({ ...bundle(), events }),
    onWake: async (wake, context) => {
      const turn = await brain.plan(wake, context.signal)
      if (context.isCurrent()) {
        activePlan = turn.plan.goals.map((item) => item.goalId)
        brain.commitTurn(turn.rawText, turn.factsPatch)
      } else {
        brain.discardTurn(turn.rawText)
      }
    },
  })
  const lower = manager.emit({ code: 'PLAN_COMPLETED' })
  await started
  const critical = manager.emit({ code: 'GRIP_LOST', lockId: 'lock-1' })
  releaseFirst()
  await Promise.all([lower, critical])
  assert.deepEqual(brain.facts, ['recovery_state: current lock observed'])
  assert.deepEqual(activePlan, ['new-goal'])
  const assistants = brain.brainMessages.filter((message) => message.role === 'assistant')
  assert.equal(assistants.length, 1)
  assert.equal(assistants[0].content, newerPlan)
})

test('recovery approval for an old lock cannot clear a new lock', async () => {
  const manager = new WakeManager({
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    buildBundle: (events) => ({ ...bundle(), events }),
    onWake: () => undefined,
  })
  await manager.emit({ code: 'GRIP_LOST', lockId: 'l1' })
  const approval = manager.captureRecovery('l1')
  await manager.emit({ code: 'WATCHDOG_STOP', lockId: 'l2' })
  assert.equal(manager.isRecoveryCurrent(approval), false)
  assert.equal(manager.activeLockId, 'l2')
})

test('brainMessages returns a copied array so callers cannot replace the append-only prefix', () => {
  const brain = new Brain({ async chat() { return { content: JSON.stringify({ diagnosis: 'Done.', queue_op: 'TASK_DONE', request_recovery: false, goals: [] }) } } })
  brain.reset('Inspect the object.', { episodeId: 'E1', task: 'PickCube-v1' })
  const systemPrompt = brain.brainMessages[0].content
  const snapshot = brain.brainMessages
  snapshot[0] = { role: 'system', content: 'caller mutation' }
  snapshot.splice(1, 1)
  assert.equal(brain.brainMessages[0].content, systemPrompt)
  assert.equal(brain.brainMessages.length, 2)
})

test('P1 wake immediately aborts an in-flight P2 lookahead wake', async () => {
  let p2Aborted = false
  let p2Started!: () => void
  const waitP2 = new Promise<void>((resolve) => { p2Started = resolve })
  const seenCodes: string[] = []
  const manager = new WakeManager({
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    buildBundle: (events) => ({ ...bundle(), events }),
    onWake: async (b, ctx) => {
      const code = b.events[0].code
      seenCodes.push(code)
      if (code === 'LOOKAHEAD_REQUEST') {
        p2Started()
        await new Promise<void>((resolve) => {
          ctx.signal.addEventListener('abort', () => { p2Aborted = true; resolve() }, { once: true })
        })
      }
      return code
    },
  })
  const p2 = manager.emit({ code: 'LOOKAHEAD_REQUEST', priority: 'P2' })
  await waitP2
  const p1 = manager.emit({ code: 'ALERT_SOFT', priority: 'P1' })
  const [p2Res, p1Res] = await Promise.all([p2, p1])
  assert.equal(p2Aborted, true)
  assert.equal(p2Res.stale, true)
  assert.equal(p1Res.stale, false)
  assert.deepEqual(seenCodes, ['LOOKAHEAD_REQUEST', 'ALERT_SOFT'])
})

test('motion refusals wake once per goal and fine forward progress is not a stall', () => {
  const events: string[] = []
  const detector = new DeterministicDetector(e => events.push(e.code))
  detector.setActiveGoal(goal('fine'))
  for (let i=0; i<5; i++) detector.recordSpatialMove([i/10,0,0],[(i+1)/10,0,0],0)
  assert.deepEqual(events, [])
  for (let i=0; i<5; i++) {
    detector.recordMotionResult('move_delta','FAILED','JOINT_LIMIT')
    detector.recordMotionResult('measure_pixel','COMPLETED')
  }
  assert.deepEqual(events, ['PROGRESS_STALL'])
  detector.setActiveGoal(goal('next'))
  detector.recordMotionResult('rotate','FAILED')
  assert.equal(events.length, 1)
})
