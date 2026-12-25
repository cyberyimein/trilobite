import test from 'node:test'
import assert from 'node:assert/strict'
import { DualArmCoordinator, formatArmWorldView, validateDualArmPlan, type DualArmEnvAdapter } from '../src/runtime/dual-arm-coordinator.ts'
import type { DualArmAction, DualArmGoal, DualArmId, DualArmReceipt, WorldSnapshot } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'

function makeGoal(goalId: string, armId: DualArmId, dependsOnGoalIds: string[] = []): DualArmGoal {
  return {
    goalId,
    armId,
    dependsOnGoalIds,
    epoch: 1,
    kind: 'TRANSPORT',
    objective: `Execute ${goalId} with ${armId} arm.`,
    visualAnchor: 'cube',
    constraints: { maxStepCm: 8, speedScale: 0.5 },
    successCriteria: 'Done.',
    abortConditions: [],
    timeoutMs: 10_000,
  }
}

function initialSnapshot(episodeId: string): WorldSnapshot {
  return {
    episodeId,
    worldRevision: 0,
    physicsStep: 0,
    controlStep: 0,
    frame: 'WORLD',
    worldLocked: false,
    arms: {
      left: {
        armId: 'left',
        agentUid: 'panda_wristcam-0',
        tcpWorldCm: [-3.8, -12.3, 18.2],
        tcpBaseCm: [62.7, 3.8, 18.2],
        tcpRpyDeg: [180, 0, 90],
        gripWidthCm: 8,
        grasped: false,
        contactForceN: 0,
        epoch: 1,
        goalId: null,
        locked: false,
        intent: { state: 'idle' },
      },
      right: {
        armId: 'right',
        agentUid: 'panda_wristcam-1',
        tcpWorldCm: [3.8, 12.3, 18.2],
        tcpBaseCm: [62.7, 3.8, 18.2],
        tcpRpyDeg: [180, 0, -90],
        gripWidthCm: 8,
        grasped: false,
        contactForceN: 0,
        epoch: 1,
        goalId: null,
        locked: false,
        intent: { state: 'idle' },
      },
    },
    objects: {
      cubeA: { posWorldCm: [0, -12, 2], sizeCm: 4, holders: [] },
      cubeB: { posWorldCm: [0, 12, 2], sizeCm: 4, holders: [] },
    },
  }
}

test('D2: validateDualArmPlan rejects missing armId, unknown dependency, and circular dependency', () => {
  const missingArm = { ...makeGoal('G1', 'left'), armId: '' as unknown as DualArmId }
  assert.equal(validateDualArmPlan([missingArm]).ok, false)

  const unknownDep = makeGoal('G1', 'left', ['G_NONEXISTENT'])
  assert.equal(validateDualArmPlan([unknownDep]).ok, false)

  const cycleA = makeGoal('GA', 'left', ['GB'])
  const cycleB = makeGoal('GB', 'right', ['GA'])
  const res = validateDualArmPlan([cycleA, cycleB])
  assert.equal(res.ok, false)
  if (!res.ok) assert.match(res.reason, /circular_dependency/)
})

test('D2: two independent Cerebellums read same WorldSnapshot with isolated histories and turn-taking dependencies', async () => {
  const snapshot = initialSnapshot('dual-ep-1')
  const executedOrder: Array<{ armId: DualArmId; goalId: string; op: string }> = []
  const seenPromptsByArm: Record<DualArmId, string[]> = { left: [], right: [] }

  const env: DualArmEnvAdapter = {
    async syncGoal(goal) {
      snapshot.arms[goal.armId].goalId = goal.goalId
      return { locked: false }
    },
    async submitOpcode(action: DualArmAction): Promise<DualArmReceipt> {
      executedOrder.push({ armId: action.armId, goalId: action.goalId, op: action.op })
      snapshot.worldRevision++
      snapshot.controlStep++
      snapshot.physicsStep += 5
      return {
        episodeId: action.episodeId,
        armId: action.armId,
        epoch: action.epoch,
        goalId: action.goalId,
        id: action.id,
        status: 'COMPLETED',
        note: 'COMPLETED',
        worldRevision: snapshot.worldRevision,
        physicsStep: snapshot.physicsStep,
        snapshot: structuredClone(snapshot),
      }
    },
    async captureWorldSnapshot() {
      return structuredClone(snapshot)
    },
  }

  const sharedModel: Model = {
    async chat() { return { content: 'done\n' } },
    async chatStream(messages, { onDelta }) {
      const text = messages
        .map((m) => (Array.isArray(m.content) ? m.content.filter((p) => p.type === 'text').map((p) => p.text).join('\n') : String(m.content ?? '')))
        .join('\n')
      if (text.includes('self=right')) {
        seenPromptsByArm.right.push(text)
        onDelta('Right arm moving cube B.\nmove_delta 2 0 0\ndone\n')
      } else {
        seenPromptsByArm.left.push(text)
        onDelta('Left arm stacking cube A.\nmove_delta 3 0 0\ndone\n')
      }
      return {}
    },
  }

  // Shared snapshot formatting injects distinct self/peer views from identical revision
  const leftView = formatArmWorldView(snapshot, 'left')
  const rightView = formatArmWorldView(snapshot, 'right')
  assert.match(leftView, /self=left peer=right/)
  assert.match(rightView, /self=right peer=left/)

  const coordinator = new DualArmCoordinator({
    episodeId: 'dual-ep-1',
    env,
    cerebellumModel: sharedModel,
  })

  // Pass left goal FIRST in array, but it depends on right goal -> right MUST execute first!
  const result = await coordinator.executeTurnTakingPlan([
    makeGoal('G_LEFT_STACK_A', 'left', ['G_RIGHT_PLACE_B']),
    makeGoal('G_RIGHT_PLACE_B', 'right', []),
  ])

  assert.deepEqual(result.completedGoalIds, ['G_RIGHT_PLACE_B', 'G_LEFT_STACK_A'])
  assert.deepEqual(executedOrder, [
    { armId: 'right', goalId: 'G_RIGHT_PLACE_B', op: 'move_delta' },
    { armId: 'left', goalId: 'G_LEFT_STACK_A', op: 'move_delta' },
  ])
  // Verify left & right Cerebellum histories are strictly isolated
  assert.equal(seenPromptsByArm.right.length, 1)
  assert.equal(seenPromptsByArm.left.length, 1)
  assert.match(seenPromptsByArm.left[0], /worldRevision=1/)
  assert.notEqual(coordinator.getCerebellum('left'), coordinator.getCerebellum('right'))
  assert.equal(coordinator.getLastReceipt('right')?.armId, 'right')
  assert.equal(coordinator.getLastReceipt('left')?.armId, 'left')
})

test('D2: cross-arm mismatched receipt is rejected immediately', async () => {
  const snapshot = initialSnapshot('dual-ep-2')
  const env: DualArmEnvAdapter = {
    async syncGoal() { return { locked: false } },
    async submitOpcode(action: DualArmAction): Promise<DualArmReceipt> {
      return {
        episodeId: action.episodeId,
        armId: action.armId === 'left' ? 'right' : 'left', // wrong arm!
        epoch: action.epoch,
        goalId: action.goalId,
        id: action.id,
        status: 'COMPLETED',
        worldRevision: 1,
        physicsStep: 5,
      }
    },
    async captureWorldSnapshot() { return structuredClone(snapshot) },
  }
  const model: Model = {
    async chat() { return { content: 'done\n' } },
    async chatStream(_messages, { onDelta }) {
      onDelta('Move.\nmove_delta 1 0 0\ndone\n')
      return {}
    },
  }
  const coordinator = new DualArmCoordinator({ episodeId: 'dual-ep-2', env, cerebellumModel: model })
  const res = await coordinator.executeTurnTakingPlan([makeGoal('G1', 'left')])
  assert.equal(res.failedGoalId, 'G1')
  assert.equal(res.reason, 'receipt_correlation_mismatch')
})
