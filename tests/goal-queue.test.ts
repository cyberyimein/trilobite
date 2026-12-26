import test from 'node:test'
import assert from 'node:assert/strict'
import { GoalQueue, evaluateSuccessChecks } from '../src/runtime/goal-queue.ts'
import type { Goal, SensorPacket } from '../src/contracts/robot-types.ts'

const goal = (goalId: string, epoch = 1): Goal => ({
  goalId,
  epoch,
  kind: 'ALIGN',
  objective: 'Center the cube under the gripper.',
  visualAnchor: 'red cube',
  constraints: {},
  successCriteria: 'The cube is centered.',
  abortConditions: [],
  timeoutMs: 1000,
})

test('replace, append, acknowledge, and advance maintain epoch and goal sequence', () => {
  const queue = new GoalQueue('E1')
  queue.replaceAll([goal('G1'), goal('G2')], 1)
  assert.equal(queue.epoch, 1)
  assert.equal(queue.goalSeq, 1)
  assert.equal(queue.activeGoal?.goalId, 'G1')
  assert.equal(queue.goalAcked, false)
  assert.equal(queue.markGoalAck({ episodeId: 'E1', epoch: 1, goalSeq: 1, goalId: 'G1', locked: false }), true)
  assert.equal(queue.goalAcked, true)
  assert.equal(queue.advance(10)?.goalId, 'G2')
  assert.equal(queue.goalSeq, 2)
  assert.equal(queue.goalAcked, false)
  queue.append([goal('G3')])
  assert.deepEqual(queue.pending.map((item) => item.goalId), ['G3'])
  queue.preemptInsert([goal('G0')], 2)
  assert.equal(queue.epoch, 2)
  assert.equal(queue.activeGoal?.goalId, 'G0')
  assert.deepEqual(queue.pending.map((item) => item.goalId), ['G2', 'G3'])
  queue.replaceAll([goal('G9')], 3)
  assert.equal(queue.activeGoal?.goalId, 'G9')
  assert.deepEqual(queue.pending, [])
})

test('rejects stale or mismatched goal acknowledgements', () => {
  const queue = new GoalQueue('E1')
  queue.replaceAll([goal('G1')], 1)
  assert.equal(queue.markGoalAck({ episodeId: 'E1', epoch: 1, goalSeq: 2, goalId: 'G1', locked: false }), false)
  assert.equal(queue.markGoalAck({ episodeId: 'E2', epoch: 1, goalSeq: 1, goalId: 'G1', locked: false }), false)
  assert.equal(queue.goalAcked, false)
})

test('requires a successful acknowledgement from the requested arm', () => {
  const queue = new GoalQueue('E1')
  queue.replaceAll([{ ...goal('G1'), armId: 'right' }], 1)
  const ack = { episodeId: 'E1', epoch: 1, goalSeq: 1, goalId: 'G1', locked: false }
  assert.equal(queue.markGoalAck(ack), false)
  assert.equal(queue.markGoalAck({ ...ack, armId: 'left' }), false)
  assert.equal(queue.markGoalAck({ ...ack, armId: 'right', status: 'FAILED' }), false)
  assert.equal(queue.goalAcked, false)
  assert.equal(queue.markGoalAck({ ...ack, armId: 'right' }), true)
})

test('evaluates only the whitelisted success checks', () => {
  const sensor: SensorPacket = { holdState: 'HOLDING', eePosCm: [0, 0, 8] }
  assert.deepEqual(evaluateSuccessChecks([{ field: 'holdState', op: 'eq', value: 'HOLDING' }], sensor), {
    valid: true,
    passed: true,
  })
  assert.equal(evaluateSuccessChecks([{ field: 'zCm', op: 'gte', value: 9 }], sensor).passed, false)
  assert.equal(evaluateSuccessChecks([{ field: 'objectId', op: 'eq', value: 'cube' }], sensor).valid, false)
  assert.equal(evaluateSuccessChecks([{ field: 'zCm', op: 'gte', value: '8' }], sensor).valid, false)
  assert.equal(evaluateSuccessChecks([{ field: 'holdState', op: 'gte', value: 'HOLDING' }], sensor).valid, false)
})

