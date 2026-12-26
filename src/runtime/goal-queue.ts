import type { Goal, GoalAck, SensorPacket } from '../contracts/robot-types.ts'

export type SuccessCheckResult = { valid: boolean; passed: boolean; reason?: string }
export type GoalQueueSnapshot = {
  episodeId: string
  epoch: number
  goalSeq: number
  current?: Goal
  waiting: Goal[]
  acked: boolean
  ackLocked: boolean
  lastVerifiedObservationId?: number
}

export function evaluateSuccessChecks(checks: unknown, sensor: SensorPacket): SuccessCheckResult {
  if (checks === undefined) return { valid: true, passed: true }
  if (!Array.isArray(checks)) return { valid: false, passed: false, reason: 'Success checks must be an array.' }
  for (const check of checks) {
    if (!check || typeof check !== 'object') {
      return { valid: false, passed: false, reason: 'A success check must be an object.' }
    }
    const item = check as Record<string, unknown>
    if (
      Object.keys(item).length !== 3 ||
      !Object.hasOwn(item, 'field') ||
      !Object.hasOwn(item, 'op') ||
      !Object.hasOwn(item, 'value')
    ) {
      return { valid: false, passed: false, reason: 'A success check contains unsupported fields.' }
    }
    if (item.field === 'holdState' && item.op === 'eq' && typeof item.value === 'string') {
      if (sensor.holdState === undefined || sensor.holdState === 'unknown') {
        return { valid: true, passed: false, reason: 'Hold state is unavailable.' }
      }
      if (sensor.holdState !== item.value) {
        return { valid: true, passed: false, reason: 'Hold state does not match the requested value.' }
      }
      continue
    }
    if (item.field === 'zCm' && item.op === 'gte' && typeof item.value === 'number' && Number.isFinite(item.value)) {
      const z =
        typeof sensor.zCm === 'number'
          ? sensor.zCm
          : Array.isArray(sensor.eePosCm) && typeof sensor.eePosCm[2] === 'number'
            ? sensor.eePosCm[2]
            : undefined
      if (typeof z !== 'number' || !Number.isFinite(z)) {
        return { valid: true, passed: false, reason: 'End-effector height is unavailable.' }
      }
      if (z < item.value) return { valid: true, passed: false, reason: 'End-effector height is below the requested threshold.' }
      continue
    }
    return { valid: false, passed: false, reason: 'Unsupported success check field, operator, or value type.' }
  }
  return { valid: true, passed: true }
}

export class GoalQueue {
  episodeId: string
  epoch = 0
  goalSeq = 0
  private current?: Goal
  private waiting: Goal[] = []
  private acked = false
  private ackLocked = false
  lastVerifiedObservationId?: number

  constructor(episodeId = '') {
    this.episodeId = episodeId
  }

  get activeGoal() {
    return this.current
  }

  get active() {
    return this.current
  }

  get pending() {
    return [...this.waiting]
  }

  get goalAcked() {
    return this.acked
  }

  get locked() {
    return this.ackLocked
  }

  snapshot(): GoalQueueSnapshot {
    return {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalSeq: this.goalSeq,
      ...(this.current && { current: { ...this.current } }),
      waiting: this.waiting.map((goal) => ({ ...goal })),
      acked: this.acked,
      ackLocked: this.ackLocked,
      ...(this.lastVerifiedObservationId !== undefined && { lastVerifiedObservationId: this.lastVerifiedObservationId }),
    }
  }

  restore(snapshot: GoalQueueSnapshot) {
    this.episodeId = snapshot.episodeId
    this.epoch = snapshot.epoch
    this.goalSeq = snapshot.goalSeq
    this.current = snapshot.current ? { ...snapshot.current } : undefined
    this.waiting = snapshot.waiting.map((goal) => ({ ...goal }))
    this.acked = snapshot.acked
    this.ackLocked = snapshot.ackLocked
    this.lastVerifiedObservationId = snapshot.lastVerifiedObservationId
  }

  abandonInstall(epoch: number, goalSeq: number) {
    this.epoch = Math.max(this.epoch, epoch)
    this.goalSeq = Math.max(this.goalSeq, goalSeq)
    this.current = undefined
    this.waiting = []
    this.acked = false
    this.ackLocked = false
    this.lastVerifiedObservationId = undefined
  }

  reset(episodeId: string) {
    this.episodeId = episodeId
    this.epoch = 0
    this.goalSeq = 0
    this.current = undefined
    this.waiting = []
    this.acked = false
    this.ackLocked = false
    this.lastVerifiedObservationId = undefined
  }

  replaceAll(goals: Goal[], newEpoch: number) {
    if (!Number.isSafeInteger(newEpoch) || newEpoch <= this.epoch) return false
    this.epoch = newEpoch
    const next = goals.map((goal) => ({ ...goal, epoch: newEpoch }))
    this.current = next.shift()
    this.waiting = next
    this.acked = false
    this.ackLocked = false
    this.lastVerifiedObservationId = undefined
    if (this.current) this.goalSeq++
    return true
  }

  preemptInsert(goals: Goal[], newEpoch: number) {
    if (!Number.isSafeInteger(newEpoch) || newEpoch <= this.epoch) return false
    this.epoch = newEpoch
    const inserted = goals.map((goal) => ({ ...goal, epoch: newEpoch }))
    const old = [...(this.current ? [this.current] : []), ...this.waiting].map((goal) => ({
      ...goal,
      epoch: newEpoch,
    }))
    this.current = inserted.shift() ?? old.shift()
    this.waiting = [...inserted, ...old]
    this.acked = false
    this.ackLocked = false
    this.lastVerifiedObservationId = undefined
    if (this.current) this.goalSeq++
    return true
  }

  append(goals: Goal[]) {
    const appended = goals.map((goal) => ({ ...goal, epoch: this.epoch }))
    if (!this.current) {
      this.current = appended.shift()
      this.acked = false
      this.ackLocked = false
      if (this.current) this.goalSeq++
    }
    this.waiting.push(...appended)
  }

  markGoalAck(ack: GoalAck) {
    if (
      !this.current ||
      ack.status === 'FAILED' ||
      ack.status === 'STALE' ||
      (this.current.armId !== undefined && ack.armId !== this.current.armId) ||
      ack.episodeId !== this.episodeId ||
      ack.epoch !== this.epoch ||
      ack.goalSeq !== this.goalSeq ||
      ack.goalId !== this.current.goalId
    )
      return false
    this.acked = true
    this.ackLocked = ack.locked
    return true
  }

  advance(verifiedObservationId: number) {
    if (!this.acked || !Number.isSafeInteger(verifiedObservationId) || verifiedObservationId < 0) return undefined
    this.lastVerifiedObservationId = verifiedObservationId
    this.current = this.waiting.shift()
    this.acked = false
    this.ackLocked = false
    if (this.current) this.goalSeq++
    return this.current
  }
}
