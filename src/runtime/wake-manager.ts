import type { Goal, HighResSnapshot, MotionPreviewResult, PixelMeasurement, RawSummary, RegionMeasurement, SensorPacket, TelemetryFrame } from '../contracts/robot-types.ts'

export type WakePriority = 'P0' | 'P1' | 'P2'

export type WakeEvent = {
  code: string
  priority?: WakePriority
  detail?: string
  lockId?: string
  at?: number
}

export type WakeBundle = {
  episodeId?: string
  task?: string
  epoch?: number
  wakeGeneration?: number
  events: WakeEvent[]
  latestSensor?: SensorPacket
  rawSummary?: RawSummary
  causalKeyframes?: TelemetryFrame[]
  recentCerebellumObservations?: string[]
  recentMeasurements?: PixelMeasurement[]
  recentRegions?: RegionMeasurement[]
  exploreSummaries?: Record<string, unknown>[]
  motionPreview?: MotionPreviewResult
  highResSnapshot?: HighResSnapshot
  snapshotError?: string
  [key: string]: unknown
}

export type WakeExecutionContext = {
  wakeGeneration: number
  lockGeneration: number
  lockId?: string
  signal: AbortSignal
  isCurrent: () => boolean
}

export type WakeManagerOptions<T = unknown> = {
  onFreeze?: (event: WakeEvent) => void
  onPause?: (event: WakeEvent) => void
  buildBundle: (events: WakeEvent[], signal?: AbortSignal) => Promise<WakeBundle> | WakeBundle
  onWake: (bundle: WakeBundle, context: WakeExecutionContext) => Promise<T> | T
  criticalCoalesceMs?: number
  recoveryCoalesceMs?: number
  routineCoalesceMs?: number
  p0CoalesceMs?: number
  p1CoalesceMs?: number
  p2CoalesceMs?: number
  coalesceMs?: Partial<Record<WakePriority, number>>
}

export type WakeOutcome<T> = {
  stale: boolean
  generation: number
  value?: T
}

type PendingWake = { event: WakeEvent; resolve: (outcome: WakeOutcome<unknown>) => void; reject: (error: Error) => void }

const p0Codes = new Set([
  'COLLISION_ESTOP', 'GRIP_LOST', 'HARD_STALL', 'WATCHDOG_STOP', 'ALERT_HARD', 'DISCONNECTED',
])
const p1Codes = new Set([
  'ALERT_SOFT', 'GOAL_TIMEOUT', 'PROGRESS_STALL', 'OSCILLATION_LOOP', 'SYNTAX_FAIL_STREAK', 'VISUAL_VERIFY_NEEDED',
])

export function priorityForWake(code: string): WakePriority {
  const normalized = code.toUpperCase()
  if (p0Codes.has(normalized)) return 'P0'
  if (p1Codes.has(normalized) || normalized.startsWith('ALERT_') || normalized.startsWith('P1:')) return 'P1'
  return 'P2'
}

function priorityRank(priority: WakePriority) {
  return priority === 'P0' ? 0 : priority === 'P1' ? 1 : 2
}

function normalizedEvent(event: WakeEvent): WakeEvent {
  const code = event.code.trim().toUpperCase()
  return { ...event, code, priority: event.priority ?? priorityForWake(code), at: event.at ?? performance.now() }
}

export class WakeManager<T = unknown> {
  private pending: PendingWake[] = []
  private timer?: ReturnType<typeof setTimeout>
  private flight?: Promise<void>
  private inFlightPriority?: WakePriority
  private controller?: AbortController
  private stopped = false
  private wakeCounter = 0
  private lockCounter = 0
  private currentLock?: string

  constructor(private readonly options: WakeManagerOptions<T>) {}

  get activeLockId() {
    return this.currentLock
  }

  get lockGenerationValue() {
    return this.lockCounter
  }

  get generation() {
    return this.wakeCounter
  }

  get wakeGeneration() {
    return this.wakeCounter
  }

  get lockGeneration() {
    return this.lockCounter
  }

  get isStopped() {
    return this.stopped
  }

  emit(eventInput: WakeEvent): Promise<WakeOutcome<T>> {
    if (this.stopped) return Promise.resolve({ stale: true, generation: this.wakeCounter })
    const event = normalizedEvent(eventInput)
    if (event.priority === 'P0') {
      this.options.onFreeze?.(event)
      this.observeCriticalLock(event.lockId)
      this.wakeCounter++
      this.controller?.abort(new Error('Superseded by a critical wake.'))
    } else if (event.priority === 'P1') {
      this.options.onPause?.(event)
      if (this.inFlightPriority === 'P2') {
        this.wakeCounter++
        this.controller?.abort(new Error('Superseded by a P1 wake.'))
      }
    }
    const promise = new Promise<WakeOutcome<T>>((resolve, reject) => {
      this.pending.push({
        event,
        resolve: resolve as (outcome: WakeOutcome<unknown>) => void,
        reject,
      })
    })
    this.schedule()
    return promise
  }

  captureRecovery(lockId = this.currentLock) {
    return { lockId, lockGeneration: this.lockCounter }
  }

  isRecoveryCurrent(token: { lockId?: string; lockGeneration: number }) {
    return token.lockGeneration === this.lockCounter && token.lockId === this.currentLock
  }

  completeRecovery(token: { lockId?: string; lockGeneration: number }) {
    if (!this.isRecoveryCurrent(token)) return false
    this.currentLock = undefined
    return true
  }

  isCurrent(context: Pick<WakeExecutionContext, 'wakeGeneration' | 'lockGeneration' | 'lockId'>) {
    return context.wakeGeneration === this.wakeCounter &&
      context.lockGeneration === this.lockCounter &&
      context.lockId === this.currentLock
  }

  clearPendingNonCritical(includeP1 = true) {
    if (!this.pending.length) return
    const kept: PendingWake[] = []
    for (const item of this.pending) {
      if (item.event.priority === 'P0' || (!includeP1 && item.event.priority === 'P1')) kept.push(item)
      else item.resolve({ stale: true, generation: this.wakeCounter })
    }
    this.pending = kept
    if (!this.pending.length && this.timer) {
      clearTimeout(this.timer)
      this.timer = undefined
      this.timerDelay = undefined
    }
  }

  abort(reason = 'Wake manager stopped.') {
    if (this.stopped) return
    this.stopped = true
    if (this.timer) clearTimeout(this.timer)
    this.timer = undefined
    this.controller?.abort(new Error(reason))
    const pending = this.pending.splice(0)
    for (const waiter of pending) waiter.resolve({ stale: true, generation: this.wakeCounter })
  }

  private observeCriticalLock(lockId?: string) {
    if (lockId && lockId === this.currentLock) return
    this.lockCounter++
    this.currentLock = lockId
  }

  private schedule() {
    if (!this.pending.length) return
    const priority = this.pending.reduce<WakePriority>((best, item) =>
      priorityRank(item.event.priority ?? 'P2') < priorityRank(best) ? item.event.priority ?? 'P2' : best,
    'P2')
    const delay = this.coalesceDelay(priority)
    if (this.timer) {
      if (delay < (this.timerDelay ?? Infinity)) {
        clearTimeout(this.timer)
        this.timer = undefined
      } else return
    }
    this.timerDelay = delay
    this.timer = setTimeout(() => {
      this.timer = undefined
      this.timerDelay = undefined
      void this.dispatch()
    }, delay)
  }

  private timerDelay?: number

  private coalesceDelay(priority: WakePriority) {
    return this.options.coalesceMs?.[priority] ?? (
      priority === 'P0'
        ? this.options.criticalCoalesceMs ?? this.options.p0CoalesceMs ?? 150
        : priority === 'P1'
          ? this.options.recoveryCoalesceMs ?? this.options.p1CoalesceMs ?? 400
          : this.options.routineCoalesceMs ?? this.options.p2CoalesceMs ?? 300
    )
  }

  private async dispatch() {
    if (this.flight) {
      await this.flight
      if (this.pending.length) this.schedule()
      return
    }
    const pending = this.pending.splice(0)
    if (!pending.length) return
    const events: WakeEvent[] = []
    const seen = new Map<string, WakeEvent>()
    for (const item of pending) {
      const key = [item.event.code, item.event.lockId ?? ''].join('\u0000')
      const existing = seen.get(key)
      if (!existing) {
        seen.set(key, item.event)
        events.push(item.event)
      } else if (item.event.detail && item.event.detail !== existing.detail) {
        const details = new Set((existing.detail ?? '').split(' | ').filter(Boolean))
        details.add(item.event.detail)
        existing.detail = [...details].join(' | ')
      }
    }
    const containsP0 = events.some((event) => event.priority === 'P0')
    const batchPriority: WakePriority = containsP0
      ? 'P0'
      : events.some((event) => event.priority === 'P1')
        ? 'P1'
        : 'P2'
    if (!containsP0) this.wakeCounter++
    const generation = this.wakeCounter
    const lockGeneration = this.lockCounter
    const lockId = this.currentLock
    const controller = new AbortController()
    this.controller = controller
    this.inFlightPriority = batchPriority
    const context: WakeExecutionContext = {
      wakeGeneration: generation,
      lockGeneration,
      lockId,
      signal: controller.signal,
      isCurrent: () => this.isCurrent({ wakeGeneration: generation, lockGeneration, lockId }),
    }
    const work = (async () => {
      try {
        const bundle = await this.options.buildBundle(events, controller.signal)
        if (controller.signal.aborted || !context.isCurrent()) {
          for (const item of pending) item.resolve({ stale: true, generation })
          return
        }
        bundle.events = events
        bundle.wakeGeneration = generation
        const value = await this.options.onWake(bundle, context)
        const outcome: WakeOutcome<T> = {
          stale: !context.isCurrent() || controller.signal.aborted,
          generation,
          ...(!controller.signal.aborted && { value }),
        }
        for (const item of pending) item.resolve(outcome)
      } catch (error) {
        if (controller.signal.aborted || !context.isCurrent()) {
          for (const item of pending) item.resolve({ stale: true, generation })
        } else {
          const failure = error instanceof Error ? error : new Error(String(error))
          for (const item of pending) item.reject(failure)
        }
      } finally {
        if (this.controller === controller) {
          this.controller = undefined
          this.inFlightPriority = undefined
        }
      }
    })()
    this.flight = work
    await work
    this.flight = undefined
    if (this.pending.length && !this.timer) this.schedule()
  }
}

type SpatialMove = { from: [number, number, number]; to: [number, number, number]; frameChangePercent: number }

function distance(first: [number, number, number], second: [number, number, number]) {
  return Math.hypot(first[0] - second[0], first[1] - second[1], first[2] - second[2])
}

const MOTION_FAILURE_LIMIT = 3
const PROGRESS_WINDOW = 4
const MIN_NET_PROGRESS_RATIO = 0.5
const OSCILLATION_PATH_CM = 4
const OSCILLATION_NET_CM = 0.6
const OSCILLATION_REVERSALS = 2
export const translationOps = new Set(['move_delta', 'move_to', 'move_ee', 'home', 'descend', 'align_pixel', 'insert'])

export class DeterministicDetector {
  private motionFailures = 0
  private activeGoal?: Goal
  private goalStartedAt = 0
  private moves: SpatialMove[] = []
  private syntaxFailureStreak = 0
  private fired = new Set<string>()

  constructor(
    private readonly onEvent: (event: WakeEvent) => void,
    private readonly frameChangeThresholdPercent = 0.5,
  ) {}

  setActiveGoal(goal?: Goal, now = performance.now()) {
    this.activeGoal = goal
    this.goalStartedAt = now
    this.moves = []
    this.syntaxFailureStreak = 0
    this.motionFailures = 0
    this.fired.clear()
  }

  checkGoalTimeout(now = performance.now()) {
    if (!this.activeGoal || now - this.goalStartedAt <= this.activeGoal.timeoutMs || this.fired.has('GOAL_TIMEOUT')) return false
    this.fired.add('GOAL_TIMEOUT')
    this.onEvent({ code: 'GOAL_TIMEOUT', priority: 'P1', detail: 'Active Goal exceeded its timeout.' })
    return true
  }

  recordMotionResult(op: string, status: string, reason?: string) {
    if (!translationOps.has(op) && op !== 'rotate' && op !== 'orient') return
    if (status === 'COMPLETED') this.motionFailures = 0
    if (status !== 'FAILED') return
    this.motionFailures++
    if (this.motionFailures < MOTION_FAILURE_LIMIT || this.fired.has('MOTION_FAILURES')) return
    this.fired.add('MOTION_FAILURES')
    this.onEvent({ code: 'PROGRESS_STALL', priority: 'P1',
      detail: `${this.motionFailures} consecutive arm movements failed. Last: ${op} ${reason ?? ''}. Replan from actual pose.` })
  }

  recordSpatialMove(from: readonly number[], to: readonly number[], frameChangePercent: number, completed = true) {
    if (!completed || from.length !== 3 || to.length !== 3 ||
      !from.every(Number.isFinite) || !to.every(Number.isFinite) || !Number.isFinite(frameChangePercent)) {
      this.moves = []
      return []
    }
    this.moves.push({ from: [from[0], from[1], from[2]], to: [to[0], to[1], to[2]], frameChangePercent })
    if (this.moves.length > PROGRESS_WINDOW) this.moves.shift()
    if (this.moves.length < PROGRESS_WINDOW) return []
    const first = this.moves[0]
    const last = this.moves[PROGRESS_WINDOW - 1]
    const pathLength = this.moves.reduce((sum, move) => sum + distance(move.from, move.to), 0)
    const netDisplacement = distance(first.from, last.to)
    let directionReversals = 0
    for (let index = 0; index < this.moves.length - 1; index++) {
      const current = this.moves[index]
      const next = this.moves[index + 1]
      const firstVector = [current.to[0] - current.from[0], current.to[1] - current.from[1], current.to[2] - current.from[2]]
      const secondVector = [next.to[0] - next.from[0], next.to[1] - next.from[1], next.to[2] - next.from[2]]
      const dotProduct = firstVector[0] * secondVector[0] + firstVector[1] * secondVector[1] + firstVector[2] * secondVector[2]
      if (dotProduct < 0) directionReversals++
    }
    const emitted: WakeEvent[] = []
    if (
      !this.fired.has('PROGRESS_STALL') &&
      this.moves.every((move) => move.frameChangePercent < this.frameChangeThresholdPercent) &&
      netDisplacement <= pathLength * MIN_NET_PROGRESS_RATIO
    ) {
      const event = { code: 'PROGRESS_STALL', priority: 'P1' as const, detail: 'Little net progress relative to the distance travelled.' }
      this.fired.add(event.code)
      this.onEvent(event)
      emitted.push(event)
    }
    if (!this.fired.has('OSCILLATION_LOOP') && pathLength > OSCILLATION_PATH_CM && netDisplacement < OSCILLATION_NET_CM && directionReversals >= OSCILLATION_REVERSALS) {
      const event = { code: 'OSCILLATION_LOOP', priority: 'P1' as const, detail: 'The end-effector path oscillated with little net displacement.' }
      this.fired.add(event.code)
      this.onEvent(event)
      emitted.push(event)
    }
    return emitted
  }

  recordCerebellumResult(result: { parseFailure?: boolean; noAction?: boolean }) {
    if (result.parseFailure || result.noAction) this.syntaxFailureStreak++
    else this.syntaxFailureStreak = 0
    if (this.syntaxFailureStreak < 3 || this.fired.has('SYNTAX_FAIL_STREAK')) return false
    this.fired.add('SYNTAX_FAIL_STREAK')
    this.onEvent({ code: 'SYNTAX_FAIL_STREAK', priority: 'P1', detail: 'The Cerebellum returned three consecutive parse or no-action failures.' })
    return true
  }
}
