import { getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import { GoalQueue, evaluateSuccessChecks } from './goal-queue.ts'
import type { Cerebellum, CerebellumTurn } from '../cerebellum/agent.ts'
import type { EmbodimentAdapter } from '../contracts/embodiment-adapter.ts'
import type { OpcodeParserEvent } from '../contracts/robot-opcode.ts'
import type { PerceptionRouter } from '../perception/router.ts'
import type { RobotEnv } from '../transport/robot-env.ts'
import type { ActionReceipt, Goal, PixelMeasurement, PreemptAck, PreemptRequest, ReflexEvent, RegionMeasurement, RobotAction, TelemetryFrame } from '../contracts/robot-types.ts'

export type SchedulerAuditCategory =
  | 'executed_ok'
  | 'parse_rejected'
  | 'pre_transport_rejected'
  | 'planning_failed'
  | 'cancelled_unsent'
  | 'outcome_unknown'

export type SchedulerActionAuditEvent = Readonly<{
  category: SchedulerAuditCategory
  turnIndex: number
  lineNumber?: number
  actionId?: number
  decisionObservationId: number
  submitObservationId?: number
  resultObservationId?: number
  op?: string
  args?: readonly (number | string)[]
  rawLine?: string
  reason?: string
}>

export type SchedulerAuditSummary = Readonly<{
  executedOk: number
  parseRejected: number
  preTransportRejected: number
  planningFailed: number
  cancelledUnsent: number
  outcomeUnknown: number
}>

type SchedulerOptions = {
  goals: GoalQueue
  perception: PerceptionRouter
  cerebellum: Cerebellum
  cerebellumByArm?: Record<string, Cerebellum>
  env: RobotEnv
  bodyConfig?: BodyConfig
  turnBased?: boolean
  turnBasedMaxRetries?: number
  extractTerminationState?: EmbodimentAdapter['extractTerminationState']
  actionValidForMs?: number
  maxEmptyGripRetries?: number
  waitTimeoutMs?: number
  p1Threshold?: number
  onAuditEvent?: (event: SchedulerActionAuditEvent) => void
  onEscalate?: (reason: string, detail?: string) => void
  onP1Escalation?: (reason: string, detail?: string) => void
  onAlert?: (reason: string, detail?: string) => void
  onReflexObserved?: (event: ReflexEvent) => void
  onCriticalReflex?: (event: ReflexEvent) => void
  inferCerebellum?: (request: () => Promise<CerebellumTurn>, frame: TelemetryFrame, armId?: string) => Promise<CerebellumTurn>
  onVisualVerify?: (goal: Goal, frame: TelemetryFrame, receipt?: ActionReceipt) => void
  onPlanCompleted?: (frame: TelemetryFrame) => void
  onActionSubmitFailed?: (action: RobotAction, before: TelemetryFrame, error: unknown) => void
  onActionCompleted?: (
    action: RobotAction,
    receipt: ActionReceipt,
    before: TelemetryFrame,
    after: TelemetryFrame,
    meta?: { stale?: boolean },
  ) => void
  onCerebellumResult?: (result: { parseFailure: boolean; noAction: boolean; observation?: string; observationMissing?: boolean }) => void
  onGoalActivated?: (goal?: Goal, meta?: { advanced?: boolean }) => void
}

export class DecisionScheduler {
  private flight?: Promise<void>
  private coalesced?: TelemetryFrame
  private nextActionId = 1
  private batchSeq = 0
  private lastReceipt?: ActionReceipt
  private lastAction?: RobotAction
  private lastActionFrame?: TelemetryFrame
  private activeBatchId?: string
  private pendingVisualDone = false
  private pendingVisualGoalId?: string
  private goalInitialChecksPassed?: boolean
  private goalCheckedDoneRequested = false
  private lastMeasurement?: PixelMeasurement
  private recentGoalRegions: Array<{ epoch: number; goalId: string; region: RegionMeasurement }> = []
  private lastVisualVerificationObservationId?: number
  private reflexFrozen = false
  private exploreFrozen = false
  private dispatchGeneration = 0
  private cerebellumAbortController?: AbortController
  private dependentActionInFlight = false
  private noActionStreak = 0
  private parseErrorStreak = 0
  private p1Escalated = false
  private turnIndex = 0
  private turnBasedRetryKey?: string
  private turnBasedRetryCount = 0
  private turnBasedRetryPending = false
  private pendingTurnFeedback?: { op: string; args?: (number | string)[]; status: string; note?: string }
  private _actionAudit: SchedulerActionAuditEvent[] = []
  private waitingObservationId?: number
  private waitingSignature?: string
  private waitingTimer?: ReturnType<typeof setTimeout>
  private emptyGripAttempts = 0
  private lastEmptyReceiptId = -1
  private stopped = false
  private readonly unsubscribe?: () => void
  private readonly unsubscribeReflex?: () => void
  latestFrame?: TelemetryFrame
  lastActionObservationId?: number

  constructor(private options: SchedulerOptions) {
    this.unsubscribe = options.env.subscribeTelemetry?.((frame) => {
      void this.onTelemetry(frame)
    })
    this.unsubscribeReflex = options.env.onReflexEvent?.((event) => this.onReflexEvent(event))
  }

  get busy() {
    return !!this.flight
  }

  get isStopped() {
    return this.stopped
  }

  get pendingDependentAction() {
    return this.dependentActionInFlight
  }

  get counters() {
    return { noActionStreak: this.noActionStreak, parseErrorStreak: this.parseErrorStreak, emptyGripAttempts: this.emptyGripAttempts }
  }

  get actionAudit(): readonly SchedulerActionAuditEvent[] {
    return this._actionAudit
  }

  auditSummary(): SchedulerAuditSummary {
    let executedOk = 0
    let parseRejected = 0
    let preTransportRejected = 0
    let planningFailed = 0
    let cancelledUnsent = 0
    let outcomeUnknown = 0
    for (const ev of this._actionAudit) {
      if (ev.category === 'executed_ok') executedOk++
      else if (ev.category === 'parse_rejected') parseRejected++
      else if (ev.category === 'pre_transport_rejected') preTransportRejected++
      else if (ev.category === 'planning_failed') planningFailed++
      else if (ev.category === 'cancelled_unsent') cancelledUnsent++
      else if (ev.category === 'outcome_unknown') outcomeUnknown++
    }
    return { executedOk, parseRejected, preTransportRejected, planningFailed, cancelledUnsent, outcomeUnknown }
  }

  private recordAudit(event: SchedulerActionAuditEvent) {
    this._actionAudit.push(Object.freeze(event))
    this.options.onAuditEvent?.(event)
  }

  async onTelemetry(frame: TelemetryFrame) {
    if (this.stopped) return
    const accepted = this.options.perception.route(frame)
    if (!accepted) return
    this.latestFrame = accepted
    if (this.flight) {
      this.coalesced = accepted
      return
    }
    this.flight = this.drainFlight(accepted)
    try {
      await this.flight
    } finally {
      this.flight = undefined
    }
  }

  get latestMeasurement() {
    return this.lastMeasurement
  }

  async idle() {
    while (this.flight) await this.flight
  }

  stop() {
    this.stopped = true
    this.cerebellumAbortController?.abort()
    if (this.waitingTimer) clearTimeout(this.waitingTimer)
    this.unsubscribe?.()
    this.unsubscribeReflex?.()
  }

  async preemptActive(reason = 'goal_preempted'): Promise<PreemptAck | undefined> {
    this.dispatchGeneration++
    this.cerebellumAbortController?.abort()
    const goal = this.options.goals.activeGoal
    if (!goal) return undefined
    return this.options.env.preempt({
      episodeId: this.options.goals.episodeId,
      epoch: goal.epoch,
      goalId: goal.goalId,
      ...(this.activeBatchId && { batchId: this.activeBatchId }),
      reason,
    })
  }

  async freeze(reason = 'critical_event') {
    this.reflexFrozen = true
    return this.preemptActive(reason)
  }

  async resume(isCurrent: () => boolean = () => true) {
    return this.syncActiveGoal(isCurrent)
  }

  async appendGoals(goals: Goal[], isCurrent: () => boolean = () => true) {
    if (!isCurrent()) return false
    const queue = this.options.goals
    const snapshot = queue.snapshot()
    const hadActive = !!queue.activeGoal
    queue.append(goals)
    const installEpoch = queue.epoch
    let accepted = true
    const needsSync = !hadActive || !queue.goalAcked || this.reflexFrozen
    if (needsSync) accepted = await this.syncActiveGoal(isCurrent)
    if (!isCurrent()) {
      if (needsSync) queue.abandonInstall(installEpoch, queue.goalSeq)
      else queue.restore(snapshot)
      this.clearGoalState()
      return false
    }
    if (!accepted) {
      queue.restore(snapshot)
      this.clearGoalState()
      return false
    }
    return true
  }

  async activateCurrentGoal() {
    return this.syncActiveGoal()
  }

  async replaceGoals(goals: Goal[], newEpoch: number, isCurrent: () => boolean = () => true) {
    if (!isCurrent()) return false
    const queue = this.options.goals
    const snapshot = queue.snapshot()
    await this.preemptActive('goal_replaced')
    if (!isCurrent()) return false
    if (!queue.replaceAll(goals, newEpoch)) return false
    const installEpoch = queue.epoch
    const accepted = await this.syncActiveGoal(isCurrent)
    if (!isCurrent()) {
      queue.abandonInstall(installEpoch, queue.goalSeq)
      this.clearGoalState()
      return false
    }
    if (!accepted) {
      queue.restore(snapshot)
      this.clearGoalState()
      return false
    }
    return true
  }

  async preemptInsert(goals: Goal[], newEpoch: number, isCurrent: () => boolean = () => true) {
    if (!isCurrent()) return false
    const queue = this.options.goals
    const snapshot = queue.snapshot()
    await this.preemptActive('goal_preempted')
    if (!isCurrent()) return false
    if (!queue.preemptInsert(goals, newEpoch)) return false
    const installEpoch = queue.epoch
    const accepted = await this.syncActiveGoal(isCurrent)
    if (!isCurrent()) {
      queue.abandonInstall(installEpoch, queue.goalSeq)
      this.clearGoalState()
      return false
    }
    if (!accepted) {
      queue.restore(snapshot)
      this.clearGoalState()
      return false
    }
    return true
  }

  async requestRecovery(requestId: string, lockId: string) {
    const ack = await this.options.env.requestRecovery(this.options.goals.episodeId, requestId, lockId)
    if (ack.approved && !ack.locked) {
      const queue = this.options.goals
      const current = queue.activeGoal
      if (current) {
        const nextEpoch = queue.epoch + 1
        queue.replaceAll([{ ...current, epoch: nextEpoch }, ...queue.pending], nextEpoch)
        await this.syncActiveGoal()
      } else {
        this.reflexFrozen = false
      }
    }
    return ack
  }

  private async syncActiveGoal(isCurrent: () => boolean = () => true, advanced = false) {
    if (!isCurrent()) return false
    const goal = this.options.goals.activeGoal
    this.options.onGoalActivated?.(goal, { advanced })
    this.clearGoalState()
    if (!goal) return true
    try {
      const ack = await this.options.env.syncGoal(goal, this.options.goals.goalSeq)
      if (!isCurrent()) return false
      const accepted = this.options.goals.markGoalAck(ack)
      if (!accepted) {
        this.escalate('goal_sync_failed', ack.note ?? 'goal_ack_mismatch')
      }
      if (accepted) {
        this.reflexFrozen = ack.locked
        if (!ack.locked) this.exploreFrozen = false
        const latest = this.options.env.latestTelemetry
        if (latest) await this.onTelemetry(latest)
      }
      return accepted && isCurrent()
    } catch (error) {
      this.escalate('goal_sync_failed', String(error))
      return false
    }
  }

  async freezeForExplore() {
    this.exploreFrozen = true
    this.dispatchGeneration++
    this.cerebellumAbortController?.abort()
    if (this.waitingTimer) clearTimeout(this.waitingTimer)
    this.waitingTimer = undefined
    await this.idle()
    this.clearGoalState()
  }

  resumeFromExplore(freshFrame?: TelemetryFrame) {
    this.exploreFrozen = false
    this.clearGoalState()
    if (freshFrame) {
      const accepted = this.options.perception.route(freshFrame)
      if (accepted) {
        this.latestFrame = accepted
        this.coalesced = this.newerOf(this.coalesced, accepted)
      }
    }
  }

  private onReflexEvent(event: ReflexEvent) {
    if (event.episodeId !== this.options.goals.episodeId) return
    this.options.onReflexObserved?.(event)
    if (event.severity !== 'CRITICAL' && event.locked !== true) return
    this.reflexFrozen = true
    this.dispatchGeneration++
    this.cerebellumAbortController?.abort()
    this.options.onCriticalReflex?.(event)
  }

  private dispatchIsCurrent(epoch: number, goalId: string, generation: number) {
    const queue = this.options.goals
    return !this.reflexFrozen && !this.exploreFrozen && this.dispatchGeneration === generation &&
      queue.epoch === epoch && queue.activeGoal?.goalId === goalId
  }

  private async drainFrom(first: TelemetryFrame) {
    let frame: TelemetryFrame | undefined = first
    while (frame) {
      this.coalesced = undefined
      await this.process(frame)
      frame = this.coalesced
    }
  }

  private async drainFlight(first: TelemetryFrame) {
    let current = this.drainFrom(first)
    for (;;) {
      await current
      const next = this.coalesced
      this.coalesced = undefined
      if (!next) return
      current = this.drainFrom(next)
    }
  }

  private async process(frame: TelemetryFrame) {
    const queue = this.options.goals
    let goal = queue.activeGoal
    if (!goal || frame.episodeId !== queue.episodeId || frame.epoch !== queue.epoch) return
    if (frame.goalId && frame.goalId !== goal.goalId) return
    if (goal.armId && frame.armId !== goal.armId) return
    if (!queue.goalAcked || queue.locked || this.reflexFrozen || this.exploreFrozen) return
    if (frame.sensor.reflexLocked === true) {
      this.reflexFrozen = true
      return
    }
    const termState = this.options.extractTerminationState?.(frame)
    if (termState?.terminated === true || termState?.truncated === true) {
      return
    }

    if (this.canVerify(goal, frame)) {
      const next = queue.advance(frame.observationId)
      this.clearGoalState()
      if (!next) {
        this.options.onPlanCompleted?.(frame)
        return
      }
      goal = next
      try {
        const ack = await this.options.env.syncGoal(next, queue.goalSeq)
        if (!queue.markGoalAck(ack)) {
          this.escalate('goal_sync_failed', ack.note ?? 'goal_ack_mismatch')
          return
        }
        if (queue.goalAcked && !queue.locked) this.options.onGoalActivated?.(next, { advanced: true })
        const latest = this.options.env.latestTelemetry
        if (latest) {
          const accepted = this.options.perception.route(latest)
          if (accepted) {
            this.latestFrame = accepted
            this.coalesced = this.newerOf(this.coalesced, accepted)
          }
        }
      } catch (error) {
        this.escalate('goal_sync_failed', String(error))
        return
      }
      if (!queue.goalAcked || queue.locked) return
    }

    if (frame.epoch !== goal.epoch || (frame.goalId && frame.goalId !== goal.goalId)) return
    if (goal.armId && frame.armId !== goal.armId) return
    if (this.lastVisualVerificationObservationId === frame.observationId) return
    if (frame.sensor.holdState === 'CLOSING' || frame.sensor.holdState === 'SLIP_COMPENSATING') return
    if (
      this.pendingVisualDone && this.pendingVisualGoalId === goal.goalId && this.lastReceipt &&
      this.lastReceipt.status === 'COMPLETED' && this.visualReceiptFrameMatches(this.lastReceipt, frame)
    ) {
      this.completeVisualVerification(goal, frame, this.lastReceipt)
      return
    }
    if (this.dependentActionInFlight) return
    const isTurnBasedRetry = this.turnBasedRetryPending
    this.turnBasedRetryPending = false
    if (!isTurnBasedRetry && this.lastActionObservationId !== undefined && frame.observationId <= this.lastActionObservationId) return
    if (this.waitingObservationId !== undefined) {
      if (frame.observationId <= this.waitingObservationId || this.waitingSignature === this.waitSignature(frame)) return
      this.waitingObservationId = undefined
      this.waitingSignature = undefined
      if (this.waitingTimer) clearTimeout(this.waitingTimer)
      this.waitingTimer = undefined
    }
    if (this.handleEmptyGrip(goal, frame)) return

    if (this.goalInitialChecksPassed === undefined) {
      if (goal.successChecks?.length) {
        const initialCheck = evaluateSuccessChecks(goal.successChecks, frame.sensor)
        this.goalInitialChecksPassed = initialCheck.valid && initialCheck.passed
      } else {
        this.goalInitialChecksPassed = false
      }
    }
    const capturedEpoch = queue.epoch
    const capturedGoalId = goal.goalId
    const capturedGeneration = this.dispatchGeneration
    const currentTurnIndex = ++this.turnIndex
    const decisionObservationId = frame.observationId
    const abortController = new AbortController()
    this.cerebellumAbortController = abortController
    let batchId: string | undefined
    let completedAllActions = true
    let previousId: number | undefined
    let actionFrame = frame
    let streamedCount = 0
    let transmittedAnyAction = false
    let localRejectionFeedback: { op: string; args?: (number | string)[]; status: string; note?: string } | undefined
    let streamChain: Promise<void> = Promise.resolve()

    const executeOne = async (
      parsed: CerebellumTurn['actions'][number],
      meta?: { lineNumber?: number; rawLine?: string },
    ) => {
      if (!completedAllActions || abortController.signal.aborted || !this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) {
        completedAllActions = false
        this.recordAudit({
          category: 'cancelled_unsent',
          turnIndex: currentTurnIndex,
          ...(meta?.lineNumber !== undefined && { lineNumber: meta.lineNumber }),
          decisionObservationId,
          submitObservationId: actionFrame.observationId,
          op: parsed.op,
          args: [...parsed.args],
          ...(meta?.rawLine !== undefined && { rawLine: meta.rawLine }),
          reason: abortController.signal.aborted ? 'aborted' : 'preceding_stop_or_goal_changed',
        })
        return
      }
      if (!batchId) {
        this.batchSeq++
        batchId = goal.epoch + '-' + queue.goalSeq + '-' + this.batchSeq
        this.activeBatchId = batchId
      }
      const action: RobotAction = {
        type: 'opcode',
        episodeId: queue.episodeId,
        ...(goal.armId ? { armId: goal.armId } : {}),
        epoch: goal.epoch,
        goalId: goal.goalId,
        batchId,
        id: this.nextActionId++,
        observationId: actionFrame.observationId,
        validForMs: parsed.op === 'home' ? Math.max(this.options.actionValidForMs ?? 900, 5000) : (this.options.actionValidForMs ?? 900),
        dependsOn: previousId === undefined ? [] : [previousId],
        ...(this.requiresHolding(goal, parsed.op, parsed.args, actionFrame) && { requires: { holdState: 'HOLDING' as const } }),
        op: parsed.op,
        args: parsed.args,
      }
      this.dependentActionInFlight = action.dependsOn.length > 0
      let result
      try {
        result = await this.options.env.submitOpcode(action)
      } catch (error) {
        this.dependentActionInFlight = false
        completedAllActions = false
        const isUnknown = (error as { code?: string } | null)?.code === 'STEP_OUTCOME_UNKNOWN'
        this.recordAudit({
          category: isUnknown ? 'outcome_unknown' : 'pre_transport_rejected',
          turnIndex: currentTurnIndex,
          ...(meta?.lineNumber !== undefined && { lineNumber: meta.lineNumber }),
          actionId: action.id,
          decisionObservationId,
          submitObservationId: action.observationId,
          op: action.op,
          args: [...action.args],
          reason: String(error),
        })
        if (this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) {
          this.options.onActionSubmitFailed?.(action, actionFrame, error)
          if (isUnknown) {
            this.reflexFrozen = true
            return
          }
          this.escalate('opcode_submit_failed', String(error))
        }
        return
      }
      this.dependentActionInFlight = false
      const isPreTransportRejection =
        result.receipt.status === 'FAILED' && result.receipt.completionObservationId === undefined
      if (result.receipt.status === 'COMPLETED') {
        transmittedAnyAction = true
        this.recordAudit({
          category: 'executed_ok',
          turnIndex: currentTurnIndex,
          ...(meta?.lineNumber !== undefined && { lineNumber: meta.lineNumber }),
          actionId: action.id,
          decisionObservationId,
          submitObservationId: action.observationId,
          resultObservationId: result.telemetry.observationId,
          op: action.op,
          args: [...action.args],
          ...(result.receipt.note && { reason: result.receipt.note }),
        })
      } else if (isPreTransportRejection) {
        localRejectionFeedback = {
          op: action.op,
          args: action.args,
          status: result.receipt.status,
          note: result.receipt.note ?? result.receipt.detail,
        }
        this.recordAudit({
          category: 'pre_transport_rejected',
          turnIndex: currentTurnIndex,
          ...(meta?.lineNumber !== undefined && { lineNumber: meta.lineNumber }),
          actionId: action.id,
          decisionObservationId,
          submitObservationId: action.observationId,
          resultObservationId: result.telemetry.observationId,
          op: action.op,
          args: [...action.args],
          reason: result.receipt.note ?? result.receipt.detail,
        })
      } else {
        transmittedAnyAction = true
        this.recordAudit({
          category: 'planning_failed',
          turnIndex: currentTurnIndex,
          ...(meta?.lineNumber !== undefined && { lineNumber: meta.lineNumber }),
          actionId: action.id,
          decisionObservationId,
          submitObservationId: action.observationId,
          resultObservationId: result.telemetry.observationId,
          op: action.op,
          args: [...action.args],
          reason: result.receipt.note ?? result.receipt.detail,
        })
      }
      const sameEpisode = action.episodeId === queue.episodeId && result.telemetry.episodeId === queue.episodeId
      if (sameEpisode) {
        if (result.telemetry.sensor.reflexLocked === true) this.reflexFrozen = true
        const routed = this.options.perception.route(result.telemetry)
        if (routed) this.coalesced = this.newerOf(this.coalesced, routed)
      }
      if (!sameEpisode || !this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) {
        completedAllActions = false
        this.options.onActionCompleted?.(action, result.receipt, actionFrame, result.telemetry, { stale: true })
        return
      }
      this.lastReceipt = result.receipt
      this.lastAction = action
      this.lastActionFrame = actionFrame
      this.lastActionObservationId = action.observationId
      this.lastMeasurement = result.receipt.status === 'COMPLETED' && this.options.perception.mode !== 'vision'
        ? result.receipt.measurement
        : undefined
      if (result.receipt.status === 'COMPLETED' && result.receipt.regionMeasurement && this.options.perception.mode !== 'vision') {
        this.recentGoalRegions = this.recentGoalRegions.filter((entry) => entry.epoch === action.epoch && entry.goalId === action.goalId)
        this.recentGoalRegions.push({ epoch: action.epoch, goalId: action.goalId, region: result.receipt.regionMeasurement })
        if (this.recentGoalRegions.length > 4) this.recentGoalRegions.shift()
      }
      this.options.onActionCompleted?.(action, result.receipt, actionFrame, result.telemetry, { stale: false })
      previousId = action.id
      actionFrame = this.coalesced ?? result.telemetry
      if (result.receipt.status !== 'COMPLETED') {
        completedAllActions = false
        return
      }
      const resultTerm = this.options.extractTerminationState?.(result.telemetry)
      if (
        resultTerm?.terminated === true ||
        resultTerm?.truncated === true ||
        result.telemetry.sensor.reflexLocked === true ||
        result.telemetry.sensor.holdState === 'CLOSING' ||
        result.telemetry.sensor.holdState === 'SLIP_COMPENSATING' ||
        result.telemetry.sensor.holdState === 'EMPTY' ||
        result.receipt.note === 'STEP_CLAMPED' ||
        result.receipt.note === 'WORKSPACE_CLAMPED' ||
        result.receipt.note === 'CONTACT_STOP'
      ) {
        completedAllActions = false
      }
    }

    let turn: CerebellumTurn
    const parserErrorsObserved: Array<{ lineNumber: number; rawLine: string; message: string }> = []
    try {
      const retryFeedback = this.pendingTurnFeedback
      this.pendingTurnFeedback = undefined
      const lastActionFeedback =
        retryFeedback ??
        (this.lastAction &&
        this.lastReceipt &&
        this.lastAction.epoch === goal.epoch &&
        this.lastAction.goalId === goal.goalId
          ? {
              op: this.lastAction.op,
              args: this.lastAction.args,
              status: this.lastReceipt.status,
              ...(this.lastReceipt.note ? { note: this.lastReceipt.note } : {}),
              ...(this.options.perception.mode !== 'vision' && this.lastReceipt.motionFeedback
                ? { motionFeedback: this.lastReceipt.motionFeedback }
                : {}),
              ...(this.options.perception.mode !== 'vision' && this.lastReceipt.deltaCm
                ? { deltaCm: this.lastReceipt.deltaCm }
                : {}),
            }
          : undefined)
      const goalRegions = this.options.perception.mode !== 'vision'
        ? this.recentGoalRegions
            .filter((entry) => entry.epoch === goal.epoch && entry.goalId === goal.goalId)
            .map((entry) => entry.region)
        : []
      const cerebellumFrame: TelemetryFrame =
        (this.lastMeasurement && this.options.perception.mode !== 'vision') || lastActionFeedback || goalRegions.length > 0
          ? {
              ...frame,
              sensor: {
                ...frame.sensor,
                ...(this.lastMeasurement && this.options.perception.mode !== 'vision'
                  ? { lastMeasurement: this.lastMeasurement }
                  : {}),
                ...(lastActionFeedback && this.options.perception.mode !== 'vision'
                  ? {
                      lastRegion: this.lastReceipt?.regionMeasurement ?? goalRegions.at(-1),
                      ...((this.options.bodyConfig ?? getBodyConfig()).advisory.fingerDescentClearance
                        ? { lastPathCheck: this.lastReceipt?.pathCheck }
                        : {}),
                    }
                  : goalRegions.length > 0
                    ? { lastRegion: goalRegions.at(-1) }
                    : {}),
                ...(goalRegions.length > 1 ? { recentRegions: goalRegions } : {}),
                ...(lastActionFeedback ? { lastAction: lastActionFeedback } : {}),
              },
            }
          : frame
      const activeCerebellum = (goal.armId && this.options.cerebellumByArm?.[goal.armId]) || this.options.cerebellum
      const request = () =>
        activeCerebellum.run(goal, cerebellumFrame, abortController.signal, {
          onAction: (parsed, _idx, meta) => {
            streamedCount++
            streamChain = streamChain.then(() => executeOne(parsed, meta))
          },
          onEvent: (event: OpcodeParserEvent) => {
            if (event.kind === 'error') {
              parserErrorsObserved.push({
                lineNumber: event.lineNumber,
                rawLine: event.rawLine,
                message: event.message,
              })
            }
          },
        })
      turn = this.options.inferCerebellum
        ? await this.options.inferCerebellum(request, cerebellumFrame, goal.armId)
        : await request()
    } catch (error) {
      await streamChain
      this.activeBatchId = undefined
      if (abortController.signal.aborted || !this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) return
      this.parseErrorStreak++
      this.escalateAfterStreak('cerebellum_error', String(error))
      return
    } finally {
      if (this.cerebellumAbortController === abortController) this.cerebellumAbortController = undefined
    }
    if (abortController.signal.aborted || !this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) {
      await streamChain
      this.activeBatchId = undefined
      return
    }
    for (const errEv of parserErrorsObserved) {
      this.recordAudit({
        category: 'parse_rejected',
        turnIndex: currentTurnIndex,
        lineNumber: errEv.lineNumber,
        decisionObservationId,
        rawLine: errEv.rawLine,
        reason: errEv.message,
      })
    }
    if (turn.ambiguityError) {
      await streamChain
      this.activeBatchId = undefined
      this.recordAudit({
        category: 'parse_rejected',
        turnIndex: currentTurnIndex,
        decisionObservationId,
        reason: turn.ambiguityError,
      })
      this.options.onCerebellumResult?.({ parseFailure: true, noAction: true, observationMissing: turn.observationMissing })
      if (this.options.turnBased) {
        this.handleTurnBasedNoProgress(goal, frame, 'ambiguous_cerebellum_output', turn.ambiguityError)
        return
      }
      this.recordNoAction()
      this.parseErrorStreak++
      this.escalateAfterStreak('ambiguous_cerebellum_output', turn.ambiguityError)
      return
    }
    if (turn.errors.length) {
      this.parseErrorStreak++
      if (!this.options.turnBased) {
        this.escalateAfterStreak('cerebellum_parse_error', turn.errors.join(' '))
      }
    } else {
      this.parseErrorStreak = 0
      if (!turn.noAction) this.p1Escalated = false
    }
    this.options.onCerebellumResult?.({
      parseFailure: turn.errors.length > 0,
      noAction: turn.noAction,
      observation: turn.observation,
      observationMissing: turn.observationMissing,
    })
    if (turn.control === 'alert') {
      await streamChain
      this.activeBatchId = undefined
      this.escalate(turn.alertReason || 'unspecified_alert')
      return
    }
    if (turn.waitRequested && !turn.actions.length) {
      await streamChain
      this.activeBatchId = undefined
      if (this.options.turnBased) {
        this.handleTurnBasedNoProgress(
          goal,
          frame,
          'turn_based_wait_no_op',
          'Turn-based environment produces no new observation on wait; emit a valid action, done, or alert.',
        )
        return
      }
      this.noActionStreak = 0
      this.setWaiting(frame)
      return
    }
    const turnBasedPostActionDone = this.options.turnBased === true && turn.control === 'done' && turn.actions.length > 0
    const visualOnlyDone = turn.control === 'done' && !goal.successChecks?.length && !turnBasedPostActionDone
    const checkedStationaryDone = turn.control === 'done' && !turn.actions.length && Boolean(goal.successChecks?.length)
    if (turn.control === 'done' && Boolean(goal.successChecks?.length)) {
      this.goalCheckedDoneRequested = true
    }
    if (!this.options.turnBased) {
      if (turn.noAction) this.recordNoAction()
      else if (!checkedStationaryDone) this.noActionStreak = 0
    }
    if (visualOnlyDone) {
      this.pendingVisualDone = true
      this.pendingVisualGoalId = goal.goalId
    }
    if (!turn.actions.length) {
      await streamChain
      this.activeBatchId = undefined
      if (visualOnlyDone) {
        this.completeVisualVerification(goal, frame)
      } else if (checkedStationaryDone) {
        if (
          !this.reflexFrozen &&
          !this.options.goals.locked &&
          frame.epoch === goal.epoch &&
          (!frame.goalId || frame.goalId === goal.goalId)
        ) {
          const result = evaluateSuccessChecks(goal.successChecks!, frame.sensor)
          if (result.valid && result.passed) {
            const next = this.options.goals.advance(frame.observationId)
            this.clearGoalState()
            if (!next) this.options.onPlanCompleted?.(frame)
            else void this.syncActiveGoal(() => true, true)
          } else {
            this.recordNoAction()
          }
        }
      } else if (this.options.turnBased) {
        const reasonCode = turn.errors.length ? 'cerebellum_parse_error' : 'no_action'
        const detail = turn.errors.length
          ? turn.errors.join(' ')
          : 'No valid action emitted on this turn-based observation.'
        this.handleTurnBasedNoProgress(goal, frame, reasonCode, detail)
      }
      return
    }
    for (let index = streamedCount; index < turn.actions.length; index++) {
      const parsed = turn.actions[index]
      streamChain = streamChain.then(() => executeOne(parsed))
    }
    await streamChain
    this.activeBatchId = undefined
    if (this.options.turnBased) {
      if (transmittedAnyAction) {
        // Real simulator step occurred; reset same-observation retry counters.
        this.turnBasedRetryKey = undefined
        this.turnBasedRetryCount = 0
        this.noActionStreak = 0
        this.p1Escalated = false
        if (turn.errors.length && this.coalesced) {
          this.pendingTurnFeedback = {
            op: 'parse_error',
            status: 'FAILED',
            note: `Trailing line rejected (${turn.errors.join(' ')}); valid prefix executed and new observation attached.`,
          }
        }
      } else if (localRejectionFeedback && this.dispatchIsCurrent(capturedEpoch, capturedGoalId, capturedGeneration)) {
        // All submitted actions were rejected pre-transport (0 official steps); actively recover on same frame!
        this.handleTurnBasedNoProgress(
          goal,
          frame,
          'pre_transport_rejected',
          `${localRejectionFeedback.op}: ${localRejectionFeedback.note ?? 'rejected locally'}`,
        )
        return
      }
    }
    if (visualOnlyDone) {
      const completedFrame = this.coalesced ?? actionFrame
      const completedReceipt = this.lastReceipt
      if (completedAllActions && completedReceipt?.status === 'COMPLETED' && this.visualReceiptFrameMatches(completedReceipt, completedFrame)) {
        this.completeVisualVerification(goal, completedFrame, completedReceipt)
      } else if (completedReceipt && completedReceipt.status !== 'COMPLETED') {
        this.pendingVisualDone = false
        this.pendingVisualGoalId = undefined
        this.escalate('visual_verification_action_failed', completedReceipt.note)
      }
    }
    if (turn.waitRequested && !this.options.turnBased) this.setWaiting(this.coalesced ?? actionFrame)
  }

  private canVerify(goal: Goal, frame: TelemetryFrame) {
    if (!goal.successChecks?.length || !this.lastReceipt || !this.lastAction || !this.lastActionFrame) return false
    if (this.lastAction.op === 'measure_pixel' && !this.goalCheckedDoneRequested) return false
    if (this.goalInitialChecksPassed && !this.goalCheckedDoneRequested) return false
    if (
      this.lastReceipt.status !== 'COMPLETED' ||
      this.lastReceipt.episodeId !== frame.episodeId ||
      this.lastReceipt.epoch !== goal.epoch ||
      this.lastReceipt.goalId !== goal.goalId ||
      this.lastReceipt.id !== this.lastAction.id ||
      this.lastReceipt.actionObservationId !== this.lastAction.observationId ||
      this.lastAction.epoch !== goal.epoch ||
      this.lastAction.goalId !== goal.goalId ||
      this.lastReceipt.completionObservationId === undefined ||
      this.lastReceipt.validForMs === undefined ||
      this.lastReceipt.actionCaptureMonoMs === undefined ||
      this.lastReceipt.startedMonoMs === undefined ||
      this.lastReceipt.completedMonoMs === undefined ||
      frame.observationId < this.lastReceipt.completionObservationId ||
      frame.observationId <= this.lastActionFrame.observationId
    )
      return false
    const { actionCaptureMonoMs, startedMonoMs, validForMs, completedMonoMs } = this.lastReceipt
    if (validForMs !== undefined && (!Number.isFinite(validForMs) || validForMs <= 0 || validForMs > this.lastAction.validForMs)) return false
    if (typeof actionCaptureMonoMs === 'number' && typeof startedMonoMs === 'number' && typeof validForMs === 'number' &&
      (startedMonoMs < actionCaptureMonoMs || startedMonoMs - actionCaptureMonoMs > validForMs)) return false
    if (frame.captureMonoMs < this.lastActionFrame.captureMonoMs || (typeof completedMonoMs === 'number' && frame.captureMonoMs < completedMonoMs))
      return false
    const result = evaluateSuccessChecks(goal.successChecks, frame.sensor)
    return result.valid && result.passed
  }

  private visualReceiptFrameMatches(receipt: ActionReceipt, frame: TelemetryFrame) {
    return receipt.status === 'COMPLETED' && receipt.episodeId === frame.episodeId && receipt.epoch === frame.epoch &&
      (receipt.armId === undefined || receipt.armId === frame.armId) &&
      receipt.goalId === frame.goalId && typeof receipt.completionObservationId === 'number' &&
      frame.observationId >= receipt.completionObservationId &&
      (receipt.completedMonoMs === undefined || frame.captureMonoMs >= receipt.completedMonoMs)
  }

  private completeVisualVerification(goal: Goal, frame: TelemetryFrame, receipt?: ActionReceipt) {
    if (!this.pendingVisualDone || this.pendingVisualGoalId !== goal.goalId) return
    if (goal.armId && frame.armId !== goal.armId) return
    if (this.reflexFrozen || this.options.goals.locked || frame.sensor.reflexLocked === true) return
    if (receipt && !this.visualReceiptFrameMatches(receipt, frame)) return
    this.pendingVisualDone = false
    this.pendingVisualGoalId = undefined
    this.goalInitialChecksPassed = undefined
    this.goalCheckedDoneRequested = false
    this.lastVisualVerificationObservationId = frame.observationId
    if (this.options.onVisualVerify) this.options.onVisualVerify(goal, frame, receipt)
    else this.escalate('visual_verification_required', 'The visual-only Goal requested verification.')
    if (this.options.onPlanCompleted) {
      const next = this.options.goals.advance(frame.observationId)
      if (!next) this.options.onPlanCompleted(frame)
      else void this.syncActiveGoal(() => true, true)
    }
  }

  private handleEmptyGrip(goal: Goal, frame: TelemetryFrame) {
    if (
      frame.sensor.holdState !== 'EMPTY' ||
      !this.lastReceipt ||
      !this.lastAction ||
      this.lastAction.goalId !== goal.goalId ||
      this.lastAction.epoch !== goal.epoch ||
      this.lastAction.op !== 'grip' ||
      this.lastAction.args[0] !== 'hold' ||
      this.lastReceipt.status !== 'COMPLETED' ||
      frame.observationId <= this.lastActionObservationId! ||
      this.lastReceipt.id === this.lastEmptyReceiptId
    )
      return false
    this.lastEmptyReceiptId = this.lastReceipt.id
    this.emptyGripAttempts++
    if (this.emptyGripAttempts >= (this.options.maxEmptyGripRetries ?? 2)) {
      this.escalate('grip_empty', 'The grasp retry budget is exhausted.')
      return true
    }
    return false
  }

  private requiresHolding(goal: Goal, op: string, args: (number | string)[], frame?: TelemetryFrame) {
    if (goal.kind === 'TRANSPORT') {
      if (goal.constraints.holdProfile === 'off') return false
      return op === 'move_delta' || op === 'move_ee' || op === 'move_to' || op === 'insert'
    }
    // In GRASP goals, only guard post-grasp upward lifts (when already HOLDING or batched after grip hold),
    // never block pre-grasp/OPEN upward repositioning or mis-handle inverted tool-frame move_ee Z.
    if (goal.kind === 'GRASP' && op === 'move_delta' && typeof args[2] === 'number' && args[2] > 0) {
      return frame?.sensor.holdState === 'HOLDING' || this.lastAction?.op === 'grip'
    }
    return false
  }

  private clearGoalState() {
    this.lastReceipt = undefined
    this.lastAction = undefined
    this.lastActionFrame = undefined
    this.lastActionObservationId = undefined
    this.lastMeasurement = undefined
    this.pendingVisualDone = false
    this.pendingVisualGoalId = undefined
    this.goalInitialChecksPassed = undefined
    this.goalCheckedDoneRequested = false
    this.lastVisualVerificationObservationId = undefined
    this.p1Escalated = false
    this.turnBasedRetryKey = undefined
    this.turnBasedRetryCount = 0
    this.turnBasedRetryPending = false
    this.pendingTurnFeedback = undefined
    this.waitingObservationId = undefined
    this.waitingSignature = undefined
    if (this.waitingTimer) clearTimeout(this.waitingTimer)
    this.waitingTimer = undefined
    this.emptyGripAttempts = 0
    this.lastEmptyReceiptId = -1
  }

  private handleTurnBasedNoProgress(goal: Goal, frame: TelemetryFrame, reason: string, detail: string) {
    if (this.stopped || this.reflexFrozen || this.exploreFrozen) return
    const termState = this.options.extractTerminationState?.(frame)
    if (termState?.terminated === true || termState?.truncated === true) return
    const stepKey = `${goal.epoch}:${goal.goalId}:${typeof termState?.step === 'number' ? termState.step : frame.observationId}`
    if (this.turnBasedRetryKey !== stepKey) {
      this.turnBasedRetryKey = stepKey
      this.turnBasedRetryCount = 0
      this.p1Escalated = false
    }
    const maxRetries = this.options.turnBasedMaxRetries ?? 2
    if (this.turnBasedRetryCount < maxRetries) {
      this.turnBasedRetryCount++
      this.pendingTurnFeedback = {
        op: reason,
        status: 'RETRY',
        note: `${detail} (same observation retry ${this.turnBasedRetryCount}/${maxRetries})`,
      }
      this.turnBasedRetryPending = true
      this.coalesced = frame
      return
    }
    // Retry budget exhausted on this (goal, step): escalate ONCE to Brain without waiting for Goal timeout
    if (!this.p1Escalated) {
      this.p1Escalated = true
      this.options.onP1Escalation?.(reason, detail)
      this.escalate('P1:' + reason, detail)
    }
  }

  private recordNoAction() {
    this.noActionStreak++
    this.escalateAfterStreak('no_action', 'The Cerebellum returned no actionable opcode.')
  }

  private escalateAfterStreak(reason: string, detail: string) {
    if (
      !this.p1Escalated &&
      (this.noActionStreak >= (this.options.p1Threshold ?? 3) || this.parseErrorStreak >= (this.options.p1Threshold ?? 3))
    ) {
      this.p1Escalated = true
      this.options.onP1Escalation?.(reason, detail)
      this.escalate('P1:' + reason, detail)
    }
  }

  private setWaiting(frame: TelemetryFrame) {
    if (this.waitingTimer) clearTimeout(this.waitingTimer)
    this.waitingObservationId = frame.observationId
    this.waitingSignature = this.waitSignature(frame)
    this.waitingTimer = setTimeout(() => {
      this.waitingTimer = undefined
      this.waitingObservationId = undefined
      this.waitingSignature = undefined
      this.escalate('wait_timeout', 'No relevant state change arrived before the wait deadline.')
    }, this.options.waitTimeoutMs ?? 3000)
    this.waitingTimer.unref?.()
  }

  private waitSignature(frame: TelemetryFrame) {
    return JSON.stringify({ sensor: frame.sensor, image: frame.mosaicJpegB64 })
  }

  private escalate(reason: string, detail?: string) {
    this.options.onEscalate?.(reason, detail)
    this.options.onAlert?.(reason, detail)
  }

  private newerOf(first?: TelemetryFrame, second?: TelemetryFrame) {
    if (!first) return second
    if (!second) return first
    return second.observationId > first.observationId ? second : first
  }
}
