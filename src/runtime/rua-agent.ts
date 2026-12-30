import { randomUUID } from 'node:crypto'
import { getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import { config } from '../config/config.ts'
import { Brain, type BrainModel, type GoalPlan } from '../brain/agent.ts'
import { EXPLORE_MAX_MODEL_TURNS, formatExploreReviewPrompt, formatExploreStepPrompt, type BrainPrompts } from '../brain/context.ts'
import { Cerebellum } from '../cerebellum/agent.ts'
import type { CerebellumPrompts } from '../cerebellum/context.ts'
import type { EmbodimentAdapter } from '../contracts/embodiment-adapter.ts'
import { DecisionScheduler } from './decision-scheduler.ts'
import { GoalQueue } from './goal-queue.ts'
import type { Model } from '../models/llm.ts'
import { filterTelemetryByMode, PerceptionRouter } from '../perception/router.ts'
import { diff, grayscale } from '../perception/image-diff.ts'
import type { Trace } from '../observability/trace.ts'
import type { RobotEnv } from '../transport/robot-env.ts'
import type { EvaluateResult, Goal, LastActionFeedback, MotionPreviewResult, PathCheck, PixelMeasurement, RegionMeasurement, ReflexEvent, TelemetryFrame } from '../contracts/robot-types.ts'
import { DeterministicDetector, translationOps, WakeManager, type WakeBundle, type WakeEvent, type WakeExecutionContext } from './wake-manager.ts'

export type RuaResult = {
  status: 'done' | 'failed'
  reason?: string
  evaluation?: EvaluateResult
  facts: string[]
  wakes: number
  epoch: number
  brainEpoch: number
  episodeId: string
  diagnosis?: string
}

export type RuaAgentOptions = {
  env: RobotEnv
  brainModel: BrainModel
  cerebellumModel: Pick<Model, 'chatStream'>
  trace?: Trace
  seed?: number
  observationMode?: 'vision' | 'sensors' | 'oracle'
  opcodeOnly?: boolean
  bodyConfig?: BodyConfig
  embodiment?: EmbodimentAdapter
  brainPrompts?: BrainPrompts
  cerebellumPrompts?: CerebellumPrompts
  timeoutMs?: number
  terminalTimeoutMs?: number
  evaluationTimeoutMs?: number
  maxWakes?: number
  minGoalTimeoutMs?: number
  maxRecoveryDenials?: number
  recoveryRetryDelayMs?: number
  coalesceMs?: Partial<Record<'P0' | 'P1' | 'P2', number>>
  /** Close the environment at run exit; disabled by default for reusable test environments. */
  closeEnvOnFinish?: boolean
}

export class RuaAgent {
  readonly brain: Brain
  readonly perception: PerceptionRouter
  readonly goals = new GoalQueue()
  readonly cerebellum: Cerebellum
  scheduler?: DecisionScheduler
  wakeManager?: WakeManager<unknown>
  detector?: DeterministicDetector

  private task = ''
  private episodeId = ''
  private resetMetadata: Record<string, unknown> = {}
  private recentCerebellumObservations: string[] = []
  private recentActionHistory: Array<{
    step: number
    op: string
    args: (number | string)[]
    status: string
    note?: string
    feedback?: string
  }> = []
  private lastRegion?: RegionMeasurement
  private recentRegions: RegionMeasurement[] = []
  private lastMotion?: LastActionFeedback
  private lastPathCheck?: PathCheck
  private recentMeasurements: PixelMeasurement[] = []
  private exploreSummaries: Record<string, unknown>[] = []
  private goalTimer?: ReturnType<typeof setTimeout>
  private recoveryRetryTimer?: ReturnType<typeof setTimeout>
  private recoveryDenials = new Map<string, number>()
  private brainRetryTimer?: ReturnType<typeof setTimeout>
  private brainValidationFailures = 0
  private consecutiveBaseDepthViews = 0
  private consecutiveMotionPreviews = 0
  private consecutiveExplores = 0
  private prematureDoneBounces = 0
  private exploreSoftWarningPending = false
  private lookaheadRequestedForGoalId?: string
  private wakes = 0
  private done = false
  private terminalStarted = false
  private terminalTransition?: Promise<void>
  private runAbortController?: AbortController
  private finish?: (result: RuaResult) => void
  private finalResult?: RuaResult
  private latestDiagnosis?: string
  private runStartedAt = 0
  private observationMissingCount = 0
  private seenObservations = new Set<string>()
  private lastSavedFrameSignature?: string
  private lastSavedFrameImage?: Buffer
  private unsubscribeTraceTelemetry?: () => void
  private finalTraceRecorded = false
  private cerebellumByArm?: Record<string, Cerebellum>
  private isDualArm = false
  private _lastActionAuditSummary?: ReturnType<DecisionScheduler['auditSummary']>

  private readonly bodyConfig: BodyConfig
  private readonly embodiment?: EmbodimentAdapter

  get lastActionAuditSummary() {
    return this.scheduler?.auditSummary() ?? this._lastActionAuditSummary
  }

  constructor(private readonly options: RuaAgentOptions) {
    this.bodyConfig = options.bodyConfig ?? getBodyConfig()
    this.embodiment = options.embodiment
    this.brain = new Brain(options.brainModel, {
      bodyConfig: this.bodyConfig,
      embodiment: this.embodiment,
      ...(options.brainPrompts && { prompts: options.brainPrompts }),
    })
    this.perception = new PerceptionRouter(
      options.observationMode ?? config.observationMode,
      20,
      10_000,
      500,
      {
        ...(this.embodiment?.filterTelemetry && { filterFrame: this.embodiment.filterTelemetry }),
        ...(this.embodiment?.keyframeStepKey && { keyframeStepKey: this.embodiment.keyframeStepKey }),
      },
    )
    this.cerebellum = new Cerebellum(options.cerebellumModel, {
      opcodeOnly: options.opcodeOnly,
      bodyConfig: this.bodyConfig,
      embodiment: this.embodiment,
      ...(options.cerebellumPrompts && { prompts: options.cerebellumPrompts }),
    })
  }

  async run(task: string, environmentTask = config.maniskillTask, signal?: AbortSignal): Promise<RuaResult> {
    if (this.finish) throw new Error('RuaAgent is already running.')
    this.task = task
    this.runStartedAt = performance.now()
    this.observationMissingCount = 0
    this.seenObservations.clear()
    this.lastSavedFrameSignature = undefined
    this.lastSavedFrameImage = undefined
    this.finalTraceRecorded = false
    this.wakes = 0
    this.done = false
    this.terminalStarted = false
    this.terminalTransition = undefined
    this.runAbortController = new AbortController()
    this.finalResult = undefined
    this.recentCerebellumObservations = []
    this.recentActionHistory = []
    this.lastRegion = undefined
    this.recentRegions = []
    this.lastMotion = undefined
    this.lastPathCheck = undefined
    this.recentMeasurements = []
    this.exploreSummaries = []
    this.recoveryDenials.clear()
    this.lookaheadRequestedForGoalId = undefined
    if (this.recoveryRetryTimer) clearTimeout(this.recoveryRetryTimer)
    this.recoveryRetryTimer = undefined
    if (this.brainRetryTimer) clearTimeout(this.brainRetryTimer)
    this.brainRetryTimer = undefined
    this.brainValidationFailures = 0
    this.consecutiveBaseDepthViews = 0
    this.consecutiveMotionPreviews = 0
    this.consecutiveExplores = 0
    this.prematureDoneBounces = 0
    this.exploreSoftWarningPending = false

    const terminal = new Promise<RuaResult>((resolve) => {
      this.finish = resolve
    })
    const timeoutMs = this.options.timeoutMs ?? config.timeout
    let timeout = setTimeout(() => { void this.fail('run_timeout') }, timeoutMs)
    const onAbort = () => { void this.fail('run_aborted') }
    signal?.addEventListener('abort', onAbort, { once: true })
    if (signal?.aborted) onAbort()

    try {
      if (this.terminalStarted) {
        const result = await terminal
        await this.recordFinalTrace(result)
        return result
      }
      const reset = await Promise.race([
        this.options.env.reset(environmentTask, this.runAbortController.signal, this.options.seed),
        terminal.then(() => undefined),
      ])
      if (!reset || this.terminalStarted) {
        const result = await terminal
        await this.recordFinalTrace(result)
        return result
      }
      this.episodeId = reset.episodeId
      this.resetMetadata = reset as unknown as Record<string, unknown>
      if (reset.observation) this.recordSensor(reset.observation)
      this.goals.reset(reset.episodeId)
      this.perception.route(reset.observation ?? this.options.env.latestTelemetry ?? this.emptyFrame(reset.episodeId))
      this.cerebellum.reset()
      const resetArms = Array.isArray(reset.arms) ? reset.arms : []
      this.isDualArm = resetArms.includes('left') && resetArms.includes('right')
      if (this.isDualArm) {
        if (this.options.timeoutMs === undefined) {
          clearTimeout(timeout)
          timeout = setTimeout(() => { void this.fail('run_timeout') }, Math.round(timeoutMs * 2))
        }
        this.cerebellumByArm = {
          left: new Cerebellum(this.options.cerebellumModel, { opcodeOnly: this.options.opcodeOnly, bodyConfig: this.bodyConfig }),
          right: new Cerebellum(this.options.cerebellumModel, { opcodeOnly: this.options.opcodeOnly, bodyConfig: this.bodyConfig }),
        }
      } else {
        this.cerebellumByArm = undefined
      }
      const defaultTask = (!task || !task.trim()) ? this.embodiment?.extractDefaultTask?.(reset) : undefined
      const effectiveTask = defaultTask ?? task
      this.task = effectiveTask
      this.brain.reset(effectiveTask, {
        ...(reset as Record<string, unknown>),
        episodeId: reset.episodeId,
        task: reset.task,
        ...(this.isDualArm ? { arms: resetArms } : {}),
        clock: reset.clock,
        observationMode: this.options.observationMode ?? config.observationMode,
        workspace: reset.workspace,
        calibration: reset.calibration,
        physicsHz: reset.physicsHz,
        controlHz: reset.controlHz,
        maxSteps: reset.maxSteps,
        clockMode: reset.clockMode,
        timeScale: reset.timeScale,
        ...(Array.isArray((reset as Record<string, unknown>).taskGoalCm) && {
          taskGoalCm: (reset as Record<string, unknown>).taskGoalCm as number[],
        }),
      })
      this.installWakeManager()
      this.installScheduler()
      this.detector = new DeterministicDetector((event) => this.requestWake(event))
      this.traceEvent('episode_reset', { episodeId: this.episodeId, task: reset.task, seed: this.options.seed })
      void this.emitWake({ code: 'TASK_START', priority: 'P2', detail: 'The task episode has started.' }).catch((error) => {
        void this.fail('brain_wake_failed: ' + String(error))
      })
      const result = await terminal
      await this.recordFinalTrace(result)
      return result
    } catch (error) {
      await this.fail('run_error: ' + String(error))
      const result = await terminal
      await this.recordFinalTrace(result)
      return result
    } finally {
      clearTimeout(timeout)
      signal?.removeEventListener('abort', onAbort)
      if (this.goalTimer) clearTimeout(this.goalTimer)
      if (this.recoveryRetryTimer) clearTimeout(this.recoveryRetryTimer)
      this.recoveryRetryTimer = undefined
      if (this.brainRetryTimer) clearTimeout(this.brainRetryTimer)
      this.brainRetryTimer = undefined
      this.scheduler?.stop()
      this._lastActionAuditSummary = this.scheduler?.auditSummary()
      this.unsubscribeTraceTelemetry?.()
      this.unsubscribeTraceTelemetry = undefined
      this.wakeManager?.abort('RuaAgent run finished.')
      this.scheduler = undefined
      this.wakeManager = undefined
      this.detector = undefined
      this.finish = undefined
      if (this.options.closeEnvOnFinish) {
        try {
          await this.options.env.close()
        } catch (error) {
          this.traceEvent('environment_close_error', { error: String(error) })
        }
      }
    }
  }

  emitWake(event: WakeEvent) {
    if (this.terminalStarted) {
      return Promise.resolve({ stale: true, generation: this.wakeManager?.generation ?? 0 })
    }
    if (!this.wakeManager) return Promise.reject(new Error('RuaAgent has not started an episode.'))
    return this.wakeManager.emit(event)
  }

  private installWakeManager() {
    this.wakeManager = new WakeManager({
      coalesceMs: this.options.coalesceMs,
      onFreeze: (event) => {
        void this.scheduler?.freeze('critical:' + event.code).catch((error) => {
          this.requestWake({ code: 'ALERT_SOFT', detail: 'Unable to freeze scheduler after ' + event.code + ': ' + String(error) })
        })
      },
      onPause: (event) => {
        void this.scheduler?.freeze('recovery:' + event.code).catch((error) => {
          this.requestWake({ code: 'ALERT_SOFT', detail: 'Unable to pause scheduler after ' + event.code + ': ' + String(error) })
        })
      },
      buildBundle: (events, wakeSignal) => this.buildWakeBundle(events, wakeSignal),
      onWake: (bundle, context) => this.handleBrainWake(bundle, context),
    })
  }

  private installScheduler() {
    const clock = this.resetMetadata?.clock as { mode?: string } | undefined
    const turnBased = clock?.mode === 'turn_based'
    const actionValidForMs = clock?.mode === 'paused' || turnBased ? 15_000 : undefined
    this.scheduler = new DecisionScheduler({
      goals: this.goals,
      perception: this.perception,
      cerebellum: this.cerebellum,
      ...(this.cerebellumByArm ? { cerebellumByArm: this.cerebellumByArm } : {}),
      env: this.options.env,
      bodyConfig: this.bodyConfig,
      turnBased,
      ...(this.embodiment?.extractTerminationState && {
        extractTerminationState: this.embodiment.extractTerminationState,
      }),
      ...(actionValidForMs !== undefined && { actionValidForMs }),
      onEscalate: (reason, detail) => {
        const code = reason.includes('GRIP_LOST') ? 'GRIP_LOST' : reason.includes('watchdog') ? 'WATCHDOG_STOP' : 'ALERT_SOFT'
        this.requestWake({ code, detail: reason + (detail ? ': ' + detail : '') })
      },
      onP1Escalation: (reason, detail) => {
        this.requestWake({ code: 'SYNTAX_FAIL_STREAK', detail: reason + (detail ? ': ' + detail : '') })
      },
      onCriticalReflex: (event) => this.handleReflexEvent(event),
      onReflexObserved: (event) => {
        const extended = event as typeof event & { selfRecovered?: boolean; latencyMs?: number }
        this.options.trace?.reflex({
          code: event.code,
          severity: event.severity,
          locked: event.locked,
          lockId: event.lockId,
          selfRecovered: extended.selfRecovered,
          latencyMs: extended.latencyMs,
        })
      },
      inferCerebellum: async (request, frame, armId) => {
        const trace = this.options.trace
        if (!trace) return request()
        const hasImage = !!frame.mosaicJpegB64 || !!frame.mosaicJpeg
        const turn = await trace.inferLayer('cerebellum', request, {
          images: hasImage ? 1 : 0,
          ...(armId ? { armId } : {}),
        })
        trace.event('cerebellum_output', {
          ...(armId ? { armId } : {}),
          goalId: frame.goalId,
          observationId: frame.observationId,
          output: turn.rawText,
          ...(turn.computedEvents?.length && { computedEvents: turn.computedEvents }),
          ...(turn.errors.length > 0 && { errors: turn.errors }),
          ...(turn.ambiguityError && { ambiguityError: turn.ambiguityError }),
        })
        return turn
      },
      onPlanCompleted: (frame) => {
        if (this.goalTimer) clearTimeout(this.goalTimer)
        this.detector?.setActiveGoal(undefined)
        this.traceEvent('plan_completed', { observationId: frame.observationId, epoch: frame.epoch })
        this.requestWake({ code: 'PLAN_COMPLETED', priority: 'P2', detail: 'The active Goal queue is empty.' })
      },
      onGoalActivated: (goal, meta) => {
        this.armGoalTimeout(goal)
        if (this.embodiment?.disableLookahead) return
        if (
          goal &&
          meta?.advanced &&
          this.goals.pending.length === 0 &&
          !this.terminalStarted &&
          !this.goals.locked &&
          !this.wakeManager?.activeLockId &&
          this.lookaheadRequestedForGoalId !== goal.goalId
        ) {
          this.lookaheadRequestedForGoalId = goal.goalId
          this.requestWake({
            code: 'LOOKAHEAD_REQUEST',
            priority: 'P2',
            detail: 'Active goal ' + goal.goalId + ' is the last remaining goal in the queue.',
          })
        }
      },
      onCerebellumResult: (result) => {
        if (result.observationMissing) {
          this.observationMissingCount++
          this.options.trace?.robotObservationMissing()
        }
        if (result.observation) {
          this.recentCerebellumObservations.push(result.observation)
          if (this.recentCerebellumObservations.length > 8) this.recentCerebellumObservations.shift()
        }
        this.detector?.recordCerebellumResult(result)
      },
      onActionCompleted: (action, receipt, before, after, meta) => {
        const capturedAt = receipt.actionCaptureMonoMs ?? before.captureMonoMs
        const startedAt = receipt.startedMonoMs
        const actionArmId = receipt.armId ?? action.armId ?? after.armId
        this.options.trace?.robotAction({
          id: action.id,
          op: action.op,
          status: receipt.status,
          ...(actionArmId && { armId: actionArmId }),
          ...(typeof receipt.worldRevision === 'number' && { worldRevision: receipt.worldRevision }),
          ...(typeof capturedAt === 'number' && typeof startedAt === 'number' && {
            obsAgeMs: Math.max(0, startedAt - capturedAt),
          }),
          staleRejected: receipt.status === 'STALE',
        })
        if (receipt.status === 'FAILED' && (receipt.note === 'episode_sealed' || receipt.note === 'budget_exhausted')) {
          void this.fail(receipt.note)
          return
        }
        const termState = this.embodiment?.extractTerminationState?.(after)
        if (termState) {
          this.recentActionHistory.push({
            step: typeof termState.step === 'number' ? termState.step : this.recentActionHistory.length + 1,
            op: action.op,
            args: [...action.args],
            status: receipt.status,
            ...(receipt.note ? { note: receipt.note } : {}),
            ...(termState.feedback !== undefined ? { feedback: termState.feedback } : {}),
          })
          if (this.recentActionHistory.length > 20) this.recentActionHistory.shift()
          if (termState.terminated === true) {
            void this.fail('episode_sealed')
            return
          }
          if (termState.truncated === true) {
            void this.fail('budget_exhausted')
            return
          }
        }
        if (after.episodeId === this.episodeId) this.recordSensor(after)
        if (meta?.stale) return
        if (receipt.status === 'COMPLETED' && action.op !== 'measure_pixel') {
          this.consecutiveExplores = 0
          this.exploreSoftWarningPending = false
        }
        if (receipt.status === 'COMPLETED' && receipt.measurement && this.perception.mode !== 'vision') {
          this.recentMeasurements.push(receipt.measurement)
          if (this.recentMeasurements.length > 6) this.recentMeasurements.shift()
        }
        if (this.perception.mode !== 'vision') {
          const fingerEnabled = this.bodyConfig.advisory.fingerDescentClearance
          this.lastPathCheck = fingerEnabled ? receipt.pathCheck : undefined
          if (receipt.status === 'COMPLETED' && receipt.regionMeasurement) {
            this.lastRegion = receipt.regionMeasurement
            this.recentRegions.push(receipt.regionMeasurement)
            if (this.recentRegions.length > 6) this.recentRegions.shift()
          } else if (action.op === 'measure_pixel' && action.args.length === 4) {
            this.lastRegion = undefined
          }
          if (receipt.regionMeasurement || (fingerEnabled && receipt.pathCheck)) {
            this.traceEvent('depth_feedback', {
              actionId: action.id,
              ...(actionArmId && { armId: actionArmId }),
              region: receipt.regionMeasurement,
              ...(fingerEnabled && { pathCheck: receipt.pathCheck }),
            })
          }
        }
        if (this.perception.mode !== 'vision' && receipt.motionFeedback) {
          this.lastMotion = { op: action.op, args: action.args, status: receipt.status, note: receipt.note, motionFeedback: receipt.motionFeedback }
          this.traceEvent('motion_feedback', {
            actionId: action.id,
            ...(actionArmId && { armId: actionArmId }),
            op: action.op,
            note: receipt.note,
            ...receipt.motionFeedback,
          })
        }
        this.detector?.recordMotionResult(action.op, receipt.status, receipt.note)
        if (!translationOps.has(action.op)) return
        const beforePosition = before.sensor.eePosCm
        const afterPosition = after.sensor.eePosCm
        if (!Array.isArray(beforePosition) || !Array.isArray(afterPosition)) return
        void this.recordSpatialMoveWithPixelDiff(before, after, beforePosition, afterPosition, receipt.status === 'COMPLETED')
      },
      onActionSubmitFailed: (action, _before, error) => {
        this.options.trace?.robotActionSubmitError({
          id: action.id,
          op: action.op,
          ...(action.armId && { armId: action.armId }),
          error: String(error),
        })
        this.traceEvent('robot_action_error', {
          id: action.id,
          op: action.op,
          ...(action.armId && { armId: action.armId }),
          error: String(error),
        })
        if ((error as { code?: string } | null)?.code === 'STEP_OUTCOME_UNKNOWN') {
          void this.fail('step_outcome_unknown')
        }
      },
      onVisualVerify: (goal, frame) => this.traceEvent('goal_verified', {
        goalId: goal.goalId,
        ...(goal.armId && { armId: goal.armId }),
        observationId: frame.observationId,
      }),
    })
    this.unsubscribeTraceTelemetry = this.options.env.subscribeTelemetry?.((frame) => this.recordSensor(frame))
    const latest = this.options.env.latestTelemetry
    if (latest) void this.scheduler.onTelemetry(latest)
  }

  private async buildWakeBundle(
    events: WakeEvent[],
    wakeSignal?: AbortSignal,
    options?: { includeBaseDepth?: boolean; motionPreview?: MotionPreviewResult },
  ): Promise<WakeBundle> {
    let highResSnapshot
    let snapshotError: string | undefined
    const snapshotSignal = wakeSignal && this.runAbortController
      ? AbortSignal.any([wakeSignal, this.runAbortController.signal])
      : wakeSignal ?? this.runAbortController?.signal
    try {
      highResSnapshot = await this.options.env.highResSnapshot(
        snapshotSignal,
        options?.includeBaseDepth ? { includeBaseDepth: true } : undefined,
      )
    } catch (error) {
      snapshotError = 'High-resolution snapshot unavailable: ' + String(error)
    }
    const latest = this.perception.latest(this.episodeId) ?? this.options.env.latestTelemetry ?? this.scheduler?.latestFrame
    const activeLockId = this.wakeManager?.activeLockId
    const lastMeasurement = this.perception.mode !== 'vision' ? this.scheduler?.latestMeasurement : undefined
    const latestSensor = latest?.sensor
      ? {
          ...latest.sensor,
          ...(lastMeasurement && { lastMeasurement }),
          ...(this.lastMotion && this.perception.mode !== 'vision' && { lastMotion: this.lastMotion }),
          ...(this.lastPathCheck && this.bodyConfig.advisory.fingerDescentClearance && this.perception.mode !== 'vision' && { lastPathCheck: this.lastPathCheck }),
          ...(this.lastRegion && this.perception.mode !== 'vision' && { lastRegion: this.lastRegion }),
          ...(activeLockId && { reflexLocked: true, lockId: activeLockId }),
        }
      : (activeLockId ? { reflexLocked: true, lockId: activeLockId } : undefined)
    const causalKeyframes = this.perception.causalKeyframes.slice(-4)
    const latestCausal = causalKeyframes.at(-1)
    return {
      episodeId: this.episodeId,
      task: this.task,
      epoch: this.goals.epoch,
      events,
      highResSnapshot,
      ...(snapshotError && { snapshotError }),
      ...(latestSensor && { latestSensor }),
      ...((latest?.rawSummary ?? latestCausal?.rawSummary) && { rawSummary: latest?.rawSummary ?? latestCausal?.rawSummary }),
      causalKeyframes,
      recentCerebellumObservations: [...this.recentCerebellumObservations],
      ...(this.recentActionHistory.length ? { recentActionHistory: [...this.recentActionHistory] } : {}),
      ...(this.recentMeasurements.length && this.perception.mode !== 'vision'
        ? { recentMeasurements: [...this.recentMeasurements] }
        : {}),
      ...(this.recentRegions.length && this.perception.mode !== 'vision'
        ? { recentRegions: [...this.recentRegions] }
        : {}),
      ...(this.exploreSummaries.length ? { exploreSummaries: [...this.exploreSummaries] } : {}),
      ...(options?.motionPreview ? { motionPreview: options.motionPreview } : {}),
      resetMetadata: this.resetMetadata,
    }
  }

  private async handleBrainWake(bundle: WakeBundle, context: WakeExecutionContext) {
    if (this.terminalStarted) return
    this.wakes++
    if (this.wakes > (this.options.maxWakes ?? 100)) {
      await this.fail('wake_budget_exhausted')
      return
    }
    this.traceEvent('brain_wake', {
      wakeGeneration: context.wakeGeneration,
      events: bundle.events.map((event) => ({ code: event.code, priority: event.priority })),
    })
    let turn
    try {
      turn = this.options.trace
        ? await this.options.trace.inferLayer('brain', () => this.brain.plan(bundle, context.signal))
        : await this.brain.plan(bundle, context.signal)
    } catch (error) {
      if (context.signal.aborted || !context.isCurrent() || this.terminalStarted) return
      const msg = error instanceof Error ? error.message : String(error)
      if (msg.includes('Invalid Brain response') || msg.includes('JSON')) {
        this.brainValidationFailures++
        this.traceEvent('brain_plan_invalid', {
          wakeGeneration: context.wakeGeneration,
          attempt: this.brainValidationFailures,
          error: msg,
        })
        if (this.brainValidationFailures < 3) {
          if (this.brainRetryTimer) clearTimeout(this.brainRetryTimer)
          this.brainRetryTimer = setTimeout(() => {
            this.brainRetryTimer = undefined
            if (this.terminalStarted) return
            this.requestWake({
              code: 'BRAIN_REPLAN_RETRY',
              priority: 'P1',
              detail: `Previous Brain plan failed validation (${msg}); re-plan cleanly with valid JSON schema.`,
            })
          }, 300)
          return
        }
      }
      throw error
    }
    this.brainValidationFailures = 0
    if (!context.isCurrent()) {
      this.brain.discardTurn(turn.rawText)
      return
    }
    this.latestDiagnosis = turn.plan.diagnosis
    this.traceEvent('brain_plan', {
      output: turn.rawText,
      diagnosis: turn.plan.diagnosis,
      queueOp: turn.plan.queue_op,
      goals: turn.plan.goals.map((goal) => ({ goalId: goal.goalId, kind: goal.kind })),
      usage: turn.usage,
      wakeGeneration: context.wakeGeneration,
    })

    if (turn.plan.queue_op === 'TASK_FAIL') {
      this.brain.discardTurn(turn.rawText)
      await this.fail(turn.plan.fail_reason ?? 'brain_task_failed')
      return
    }
    if (turn.plan.queue_op === 'VIEW_BASE_DEPTH') {
      this.brain.commitTurn(turn.rawText, turn.factsPatch)
      this.consecutiveBaseDepthViews++
      const disabledInVision = this.perception.mode === 'vision'
      const limitReached = this.consecutiveBaseDepthViews > 2
      if (disabledInVision || limitReached) {
        const detail = disabledInVision
          ? 'Fixed base-camera height map is disabled in vision mode; proceed using RGB views only.'
          : 'Base height map was already inspected twice consecutively without moving; proceed with an actionable plan or terminal decision.'
        this.traceEvent('base_depth_view', { ok: false, reason: disabledInVision ? 'vision_mode_disabled' : 'consecutive_limit' })
        const follow = await this.buildWakeBundle([{ code: 'BASE_DEPTH_UNAVAILABLE', priority: 'P2', detail }], context.signal)
        if (context.isCurrent() && !this.terminalStarted) {
          await this.handleBrainWake(follow, context)
        }
        return
      }
      const follow = await this.buildWakeBundle(
        [{ code: 'BASE_DEPTH_READY', priority: 'P2', detail: 'Fixed base-camera height map Z (cm) attached.' }],
        context.signal,
        { includeBaseDepth: true },
      )
      const hasHeight = !!follow.highResSnapshot?.baseHeightRgb
      this.traceEvent('base_depth_view', {
        ok: hasHeight,
        observationId: follow.highResSnapshot?.observationId,
        wakeGeneration: context.wakeGeneration,
      })
      if (hasHeight && typeof follow.highResSnapshot?.baseHeightRgb === 'string' && this.options.trace) {
        const cleaned = follow.highResSnapshot.baseHeightRgb.replace(/^data:image\/jpeg;base64,/, '')
        if (cleaned) {
          this.options.trace.frame(
            { jpeg: Buffer.from(cleaned, 'base64'), cursor: '—', width: 256, height: 304 },
            `[BASE HEIGHT MAP #${follow.highResSnapshot?.observationId ?? 0}]`,
          )
        }
      }
      if (context.isCurrent() && !this.terminalStarted) {
        await this.handleBrainWake(follow, context)
      }
      return
    }
    this.consecutiveBaseDepthViews = 0
    if (turn.plan.queue_op === 'PREVIEW_MOTION') {
      this.brain.commitTurn(turn.rawText, turn.factsPatch)
      this.consecutiveMotionPreviews++
      const disabledInVision = this.perception.mode === 'vision'
      const unsupported = !this.options.env.previewMotion
      const limitReached = this.consecutiveMotionPreviews > 2
      if (disabledInVision || unsupported || limitReached) {
        const reason = disabledInVision ? 'vision_mode_disabled' : unsupported ? 'preview_unsupported' : 'consecutive_limit'
        const detail = disabledInVision
          ? 'Kinematic motion preview is disabled in vision mode; proceed using RGB views only.'
          : unsupported
            ? 'Environment does not support PREVIEW_MOTION; proceed with normal Goal planning.'
            : 'Kinematic motion preview was already run twice consecutively without moving; proceed with an actionable plan or terminal decision.'
        this.traceEvent('motion_preview', { ok: false, reason, wakeGeneration: context.wakeGeneration })
        const follow = await this.buildWakeBundle([{ code: 'PREVIEW_MOTION_UNAVAILABLE', priority: 'P2', detail }], context.signal)
        if (context.isCurrent() && !this.terminalStarted) {
          await this.handleBrainWake(follow, context)
        }
        return
      }
      let preview: MotionPreviewResult
      try {
        preview = await this.options.env.previewMotion!(
          {
            episodeId: this.episodeId,
            candidates: turn.plan.preview_candidates ?? [],
            ...(turn.plan.preview_keep_level !== undefined && { keepLevel: turn.plan.preview_keep_level }),
          },
          context.signal,
        )
      } catch (err) {
        preview = {
          type: 'preview_motion_result',
          ok: false,
          episodeId: this.episodeId,
          collisionChecked: false,
          reason: String(err),
          results: [],
        }
      }
      this.traceEvent('motion_preview', {
        ok: preview.ok,
        collisionChecked: preview.collisionChecked,
        reason: preview.reason,
        results: preview.results,
        wakeGeneration: context.wakeGeneration,
      })
      const follow = await this.buildWakeBundle(
        [
          {
            code: preview.ok ? 'PREVIEW_MOTION_READY' : 'PREVIEW_MOTION_UNAVAILABLE',
            priority: 'P2',
            detail: preview.ok
              ? 'Read-only kinematic preview results attached (collisionChecked=false; 0 physics steps elapsed). Choose a reachable path or adjust strategy.'
              : `Kinematic motion preview failed (${preview.reason ?? 'unknown'}); continue planning without preview.`,
          },
        ],
        context.signal,
        { motionPreview: preview },
      )
      if (context.isCurrent() && !this.terminalStarted) {
        await this.handleBrainWake(follow, context)
      }
      return
    }
    this.consecutiveMotionPreviews = 0
    if (turn.plan.queue_op === 'EXPLORE') {
      this.brain.commitTurn(turn.rawText, turn.factsPatch)
      if (this.consecutiveExplores >= 2 && !this.exploreSoftWarningPending) {
        this.exploreSoftWarningPending = true
        this.traceEvent('explore_soft_warning', {
          consecutiveExplores: this.consecutiveExplores,
          wakeGeneration: context.wakeGeneration,
        })
        const follow = await this.buildWakeBundle(
          [
            {
              code: 'EXPLORE_CONFIRM_NEEDED',
              priority: 'P2',
              detail:
                `You have already run ${this.consecutiveExplores} consecutive EXPLORE rounds without moving via a Goal (EXPLORE always returns to the starting pose). ` +
                'Consider VIEW_BASE_DEPTH or an APPROACH Goal to change viewpoint permanently; if you still confirm another EXPLORE is needed, output queue_op: "EXPLORE" again.',
            },
          ],
          context.signal,
        )
        if (context.isCurrent() && !this.terminalStarted) {
          await this.handleBrainWake(follow, context)
        }
        return
      }
      this.exploreSoftWarningPending = false
      this.consecutiveExplores++
      await this.runExploreSession(turn.plan.explore_objective ?? turn.plan.diagnosis, context)
      return
    }
    if (turn.plan.goals.some((goal) => goal.kind !== 'INSPECT')) {
      this.exploreSoftWarningPending = false
    }
    if (turn.plan.queue_op === 'TASK_DONE') {
      if (this.embodiment?.onPrematureTaskDone) {
        const latestFrame = this.options.env.latestTelemetry
        const guard = this.embodiment.onPrematureTaskDone({
          latestFrame,
          bounceCount: this.prematureDoneBounces,
        })
        if (guard.intercept) {
          this.prematureDoneBounces++
          this.brain.commitTurn(turn.rawText, turn.factsPatch)
          this.traceEvent('premature_done_intercepted', {
            bounce: this.prematureDoneBounces,
            wakeGeneration: context.wakeGeneration,
          })
          const follow = await this.buildWakeBundle(
            [
              {
                code: guard.wakeCode ?? 'EPISODE_NOT_TERMINATED',
                priority: 'P1',
                detail: guard.detail ?? 'Episode has not terminated yet; diagnose and issue a corrective Goal.',
              },
            ],
            context.signal,
          )
          if (context.isCurrent() && !this.terminalStarted) {
            await this.handleBrainWake(follow, context)
          }
          return
        }
      }
      const terminal = this.beginTerminal('task_done')
      if (!terminal.claimed) {
        this.brain.discardTurn(turn.rawText)
        await terminal.completion
        return
      }
      await terminal.completion
      let evaluation: EvaluateResult
      try {
        evaluation = await this.evaluateBounded()
      } catch (error) {
        this.brain.discardTurn(turn.rawText)
        this.complete('failed', 'evaluation_failed: ' + String(error), {
          success: false,
          score: null,
          terminated: false,
          truncated: false,
          detail: 'Evaluation failed: ' + String(error),
        })
        return
      }
      if (!context.isCurrent()) {
        this.brain.discardTurn(turn.rawText)
        return
      }
      this.brain.commitTurn(turn.rawText, evaluation.success === true ? turn.factsPatch : [])
      this.traceEvent('summary', { status: 'done', evaluation, facts: this.brain.facts, wakes: this.wakes })
      this.complete('done', undefined, evaluation)
      return
    }

    let recoveryApproved = false
    const sensorLockId = typeof bundle.latestSensor?.lockId === 'string' && bundle.latestSensor.lockId ? bundle.latestSensor.lockId : undefined
    const lockId = sensorLockId ?? this.wakeManager?.activeLockId
    const environmentLocked = bundle.latestSensor?.reflexLocked === true || this.goals.locked || !!this.wakeManager?.activeLockId
    if (environmentLocked && !turn.plan.request_recovery) {
      this.brain.discardTurn(turn.rawText)
      await this.fail('recovery_required')
      return
    }
    if (turn.plan.request_recovery && environmentLocked && !lockId) {
      this.brain.discardTurn(turn.rawText)
      await this.fail('recovery_lock_missing')
      return
    }
    let recoveryToken: { lockId?: string; lockGeneration: number } | undefined
    if (turn.plan.request_recovery && lockId) {
      const trackedLock = this.wakeManager!.activeLockId
      recoveryToken = trackedLock && trackedLock === lockId ? this.wakeManager!.captureRecovery(trackedLock) : undefined
      const requestId = 'recovery-' + randomUUID()
      this.traceEvent('recovery_request', { requestId, lockId, wakeGeneration: context.wakeGeneration })
      const recovery = await this.options.env.requestRecovery(this.episodeId, requestId, lockId)
      const recoveryStillCurrent = recoveryToken
        ? this.wakeManager!.isRecoveryCurrent(recoveryToken)
        : this.wakeManager!.activeLockId === trackedLock
      if (!context.isCurrent() || !recoveryStillCurrent) {
        this.brain.discardTurn(turn.rawText)
        return
      }
      if (!recovery.approved || recovery.locked || recovery.lockId !== lockId) {
        const reason = recovery.reason ?? 'approval_not_current'
        const attempt = (this.recoveryDenials.get(lockId) ?? 0) + 1
        const maxAttempts = this.options.maxRecoveryDenials ?? 3
        this.recoveryDenials.set(lockId, attempt)
        this.traceEvent('recovery_denied', { lockId, reason, attempt, maxAttempts })
        this.brain.discardTurn(turn.rawText)
        if (attempt >= maxAttempts) {
          await this.fail('recovery_denied: ' + reason)
          return
        }
        const delayMs = this.options.recoveryRetryDelayMs ?? 500
        if (this.recoveryRetryTimer) clearTimeout(this.recoveryRetryTimer)
        this.recoveryRetryTimer = setTimeout(() => {
          this.recoveryRetryTimer = undefined
          if (this.terminalStarted) return
          if (trackedLock && this.wakeManager?.activeLockId !== trackedLock) return
          this.requestWake({
            code: 'RECOVERY_RETRY',
            priority: 'P1',
            lockId,
            detail: `PC denied recovery (${reason}, attempt ${attempt}/${maxAttempts}); re-evaluate safety before retrying.`,
          })
        }, delayMs)
        return
      }
      this.recoveryDenials.delete(lockId)
      recoveryApproved = true
      this.traceEvent('recovery_approved', { lockId })
    }

    if (recoveryApproved || turn.plan.queue_op === 'REPLACE_ALL' || turn.plan.queue_op === 'PREEMPT_INSERT') {
      const includeP1 = bundle.events.some((event) => event.priority === 'P0' || event.priority === 'P1')
      this.wakeManager?.clearPendingNonCritical(includeP1)
    }
    if (turn.spatialMemoryPatch && this.perception.mode !== 'vision' && context.isCurrent()) {
      try {
        const smAck = await this.options.env.syncSpatialMemory?.(this.episodeId, turn.spatialMemoryPatch)
        if (smAck) {
          this.traceEvent('spatial_memory_committed', {
            ok: smAck.ok,
            entries: smAck.spatialMemory,
            epoch: this.goals.epoch,
          })
        }
      } catch (error) {
        this.traceEvent('spatial_memory_error', { error: String(error) })
      }
    }
    let installed = false
    let stillCurrent = false
    try {
      installed = await this.installPlan(turn.plan, recoveryApproved, context.isCurrent)
      stillCurrent = context.isCurrent()
    } finally {
      if (recoveryApproved && recoveryToken) {
        this.wakeManager?.completeRecovery(recoveryToken)
      }
    }
    if (!installed || !stillCurrent || this.goals.locked) {
      this.brain.discardTurn(turn.rawText)
      return
    }
    this.brain.commitTurn(turn.rawText, turn.factsPatch)
    this.traceEvent('facts_committed', { facts: this.brain.facts, epoch: this.goals.epoch })
    const latest = this.options.env.latestTelemetry
    if (latest && this.scheduler) void this.scheduler.onTelemetry(latest)
  }

  private async runExploreSession(objective: string, context: WakeExecutionContext) {
    if (!this.options.env.exploreStart || !this.options.env.exploreAction || !this.options.env.exploreEnd || !this.options.env.exploreSummary) {
      this.requestWake({ code: 'EXPLORE_UNAVAILABLE', priority: 'P1', detail: 'Environment does not support EXPLORE mode; plan normal goals instead.' })
      return
    }
    await this.scheduler?.freezeForExplore()
    const preExploreObsId = this.options.env.latestTelemetry?.observationId ?? 0
    let resumeObservation: TelemetryFrame | undefined = this.options.env.latestTelemetry
    let safeToResume = false
    const startReqId = 'exp-' + randomUUID().slice(0, 8)
    let sessionId: string | undefined
    let endReason = 'evidence_collected'
    let transportError: unknown = undefined

    const reconcileAfterError = async (err: unknown): Promise<boolean> => {
      this.traceEvent('explore_transport_error', {
        requestId: startReqId,
        sessionId,
        error: String(err),
      })
      let health: Record<string, unknown>
      try {
        health = await this.options.env.health()
      } catch (healthErr) {
        this.traceEvent('explore_reconcile_failed', { sessionId, reason: 'health_unreachable', error: String(healthErr) })
        await this.fail('explore_state_unknown')
        return false
      }
      const pcEpisode = typeof health.episodeId === 'string' ? health.episodeId : this.episodeId
      const clock = (health.clock && typeof health.clock === 'object') ? (health.clock as Record<string, unknown>) : undefined
      if (pcEpisode !== this.episodeId || clock?.sealed === true) {
        this.traceEvent('explore_reconcile_failed', { sessionId, reason: 'episode_mismatch_or_sealed', pcEpisode })
        await this.fail('episode_sealed')
        return false
      }
      const pcLocked = health.locked === true
      const pcState = typeof health.exploreState === 'string' ? health.exploreState : 'NORMAL'
      const pcSessionId = typeof health.exploreSessionId === 'string' && health.exploreSessionId
        ? health.exploreSessionId
        : (sessionId ?? ('exp-' + startReqId))

      if (pcLocked || pcState === 'RECOVERY_REQUIRED') {
        this.requestWake({
          code: 'EXPLORE_RETURN_BLOCKED',
          priority: 'P1',
          detail: `EXPLORE transport interrupted and PC is in ${pcState} (locked=${pcLocked}); recovery required.`,
        })
        return false
      }
      if (pcState === 'NORMAL') {
        const latest = this.options.env.latestTelemetry
        resumeObservation = latest && latest.observationId > preExploreObsId ? latest : undefined
        this.requestWake({
          code: 'EXPLORE_INTERRUPTED',
          priority: 'P1',
          detail: `EXPLORE transport error (${String(err)}); PC confirmed NORMAL and unlocked.`,
        })
        return true
      }
      if (pcState === 'EXPLORING' && this.options.env.exploreEnd) {
        try {
          const endRes = await this.options.env.exploreEnd({
            sessionId: pcSessionId,
            requestId: 'end-rec-' + randomUUID().slice(0, 8),
            reason: endReason || 'transport_recovery',
          })
          if (endRes.observation) resumeObservation = endRes.observation
          if (!endRes.ok || endRes.returnResult !== 'VERIFIED') {
            this.requestWake({
              code: 'EXPLORE_RETURN_BLOCKED',
              priority: 'P1',
              detail: `EXPLORE recovery return ${endRes.returnResult}; recovery required.`,
            })
            return false
          }
          if (this.options.env.exploreSummary) {
            const sumAck = await this.options.env.exploreSummary({
              sessionId: pcSessionId,
              episodeId: this.episodeId,
              inferences: ['explore_transport_recovery: ' + String(err)],
            })
            if (sumAck.ok && sumAck.state === 'NORMAL') {
              this.requestWake({
                code: 'EXPLORE_RECOVERED',
                priority: 'P1',
                detail: `EXPLORE session ${pcSessionId} returned and released after transport error; continue planning.`,
              })
              return true
            }
          }
        } catch (recErr) {
          this.traceEvent('explore_reconcile_failed', { sessionId: pcSessionId, reason: 'explore_end_failed', error: String(recErr) })
        }
        await this.fail('explore_state_unknown')
        return false
      }
      if (pcState === 'REVIEWING' && this.options.env.exploreSummary) {
        try {
          const sumAck = await this.options.env.exploreSummary({
            sessionId: pcSessionId,
            episodeId: this.episodeId,
            inferences: ['explore_transport_recovery: ' + String(err)],
          })
          if (sumAck.ok && sumAck.state === 'NORMAL') {
            const latest = this.options.env.latestTelemetry
            resumeObservation = latest && latest.observationId > preExploreObsId ? latest : undefined
            this.requestWake({
              code: 'EXPLORE_RECOVERED',
              priority: 'P1',
              detail: `EXPLORE session ${pcSessionId} summary flushed after transport error; continue planning.`,
            })
            return true
          }
        } catch (recErr) {
          this.traceEvent('explore_reconcile_failed', { sessionId: pcSessionId, reason: 'explore_summary_failed', error: String(recErr) })
        }
        await this.fail('explore_state_unknown')
        return false
      }
      this.traceEvent('explore_reconcile_failed', { sessionId: pcSessionId, reason: 'unhandled_pc_state', pcState })
      await this.fail('explore_state_unknown')
      return false
    }

    try {
      const startAck = await this.options.env.exploreStart({
        requestId: startReqId,
        episodeId: this.episodeId,
        epoch: this.goals.epoch,
        goalId: this.goals.activeGoal?.goalId ?? '',
        objective,
        allowMotion: true,
      })
      this.traceEvent('explore_start', { ok: startAck.ok, sessionId: startAck.sessionId, reason: startAck.reason, state: startAck.state })
      if (!startAck.ok || !startAck.sessionId) {
        safeToResume = !startAck.state || startAck.state === 'NORMAL'
        this.requestWake({
          code: 'EXPLORE_REJECTED',
          priority: 'P1',
          detail: `EXPLORE rejected (${startAck.reason ?? startAck.state}); continue with normal Goal planning.`,
        })
        return
      }
      sessionId = startAck.sessionId
      let currentObs = startAck.observation ? filterTelemetryByMode(startAck.observation, this.perception.mode) : undefined
      let currentObsId = startAck.startObservationId ?? currentObs?.observationId ?? 0
      let actionId = 0
      const collectedMeasurements: Array<Record<string, unknown>> = []
      const collectedActions: Array<Record<string, unknown>> = []

      for (let step = 0; step < EXPLORE_MAX_MODEL_TURNS; step++) {
        if (this.terminalStarted || !context.isCurrent()) {
          endReason = 'interrupted'
          break
        }
        const prompt = formatExploreStepPrompt({
          sessionId,
          step: step + 1,
          maxSteps: EXPLORE_MAX_MODEL_TURNS,
          objective,
          observationId: currentObsId,
          sensor: currentObs?.sensor,
          collectedMeasurements,
          collectedActions,
        })
        let decision
        try {
          decision = this.options.trace
            ? await this.options.trace.inferLayer('brain', () => this.brain.exploreStep(prompt, currentObs, context.signal))
            : await this.brain.exploreStep(prompt, currentObs, context.signal)
        } catch (err) {
          endReason = 'explore_inference_error: ' + String(err)
          break
        }
        if (decision.end || !decision.actions.length) {
          endReason = decision.reason ?? 'brain_finished'
          break
        }
        // Execute read-only batch or at most 1 motion op per turn (Section 4.2)
        let motionExecuted = false
        let hitRecovery = false
        for (const act of decision.actions) {
          const isReadOnly = act.op === 'measure_pixel' || act.op === 'preview_motion'
          if (!isReadOnly && motionExecuted) break
          actionId++
          const ack = await this.options.env.exploreAction({
            sessionId,
            episodeId: this.episodeId,
            epoch: this.goals.epoch,
            actionId,
            observationId: currentObsId,
            op: act.op,
            args: act.args,
          })
          this.traceEvent('explore_action', { sessionId, actionId, op: act.op, status: ack.status, note: ack.note, measurementId: ack.measurementId, motionFeedback: ack.motionFeedback, pathCheck: ack.pathCheck })
          if (!isReadOnly) motionExecuted = true
          if (ack.observation) {
            currentObs = filterTelemetryByMode(ack.observation, this.perception.mode)
            currentObsId = ack.observationId ?? currentObs.observationId
          }
          if (ack.regionMeasurement && this.perception.mode !== 'vision') {
            collectedMeasurements.push({ ...ack.regionMeasurement })
            this.traceEvent('explore_region', { sessionId, actionId, region: ack.regionMeasurement })
          }
          if (ack.motionPreview && this.perception.mode !== 'vision') {
            this.traceEvent('explore_motion_preview', { sessionId, actionId, preview: ack.motionPreview })
          }
          if (ack.measurement && this.perception.mode !== 'vision') collectedMeasurements.push(ack.measurement as unknown as Record<string, unknown>)
          collectedActions.push({
            actionId,
            op: act.op,
            status: ack.status,
            note: ack.note,
            ...(this.perception.mode !== 'vision' ? { actualDeltaCm: ack.actualDeltaCm, actualYawDeltaDeg: ack.actualYawDeltaDeg, motionFeedback: ack.motionFeedback } : {}),
            ...(ack.motionPreview && this.perception.mode !== 'vision' ? { motionPreview: ack.motionPreview } : {}),
            ...(this.perception.mode !== 'vision' && this.bodyConfig.advisory.fingerDescentClearance ? { pathCheck: ack.pathCheck } : {}),
            observationId: currentObsId,
          })
          if (ack.status === 'STALE') {
            // Fresh HD observation is now loaded in currentObs/currentObsId; stop batch so Brain re-decides on the fresh frame.
            break
          }
          if (ack.state === 'RECOVERY_REQUIRED') {
            hitRecovery = true
            endReason = 'recovery_required'
            break
          }
        }
        if (hitRecovery) break
      }

      const endResult = await this.options.env.exploreEnd({
        sessionId,
        requestId: 'end-' + randomUUID().slice(0, 8),
        reason: endReason,
      })
      if (endResult.observation) resumeObservation = endResult.observation
      this.traceEvent('explore_result', {
        sessionId,
        ok: endResult.ok,
        returnResult: endResult.returnResult,
        sceneCheck: endResult.sceneCheck,
        returnMetrics: endResult.returnMetrics,
      })
      if (!endResult.ok || endResult.returnResult !== 'VERIFIED') {
        this.requestWake({
          code: 'EXPLORE_RETURN_BLOCKED',
          priority: 'P1',
          detail: `EXPLORE return ${endResult.returnResult} (${JSON.stringify(endResult.returnMetrics ?? {})}); recovery required.`,
        })
        return
      }

      // REVIEWING phase: independent read-only Brain summary verified by PC (Section 7.2)
      const reviewPrompt = formatExploreReviewPrompt({
        sessionId,
        returnResult: endResult.returnResult,
        sceneCheck: endResult.sceneCheck,
        objective,
        collectedMeasurements,
        collectedActions,
      })
      const reviewObs = endResult.observation ? filterTelemetryByMode(endResult.observation, this.perception.mode) : undefined
      try {
        const review = this.options.trace
          ? await this.options.trace.inferLayer('brain', () => this.brain.reviewExplore(reviewPrompt, reviewObs, context.signal))
          : await this.brain.reviewExplore(reviewPrompt, reviewObs, context.signal)
        const sumAck = await this.options.env.exploreSummary({
          sessionId,
          episodeId: this.episodeId,
          ...review.summary,
        })
        if (sumAck.ok && sumAck.summary) {
          this.exploreSummaries.push(sumAck.summary)
          if (this.exploreSummaries.length > 6) this.exploreSummaries.shift()
        }
        if (review.spatialMemoryPatch && this.perception.mode !== 'vision') {
          await this.options.env.syncSpatialMemory?.(this.episodeId, review.spatialMemoryPatch)
        }
        this.traceEvent('explore_summary', { sessionId, ok: sumAck.ok, summary: sumAck.summary })
        safeToResume = sumAck.ok === true && sumAck.state === 'NORMAL'
      } catch (err) {
        // Fallback: still release REVIEWING state cleanly if summary inference fails (Section 7.2 step 4)
        const fallbackAck = await this.options.env.exploreSummary({ sessionId, episodeId: this.episodeId, inferences: ['summary_fallback: ' + String(err)] })
        safeToResume = fallbackAck.ok === true && fallbackAck.state === 'NORMAL'
      }

      this.requestWake({
        code: 'EXPLORE_COMPLETED',
        priority: 'P2',
        detail: `EXPLORE session ${sessionId} verified and summarized; plan next Goal using the new evidence.`,
      })
    } catch (err) {
      transportError = err
      safeToResume = await reconcileAfterError(err)
    } finally {
      if (safeToResume) {
        this.scheduler?.resumeFromExplore(resumeObservation)
      } else if (transportError !== undefined) {
        this.traceEvent('explore_resume_withheld', { sessionId, reason: 'pc_release_unconfirmed' })
      }
    }
  }

  private async installPlan(plan: GoalPlan, recoveryApproved: boolean, isCurrent: () => boolean) {
    const scheduler = this.scheduler
    if (!scheduler || !plan.goals.length || !isCurrent()) return false
    let accepted = false
    if (recoveryApproved || plan.queue_op === 'REPLACE_ALL') {
      const nextEpoch = this.goals.epoch + 1
      accepted = await scheduler.replaceGoals(plan.goals, nextEpoch, isCurrent)
    } else if (plan.queue_op === 'PREEMPT_INSERT') {
      const nextEpoch = this.goals.epoch + 1
      accepted = await scheduler.preemptInsert(plan.goals, nextEpoch, isCurrent)
    } else if (plan.queue_op === 'APPEND') {
      accepted = await scheduler.appendGoals(plan.goals, isCurrent)
    }
    this.traceEvent('goal_plan_installed', {
      accepted,
      queueOp: recoveryApproved ? 'RECOVERY_REPLACE_ALL' : plan.queue_op,
      epoch: this.goals.epoch,
      goalId: this.goals.activeGoal?.goalId,
      goalSeq: this.goals.goalSeq,
    })
    return accepted
  }

  private handleReflexEvent(event: ReflexEvent) {
    if (event.severity !== 'CRITICAL' && event.locked !== true) return
    const code = event.code.toUpperCase()
    const criticalEvent: WakeEvent = {
      code,
      priority: event.severity === 'CRITICAL' ? 'P0' : undefined,
      lockId: event.lockId,
      detail: event.detail ?? 'The local reflex layer reported ' + code + '.',
    }
    this.requestWake(criticalEvent)
  }

  private recordSensor(frame: TelemetryFrame) {
    const key = frame.episodeId + ':' + frame.observationId
    if (this.seenObservations.has(key)) return
    this.seenObservations.add(key)
    const image = this.extractMosaicBuffer(frame)
    if (image?.length) {
      const signature = [
        frame.epoch,
        frame.goalId,
        frame.physicsStep ?? '',
        frame.sensor.holdState ?? '',
        frame.sensor.contactState ?? '',
        frame.sensor.reflexLocked === true ? '1' : '0',
      ].join('|')
      const stateChanged = signature !== this.lastSavedFrameSignature
      const imageChanged = !this.lastSavedFrameImage || !image.equals(this.lastSavedFrameImage)
      if (stateChanged || imageChanged) {
        this.lastSavedFrameSignature = signature
        this.lastSavedFrameImage = image
        this.options.trace?.frame(
          { jpeg: Buffer.from(image), cursor: '—', width: 512, height: 256 },
          `[ROBOT OBSERVATION #${frame.observationId}] ${frame.sensor.holdState ?? 'unknown'} · ${frame.sensor.contactState ?? 'unknown'}`,
        )
      }
    }
    const position = frame.sensor.eePosCm
    this.options.trace?.robotSensor({
      observationId: frame.observationId,
      ...(frame.armId && { armId: frame.armId }),
      ...(typeof frame.worldRevision === 'number' && { worldRevision: frame.worldRevision }),
      captureMonoMs: frame.captureMonoMs,
      physicsStep: frame.physicsStep,
      holdState: frame.sensor.holdState,
      contactState: frame.sensor.contactState,
      zCm: Array.isArray(position) ? position[2] : undefined,
      centerDepthCm: typeof frame.sensor.centerDepthCm === 'number' ? frame.sensor.centerDepthCm : undefined,
      activeReflexes: Array.isArray(frame.sensor.activeReflexes) ? frame.sensor.activeReflexes : undefined,
      locked: frame.sensor.reflexLocked === true,
    })
  }

  private async recordFinalTrace(result: RuaResult) {
    if (this.finalTraceRecorded || !this.options.trace) return
    this.finalTraceRecorded = true
    let health: Record<string, unknown> = {}
    let healthTimer: ReturnType<typeof setTimeout> | undefined
    try {
      health = await Promise.race([
        this.options.env.health(),
        new Promise<Record<string, unknown>>((resolve) => {
          healthTimer = setTimeout(() => resolve({}), 500)
        }),
      ])
    } catch {
      health = {}
    } finally {
      if (healthTimer) clearTimeout(healthTimer)
    }
    const healthClock = this.isRecord(health.clock) ? health.clock : {}
    const resetClock = this.isRecord(this.resetMetadata.clock) ? this.resetMetadata.clock : {}
    const physicsSteps = this.numberFrom(healthClock.physicsSteps, resetClock.physicsSteps, this.options.env.latestTelemetry?.physicsStep)
    const physicsHz = this.numberFrom(this.resetMetadata.physicsHz, 100)
    const wallTimeMs = this.numberFrom(healthClock.wallTimeMs, performance.now() - this.runStartedAt)
    const simulationTimeMs = this.numberFrom(healthClock.simulationTimeMs, (physicsSteps / physicsHz) * 1000)
    const controlSteps = this.numberFrom(healthClock.controlSteps, resetClock.controlSteps, Math.floor(physicsSteps / 5))
    this.options.trace.robotClock({ wallTimeMs, simulationTimeMs, physicsSteps, controlSteps })

    const reflexMetrics = this.isRecord(health.reflexMetrics) ? health.reflexMetrics : {}
    const evaluationSuccess = result.evaluation?.success === true
    const falseDone = result.status === 'done' && result.evaluation?.success === false
    this.options.trace.robotOutcome({
      success: evaluationSuccess,
      ...((result.evaluation?.terminationReason || result.reason) && {
        terminationReason: result.evaluation?.terminationReason ?? result.reason,
      }),
      dropCount: this.numberFrom(reflexMetrics.dropCount),
      observationMissingCount: this.observationMissingCount,
      falseDone,
    })
    this.traceEvent('robot_summary', { summary: this.options.trace.robotSummary() })
  }

  private isRecord(value: unknown): value is Record<string, unknown> {
    return !!value && typeof value === 'object' && !Array.isArray(value)
  }

  private numberFrom(...values: unknown[]): number {
    const value = values.find((candidate) => typeof candidate === 'number' && Number.isFinite(candidate))
    return typeof value === 'number' ? value : 0
  }

  private requestWake(event: WakeEvent) {
    void this.emitWake(event).catch((error) => {
      void this.fail('brain_wake_failed: ' + String(error))
    })
  }

  private extractMosaicBuffer(frame: TelemetryFrame): Buffer | undefined {
    if (frame.mosaicJpeg?.length) return Buffer.from(frame.mosaicJpeg)
    if (frame.mosaicJpegB64) {
      const cleaned = frame.mosaicJpegB64.replace(/^data:image\/jpeg;base64,/, '')
      if (cleaned.length) return Buffer.from(cleaned, 'base64')
    }
    return undefined
  }

  private async computeFrameChangePercent(before: TelemetryFrame, after: TelemetryFrame): Promise<number | undefined> {
    const beforeBuf = this.extractMosaicBuffer(before)
    const afterBuf = this.extractMosaicBuffer(after)
    if (!beforeBuf || !afterBuf) return undefined
    if (beforeBuf.equals(afterBuf)) return 0
    try {
      const [grayA, grayB] = await Promise.all([grayscale(beforeBuf), grayscale(afterBuf)])
      return diff(grayA, grayB).ratio * 100
    } catch {
      return 1
    }
  }

  private async recordSpatialMoveWithPixelDiff(
    before: TelemetryFrame,
    after: TelemetryFrame,
    beforePosition: readonly number[],
    afterPosition: readonly number[],
    completed: boolean,
  ) {
    const frameChange = await this.computeFrameChangePercent(before, after)
    if (this.terminalStarted || frameChange === undefined) return
    this.detector?.recordSpatialMove(beforePosition, afterPosition, frameChange, completed)
  }

  private armGoalTimeout(goal?: Goal) {
    if (this.goalTimer) clearTimeout(this.goalTimer)
    this.goalTimer = undefined
    if (!goal) {
      this.detector?.setActiveGoal(undefined)
      return
    }
    const defaultMinGoalTimeoutMs = this.isDualArm ? 45_000 : 0
    const effectiveTimeoutMs = Math.max(goal.timeoutMs, this.options.minGoalTimeoutMs ?? defaultMinGoalTimeoutMs)
    this.detector?.setActiveGoal({ ...goal, timeoutMs: effectiveTimeoutMs })
    this.goalTimer = setTimeout(() => {
      this.detector?.checkGoalTimeout(performance.now())
    }, effectiveTimeoutMs + 1)
  }

  private emptyFrame(episodeId: string): TelemetryFrame {
    return {
      episodeId,
      epoch: 0,
      goalId: '',
      observationId: 0,
      captureMonoMs: 0,
      sensor: {},
    }
  }

  private complete(status: 'done' | 'failed', reason?: string, evaluation?: EvaluateResult) {
    if (this.done) return
    this.done = true
    const result: RuaResult = {
      status,
      ...(reason && { reason }),
      ...(evaluation && { evaluation }),
      facts: this.brain.facts,
      wakes: this.wakes,
      epoch: this.goals.epoch,
      brainEpoch: this.brain.epoch,
      episodeId: this.episodeId,
      ...(this.latestDiagnosis && { diagnosis: this.latestDiagnosis }),
    }
    this.finalResult = result
    this.finish?.(result)
  }

  private async fail(reason: string) {
    if (this.done) return
    const terminal = this.beginTerminal(reason)
    if (!terminal.claimed) {
      await terminal.completion
      return
    }
    await terminal.completion
    let evaluation: EvaluateResult
    try {
      evaluation = await this.evaluateBounded()
    } catch (error) {
      evaluation = {
        success: false,
        score: null,
        terminated: false,
        truncated: false,
        detail: 'Evaluation failed: ' + String(error),
      }
    }
    if (reason === 'episode_sealed' && evaluation.success === true) {
      this.complete('done', undefined, evaluation)
      return
    }
    this.complete('failed', reason, evaluation)
  }

  private beginTerminal(reason: string) {
    if (this.terminalTransition) {
      return { claimed: false, completion: this.terminalTransition }
    }
    this.terminalStarted = true
    this.runAbortController?.abort(new Error('Terminal transition: ' + reason))
    if (this.goalTimer) clearTimeout(this.goalTimer)
    this.goalTimer = undefined
    if (this.recoveryRetryTimer) clearTimeout(this.recoveryRetryTimer)
    this.recoveryRetryTimer = undefined
    if (this.brainRetryTimer) clearTimeout(this.brainRetryTimer)
    this.brainRetryTimer = undefined
    const freeze = this.scheduler?.freeze('terminal:' + reason)
    this.scheduler?.stop()
    this.wakeManager?.abort('Terminal transition: ' + reason)
    const freezeCompletion: Promise<void> = freeze
      ? freeze.then(() => undefined).catch((error) => {
          this.traceEvent('terminal_preempt_error', { reason, error: String(error) })
        })
      : Promise.resolve()
    const timeoutMs = this.options.terminalTimeoutMs ?? 1000
    let timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<void>((resolve) => {
      timer = setTimeout(resolve, timeoutMs)
    })
    const completion = Promise.race([freezeCompletion, timeout]).finally(() => {
      if (timer) clearTimeout(timer)
    })
    this.terminalTransition = completion
    return { claimed: true, completion }
  }

  private async evaluateBounded() {
    const timeoutMs = this.options.evaluationTimeoutMs ?? 3000
    let timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error('Evaluation timed out.')), timeoutMs)
    })
    try {
      return await Promise.race([this.options.env.evaluate(), timeout])
    } finally {
      if (timer) clearTimeout(timer)
    }
  }

  private traceEvent(event: string, data: Record<string, unknown>) {
    this.options.trace?.event(event, data)
  }
}
