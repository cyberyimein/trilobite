/**
 * Turn-based RobotEnv implementation for EmbodiedBench (EB-Manipulation).
 *
 * Design principles (docs/RUA_EMBODIMENT_ADAPTATION.md):
 * - Reuses RUA's RobotEnv session boundary without wrapping ManiSkill L0 or fabricating sensors.
 * - Strictly validates actions against EB capability manifest and 7-DoF discrete bounds before
 *   sending to eb_server; local rejections never trigger free simulator steps and are audited.
 * - Strictly separates requested action, sent discrete action, and observed state (never writes
 *   commanded targets into measured TCP pose).
 * - Omits unavailable optional RobotEnv methods (previewMotion, explore*, syncSpatialMemory,
 *   onReflexEvent) and throws UnsupportedCapabilityError on unsupported required calls
 *   (requestRecovery, highResSnapshot with includeBaseDepth).
 */

import type {
  ActionReceipt,
  EvaluateResult,
  Goal,
  GoalAck,
  HighResSnapshot,
  PreemptAck,
  PreemptRequest,
  RecoveryAck,
  ResetResponse,
  RobotAction,
  TelemetryFrame,
} from '../../contracts/robot-types.ts'
import type { RobotEnv, SubmitResult } from '../robot-env.ts'
import {
  decodeRobotActionForEb,
  discreteActionToContinuousPose,
  EB_DEFAULT_RESOLUTION,
  EB_MAX_EPISODE_STEPS,
  parseEbTaskSpec,
  type DiscreteAction7D,
  type EbActionRejectionCode,
  type EbContinuousPose,
  type EbEvalSet,
} from './action-codec.ts'
import {
  createEbCapabilities,
  type EbCapabilitiesManifest,
  type EbCapabilityOptions,
  UnsupportedCapabilityError,
} from './capabilities.ts'
import {
  ebObservationToTelemetryFrame,
  sanitizeEbObservation,
  type EbPublicObservation,
} from './privacy.ts'
import { EbEnhancementPipeline, type EbEnhancementsPayload } from './enhancements.ts'
import {
  compileEbMotionAction,
  DEFAULT_EB_MOTION_MODE,
  updateCommandedTargetAfterStep,
  type EbCommandedTargetState,
  type EbMotionMode,
  type EbMotionRejectionCode,
} from '../../embodiment/eb-motion.ts'

export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

export type EmbodiedBenchEnvOptions = {
  baseUrl?: string
  token?: string
  defaultEvalSet?: EbEvalSet
  defaultEpisodeIndex?: number
  resolution?: number
  detectionBox?: boolean
  multiview?: boolean
  capabilities?: EbCapabilitiesManifest
  capabilityOptions?: EbCapabilityOptions
  motionMode?: EbMotionMode
  /** If true, close() sends { shutdown: true } to eb_server. Default: false (reuse live EBManEnv). */
  shutdownServerOnClose?: boolean
  fetchImpl?: FetchLike
}

export class EbUncertainOutcomeError extends Error {
  readonly code = 'STEP_OUTCOME_UNKNOWN'
  readonly actionId: number
  readonly sentDiscreteAction: DiscreteAction7D

  constructor(actionId: number, sentDiscreteAction: DiscreteAction7D, causeMessage: string) {
    super(
      `EB step outcome is unknown after dispatch (actionId=${actionId}, action=[${sentDiscreteAction.join(',')}]): ${causeMessage}. Refusing blind resend.`,
    )
    this.name = 'EbUncertainOutcomeError'
    this.actionId = actionId
    this.sentDiscreteAction = sentDiscreteAction
  }
}

export type EbActionAuditEntry = Readonly<{
  actionId: number
  episodeId: string
  requestedOp: string
  requestedArgs: readonly (number | string)[]
  decision: 'SENT' | 'REJECTED_LOCAL' | 'OUTCOME_UNKNOWN'
  rejectionCode?: EbActionRejectionCode | EbMotionRejectionCode | 'STEP_OUTCOME_UNKNOWN'
  rejectionMessage?: string
  compiledFrom?: 'eb_act' | 'move_to' | 'move_delta'
  referenceStep?: number
  sentDiscreteAction?: DiscreteAction7D
  sentContinuousPose?: EbContinuousPose
  actionSuccess?: boolean
  observedStep?: number
  observedObservationId?: number
  envFeedback?: string
  startedMonoMs?: number
}>

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function normalizeEbEvaluateResult(value: unknown): EvaluateResult {
  if (!isRecord(value)) return { success: undefined, score: null, terminated: false, truncated: false, raw: value }
  const raw = isRecord(value.raw) ? value.raw : value
  const success =
    typeof value.success === 'boolean'
      ? value.success
      : typeof raw.success === 'boolean'
        ? raw.success
        : typeof raw.score === 'number'
          ? raw.score >= 1
          : undefined
  const score =
    typeof value.score === 'number' || value.score === null
      ? value.score
      : typeof raw.score === 'number'
        ? raw.score
        : typeof success === 'boolean'
          ? Number(success)
          : null
  return {
    success,
    score,
    terminated: value.terminated === true,
    truncated: value.truncated === true,
    terminationReason: typeof value.terminationReason === 'string' ? value.terminationReason : null,
    raw,
  }
}

export class EmbodiedBenchRobotEnv implements RobotEnv {
  readonly capabilities: EbCapabilitiesManifest
  readonly motionMode: EbMotionMode
  private readonly baseUrl: string
  private readonly token?: string
  private readonly defaultEvalSet: EbEvalSet
  private readonly defaultEpisodeIndex: number
  private readonly resolution: number
  private readonly detectionBox: boolean
  readonly multiview: boolean
  private readonly shutdownServerOnClose: boolean
  private readonly fetchImpl: FetchLike
  private readonly enhancementPipeline: EbEnhancementPipeline

  private listeners = new Set<(frame: TelemetryFrame) => void>()
  private latestFrame?: TelemetryFrame
  private latestPublicObs?: EbPublicObservation
  private latestEnhancements?: EbEnhancementsPayload
  private episodeId = ''
  private epoch = 0
  private goalSeq = 0
  private goalId = ''
  private terminated = false
  private truncated = false
  private stepCount = 0
  private maxSteps = EB_MAX_EPISODE_STEPS
  private transportObservationId = 0
  private lastReceivedMonoMs?: number
  private stepInFlight = false
  private outcomeUncertain = false
  private closed = false
  private lastAcceptedTarget?: EbCommandedTargetState
  private _auditLog: EbActionAuditEntry[] = []

  constructor(options: EmbodiedBenchEnvOptions = {}) {
    this.baseUrl = (options.baseUrl ?? process.env.EB_SERVER_URL ?? 'http://127.0.0.1:8100').replace(/\/$/, '')
    this.token = options.token ?? process.env.RUA_EB_TOKEN
    this.defaultEvalSet = options.defaultEvalSet ?? 'base'
    this.defaultEpisodeIndex = options.defaultEpisodeIndex ?? 0
    this.resolution = options.resolution ?? EB_DEFAULT_RESOLUTION
    this.detectionBox = options.detectionBox ?? true
    this.multiview = options.multiview ?? options.capabilityOptions?.multiview ?? false
    this.shutdownServerOnClose = options.shutdownServerOnClose ?? false
    this.capabilities =
      options.capabilities ??
      createEbCapabilities({
        ...options.capabilityOptions,
        multiview: this.multiview,
      })
    this.motionMode = options.motionMode ?? DEFAULT_EB_MOTION_MODE
    this.enhancementPipeline = new EbEnhancementPipeline(this.capabilities)
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis)
  }

  get lastCommandedTarget(): EbCommandedTargetState | undefined {
    return this.lastAcceptedTarget
  }

  get latestTelemetry(): TelemetryFrame | undefined {
    return this.latestFrame
  }

  get latestObservation(): EbPublicObservation | undefined {
    return this.latestPublicObs
  }

  get auditLog(): readonly EbActionAuditEntry[] {
    return this._auditLog
  }

  get rejectedActionCount(): number {
    return this._auditLog.filter((entry) => entry.decision === 'REJECTED_LOCAL').length
  }

  private headers(): Record<string, string> {
    return {
      'Content-Type': 'application/json',
      ...(this.token && { Authorization: 'Bearer ' + this.token }),
    }
  }

  private async http(path: string, init?: RequestInit): Promise<Record<string, unknown>> {
    if (this.closed) {
      throw new Error('EmbodiedBench environment is closed.')
    }
    const response = await this.fetchImpl(this.baseUrl + path, {
      ...init,
      headers: { ...this.headers(), ...(init?.headers ?? {}) },
    })
    const text = await response.text()
    let parsed: unknown
    try {
      parsed = text ? JSON.parse(text) : {}
    } catch {
      parsed = { raw: text }
    }
    if (!response.ok) {
      const errObj = isRecord(parsed) && isRecord(parsed.error) ? parsed.error : undefined
      const code = typeof errObj?.code === 'string' ? errObj.code : `HTTP_${response.status}`
      const message = typeof errObj?.message === 'string' ? errObj.message : text || response.statusText
      throw new Error(`EmbodiedBench request failed (${response.status} ${path}) [${code}]: ${message}`)
    }
    if (!isRecord(parsed)) {
      throw new Error(`EmbodiedBench response from ${path} was not a JSON object.`)
    }
    return parsed
  }

  private emitTelemetry(frame: TelemetryFrame): void {
    this.latestFrame = frame
    for (const listener of this.listeners) {
      listener(frame)
    }
  }

  async reset(task?: string, signal?: AbortSignal, _seed?: number): Promise<ResetResponse> {
    if (this.closed) {
      throw new Error('EmbodiedBench environment is closed.')
    }
    // Clear previous episode state BEFORE validating or calling /reset so a failed reset
    // can never reuse stale episodeId/observation or evaluate the previous episode.
    this.episodeId = ''
    this.epoch = 0
    this.goalSeq = 0
    this.goalId = ''
    this.terminated = false
    this.truncated = false
    this.stepCount = 0
    this.transportObservationId = 0
    this.lastReceivedMonoMs = undefined
    this.stepInFlight = false
    this.outcomeUncertain = false
    this.lastAcceptedTarget = undefined
    this._auditLog = []
    this.latestPublicObs = undefined
    this.latestFrame = undefined
    this.latestEnhancements = undefined

    const spec = parseEbTaskSpec(task, this.defaultEvalSet, this.defaultEpisodeIndex)
    const raw = await this.http('/reset', {
      method: 'POST',
      body: JSON.stringify({
        evalSet: spec.evalSet,
        episodeIndex: spec.episodeIndex,
        resolution: this.resolution,
        detectionBox: this.detectionBox,
        ...(this.multiview && { multiview: true }),
      }),
      ...(signal && { signal }),
    })

    const obs = sanitizeEbObservation(raw.observation)
    const receivedMonoMs = performance.now()
    this.episodeId = obs.episodeId
    this.epoch = 0
    this.goalSeq = 0
    this.goalId = ''
    this.terminated = obs.terminated
    this.truncated = obs.truncated
    this.stepCount = obs.step
    this.maxSteps = obs.maxSteps
    this.transportObservationId = obs.observationId
    this.lastReceivedMonoMs = receivedMonoMs
    this._auditLog = []
    this.latestPublicObs = obs
    this.latestEnhancements = this.enhancementPipeline.onReset(obs)

    const frame = ebObservationToTelemetryFrame(obs, {
      epoch: this.epoch,
      goalId: this.goalId,
      capabilities: this.capabilities,
      transportObservationId: this.transportObservationId,
      receivedMonoMs,
      enhancements: this.latestEnhancements,
    })
    this.emitTelemetry(frame)

    return {
      episodeId: obs.episodeId,
      task: `${obs.evalSet}:${obs.episodeIndex}`,
      clock: { mode: 'turn_based', step: obs.step, maxSteps: obs.maxSteps },
      observation: frame,
      maxSteps: obs.maxSteps,
      eb: {
        evalSet: obs.evalSet,
        episodeIndex: obs.episodeIndex,
        taskVariation: obs.taskVariation,
        instruction: obs.instruction,
        resolution: obs.resolution,
        capabilities: this.capabilities,
      },
    }
  }

  async syncGoal(goal: Goal, goalSeq: number): Promise<GoalAck> {
    if (this.closed) {
      throw new Error('EmbodiedBench environment is closed.')
    }
    if (!this.episodeId) {
      throw new Error('Cannot syncGoal before EmbodiedBench reset().')
    }
    if (goal.epoch < this.epoch || (goal.epoch === this.epoch && goalSeq < this.goalSeq)) {
      throw new Error('Stale goal synchronization.')
    }
    if (goal.epoch === this.epoch && goalSeq === this.goalSeq) {
      if (goal.goalId !== this.goalId) {
        throw new Error('Conflicting goal synchronization.')
      }
      return {
        episodeId: this.episodeId,
        epoch: this.epoch,
        goalSeq,
        goalId: goal.goalId,
        locked: false,
      }
    }
    this.epoch = goal.epoch
    this.goalSeq = goalSeq
    this.goalId = goal.goalId
    if (this.latestPublicObs && !this.stepInFlight) {
      // Advance transport observationId (never simulator step) so DecisionScheduler/PerceptionRouter
      // dispatches the newly synced Goal against the current scene observation.
      // Preserve lastReceivedMonoMs: syncGoal MUST NOT refresh the observation reception clock!
      // When a step is currently in flight, wait for its post-step observation to carry the new epoch/goalId.
      this.transportObservationId++
      const updated = ebObservationToTelemetryFrame(this.latestPublicObs, {
        epoch: this.epoch,
        goalId: this.goalId,
        capabilities: this.capabilities,
        transportObservationId: this.transportObservationId,
        receivedMonoMs: this.lastReceivedMonoMs,
        enhancements: this.latestEnhancements,
        lastCommandedTarget: this.lastAcceptedTarget,
      })
      this.latestFrame = updated
    }
    return {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalSeq,
      goalId: goal.goalId,
      locked: false,
    }
  }

  private rejectLocally(
    action: RobotAction,
    code: EbActionRejectionCode | EbMotionRejectionCode,
    message: string,
    extra?: { referenceStep?: number },
  ): SubmitResult {
    this._auditLog.push(
      Object.freeze({
        actionId: action.id,
        episodeId: action.episodeId,
        requestedOp: action.op,
        requestedArgs: Object.freeze([...action.args]),
        decision: 'REJECTED_LOCAL',
        rejectionCode: code,
        rejectionMessage: message,
        ...(extra?.referenceStep !== undefined && { referenceStep: extra.referenceStep }),
      }),
    )
    const fallbackFrame: TelemetryFrame = this.latestFrame ?? {
      episodeId: action.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      observationId: action.observationId,
      captureMonoMs: performance.now(),
      sensor: { eePosCm: 'unknown', holdState: 'unknown', contactState: 'unknown', reflexLocked: false },
    }
    const receipt: ActionReceipt = {
      episodeId: action.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      id: action.id,
      status: 'FAILED',
      note: code,
      detail: message,
      actionObservationId: action.observationId,
      observationId: fallbackFrame.observationId,
    }
    return { receipt, telemetry: fallbackFrame }
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    if (this.closed) {
      throw new Error('EmbodiedBench environment is closed.')
    }
    if (this.outcomeUncertain) {
      return this.rejectLocally(
        action,
        'EPISODE_TERMINATED',
        'Previous step outcome is unknown after a transport failure; episode halted to prevent duplicate execution.',
      )
    }
    if (this.stepInFlight) {
      return this.rejectLocally(
        action,
        'EPISODE_TERMINATED',
        'Concurrent EB step rejected: at most one official step may be in flight at a time.',
      )
    }
    if (!this.episodeId || action.episodeId !== this.episodeId) {
      return this.rejectLocally(
        action,
        'EPISODE_MISMATCH',
        `Episode mismatch: active episode is '${this.episodeId || '<none>'}', got '${action.episodeId}'.`,
      )
    }
    if (this.terminated || this.truncated) {
      return this.rejectLocally(
        action,
        'EPISODE_TERMINATED',
        `Episode '${this.episodeId}' has already ended (terminated=${this.terminated}, truncated=${this.truncated}); refusing further actions.`,
      )
    }
    if (this.stepCount >= this.maxSteps) {
      return this.rejectLocally(
        action,
        'STEP_BUDGET_EXHAUSTED',
        `Step budget exhausted (${this.stepCount}/${this.maxSteps}); refusing further actions.`,
      )
    }

    let compiledAction: DiscreteAction7D
    let compiledFrom: 'eb_act' | 'move_to' | 'move_delta' = 'eb_act'
    let referenceStep: number | undefined
    const opLower = action.op.toLowerCase()
    if (this.motionMode === 'compact' && (opLower === 'move_to' || opLower === 'move_delta')) {
      const compiled = compileEbMotionAction(action, {
        motionMode: this.motionMode,
        episodeId: this.episodeId,
        lastTarget: this.lastAcceptedTarget,
      })
      if (!compiled.ok) {
        return this.rejectLocally(action, compiled.code, compiled.message, {
          referenceStep: compiled.referenceStep,
        })
      }
      compiledAction = compiled.action
      compiledFrom = compiled.compiledFrom
      referenceStep = compiled.referenceStep
    } else {
      const decoded = decodeRobotActionForEb(action, this.capabilities)
      if (!decoded.ok) {
        return this.rejectLocally(action, decoded.code, decoded.message)
      }
      compiledAction = decoded.action
    }

    const prevReceivedMonoMs = this.lastReceivedMonoMs
    const startedMonoMs = performance.now()
    const sentPose = discreteActionToContinuousPose(compiledAction)
    this.stepInFlight = true
    let raw: Record<string, unknown>
    try {
      raw = await this.http('/step', {
        method: 'POST',
        body: JSON.stringify({
          episodeId: this.episodeId,
          action: [...compiledAction],
        }),
      })
    } catch (err) {
      this.outcomeUncertain = true
      const msg = err instanceof Error ? err.message : String(err)
      this._auditLog.push(
        Object.freeze({
          actionId: action.id,
          episodeId: this.episodeId,
          requestedOp: action.op,
          requestedArgs: Object.freeze([...action.args]),
          decision: 'OUTCOME_UNKNOWN',
          rejectionCode: 'STEP_OUTCOME_UNKNOWN',
          rejectionMessage: msg,
          compiledFrom,
          ...(referenceStep !== undefined && { referenceStep }),
          sentDiscreteAction: compiledAction,
          sentContinuousPose: sentPose,
        }),
      )
      throw new EbUncertainOutcomeError(action.id, compiledAction, msg)
    } finally {
      this.stepInFlight = false
    }
    const completedMonoMs = performance.now()
    const receivedMonoMs = completedMonoMs

    const obs = sanitizeEbObservation(raw.observation)
    const actionSuccess = obs.actionSuccess === true
    this.terminated = obs.terminated
    this.truncated = obs.truncated
    this.stepCount = obs.step
    this.maxSteps = obs.maxSteps
    this.latestPublicObs = obs
    this.lastAcceptedTarget = updateCommandedTargetAfterStep({
      previous: this.lastAcceptedTarget,
      episodeId: obs.episodeId,
      step: obs.step,
      sentAction: compiledAction,
      actionSuccess,
      taskVariation: obs.taskVariation,
    })
    this.latestEnhancements = this.enhancementPipeline.onStep(obs, compiledAction)
    this.transportObservationId = Math.max(this.transportObservationId + 1, obs.observationId)
    this.lastReceivedMonoMs = receivedMonoMs

    const frame = ebObservationToTelemetryFrame(obs, {
      epoch: this.epoch,
      goalId: this.goalId,
      capabilities: this.capabilities,
      transportObservationId: this.transportObservationId,
      receivedMonoMs,
      enhancements: this.latestEnhancements,
      lastCommandedTarget: this.lastAcceptedTarget,
    })
    this.emitTelemetry(frame)

    this._auditLog.push(
      Object.freeze({
        actionId: action.id,
        episodeId: this.episodeId,
        requestedOp: action.op,
        requestedArgs: Object.freeze([...action.args]),
        decision: 'SENT',
        compiledFrom,
        ...(referenceStep !== undefined && { referenceStep }),
        sentDiscreteAction: compiledAction,
        sentContinuousPose: sentPose,
        actionSuccess,
        startedMonoMs,
        observedStep: obs.step,
        observedObservationId: obs.observationId,
        ...(obs.envFeedback !== undefined && { envFeedback: obs.envFeedback }),
      }),
    )

    const receipt: ActionReceipt = {
      episodeId: obs.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      id: action.id,
      status: actionSuccess ? 'COMPLETED' : 'FAILED',
      note: actionSuccess ? 'EB_STEP_VALID' : 'EB_PLANNING_FAILED',
      ...(obs.envFeedback !== undefined && { detail: obs.envFeedback }),
      actionObservationId: action.observationId,
      completionObservationId: frame.observationId,
      observationId: frame.observationId,
      actionCaptureMonoMs: prevReceivedMonoMs ?? startedMonoMs,
      validForMs: action.validForMs,
      startedMonoMs,
      completedMonoMs,
      elapsedMs: Math.max(0, completedMonoMs - startedMonoMs),
    }

    return { receipt, telemetry: frame }
  }

  async requestRecovery(_episodeId: string, _requestId: string, _lockId: string): Promise<RecoveryAck> {
    throw new UnsupportedCapabilityError(
      'reflexRecoveryLock',
      'EmbodiedBench has no L0 hardware reflex lock or recovery protocol; requestRecovery is unavailable.',
    )
  }

  async preempt(req: PreemptRequest): Promise<PreemptAck> {
    // Official EB steps execute atomically per turn; mid-step preemption is not supported.
    return {
      ...req,
      type: 'preempt_ack',
      cancelled: false,
    }
  }

  async highResSnapshot(_signal?: AbortSignal, options?: { includeBaseDepth?: boolean }): Promise<HighResSnapshot> {
    if (options?.includeBaseDepth) {
      throw new UnsupportedCapabilityError(
        'pixelDepthMeasurement',
        'EmbodiedBench does not permit raw depth images for decision-making (includeBaseDepth is unavailable).',
      )
    }
    if (!this.latestPublicObs || !this.latestFrame) {
      throw new Error('No EmbodiedBench observation is available yet; call reset() first.')
    }
    // Honestly expose ONLY native front_rgb; omit wristRgb, sideRgb, baseHeightRgb.
    return {
      type: 'snapshot',
      episodeId: this.latestPublicObs.episodeId,
      observationId: this.latestPublicObs.observationId,
      captureMonoMs: this.latestPublicObs.captureMonoMs,
      baseRgb: this.latestPublicObs.frontRgbB64,
      mosaicJpegB64: this.latestPublicObs.frontRgbB64,
      sensor: this.latestFrame.sensor,
      observation: this.latestFrame,
    }
  }

  async evaluate(signal?: AbortSignal): Promise<EvaluateResult> {
    if (!this.episodeId) {
      throw new Error('Cannot evaluate EmbodiedBench without an active episode; reset() has not succeeded.')
    }
    const raw = await this.http('/evaluate', {
      method: 'POST',
      body: JSON.stringify({ episodeId: this.episodeId }),
      ...(signal && { signal }),
    })
    return normalizeEbEvaluateResult(raw)
  }

  async health(signal?: AbortSignal): Promise<Record<string, unknown>> {
    return this.http('/health', signal ? { signal } : undefined)
  }

  subscribeTelemetry(listener: (frame: TelemetryFrame) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  async close(): Promise<void> {
    if (this.closed) return
    if (this.shutdownServerOnClose) {
      try {
        await this.http('/close', { method: 'POST', body: JSON.stringify({ shutdown: true }) })
      } catch {
        // Ignore network errors while tearing down server.
      }
    }
    this.closed = true
    this.listeners.clear()
    this.latestFrame = undefined
    this.latestPublicObs = undefined
    this.latestEnhancements = undefined
  }
}
