import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import type { Stats } from './llm.ts'
import type { Action } from './opcode.ts'
import type { DesktopEnv, Frame } from './env.ts'

export type InferenceLayer = 'brain' | 'cerebellum'

export type LayerSummary = {
  calls: number
  promptTokenCalls: number
  completionTokenCalls: number
  reasoningTokenCalls: number
  cachedTokenCalls: number
  costCalls: number
  promptTokens: number | null
  completionTokens: number | null
  reasoningTokens: number | null
  cachedTokens: number | null
  images: number
  usd: number | null
  usageCoverage: number
  costCoverage: number
  cacheReadRatio: number | null
}

export type RobotSummary = {
  brain: LayerSummary
  cerebellum: LayerSummary
  obsAgeP50Ms: number | null
  obsAgeP95Ms: number | null
  staleRejectedActions: number
  totalSubmittedActions: number
  observationCount: number
  observationMissingCount: number
  submitErrors: number
  reflex: {
    interventions: number
    selfRecovered: number
    escalations: number
  }
  clock: {
    wallTimeMs: number
    simulationTimeMs: number
    physicsSteps: number
    controlSteps: number
    measuredRate: number | null
  }
}

type LayerTotals = {
  calls: number
  usageCalls: number
  promptTokenCalls: number
  completionTokenCalls: number
  reasoningTokenCalls: number
  cachedTokenCalls: number
  costCalls: number
  promptTokens: number
  completionTokens: number
  reasoningTokens: number
  cachedTokens: number
  images: number
  usd: number
}

export type RobotSensorSample = {
  observationId: number
  captureMonoMs?: number
  physicsStep?: number
  holdState?: string
  contactState?: string
  zCm?: number
  centerDepthCm?: number
  activeReflexes?: string[]
  locked?: boolean
}

export class Trace {
  private start = performance.now()
  private firstFrame?: number
  private firstAction?: number
  private inference: number[][] = []
  private execution: number[][] = []
  private valid = 0
  private invalid = 0
  private promptTokens = 0
  private completionTokens = 0
  private reasoningTokens = 0
  private cachedTokens = 0
  private usd = 0
  private frames = 0
  private zooms = 0
  private inspects = 0
  private verifyIntercepts = 0
  private stuckWarnings = 0
  private loopDetections = 0
  private duplicateTurnAborts = 0
  private batchesMerged = 0
  private inferenceCalls = 0
  private usageCalls = 0
  private promptTokenCalls = 0
  private completionTokenCalls = 0
  private reasoningTokenCalls = 0
  private cachedTokenCalls = 0
  private costCalls = 0
  private layerTotals: Record<InferenceLayer, LayerTotals> = {
    brain: this.emptyLayerTotals(),
    cerebellum: this.emptyLayerTotals(),
  }
  private layerSpanCounts: Record<InferenceLayer, number> = { brain: 0, cerebellum: 0 }
  private observationAges: number[] = []
  private submittedActions = 0
  private actionSubmitErrors = 0
  private staleRejectedActions = 0
  private missingObservations = 0
  private reflexInterventions = 0
  private reflexSelfRecovered = 0
  private reflexEscalations = 0
  private clock = {
    wallTimeMs: 0,
    simulationTimeMs: 0,
    physicsSteps: 0,
    controlSteps: 0,
  }
  private robotOutcomeValue?: {
    success: boolean
    terminationReason?: string
    dropCount?: number
    observationMissingCount?: number
    falseDone?: boolean
  }
  readonly id?: string
  readonly dir?: string
  constructor(
    mode?: string,
    task = '',
    private onEvent?: (record: Record<string, unknown>) => void,
  ) {
    if (mode) {
      this.id =
        new Date().toISOString().replaceAll(':', '-') +
        '_' +
        mode +
        '_' +
        task.replace(/[^\p{L}\p{N}_-]/gu, '_').slice(0, 50)
      this.dir = 'runs/' + this.id
      mkdirSync(this.dir + '/frames', { recursive: true })
      this.event('start', { task, mode })
    }
  }
  elapsed() {
    return performance.now() - this.start
  }
  event(event: string, data: object = {}) {
    const t = this.elapsed()
    if (this.dir)
      appendFileSync(this.dir + '/trace.jsonl', JSON.stringify({ t, event, ...data }) + '\n')
    this.onEvent?.({ runId: this.id, t, event, ...data })
  }
  frame(frame: Frame, text: string) {
    this.frames++
    if (this.dir) writeFileSync(this.dir + '/frames/' + this.frames + '.jpg', frame.jpeg)
    this.firstFrame ??= this.elapsed()
    this.event('frame', { id: this.frames, text })
  }
  validation(ok: boolean, detail: unknown) {
    if (ok) this.valid++
    else this.invalid++
    this.event('validation', { ok, detail })
  }
  memory(recap: string[], plan: string[], facts: string[] = []) {
    if (!recap.length && !plan.length && !facts.length) return
    this.event('memory', { recap, plan, ...(facts.length && { facts }) })
  }
  guard(
    kind: 'verify_done' | 'stuck' | 'loop' | 'duplicate_turn' | 'policy_retry' | 'zoom' | 'inspect' | 'poll_retry',
    detail: string,
  ) {
    if (kind === 'zoom') this.zooms++
    else if (kind === 'inspect') this.inspects++
    else if (kind === 'verify_done') this.verifyIntercepts++
    else if (kind === 'stuck') this.stuckWarnings++
    else if (kind === 'loop') this.loopDetections++
    else if (kind === 'duplicate_turn') this.duplicateTurnAborts++
    this.event('guard', { kind, detail })
  }
  async infer<T extends Stats>(request: () => Promise<T>) {
    const start = this.elapsed()
    this.inferenceCalls++
    this.event('inference_start')
    try {
      const result = await request()
      const { usage, provider, ttftMs, totalMs } = result
      if (usage && typeof usage === 'object') {
        this.usageCalls++
        const promptTokens = measured(usage.prompt_tokens)
        const completionTokens = measured(usage.completion_tokens)
        const reasoningTokens = measured(usage.completion_tokens_details?.reasoning_tokens) ?? measured(usage.reasoning_tokens)
        const cachedTokens = measured(usage.prompt_tokens_details?.cached_tokens)
        const usd = measured(usage.cost)
        if (promptTokens !== undefined) { this.promptTokens += promptTokens; this.promptTokenCalls++ }
        if (completionTokens !== undefined) { this.completionTokens += completionTokens; this.completionTokenCalls++ }
        if (reasoningTokens !== undefined) { this.reasoningTokens += reasoningTokens; this.reasoningTokenCalls++ }
        if (cachedTokens !== undefined) { this.cachedTokens += cachedTokens; this.cachedTokenCalls++ }
        if (usd !== undefined) { this.usd += usd; this.costCalls++ }
      }
      this.event('usage', { usage, ...(provider && { provider }), ttftMs, totalMs })
      return result
    } finally {
      this.inference.push([start, this.elapsed()])
      this.event('inference_end')
    }
  }

  async inferLayer<T extends Stats>(
    layer: InferenceLayer,
    request: () => Promise<T>,
    options: { images?: number } = {},
  ) {
    const start = this.elapsed()
    this.inferenceCalls++
    const spanId = layer + '-' + ++this.layerSpanCounts[layer]
    const totals = this.layerTotals[layer]
    let images = Math.max(0, options.images ?? 0)
    totals.calls++
    totals.images += images
    this.event('inference_start', { layer, spanId })

    let usageRecorded = false
    try {
      const result = await request()
      const reportedImages = (result as T & { images?: unknown }).images
      if (options.images === undefined && typeof reportedImages === 'number' && Number.isFinite(reportedImages)) {
        const nextImages = Math.max(0, reportedImages)
        totals.images += nextImages - images
        images = nextImages
      }
      const durationMs = this.elapsed() - start
      const usage = result.usage
      const usagePresent = !!usage && typeof usage === 'object'
      const promptTokens = measured(usage?.prompt_tokens)
      const completionTokens = measured(usage?.completion_tokens)
      const reasoningTokens = measured(usage?.completion_tokens_details?.reasoning_tokens) ?? measured(usage?.reasoning_tokens)
      const cachedTokens = measured(usage?.prompt_tokens_details?.cached_tokens)
      const usd = measured(usage?.cost)

      if (usagePresent) {
        totals.usageCalls++
        this.usageCalls++
        if (promptTokens !== undefined) {
          totals.promptTokenCalls++
          totals.promptTokens += promptTokens
          this.promptTokenCalls++
          this.promptTokens += promptTokens
        }
        if (completionTokens !== undefined) {
          totals.completionTokenCalls++
          totals.completionTokens += completionTokens
          this.completionTokenCalls++
          this.completionTokens += completionTokens
        }
        if (reasoningTokens !== undefined) {
          totals.reasoningTokenCalls++
          totals.reasoningTokens += reasoningTokens
          this.reasoningTokenCalls++
          this.reasoningTokens += reasoningTokens
        }
        if (cachedTokens !== undefined) {
          totals.cachedTokenCalls++
          totals.cachedTokens += cachedTokens
          this.cachedTokenCalls++
          this.cachedTokens += cachedTokens
        }
        if (usd !== undefined) {
          totals.costCalls++
          totals.usd += usd
          this.costCalls++
          this.usd += usd
        }
      }
      usageRecorded = true
      this.event('usage', {
        layer,
        spanId,
        ...(result.provider && { provider: result.provider }),
        ttftMs: result.ttftMs ?? null,
        totalMs: result.totalMs ?? durationMs,
        promptTokens: promptTokens ?? null,
        completionTokens: completionTokens ?? null,
        reasoningTokens: reasoningTokens ?? null,
        cachedTokens: cachedTokens ?? null,
        usd: usd ?? null,
        images,
        usagePresent,
        promptTokensPresent: promptTokens !== undefined,
        completionTokensPresent: completionTokens !== undefined,
        reasoningTokensPresent: reasoningTokens !== undefined,
        cachedTokensPresent: cachedTokens !== undefined,
        usdPresent: usd !== undefined,
        ...(usage && { usage }),
      })
      return result
    } finally {
      const end = this.elapsed()
      if (!usageRecorded) {
        this.event('usage', {
          layer,
          spanId,
          ttftMs: null,
          totalMs: end - start,
          promptTokens: null,
          completionTokens: null,
          reasoningTokens: null,
          cachedTokens: null,
          usd: null,
          images,
          usagePresent: false,
          promptTokensPresent: false,
          completionTokensPresent: false,
          reasoningTokensPresent: false,
          cachedTokensPresent: false,
          usdPresent: false,
        })
      }
      this.inference.push([start, end])
      this.event('inference_end', { layer, spanId })
    }
  }

  reflex(event: {
    code: string
    severity: string
    locked?: boolean
    lockId?: string
    selfRecovered?: boolean
    latencyMs?: number
  }) {
    this.reflexInterventions++
    if (event.selfRecovered) this.reflexSelfRecovered++
    if (event.severity.toUpperCase() === 'CRITICAL' || event.locked) this.reflexEscalations++
    this.event('robot_reflex', event)
  }

  robotSensor(sample: RobotSensorSample) {
    this.event('robot_sensor', sample)
  }

  robotAction(event: {
    id: number
    op: string
    status: string
    obsAgeMs?: number
    staleRejected?: boolean
  }) {
    this.submittedActions++
    if (typeof event.obsAgeMs === 'number' && Number.isFinite(event.obsAgeMs) && event.obsAgeMs >= 0) {
      this.observationAges.push(event.obsAgeMs)
    }
    if (event.staleRejected || event.status.toUpperCase() === 'STALE') this.staleRejectedActions++
    this.event('robot_action', event)
  }

  robotActionSubmitError(event: { id: number; op: string; error: string }) {
    this.actionSubmitErrors++
    this.event('robot_action_submit_error', event)
  }

  robotObservationMissing(count = 1) {
    if (!Number.isFinite(count) || count < 0) return
    this.missingObservations += count
  }

  robotClock(clock: {
    wallTimeMs: number
    simulationTimeMs: number
    physicsSteps: number
    controlSteps: number
  }) {
    this.clock = { ...clock }
    this.event('robot_clock', {
      ...clock,
      measuredRate: clock.wallTimeMs > 0 ? clock.simulationTimeMs / clock.wallTimeMs : null,
    })
  }

  robotOutcome(outcome: {
    success: boolean
    terminationReason?: string
    dropCount?: number
    observationMissingCount?: number
    falseDone?: boolean
  }) {
    this.robotOutcomeValue = { ...outcome }
    if (outcome.observationMissingCount !== undefined) this.missingObservations = outcome.observationMissingCount
    this.event('robot_outcome', outcome)
  }

  robotSummary(): RobotSummary {
    const summarizeLayer = (layer: InferenceLayer): LayerSummary => {
      const totals = this.layerTotals[layer]
      return {
        calls: totals.calls,
        promptTokenCalls: totals.promptTokenCalls,
        completionTokenCalls: totals.completionTokenCalls,
        reasoningTokenCalls: totals.reasoningTokenCalls,
        cachedTokenCalls: totals.cachedTokenCalls,
        costCalls: totals.costCalls,
        promptTokens: measuredTotal(totals.promptTokens, totals.promptTokenCalls),
        completionTokens: measuredTotal(totals.completionTokens, totals.completionTokenCalls),
        reasoningTokens: measuredTotal(totals.reasoningTokens, totals.reasoningTokenCalls),
        cachedTokens: measuredTotal(totals.cachedTokens, totals.cachedTokenCalls),
        images: totals.images,
        usd: measuredTotal(totals.usd, totals.costCalls),
        usageCoverage: totals.calls ? totals.usageCalls / totals.calls : 0,
        costCoverage: totals.calls ? totals.costCalls / totals.calls : 0,
        cacheReadRatio:
          totals.promptTokenCalls > 0 && totals.cachedTokenCalls === totals.promptTokenCalls && totals.promptTokens > 0
            ? totals.cachedTokens / totals.promptTokens
            : null,
      }
    }
    const percentile = (fraction: number) => {
      if (!this.observationAges.length) return null
      const sorted = [...this.observationAges].sort((a, b) => a - b)
      const index = Math.max(0, Math.ceil(fraction * sorted.length) - 1)
      return sorted[index]
    }
    const measuredRate = this.clock.wallTimeMs > 0 ? this.clock.simulationTimeMs / this.clock.wallTimeMs : null
    return {
      brain: summarizeLayer('brain'),
      cerebellum: summarizeLayer('cerebellum'),
      obsAgeP50Ms: percentile(0.5),
      obsAgeP95Ms: percentile(0.95),
      staleRejectedActions: this.staleRejectedActions,
      totalSubmittedActions: this.submittedActions,
      observationCount: this.layerTotals.cerebellum.calls,
      observationMissingCount: this.robotOutcomeValue?.observationMissingCount ?? this.missingObservations,
      submitErrors: this.actionSubmitErrors,
      reflex: {
        interventions: this.reflexInterventions,
        selfRecovered: this.reflexSelfRecovered,
        escalations: this.reflexEscalations,
      },
      clock: {
        ...this.clock,
        measuredRate,
      },
    }
  }
  async execute(env: DesktopEnv, action: Action, signal: AbortSignal) {
    signal.throwIfAborted()
    const start = this.elapsed()
    this.firstAction ??= start
    this.event('action_start', { action })
    try {
      await env.executeAction(action, signal)
    } catch (error) {
      this.event('action_error', { error: String(error) })
      throw error
    } finally {
      this.execution.push([start, this.elapsed()])
      this.event('action_end', { action })
    }
  }
  async executeBatch(env: DesktopEnv, actions: Action[], signal: AbortSignal) {
    if (actions.length <= 1 || !env.executeBatch) {
      for (const a of actions) await this.execute(env, a, signal)
      return
    }
    signal.throwIfAborted()
    const start = this.elapsed()
    this.firstAction ??= start
    this.batchesMerged++
    this.event('action_start', { action: { op: 'batch', actions } })
    try {
      await env.executeBatch(actions, signal)
    } catch (error) {
      this.event('action_error', { error: String(error) })
      throw error
    } finally {
      this.execution.push([start, this.elapsed()])
      this.event('action_end', { action: { op: 'batch', count: actions.length } })
    }
  }
  summary() {
    let overlap = 0,
      total = 0
    for (const [a, b] of this.execution) {
      total += b - a
      for (const [x, y] of this.inference) overlap += Math.max(0, Math.min(b, y) - Math.max(a, x))
    }
    return {
      wallMs: this.elapsed(),
      ttfaMs: this.firstAction === undefined ? null : this.firstAction - (this.firstFrame ?? 0),
      overlapRatio: total ? overlap / total : 0,
      validActionRate: this.valid / (this.valid + this.invalid || 1),
      frames: this.frames,
      promptTokens: this.promptTokens,
      completionTokens: this.completionTokens,
      reasoningTokens: this.reasoningTokens,
      cachedTokens: this.cachedTokens,
      usd: this.usd,
      zooms: this.zooms,
      inspects: this.inspects,
      verifyIntercepts: this.verifyIntercepts,
      stuckWarnings: this.stuckWarnings,
      loopDetections: this.loopDetections,
      duplicateTurnAborts: this.duplicateTurnAborts,
      batchesMerged: this.batchesMerged,
      usageCoverage: this.inferenceCalls ? this.usageCalls / this.inferenceCalls : 0,
      costCoverage: this.inferenceCalls ? this.costCalls / this.inferenceCalls : 0,
      promptTokenCalls: this.promptTokenCalls,
      completionTokenCalls: this.completionTokenCalls,
      reasoningTokenCalls: this.reasoningTokenCalls,
      cachedTokenCalls: this.cachedTokenCalls,
      costCalls: this.costCalls,
    }
  }

  private emptyLayerTotals(): LayerTotals {
    return {
      calls: 0,
      usageCalls: 0,
      promptTokenCalls: 0,
      completionTokenCalls: 0,
      reasoningTokenCalls: 0,
      cachedTokenCalls: 0,
      costCalls: 0,
      promptTokens: 0,
      completionTokens: 0,
      reasoningTokens: 0,
      cachedTokens: 0,
      images: 0,
      usd: 0,
    }
  }
}

function measured(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined
}

function measuredTotal(total: number, calls: number): number | null {
  return calls > 0 ? total : null
}
