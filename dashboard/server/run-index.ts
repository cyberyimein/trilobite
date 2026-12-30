import { open, readdir, readFile, stat } from 'node:fs/promises'
import { basename, join } from 'node:path'
import type { RobotSummary } from '../../src/observability/trace.ts'

export type TraceEvent = {
  t: number
  event: string
  [key: string]: unknown
}

export type RunSummary = {
  id: string
  mode: string
  task: string
  status: 'running' | 'done' | 'error'
  wallMs: number
  ttfaMs: number | null
  overlapRatio: number
  validActionRate: number
  frames: number
  promptTokens: number
  completionTokens: number
  usd: number
  score: number | null
  eb?: {
    group?: string
    instance?: string
    actions: number
    failed: number
    reason?: string
  }
}

export type RunSpans = {
  inferenceSpans: [number, number][]
  executionSpans: [number, number][]
  frameMarkers: { t: number; id: number }[]
  preemptMarkers: { t: number; ratio: number }[]
}

export type RunFrame = {
  id: number
  t: number
  text: string
  url: string
}

export type RuaLayerSpan = {
  id: string
  layer: 'brain' | 'cerebellum'
  armId?: string
  startMs: number
  endMs: number
  ttftMs: number | null
  totalMs: number | null
  promptTokens: number
  completionTokens: number
  reasoningTokens: number
  cachedTokens: number
  usd: number
  images: number
  usagePresent: boolean
}

export type RuaReflexEvent = {
  t: number
  code: string
  severity: string
  locked?: boolean
  lockId?: string
  selfRecovered?: boolean
  latencyMs?: number
}

export type SensorSample = {
  t: number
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

export type RuaTracks = {
  brain: RuaLayerSpan[]
  cerebellum: RuaLayerSpan[]
  reflex: RuaReflexEvent[]
}

export type RunDetail = {
  meta: RunSummary
  events: TraceEvent[]
  spans: RunSpans
  frames: RunFrame[]
  tracks: RuaTracks
  sensorSeries: SensorSample[]
  robotSummary?: RobotSummary
}

export type RunIndexOptions = {
  runsDir?: string
  concurrency?: number
  maxDetailCache?: number
}

export type RunIndexStats = Readonly<{
  fullParses: number
  incrementalReads: number
  detailParses: number
  detailCacheHits: number
  detailCacheSize: number
  indexedRuns: number
}>

export function isValidRunId(id: string): boolean {
  if (!id || id === '.' || id === '..') return false
  if (id.includes('/') || id.includes('\\') || id.includes('..') || id.includes('\0')) return false
  return basename(id) === id
}

function parseMetaFromId(id: string): { mode: string; task: string } {
  const match = id.match(/^[^_]+_(rua|eb(?:-[cde])?|mode\d+)_(.*)$/)
  if (match) return { mode: match[1], task: match[2].replaceAll('_', ' ') }
  return { mode: 'unknown', task: id }
}

const robotModes = new Set(['rua', 'eb', 'eb-c', 'eb-d', 'eb-e'])

/**
 * Shared robot-run recognition rule used by list, detail, and frame endpoints.
 * Prefers explicit `mode` in trace events; falls back to runId only when mode is absent.
 * Unknown runs return false and are skipped cleanly.
 */
export function isRobotRun(id: string, events: TraceEvent[]): boolean {
  let explicitMode: string | undefined
  for (const ev of events) {
    if ((ev.event === 'start' || ev.event === 'summary' || ev.event === 'error') && typeof ev.mode === 'string' && ev.mode) {
      explicitMode = ev.mode
      if (ev.event === 'start') break
    }
  }
  return robotModes.has(explicitMode ?? parseMetaFromId(id).mode)
}

function parseJsonLine(line: string): TraceEvent | undefined {
  const trimmed = line.trim()
  if (!trimmed) return undefined
  try {
    const parsed = JSON.parse(trimmed)
    if (parsed && typeof parsed === 'object' && typeof parsed.event === 'string') {
      return {
        ...parsed,
        t: typeof parsed.t === 'number' && Number.isFinite(parsed.t) ? parsed.t : 0,
      }
    }
  } catch {
    // Ignore malformed or incomplete trailing JSON line.
  }
  return undefined
}

function parseTraceText(raw: string): TraceEvent[] {
  const events: TraceEvent[] = []
  for (const line of raw.split('\n')) {
    const ev = parseJsonLine(line)
    if (ev) events.push(ev)
  }
  return events
}

function computeOverlap(
  inferenceSpans: [number, number][],
  executionSpans: [number, number][],
): number {
  let overlap = 0
  let total = 0
  for (const [a, b] of executionSpans) {
    total += b - a
    for (const [x, y] of inferenceSpans) {
      overlap += Math.max(0, Math.min(b, y) - Math.max(a, x))
    }
  }
  return total ? overlap / total : 0
}

function computeSpans(events: TraceEvent[], wallMs: number): RunSpans {
  const inferenceSpans: [number, number][] = []
  const executionSpans: [number, number][] = []
  const frameMarkers: { t: number; id: number }[] = []
  const preemptMarkers: { t: number; ratio: number }[] = []

  let inferStart: number | undefined
  let actionStart: number | undefined

  for (const ev of events) {
    switch (ev.event) {
      case 'inference_start':
        inferStart = ev.t
        break
      case 'inference_end':
        if (inferStart !== undefined) {
          inferenceSpans.push([inferStart, Math.max(inferStart, ev.t)])
          inferStart = undefined
        }
        break
      case 'action_start':
        actionStart = ev.t
        break
      case 'action_end':
        if (actionStart !== undefined) {
          executionSpans.push([actionStart, Math.max(actionStart, ev.t)])
          actionStart = undefined
        }
        break
      case 'frame':
        frameMarkers.push({ t: ev.t, id: Number(ev.id ?? frameMarkers.length + 1) })
        break
      case 'preempt':
        preemptMarkers.push({ t: ev.t, ratio: Number(ev.ratio ?? 0) })
        break
    }
  }

  if (inferStart !== undefined) inferenceSpans.push([inferStart, Math.max(inferStart, wallMs)])
  if (actionStart !== undefined) executionSpans.push([actionStart, Math.max(actionStart, wallMs)])

  return { inferenceSpans, executionSpans, frameMarkers, preemptMarkers }
}

type SummaryAccumulator = {
  explicitMode?: string
  hasStartExplicitMode: boolean
  startTask?: string
  hasStart: boolean
  summaryEv?: TraceEvent
  outcome?: TraceEvent
  instance?: string
  ebActions: number
  ebFailed: number
  evalScore?: number
  errorEv?: TraceEvent
  firstFrame?: number
  firstAction?: number
  valid: number
  invalid: number
  promptTokens: number
  completionTokens: number
  usd: number
  lastT: number
  inferStart?: number
  actionStart?: number
  inferenceSpans: [number, number][]
  executionSpans: [number, number][]
  frameCount: number
}

function createAccumulator(): SummaryAccumulator {
  return {
    hasStartExplicitMode: false,
    hasStart: false,
    ebActions: 0,
    ebFailed: 0,
    valid: 0,
    invalid: 0,
    promptTokens: 0,
    completionTokens: 0,
    usd: 0,
    lastT: 0,
    inferenceSpans: [],
    executionSpans: [],
    frameCount: 0,
  }
}

function cloneAccumulator(acc: SummaryAccumulator): SummaryAccumulator {
  return {
    ...acc,
    inferenceSpans: acc.inferenceSpans.slice(),
    executionSpans: acc.executionSpans.slice(),
  }
}

function applyEventToAccumulator(acc: SummaryAccumulator, ev: TraceEvent) {
  if (ev.t > acc.lastT) acc.lastT = ev.t

  if ((ev.event === 'start' || ev.event === 'summary' || ev.event === 'error') && typeof ev.mode === 'string' && ev.mode) {
    if (!acc.hasStartExplicitMode) {
      acc.explicitMode = ev.mode
      if (ev.event === 'start') acc.hasStartExplicitMode = true
    }
  }

  if (ev.event === 'start' && !acc.hasStart) {
    acc.hasStart = true
    if (ev.task !== undefined) acc.startTask = String(ev.task)
  } else if (ev.event === 'episode_reset' && typeof ev.task === 'string') {
    acc.instance = ev.task
  } else if (ev.event === 'robot_outcome') {
    acc.outcome = ev
  } else if (ev.event === 'robot_action' && ev.op === 'eb_act') {
    acc.ebActions++
    if (ev.status === 'FAILED') acc.ebFailed++
  } else if (ev.event === 'summary') {
    acc.summaryEv = ev
  } else if (ev.event === 'evaluation') {
    if (typeof ev.score === 'number') acc.evalScore = ev.score
  } else if (ev.event === 'error') {
    acc.errorEv = ev
  } else if (ev.event === 'frame') {
    if (acc.firstFrame === undefined) acc.firstFrame = ev.t
    acc.frameCount++
  } else if (ev.event === 'action_start') {
    if (acc.firstAction === undefined) acc.firstAction = ev.t
    acc.actionStart = ev.t
  } else if (ev.event === 'action_end') {
    if (acc.actionStart !== undefined) {
      acc.executionSpans.push([acc.actionStart, Math.max(acc.actionStart, ev.t)])
      acc.actionStart = undefined
    }
  } else if (ev.event === 'inference_start') {
    acc.inferStart = ev.t
  } else if (ev.event === 'inference_end') {
    if (acc.inferStart !== undefined) {
      acc.inferenceSpans.push([acc.inferStart, Math.max(acc.inferStart, ev.t)])
      acc.inferStart = undefined
    }
  } else if (ev.event === 'validation') {
    if (ev.ok) acc.valid++
    else acc.invalid++
  } else if (ev.event === 'usage' && ev.usage && typeof ev.usage === 'object') {
    const u = ev.usage as { prompt_tokens?: number; completion_tokens?: number; cost?: number }
    acc.promptTokens += typeof u.prompt_tokens === 'number' ? u.prompt_tokens : 0
    acc.completionTokens += typeof u.completion_tokens === 'number' ? u.completion_tokens : 0
    acc.usd += typeof u.cost === 'number' ? u.cost : 0
  }
}

function finalizeSummary(id: string, acc: SummaryAccumulator): { isRobot: boolean; meta: RunSummary } {
  const fallback = parseMetaFromId(id)
  const mode = acc.explicitMode ?? fallback.mode
  const isRobot = robotModes.has(mode)
  const eb = isRobot && mode !== 'rua'
  const terminal = acc.summaryEv ?? acc.errorEv
  const status: RunSummary['status'] = acc.errorEv ? 'error' : acc.summaryEv || (eb && acc.outcome) ? 'done' : 'running'
  const task = String((eb ? terminal?.task : undefined) ?? acc.startTask ?? terminal?.task ?? fallback.task)
  const wallMs = typeof terminal?.wallMs === 'number' ? terminal.wallMs : acc.lastT

  const inferenceSpans = acc.inferStart !== undefined
    ? [...acc.inferenceSpans, [acc.inferStart, Math.max(acc.inferStart, wallMs)] as [number, number]]
    : acc.inferenceSpans
  const executionSpans = acc.actionStart !== undefined
    ? [...acc.executionSpans, [acc.actionStart, Math.max(acc.actionStart, wallMs)] as [number, number]]
    : acc.executionSpans

  const ttfaMs =
    terminal && 'ttfaMs' in terminal && (typeof terminal.ttfaMs === 'number' || terminal.ttfaMs === null)
      ? (terminal.ttfaMs as number | null)
      : acc.firstAction === undefined
        ? null
        : acc.firstAction - (acc.firstFrame ?? 0)

  const overlapRatio =
    typeof terminal?.overlapRatio === 'number'
      ? terminal.overlapRatio
      : computeOverlap(inferenceSpans, executionSpans)

  const validActionRate =
    typeof terminal?.validActionRate === 'number'
      ? terminal.validActionRate
      : acc.valid / (acc.valid + acc.invalid || 1)

  const frames = typeof terminal?.frames === 'number' ? terminal.frames : acc.frameCount

  const finalPromptTokens =
    typeof terminal?.promptTokens === 'number' ? terminal.promptTokens : acc.promptTokens
  const finalCompletionTokens =
    typeof terminal?.completionTokens === 'number' ? terminal.completionTokens : acc.completionTokens
  const finalUsd = typeof terminal?.usd === 'number' ? terminal.usd : acc.usd

  const evaluation = (acc.summaryEv?.evaluation ?? (acc.summaryEv?.result as { evaluation?: unknown } | undefined)?.evaluation) as
    | { score?: unknown; success?: unknown }
    | undefined
  const score =
    acc.evalScore !== undefined
      ? acc.evalScore
      : typeof evaluation?.score === 'number'
        ? evaluation.score
        : typeof evaluation?.success === 'boolean'
          ? (evaluation.success ? 1 : 0)
          : eb && typeof acc.outcome?.success === 'boolean' ? Number(acc.outcome.success) : null

  return {
    isRobot,
    meta: {
      id,
      mode,
      task,
      status,
      wallMs,
      ttfaMs,
      overlapRatio,
      validActionRate,
      frames,
      promptTokens: finalPromptTokens,
      completionTokens: finalCompletionTokens,
      usd: finalUsd,
      score,
      ...(eb && { eb: {
        group: typeof terminal?.ebGroup === 'string' ? terminal.ebGroup : mode.split('-')[1]?.toUpperCase(),
        instance: acc.instance,
        actions: acc.ebActions,
        failed: acc.ebFailed,
        reason: typeof acc.outcome?.terminationReason === 'string' ? acc.outcome.terminationReason : undefined,
      } }),
    },
  }
}

function buildRunDetail(id: string, events: TraceEvent[]): RunDetail | null {
  if (!isRobotRun(id, events)) return null
  const acc = createAccumulator()
  for (const ev of events) applyEventToAccumulator(acc, ev)
  const { meta } = finalizeSummary(id, acc)
  const spans = computeSpans(events, meta.wallMs)
  const frames: RunFrame[] = []
  for (const ev of events) {
    if (ev.event !== 'frame') continue
    const frameId = Number(ev.id ?? frames.length + 1)
    frames.push({
      id: frameId,
      t: ev.t,
      text: typeof ev.text === 'string' ? ev.text : '',
      url: `/api/runs/${encodeURIComponent(id)}/frames/${frameId}`,
    })
  }
  const tracks: RuaTracks = { brain: [], cerebellum: [], reflex: [] }
  const spansById = new Map<string, RuaLayerSpan>()
  const sensorSeries: SensorSample[] = []
  let robotSummary: RobotSummary | undefined

  for (const ev of events) {
    if ((ev.event === 'inference_start' || ev.event === 'inference_end' || ev.event === 'usage') &&
      (ev.layer === 'brain' || ev.layer === 'cerebellum')) {
      const layer = ev.layer
      const spanId = typeof ev.spanId === 'string' ? ev.spanId : layer + '-' + spansById.size
      let span = spansById.get(spanId)
      if (!span) {
        span = {
          id: spanId,
          layer,
          ...(typeof ev.armId === 'string' && ev.armId ? { armId: ev.armId } : {}),
          startMs: ev.t,
          endMs: ev.t,
          ttftMs: null,
          totalMs: null,
          promptTokens: 0,
          completionTokens: 0,
          reasoningTokens: 0,
          cachedTokens: 0,
          usd: 0,
          images: 0,
          usagePresent: false,
        }
        spansById.set(spanId, span)
        tracks[layer].push(span)
      }
      if (typeof ev.armId === 'string' && ev.armId && !span.armId) span.armId = ev.armId
      if (ev.event === 'inference_start') span.startMs = ev.t
      else if (ev.event === 'inference_end') span.endMs = ev.t
      else {
        span.ttftMs = typeof ev.ttftMs === 'number' ? ev.ttftMs : null
        span.totalMs = typeof ev.totalMs === 'number' ? ev.totalMs : null
        span.promptTokens = numeric(ev.promptTokens)
        span.completionTokens = numeric(ev.completionTokens)
        span.reasoningTokens = numeric(ev.reasoningTokens)
        span.cachedTokens = numeric(ev.cachedTokens)
        span.usd = numeric(ev.usd)
        span.images = numeric(ev.images)
        span.usagePresent = ev.usagePresent === true
      }
    } else if (ev.event === 'robot_reflex') {
      tracks.reflex.push({
        t: ev.t,
        code: String(ev.code ?? 'UNKNOWN'),
        severity: String(ev.severity ?? 'UNKNOWN'),
        ...(typeof ev.locked === 'boolean' && { locked: ev.locked }),
        ...(typeof ev.lockId === 'string' && { lockId: ev.lockId }),
        ...(typeof ev.selfRecovered === 'boolean' && { selfRecovered: ev.selfRecovered }),
        ...(typeof ev.latencyMs === 'number' && { latencyMs: ev.latencyMs }),
      })
    } else if (ev.event === 'robot_sensor') {
      sensorSeries.push({
        t: ev.t,
        observationId: numeric(ev.observationId),
        ...(typeof ev.captureMonoMs === 'number' && { captureMonoMs: ev.captureMonoMs }),
        ...(typeof ev.physicsStep === 'number' && { physicsStep: ev.physicsStep }),
        ...(typeof ev.holdState === 'string' && { holdState: ev.holdState }),
        ...(typeof ev.contactState === 'string' && { contactState: ev.contactState }),
        ...(typeof ev.zCm === 'number' && { zCm: ev.zCm }),
        ...(typeof ev.centerDepthCm === 'number' && { centerDepthCm: ev.centerDepthCm }),
        ...(Array.isArray(ev.activeReflexes) && { activeReflexes: ev.activeReflexes.filter((item): item is string => typeof item === 'string') }),
        ...(typeof ev.locked === 'boolean' && { locked: ev.locked }),
      })
    } else if (ev.event === 'robot_summary' && isRecord(ev.summary)) {
      robotSummary = ev.summary as unknown as RobotSummary
    } else if (ev.event === 'summary' && isRecord(ev.robotSummary)) {
      robotSummary = ev.robotSummary as unknown as RobotSummary
    }
  }
  if (meta.wallMs > 0) {
    for (const span of spansById.values()) {
      if (span.endMs === span.startMs) span.endMs = meta.wallMs
    }
  }
  return { meta, events, spans, frames, tracks, sensorSeries, ...(robotSummary && { robotSummary }) }
}

function numeric(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

type SummaryEntry = {
  id: string
  ino: number
  size: number
  mtimeMs: number
  offset: number
  tailBytes: Buffer
  tailCheckBytes: Buffer
  acc: SummaryAccumulator
  isRobot: boolean
  summary: RunSummary
}

type DetailCacheEntry = {
  ino: number
  size: number
  mtimeMs: number
  detail: RunDetail
}

async function readSlice(filePath: string, offset: number, length: number): Promise<Buffer> {
  if (length <= 0) return Buffer.alloc(0)
  const fh = await open(filePath, 'r')
  try {
    const buf = Buffer.allocUnsafe(length)
    let total = 0
    while (total < length) {
      const { bytesRead } = await fh.read(buf, total, length - total, offset + total)
      if (bytesRead === 0) break
      total += bytesRead
    }
    return total === length ? buf : buf.subarray(0, total)
  } finally {
    await fh.close()
  }
}

export class RunIndex {
  private readonly runsDir: string
  private readonly concurrency: number
  private readonly maxDetailCache: number
  private readonly summaries = new Map<string, SummaryEntry>()
  private readonly detailCache = new Map<string, DetailCacheEntry>()
  private readonly inFlightSync = new Map<string, Promise<SummaryEntry | null>>()
  private fullParses = 0
  private incrementalReads = 0
  private detailParses = 0
  private detailCacheHits = 0

  constructor(options: RunIndexOptions = {}) {
    this.runsDir = options.runsDir ?? 'runs'
    this.concurrency = Math.max(1, options.concurrency ?? 8)
    this.maxDetailCache = Math.max(1, options.maxDetailCache ?? 12)
  }

  get dir(): string {
    return this.runsDir
  }

  get stats(): RunIndexStats {
    return {
      fullParses: this.fullParses,
      incrementalReads: this.incrementalReads,
      detailParses: this.detailParses,
      detailCacheHits: this.detailCacheHits,
      detailCacheSize: this.detailCache.size,
      indexedRuns: this.summaries.size,
    }
  }

  invalidate(id: string): void {
    this.detailCache.delete(id)
  }

  async syncRun(id: string): Promise<SummaryEntry | null> {
    if (!isValidRunId(id)) return null
    const previous = this.inFlightSync.get(id)
    const run = (previous ? previous.catch(() => null) : Promise.resolve(null)).then(() => this.syncRunInternal(id))
    this.inFlightSync.set(id, run)
    try {
      return await run
    } finally {
      if (this.inFlightSync.get(id) === run) {
        this.inFlightSync.delete(id)
      }
    }
  }

  private async syncRunInternal(id: string): Promise<SummaryEntry | null> {
    const tracePath = join(this.runsDir, id, 'trace.jsonl')
    let st
    try {
      st = await stat(tracePath)
    } catch {
      this.summaries.delete(id)
      this.detailCache.delete(id)
      return null
    }
    if (!st.isFile()) {
      this.summaries.delete(id)
      this.detailCache.delete(id)
      return null
    }

    const existing = this.summaries.get(id)
    if (existing && existing.ino === st.ino && existing.size === st.size && existing.mtimeMs === st.mtimeMs) {
      return existing
    }

    // Invalidate detail cache if trace changed
    const cachedDetail = this.detailCache.get(id)
    if (cachedDetail && (cachedDetail.ino !== st.ino || cachedDetail.size !== st.size || cachedDetail.mtimeMs !== st.mtimeMs)) {
      this.detailCache.delete(id)
    }

    const canTryIncremental = existing !== undefined && existing.ino === st.ino && st.size > existing.offset
    let entry: SummaryEntry | undefined
    let chunk: Buffer | undefined

    if (canTryIncremental && existing) {
      const checkLen = existing.tailCheckBytes.length
      if (checkLen > 0 && existing.offset >= checkLen) {
        const probe = await readSlice(tracePath, existing.offset - checkLen, checkLen + (st.size - existing.offset))
        if (probe.length >= checkLen && probe.subarray(0, checkLen).equals(existing.tailCheckBytes)) {
          entry = existing
          chunk = probe.subarray(checkLen)
          this.incrementalReads++
        }
      } else {
        entry = existing
        chunk = await readSlice(tracePath, existing.offset, st.size - existing.offset)
        this.incrementalReads++
      }
    }

    if (!entry || !chunk) {
      entry = {
        id,
        ino: st.ino,
        size: 0,
        mtimeMs: st.mtimeMs,
        offset: 0,
        tailBytes: Buffer.alloc(0),
        tailCheckBytes: Buffer.alloc(0),
        acc: createAccumulator(),
        isRobot: false,
        summary: finalizeSummary(id, createAccumulator()).meta,
      }
      chunk = await readSlice(tracePath, 0, st.size)
      this.fullParses++
    }

    const combined = entry.tailBytes.length > 0 ? Buffer.concat([entry.tailBytes, chunk]) : chunk
    const lastNl = combined.lastIndexOf(0x0a) // 0x0a ('\n') never appears inside multi-byte UTF-8 sequences
    if (lastNl >= 0) {
      const completeText = combined.subarray(0, lastNl + 1).toString('utf8')
      for (const line of completeText.split('\n')) {
        const ev = parseJsonLine(line)
        if (ev) applyEventToAccumulator(entry.acc, ev)
      }
      entry.tailBytes = lastNl + 1 < combined.length ? Buffer.from(combined.subarray(lastNl + 1)) : Buffer.alloc(0)
    } else {
      entry.tailBytes = combined.length > 0 ? Buffer.from(combined) : Buffer.alloc(0)
    }

    const tailCombined = entry.tailCheckBytes.length > 0 ? Buffer.concat([entry.tailCheckBytes, chunk]) : chunk
    entry.tailCheckBytes = tailCombined.length > 64 ? Buffer.from(tailCombined.subarray(tailCombined.length - 64)) : Buffer.from(tailCombined)
    entry.ino = st.ino
    entry.offset = entry.offset + chunk.length
    entry.size = st.size
    entry.mtimeMs = st.mtimeMs

    // If trailing bytes without newline happen to be a complete JSON event, include provisionally without advancing committed state.
    let accForSummary = entry.acc
    if (entry.tailBytes.length > 0) {
      const provisional = parseJsonLine(entry.tailBytes.toString('utf8'))
      if (provisional) {
        accForSummary = cloneAccumulator(entry.acc)
        applyEventToAccumulator(accForSummary, provisional)
      }
    }

    const finalized = finalizeSummary(id, accForSummary)
    entry.isRobot = finalized.isRobot
    entry.summary = finalized.meta
    this.summaries.set(id, entry)
    return entry
  }

  async listRuns(): Promise<RunSummary[]> {
    let entries
    try {
      entries = await readdir(this.runsDir, { withFileTypes: true })
    } catch {
      this.summaries.clear()
      this.detailCache.clear()
      return []
    }

    const candidateIds: string[] = []
    const presentSet = new Set<string>()
    for (const entry of entries) {
      if (!entry.isDirectory() || !isValidRunId(entry.name)) continue
      candidateIds.push(entry.name)
      presentSet.add(entry.name)
    }

    // Evict removed runs
    for (const id of [...this.summaries.keys()]) {
      if (!presentSet.has(id)) {
        this.summaries.delete(id)
        this.detailCache.delete(id)
      }
    }

    // Bounded-concurrency async sync
    let cursor = 0
    const workerCount = Math.min(this.concurrency, candidateIds.length)
    const workers = Array.from({ length: workerCount }, async () => {
      while (cursor < candidateIds.length) {
        const id = candidateIds[cursor++]
        await this.syncRun(id)
      }
    })
    await Promise.all(workers)

    const result: RunSummary[] = []
    for (const id of candidateIds) {
      const entry = this.summaries.get(id)
      if (entry?.isRobot) result.push(entry.summary)
    }
    result.sort((a, b) => b.id.localeCompare(a.id))
    return result
  }

  async getRunDetail(id: string): Promise<RunDetail | null> {
    if (!isValidRunId(id)) throw new Error('Invalid run id')
    const tracePath = join(this.runsDir, id, 'trace.jsonl')
    let st
    try {
      st = await stat(tracePath)
    } catch {
      this.summaries.delete(id)
      this.detailCache.delete(id)
      return null
    }
    if (!st.isFile()) {
      this.summaries.delete(id)
      this.detailCache.delete(id)
      return null
    }

    const cached = this.detailCache.get(id)
    if (cached && cached.ino === st.ino && cached.size === st.size && cached.mtimeMs === st.mtimeMs) {
      // Promote to most-recently-used
      this.detailCache.delete(id)
      this.detailCache.set(id, cached)
      this.detailCacheHits++
      return cached.detail
    }

    const raw = await readFile(tracePath, 'utf8')
    this.detailParses++
    const events = parseTraceText(raw)
    const detail = buildRunDetail(id, events)
    if (!detail) {
      this.detailCache.delete(id)
      return null
    }

    this.detailCache.delete(id)
    this.detailCache.set(id, { ino: st.ino, size: st.size, mtimeMs: st.mtimeMs, detail })
    while (this.detailCache.size > this.maxDetailCache) {
      const oldestKey = this.detailCache.keys().next().value
      if (oldestKey === undefined) break
      this.detailCache.delete(oldestKey)
    }
    return detail
  }

  async readFrame(id: string, frameNumber: string): Promise<Buffer | null> {
    if (!isValidRunId(id) || !/^[1-9]\d*$/.test(frameNumber)) {
      throw new Error('Invalid run id or frame number')
    }
    const entry = await this.syncRun(id)
    if (!entry || !entry.isRobot) return null
    const framePath = join(this.runsDir, id, 'frames', frameNumber + '.jpg')
    try {
      return await readFile(framePath)
    } catch {
      return null
    }
  }
}

export async function listRuns(runsDir = 'runs'): Promise<RunSummary[]> {
  return new RunIndex({ runsDir }).listRuns()
}

export async function getRunDetail(runsDir = 'runs', id: string): Promise<RunDetail | null> {
  return new RunIndex({ runsDir }).getRunDetail(id)
}
