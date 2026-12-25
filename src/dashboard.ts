import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import { basename, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { config } from './config/config.ts'
import type { RobotSummary } from './observability/trace.ts'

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

export type DashboardOptions = {
  port?: number
  runsDir?: string
  heartbeatMs?: number
}

const htmlPath = fileURLToPath(new URL('./dashboard.html', import.meta.url))
const iconPath = fileURLToPath(new URL('./blobfish-icon.png', import.meta.url))

export function isValidRunId(id: string): boolean {
  if (!id || id === '.' || id === '..') return false
  if (id.includes('/') || id.includes('\\') || id.includes('..') || id.includes('\0')) return false
  return basename(id) === id
}

function parseTraceFile(filePath: string): TraceEvent[] {
  const raw = readFileSync(filePath, 'utf8')
  const events: TraceEvent[] = []
  for (const line of raw.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    try {
      const parsed = JSON.parse(trimmed)
      if (parsed && typeof parsed === 'object' && typeof parsed.event === 'string') {
        events.push({
          ...parsed,
          t: typeof parsed.t === 'number' && Number.isFinite(parsed.t) ? parsed.t : 0,
        })
      }
    } catch {
      // Ignore partial trailing line while a run is actively writing.
    }
  }
  return events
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

function parseMetaFromId(id: string): { mode: string; task: string } {
  const match = id.match(/^[^_]+_(rua|mode\d+)_(.*)$/)
  if (match) return { mode: match[1], task: match[2].replaceAll('_', ' ') }
  return { mode: 'unknown', task: id }
}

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
  if (explicitMode !== undefined) return explicitMode === 'rua'
  return parseMetaFromId(id).mode === 'rua'
}

function summarizeRun(id: string, events: TraceEvent[]): { meta: RunSummary; spans: RunSpans } {
  let startEv: TraceEvent | undefined
  let summaryEv: TraceEvent | undefined
  let evalEv: TraceEvent | undefined
  let errorEv: TraceEvent | undefined
  let firstFrame: number | undefined
  let firstAction: number | undefined
  let valid = 0
  let invalid = 0
  let promptTokens = 0
  let completionTokens = 0
  let usd = 0
  let lastT = 0

  for (const ev of events) {
    if (ev.t > lastT) lastT = ev.t
    if (ev.event === 'start' && !startEv) startEv = ev
    else if (ev.event === 'summary') summaryEv = ev
    else if (ev.event === 'evaluation') evalEv = ev
    else if (ev.event === 'error') errorEv = ev
    else if (ev.event === 'frame' && firstFrame === undefined) firstFrame = ev.t
    else if (ev.event === 'action_start' && firstAction === undefined) firstAction = ev.t
    else if (ev.event === 'validation') {
      if (ev.ok) valid++
      else invalid++
    } else if (ev.event === 'usage' && ev.usage && typeof ev.usage === 'object') {
      const u = ev.usage as { prompt_tokens?: number; completion_tokens?: number; cost?: number }
      promptTokens += typeof u.prompt_tokens === 'number' ? u.prompt_tokens : 0
      completionTokens += typeof u.completion_tokens === 'number' ? u.completion_tokens : 0
      usd += typeof u.cost === 'number' ? u.cost : 0
    }
  }

  const terminal = summaryEv ?? errorEv
  const status: RunSummary['status'] = errorEv ? 'error' : summaryEv ? 'done' : 'running'
  const fallback = parseMetaFromId(id)
  const mode = String(startEv?.mode ?? terminal?.mode ?? fallback.mode)
  const task = String(startEv?.task ?? terminal?.task ?? fallback.task)
  const wallMs = typeof terminal?.wallMs === 'number' ? terminal.wallMs : lastT
  const spans = computeSpans(events, wallMs)

  const ttfaMs =
    terminal && 'ttfaMs' in terminal && (typeof terminal.ttfaMs === 'number' || terminal.ttfaMs === null)
      ? (terminal.ttfaMs as number | null)
      : firstAction === undefined
        ? null
        : firstAction - (firstFrame ?? 0)

  const overlapRatio =
    typeof terminal?.overlapRatio === 'number'
      ? terminal.overlapRatio
      : computeOverlap(spans.inferenceSpans, spans.executionSpans)

  const validActionRate =
    typeof terminal?.validActionRate === 'number'
      ? terminal.validActionRate
      : valid / (valid + invalid || 1)

  const frames = typeof terminal?.frames === 'number' ? terminal.frames : spans.frameMarkers.length

  const finalPromptTokens =
    typeof terminal?.promptTokens === 'number' ? terminal.promptTokens : promptTokens
  const finalCompletionTokens =
    typeof terminal?.completionTokens === 'number' ? terminal.completionTokens : completionTokens
  const finalUsd = typeof terminal?.usd === 'number' ? terminal.usd : usd

  const evaluation = (summaryEv?.evaluation ?? (summaryEv?.result as { evaluation?: unknown } | undefined)?.evaluation) as
    | { score?: unknown; success?: unknown }
    | undefined
  const score =
    typeof evalEv?.score === 'number'
      ? evalEv.score
      : typeof evaluation?.score === 'number'
        ? evaluation.score
        : typeof evaluation?.success === 'boolean'
          ? (evaluation.success ? 1 : 0)
          : null

  return {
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
    },
    spans,
  }
}

export function listRuns(runsDir = 'runs'): RunSummary[] {
  if (!existsSync(runsDir)) return []
  const summaries: RunSummary[] = []
  for (const entry of readdirSync(runsDir, { withFileTypes: true })) {
    if (!entry.isDirectory() || !isValidRunId(entry.name)) continue
    const tracePath = join(runsDir, entry.name, 'trace.jsonl')
    if (!existsSync(tracePath)) continue
    const events = parseTraceFile(tracePath)
    if (!isRobotRun(entry.name, events)) continue
    summaries.push(summarizeRun(entry.name, events).meta)
  }
  summaries.sort((a, b) => b.id.localeCompare(a.id))
  return summaries
}

export function getRunDetail(runsDir = 'runs', id: string): RunDetail | null {
  if (!isValidRunId(id)) throw new Error('Invalid run id')
  const tracePath = join(runsDir, id, 'trace.jsonl')
  if (!existsSync(tracePath)) return null
  const events = parseTraceFile(tracePath)
  if (!isRobotRun(id, events)) return null
  const { meta, spans } = summarizeRun(id, events)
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
      const id = typeof ev.spanId === 'string' ? ev.spanId : layer + '-' + spansById.size
      let span = spansById.get(id)
      if (!span) {
        span = {
          id,
          layer,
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
        spansById.set(id, span)
        tracks[layer].push(span)
      }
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

function sendJson(res: ServerResponse, status: number, body: unknown) {
  const payload = JSON.stringify(body)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-cache',
  })
  res.end(payload)
}

function decodeSegment(raw: string): string | null {
  try {
    return decodeURIComponent(raw)
  } catch {
    return null
  }
}

export class DashboardServer {
  private server?: Server
  private clients = new Set<ServerResponse>()
  private heartbeat?: NodeJS.Timeout
  private readonly port: number
  private readonly runsDir: string
  private readonly heartbeatMs: number

  constructor(options: DashboardOptions = {}) {
    this.port = options.port ?? config.dashboardPort ?? 3456
    this.runsDir = options.runsDir ?? 'runs'
    this.heartbeatMs = options.heartbeatMs ?? 15000
  }

  async start(): Promise<{ url: string; port: number }> {
    const server = createServer((req, res) => this.handle(req, res))
    this.server = server
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(this.port, '127.0.0.1', () => {
        server.off('error', reject)
        resolve()
      })
    })
    const addr = server.address()
    const port = typeof addr === 'object' && addr ? addr.port : this.port
    this.heartbeat = setInterval(() => {
      for (const client of this.clients) {
        if (client.writableEnded || client.destroyed) this.clients.delete(client)
        else client.write(': ping\n\n')
      }
    }, this.heartbeatMs)
    this.heartbeat.unref()
    return { url: `http://127.0.0.1:${port}`, port }
  }

  async close(): Promise<void> {
    if (this.heartbeat) {
      clearInterval(this.heartbeat)
      this.heartbeat = undefined
    }
    for (const client of this.clients) {
      client.end()
    }
    this.clients.clear()
    const server = this.server
    this.server = undefined
    if (!server) return
    await new Promise<void>((resolve, reject) => {
      server.close((err) => (err ? reject(err) : resolve()))
    })
  }

  publish(event: Record<string, unknown>): void {
    const chunk = `data: ${JSON.stringify(event)}\n\n`
    for (const client of this.clients) {
      if (client.writableEnded || client.destroyed) {
        this.clients.delete(client)
        continue
      }
      client.write(chunk)
    }
  }

  private handle(req: IncomingMessage, res: ServerResponse) {
    if (req.method !== 'GET') {
      sendJson(res, 405, { error: 'Method not allowed' })
      return
    }

    const rawPath = (req.url ?? '/').split('?')[0]

    if (rawPath === '/' || rawPath === '/index.html') {
      const html = readFileSync(htmlPath, 'utf8')
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Cache-Control': 'no-cache',
      })
      res.end(html)
      return
    }

    if (rawPath === '/blobfish-icon.png') {
      const icon = readFileSync(iconPath)
      res.writeHead(200, {
        'Content-Type': 'image/png',
        'Cache-Control': 'no-cache',
      })
      res.end(icon)
      return
    }

    if (rawPath === '/api/runs') {
      sendJson(res, 200, listRuns(this.runsDir))
      return
    }

    if (rawPath === '/api/live') {
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      })
      res.write(': connected\n\n')
      this.clients.add(res)
      req.on('close', () => this.clients.delete(res))
      return
    }

    if (rawPath.startsWith('/api/runs/')) {
      const parts = rawPath.slice('/api/runs/'.length).split('/')
      if (parts.length === 1) {
        const id = decodeSegment(parts[0])
        if (!id || !isValidRunId(id)) {
          sendJson(res, 400, { error: 'Invalid run id' })
          return
        }
        const detail = getRunDetail(this.runsDir, id)
        if (!detail) {
          sendJson(res, 404, { error: 'Run not found' })
          return
        }
        sendJson(res, 200, detail)
        return
      }

      if (parts.length === 3 && parts[1] === 'frames') {
        const id = decodeSegment(parts[0])
        const n = decodeSegment(parts[2])
        if (!id || !n || !isValidRunId(id) || !/^[1-9]\d*$/.test(n)) {
          sendJson(res, 400, { error: 'Invalid run id or frame number' })
          return
        }
        const tracePath = join(this.runsDir, id, 'trace.jsonl')
        if (!existsSync(tracePath) || !isRobotRun(id, parseTraceFile(tracePath))) {
          sendJson(res, 404, { error: 'Run not found' })
          return
        }
        const framePath = join(this.runsDir, id, 'frames', n + '.jpg')
        if (!existsSync(framePath)) {
          sendJson(res, 404, { error: 'Frame not found' })
          return
        }
        const jpeg = readFileSync(framePath)
        res.writeHead(200, {
          'Content-Type': 'image/jpeg',
          'Cache-Control': 'public, max-age=60',
        })
        res.end(jpeg)
        return
      }

      if (parts.some((p) => p === '..' || p.includes('%2e') || p.includes('%2E'))) {
        sendJson(res, 400, { error: 'Invalid run id' })
        return
      }
    }

    sendJson(res, 404, { error: 'Not found' })
  }
}
