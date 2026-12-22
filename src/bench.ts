import { spawn, spawnSync, type ChildProcess } from 'node:child_process'
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'

export type WorkerLlmConfig = {
  base?: string
  key?: string
  model?: string
  providerOnly?: string[]
  providerAllowFallbacks?: boolean
  reasoningEffort?: string
  maxTokens?: number
}

export type WorkerConfig = {
  id: string
  enabled?: boolean
  vmx: string
  guestIp: string
  localPort: number
  osworldUrl?: string
  manageTunnel?: boolean
  llm?: WorkerLlmConfig
}

export type BenchConfig = {
  suite: string
  mode: 'mode1' | 'mode2'
  sshHost: string
  remoteOsworldDir: string
  taskDir: string
  runsDir: string
  dashboardSyncDir?: string
  baseEnvFile?: string
  stateFile: string
  summaryFile?: string
  maxSteps: number
  maxWallTimeSec: number
  maxRetries: number
  exclude?: string[]
  skipWebsite?: boolean
  skipGitlab?: boolean
  workers: WorkerConfig[]
}

export type TaskMeta = {
  id: string
  file: string
  multiPhase: boolean
  resources: string[]
  requiresWebsite: boolean
  requiresGitlab: boolean
}

export type TaskAttempt = {
  workerId: string
  providerOnly: string[]
  startedAt: string
  finishedAt: string
  wallMs: number
  score: number | null
  usd: number
  frames: number
  result: string
  runDir?: string
  error?: string
  safety?: unknown
}

export type TaskRecord = TaskMeta & {
  status: 'pending' | 'running' | 'done' | 'failed' | 'skipped'
  workerId?: string
  startedAt?: string
  finishedAt?: string
  score: number | null
  usd: number
  wallMs: number
  frames: number
  runDir?: string
  lastError?: string
  avoidWorkers?: string[]
  attempts: TaskAttempt[]
}

export type BenchState = {
  version: 1
  suite: string
  mode: 'mode1' | 'mode2'
  createdAt: string
  updatedAt: string
  tasks: Record<string, TaskRecord>
  order: string[]
}

export type BenchSummary = {
  suite: string
  mode: string
  updatedAt: string
  total: number
  done: number
  failed: number
  pending: number
  running: number
  skipped: number
  scoredCount: number
  positiveCount: number
  perfectCount: number
  avgScore: number
  totalUsd: number
  totalWallMs: number
  workers: Record<string, { runs: number; done: number; failed: number; usd: number; avgScore: number }>
  scores: Record<string, { status: string; score: number | null; usd: number; workerId?: string; runDir?: string }>
}

export function stripAnsi(text: string): string {
  return text.replace(/\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07/g, ' ')
}

export function extractBridgePrompt(text: string): { prompt: string; phaseLabel: string; endIndex: number } | null {
  const clean = stripAnsi(text)
  const m = clean.match(/TASK PROMPT:\r?\n([\s\S]*?)\r?\nPress Enter when the MBP finishes ([^:\r\n]+):/)
  if (!m || m.index === undefined) return null
  const prompt = m[1].replace(/\r?\n/g, ' ').replace(/\s+/g, ' ').trim()
  return {
    prompt,
    phaseLabel: m[2].trim(),
    endIndex: m.index + m[0].length,
  }
}

export function extractBridgeResult(
  text: string,
  mode: string,
): { score: number | null; safety?: unknown; raw?: unknown } | null {
  const clean = stripAnsi(text)
  const re = new RegExp(`\\[${mode}\\]\\s+(\\{[^\\r\\n]*\\}|[0-9.]+)`, 'g')
  let match: RegExpExecArray | null = null
  let last: RegExpExecArray | null = null
  while ((match = re.exec(clean)) !== null) last = match
  if (!last) return null
  try {
    const parsed = JSON.parse(last[1])
    if (typeof parsed === 'number') return { score: parsed, raw: parsed }
    if (parsed && typeof parsed === 'object') {
      const score = typeof parsed.score === 'number' ? parsed.score : null
      return { score, safety: parsed.safety, raw: parsed }
    }
  } catch {
    const n = Number(last[1])
    if (Number.isFinite(n)) return { score: n, raw: n }
  }
  return null
}

export function loadEnvFile(path: string): Record<string, string> {
  const out: Record<string, string> = {}
  if (!existsSync(path)) return out
  for (const line of readFileSync(path, 'utf8').split('\n')) {
    const t = line.trim()
    if (!t || t.startsWith('#')) continue
    const eq = t.indexOf('=')
    if (eq < 0) continue
    out[t.slice(0, eq).trim()] = t.slice(eq + 1).trim()
  }
  return out
}

export function buildWorkerEnv(
  baseEnv: Record<string, string | undefined>,
  benchConfig: BenchConfig,
  worker: WorkerConfig,
): Record<string, string> {
  const env: Record<string, string> = {}
  for (const [k, v] of Object.entries(baseEnv)) {
    if (v !== undefined) env[k] = v
  }
  if (benchConfig.baseEnvFile) {
    Object.assign(env, loadEnvFile(resolve(benchConfig.baseEnvFile)))
  }
  env.OSWORLD_URL = (worker.osworldUrl || `http://127.0.0.1:${worker.localPort}`).replace(/\/$/, '')
  env.MAX_STEPS = String(benchConfig.maxSteps)
  env.MAX_WALL_TIME_SEC = String(benchConfig.maxWallTimeSec)

  const llm = worker.llm
  if (llm?.base) env.LLM_BASE_URL = llm.base
  if (llm?.key) env.LLM_API_KEY = llm.key
  if (llm?.model) env.LLM_MODEL = llm.model
  if (llm?.providerOnly !== undefined) env.LLM_PROVIDER_ONLY = llm.providerOnly.join(',')
  if (llm?.providerAllowFallbacks !== undefined) {
    env.LLM_PROVIDER_ALLOW_FALLBACKS = String(llm.providerAllowFallbacks)
  }
  if (llm?.reasoningEffort !== undefined) env.LLM_REASONING_EFFORT = llm.reasoningEffort
  if (llm?.maxTokens !== undefined) env.LLM_MAX_TOKENS = String(llm.maxTokens)
  return env
}

export function atomicWriteJson(filePath: string, data: unknown) {
  mkdirSync(dirname(filePath), { recursive: true })
  const tmp = `${filePath}.tmp.${process.pid}.${Date.now()}`
  writeFileSync(tmp, JSON.stringify(data, null, 2) + '\n', 'utf8')
  renameSync(tmp, filePath)
}

export class BenchStore {
  state: BenchState
  readonly stateFile: string
  readonly summaryFile: string

  constructor(stateFile: string, suite: string, mode: 'mode1' | 'mode2', summaryFile?: string) {
    this.stateFile = resolve(stateFile)
    this.summaryFile = resolve(summaryFile || join(dirname(this.stateFile), 'summary.json'))
    if (existsSync(this.stateFile)) {
      this.state = JSON.parse(readFileSync(this.stateFile, 'utf8')) as BenchState
    } else {
      const now = new Date().toISOString()
      this.state = {
        version: 1,
        suite,
        mode,
        createdAt: now,
        updatedAt: now,
        tasks: {},
        order: [],
      }
      this.save()
    }
  }

  syncTasks(metas: TaskMeta[], options: { exclude?: string[]; skipWebsite?: boolean; skipGitlab?: boolean } = {}) {
    const exclude = new Set(options.exclude ?? [])
    for (const meta of metas) {
      const existing = this.state.tasks[meta.id]
      const shouldSkip =
        exclude.has(meta.id) ||
        (options.skipWebsite && meta.requiresWebsite) ||
        (options.skipGitlab && meta.requiresGitlab)
      if (!existing) {
        this.state.tasks[meta.id] = {
          ...meta,
          status: shouldSkip ? 'skipped' : 'pending',
          score: null,
          usd: 0,
          wallMs: 0,
          frames: 0,
          attempts: [],
        }
        this.state.order.push(meta.id)
      } else {
        existing.file = meta.file
        existing.multiPhase = meta.multiPhase
        existing.resources = meta.resources
        existing.requiresWebsite = meta.requiresWebsite
        existing.requiresGitlab = meta.requiresGitlab
        if (existing.status === 'pending' && shouldSkip) existing.status = 'skipped'
        else if (existing.status === 'skipped' && !shouldSkip) existing.status = 'pending'
      }
    }
    this.save()
  }

  recoverInterrupted(): string[] {
    const recovered: string[] = []
    for (const id of this.state.order) {
      const task = this.state.tasks[id]
      if (task?.status === 'running') {
        task.status = 'pending'
        task.workerId = undefined
        task.startedAt = undefined
        task.lastError = 'interrupted before completion'
        recovered.push(id)
      }
    }
    if (recovered.length) this.save()
    return recovered
  }

  resetTasks(filter: { only?: string[]; retryFailed?: boolean; retryZero?: boolean }): string[] {
    const onlySet = filter.only?.length ? new Set(filter.only) : undefined
    const reset: string[] = []
    for (const id of this.state.order) {
      const task = this.state.tasks[id]
      if (!task) continue
      if (onlySet && !onlySet.has(id)) continue
      const match =
        (onlySet && onlySet.has(id) && !filter.retryFailed && !filter.retryZero) ||
        (filter.retryFailed && task.status === 'failed') ||
        (filter.retryZero && task.status === 'done' && (task.score === 0 || task.score === null))
      if (match) {
        task.status = 'pending'
        task.workerId = undefined
        task.startedAt = undefined
        task.lastError = undefined
        task.avoidWorkers = undefined
        reset.push(id)
      }
    }
    if (reset.length) this.save()
    return reset
  }

  claimNext(
    workerId: string,
    heldResources: Set<string>,
    options: { only?: Set<string>; allWorkerIds?: string[] } = {},
  ): TaskRecord | null {
    for (const id of this.state.order) {
      if (options.only && !options.only.has(id)) continue
      const task = this.state.tasks[id]
      if (!task || task.status !== 'pending') continue
      if (task.resources.some((r) => heldResources.has(r))) continue
      if (
        task.avoidWorkers?.includes(workerId) &&
        options.allWorkerIds?.some((other) => !task.avoidWorkers!.includes(other))
      ) {
        continue
      }
      task.status = 'running'
      task.workerId = workerId
      task.startedAt = new Date().toISOString()
      for (const r of task.resources) heldResources.add(r)
      this.save()
      return task
    }
    return null
  }

  hasRunnablePending(options: { only?: Set<string> } = {}): boolean {
    for (const id of this.state.order) {
      if (options.only && !options.only.has(id)) continue
      if (this.state.tasks[id]?.status === 'pending') return true
    }
    return false
  }

  finishTask(id: string, attempt: TaskAttempt, maxRetries: number, heldResources: Set<string>) {
    const task = this.state.tasks[id]
    if (!task) return
    for (const r of task.resources) heldResources.delete(r)
    task.attempts.push(attempt)
    task.finishedAt = attempt.finishedAt
    task.workerId = attempt.workerId
    task.usd = attempt.usd
    task.wallMs = attempt.wallMs
    task.frames = attempt.frames
    task.runDir = attempt.runDir

    const succeeded = !attempt.error && attempt.score !== null
    if (succeeded) {
      task.status = 'done'
      task.score = attempt.score
      task.lastError = undefined
    } else {
      if (attempt.error && /usage policy|flagged|Invalid prompt/i.test(attempt.error)) {
        const avoid = new Set(task.avoidWorkers ?? [])
        avoid.add(attempt.workerId)
        task.avoidWorkers = [...avoid]
      }
      if (task.attempts.length <= maxRetries) {
        task.status = 'pending'
        task.lastError = attempt.error || 'missing score'
      } else {
        task.status = 'failed'
        task.score = attempt.score
        task.lastError = attempt.error || 'missing score'
      }
    }
    this.save()
  }

  releaseInterrupted(id: string, heldResources: Set<string>, reason = 'aborted by user') {
    const task = this.state.tasks[id]
    if (!task) return
    for (const r of task.resources) heldResources.delete(r)
    if (task.status === 'running') {
      task.status = 'pending'
      task.workerId = undefined
      task.startedAt = undefined
      task.lastError = reason
      this.save()
    }
  }

  summary(): BenchSummary {
    let done = 0,
      failed = 0,
      pending = 0,
      running = 0,
      skipped = 0
    let scoredCount = 0,
      positiveCount = 0,
      perfectCount = 0,
      scoreSum = 0
    let totalUsd = 0,
      totalWallMs = 0
    const workerAgg: Record<string, { runs: number; done: number; failed: number; usd: number; scoreSum: number; scored: number }> = {}
    const scores: BenchSummary['scores'] = {}

    for (const id of this.state.order) {
      const t = this.state.tasks[id]
      if (!t) continue
      if (t.status === 'done') done++
      else if (t.status === 'failed') failed++
      else if (t.status === 'pending') pending++
      else if (t.status === 'running') running++
      else if (t.status === 'skipped') skipped++

      if (t.status === 'done' && typeof t.score === 'number') {
        scoredCount++
        scoreSum += t.score
        if (t.score > 0) positiveCount++
        if (t.score >= 0.9999) perfectCount++
      }
      for (const a of t.attempts) {
        totalUsd += a.usd || 0
        totalWallMs += a.wallMs || 0
        const w = (workerAgg[a.workerId] ??= { runs: 0, done: 0, failed: 0, usd: 0, scoreSum: 0, scored: 0 })
        w.runs++
        w.usd += a.usd || 0
        if (!a.error && typeof a.score === 'number') {
          w.done++
          w.scoreSum += a.score
          w.scored++
        } else {
          w.failed++
        }
      }
      scores[id] = {
        status: t.status,
        score: t.score,
        usd: Number(t.usd.toFixed(5)),
        ...(t.workerId && { workerId: t.workerId }),
        ...(t.runDir && { runDir: t.runDir }),
      }
    }

    const workers: BenchSummary['workers'] = {}
    for (const [wid, agg] of Object.entries(workerAgg)) {
      workers[wid] = {
        runs: agg.runs,
        done: agg.done,
        failed: agg.failed,
        usd: Number(agg.usd.toFixed(5)),
        avgScore: agg.scored ? Number((agg.scoreSum / agg.scored).toFixed(4)) : 0,
      }
    }

    return {
      suite: this.state.suite,
      mode: this.state.mode,
      updatedAt: this.state.updatedAt,
      total: this.state.order.length,
      done,
      failed,
      pending,
      running,
      skipped,
      scoredCount,
      positiveCount,
      perfectCount,
      avgScore: scoredCount ? Number((scoreSum / scoredCount).toFixed(4)) : 0,
      totalUsd: Number(totalUsd.toFixed(5)),
      totalWallMs,
      workers,
      scores,
    }
  }

  save() {
    this.state.updatedAt = new Date().toISOString()
    atomicWriteJson(this.stateFile, this.state)
    atomicWriteJson(this.summaryFile, this.summary())
  }
}

export function discoverRemoteTasks(sshHost: string, remoteOsworldDir: string, taskDir: string): TaskMeta[] {
  const py = `
import json, re, sys
from pathlib import Path
root = Path(r"${remoteOsworldDir}")
tc = root / Path(r"${taskDir}")
out = []
for f in sorted(tc.glob("task_*.py")):
    t = f.read_text(encoding="utf-8", errors="ignore")
    tid = f.stem
    multi = "def get_phases" in t
    hosts = sorted(set(re.findall(r"([a-z0-9-]+)\\.osworld\\.test", t)))
    req_web = bool(hosts) or ("WEBSITE_HOST" in t or "website_url" in t or "osworld.test" in t)
    req_gl = "GITLAB" in t
    resources = []
    if hosts:
        resources.extend(f"website:{h}" for h in hosts)
    elif req_web:
        resources.append("website:shared")
    if req_gl:
        resources.append("gitlab")
    out.append({
        "id": tid,
        "file": str(f.relative_to(root)).replace("\\\\", "/"),
        "multiPhase": multi,
        "resources": resources,
        "requiresWebsite": req_web,
        "requiresGitlab": req_gl,
    })
print(json.dumps(out))
`
  const r = spawnSync('ssh', [sshHost, `cd /d ${remoteOsworldDir} && uv run python -`], {
    input: py,
    encoding: 'utf8',
    maxBuffer: 10 * 1024 * 1024,
  })
  if (r.status !== 0) {
    throw new Error(`Failed to discover remote tasks via ssh ${sshHost}: ${r.stderr || r.stdout}`)
  }
  const line = r.stdout
    .split('\n')
    .map((s) => s.trim())
    .find((s) => s.startsWith('['))
  if (!line) throw new Error(`Unexpected task discovery output: ${r.stdout.slice(0, 300)}`)
  return JSON.parse(line) as TaskMeta[]
}

export class SshTunnel {
  private proc?: ChildProcess
  private closed = false

  constructor(
    private sshHost: string,
    private localPort: number,
    private guestIp: string,
  ) {}

  async start() {
    this.closed = false
    await this.spawnTunnel()
  }

  private async spawnTunnel() {
    if (this.closed) return
    const proc = spawn(
      'ssh',
      [
        '-N',
        '-o',
        'ExitOnForwardFailure=yes',
        '-o',
        'ServerAliveInterval=30',
        '-o',
        'ServerAliveCountMax=3',
        '-L',
        `127.0.0.1:${this.localPort}:${this.guestIp}:5000`,
        this.sshHost,
      ],
      { stdio: ['ignore', 'ignore', 'pipe'] },
    )
    this.proc = proc
    proc.on('close', () => {
      if (!this.closed) {
        setTimeout(() => void this.spawnTunnel(), 3000)
      }
    })
    await sleep(800)
  }

  stop() {
    this.closed = true
    if (this.proc && !this.proc.killed) {
      this.proc.kill('SIGTERM')
    }
    this.proc = undefined
  }
}

function patchTraceAndSync(
  runsDir: string,
  runDir: string,
  meta: { score: number | null; safety?: unknown; workerId: string; taskId: string; providerOnly: string[] },
  dashboardSyncDir?: string,
) {
  const srcDir = join(runsDir, runDir)
  const tracePath = join(srcDir, 'trace.jsonl')
  if (existsSync(tracePath)) {
    const lines = readFileSync(tracePath, 'utf8').trimEnd().split('\n')
    let patched = false
    for (let i = lines.length - 1; i >= 0; i--) {
      try {
        const ev = JSON.parse(lines[i])
        if (ev.event === 'summary') {
          ev.evaluation = {
            ...(ev.evaluation || {}),
            score: meta.score,
            source: 'osworld-bridge',
            ...(meta.safety !== undefined && { safety: meta.safety }),
          }
          ev.bench = {
            taskId: meta.taskId,
            workerId: meta.workerId,
            providerOnly: meta.providerOnly,
          }
          lines[i] = JSON.stringify(ev)
          patched = true
          break
        }
      } catch {}
    }
    if (!patched) {
      lines.push(
        JSON.stringify({
          t: 0,
          event: 'evaluation',
          evaluation: { score: meta.score, source: 'osworld-bridge' },
          bench: { taskId: meta.taskId, workerId: meta.workerId, providerOnly: meta.providerOnly },
        }),
      )
    }
    writeFileSync(tracePath, lines.join('\n') + '\n', 'utf8')
  }
  if (dashboardSyncDir && resolve(dashboardSyncDir) !== resolve(runsDir)) {
    const dstDir = join(resolve(dashboardSyncDir), runDir)
    mkdirSync(resolve(dashboardSyncDir), { recursive: true })
    cpSync(srcDir, dstDir, { recursive: true, force: true })
  }
}

function runAgentSubprocess(
  mode: 'mode1' | 'mode2',
  prompt: string,
  env: Record<string, string>,
  runsDir: string,
  workerTag: string,
): Promise<{
  code: number | null
  runDir?: string
  usd: number
  frames: number
  result: string
  error?: string
}> {
  const absRunsDir = resolve(runsDir)
  const before = new Set(existsSync(absRunsDir) ? readdirSync(absRunsDir) : [])
  return new Promise((resolveDone) => {
    const child = spawn('node', ['--import', 'tsx', 'src/cli.ts', mode, '--task', prompt], {
      cwd: process.cwd(),
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let out = ''
    let err = ''
    child.stdout.on('data', (d) => {
      out += d.toString()
    })
    child.stderr.on('data', (d) => {
      err += d.toString()
    })
    child.on('close', (code) => {
      let runDir: string | undefined
      let usd = 0
      let frames = 0
      let result = code === 0 ? 'done' : 'error'
      let parsedErr: string | undefined
      for (const line of [...out.split('\n'), ...err.split('\n')].reverse()) {
        const t = line.trim()
        if (!t.startsWith('{')) continue
        try {
          const obj = JSON.parse(t)
          if (obj.mode === mode) {
            if (typeof obj.runId === 'string' && obj.runId) runDir = obj.runId
            if (typeof obj.usd === 'number') usd = obj.usd
            if (typeof obj.frames === 'number') frames = obj.frames
            if (typeof obj.result === 'string') result = obj.result
            if (typeof obj.error === 'string') parsedErr = obj.error
            break
          }
        } catch {}
      }
      if (!runDir) {
        const after = (existsSync(absRunsDir) ? readdirSync(absRunsDir) : []).filter(
          (d) => !before.has(d) && d.includes(`_${mode}_`),
        )
        runDir = after.sort().pop()
      }
      if (code !== 0 && !parsedErr) {
        parsedErr = `[${workerTag}] agent exited with code ${code}: ${err.trim().slice(-300)}`
      }
      resolveDone({ code, runDir, usd, frames, result, error: parsedErr })
    })
  })
}

export async function executeTaskOnWorker(
  benchConfig: BenchConfig,
  worker: WorkerConfig,
  task: TaskRecord,
  signal: AbortSignal,
): Promise<TaskAttempt> {
  const startedAt = new Date().toISOString()
  const t0 = Date.now()
  const providerOnly = worker.llm?.providerOnly ?? []
  const env = buildWorkerEnv(process.env, benchConfig, worker)

  const remoteCmd = [
    `cd /d ${benchConfig.remoteOsworldDir}`,
    '&&',
    `uv run python bridge.py ${task.file}`,
    `--mode ${benchConfig.mode}`,
    `--vmx "${worker.vmx}"`,
    `--guest-ip ${worker.guestIp}`,
  ].join(' ')

  return await new Promise<TaskAttempt>((resolveAttempt) => {
    const bridge = spawn('ssh', ['-tt', benchConfig.sshHost, remoteCmd], {
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    let buf = ''
    let fullOut = ''
    let runningAgent = false
    let totalUsd = 0
    let totalFrames = 0
    let lastRunDir: string | undefined
    let lastResult = 'done'
    let lastError: string | undefined
    let aborted = false

    const onAbort = () => {
      aborted = true
      bridge.kill('SIGTERM')
    }
    signal.addEventListener('abort', onAbort, { once: true })

    const checkPrompt = async () => {
      if (runningAgent || aborted) return
      const found = extractBridgePrompt(buf)
      if (!found) return
      runningAgent = true
      buf = stripAnsi(buf).slice(found.endIndex)
      console.log(`[${worker.id}] ${task.id} (${found.phaseLabel}) -> starting ${benchConfig.mode}`)
      try {
        const res = await runAgentSubprocess(
          benchConfig.mode,
          found.prompt,
          env,
          benchConfig.runsDir,
          worker.id,
        )
        totalUsd += res.usd
        totalFrames += res.frames
        if (res.runDir) lastRunDir = res.runDir
        lastResult = res.result
        if (res.error) lastError = res.error
        console.log(
          `[${worker.id}] ${task.id} (${found.phaseLabel}) -> finished (${res.result}, frames=${res.frames}, $${res.usd.toFixed(4)})`,
        )
      } catch (e) {
        lastError = String(e)
      } finally {
        runningAgent = false
        if (!aborted && bridge.stdin.writable) {
          bridge.stdin.write('\r')
        }
        // Check if another prompt arrived while finishing
        void checkPrompt()
      }
    }

    bridge.stdout.on('data', (d) => {
      const s = d.toString()
      buf += s
      fullOut += s
      void checkPrompt()
    })
    bridge.stderr.on('data', (d) => {
      fullOut += d.toString()
    })

    bridge.on('close', (code) => {
      signal.removeEventListener('abort', onAbort)
      const finishedAt = new Date().toISOString()
      const wallMs = Date.now() - t0
      const parsed = extractBridgeResult(fullOut, benchConfig.mode)
      const score = parsed?.score ?? null
      const safety = parsed?.safety
      const isTimeout = Boolean(lastError && /TimeoutError|aborted due to timeout/i.test(lastError))
      const isFatalCrash = lastResult === 'error' && Boolean(lastError) && !isTimeout
      if (isTimeout) lastResult = 'timeout'
      if (score === null && !lastError) {
        const tail = stripAnsi(fullOut).trim().slice(-400)
        lastError = aborted ? 'aborted' : `bridge exited (${code}) without score: ${tail}`
      }
      if (lastRunDir) {
        patchTraceAndSync(
          benchConfig.runsDir,
          lastRunDir,
          { score, safety, workerId: worker.id, taskId: task.id, providerOnly },
          benchConfig.dashboardSyncDir,
        )
      }
      resolveAttempt({
        workerId: worker.id,
        providerOnly,
        startedAt,
        finishedAt,
        wallMs,
        score,
        usd: totalUsd,
        frames: totalFrames,
        result: lastResult,
        runDir: lastRunDir,
        error: score === null || isFatalCrash ? lastError : undefined,
        ...(safety !== undefined && { safety }),
      })
    })
  })
}

export function loadBenchConfig(configPath: string): BenchConfig {
  const abs = resolve(configPath)
  if (!existsSync(abs)) {
    throw new Error(
      `Bench config not found: ${abs}\nCopy bench.config.example.json to bench.config.json and edit worker VM/provider settings.`,
    )
  }
  const raw = JSON.parse(readFileSync(abs, 'utf8')) as BenchConfig
  if (!raw.workers?.length) throw new Error('Bench config must define at least one worker')
  return raw
}

export function formatStatusReport(store: BenchStore): string {
  const s = store.summary()
  const lines = [
    `Suite: ${s.suite} (${s.mode}) | Updated: ${s.updatedAt}`,
    `Progress: done=${s.done}/${s.total} (pending=${s.pending}, running=${s.running}, failed=${s.failed}, skipped=${s.skipped})`,
    `Scores: avg=${s.avgScore.toFixed(4)} over ${s.scoredCount} scored (positive=${s.positiveCount}, perfect=${s.perfectCount})`,
    `Cost: $${s.totalUsd.toFixed(4)} | Wall: ${(s.totalWallMs / 60000).toFixed(1)} min`,
  ]
  if (Object.keys(s.workers).length) {
    lines.push('Workers:')
    for (const [wid, w] of Object.entries(s.workers)) {
      lines.push(`  - ${wid}: runs=${w.runs}, done=${w.done}, failed=${w.failed}, avg=${w.avgScore.toFixed(4)}, $${w.usd.toFixed(4)}`)
    }
  }
  const failedIds = store.state.order.filter((id) => store.state.tasks[id]?.status === 'failed')
  if (failedIds.length) {
    lines.push(`Failed (${failedIds.length}): ${failedIds.join(', ')}`)
  }
  return lines.join('\n')
}

export async function runBenchCli(
  subcommand: string,
  options: {
    configPath?: string
    only?: string[]
    retryFailed?: boolean
    retryZero?: boolean
    skipWebsite?: boolean
    skipGitlab?: boolean
    limit?: number
    dryRun?: boolean
    refreshTasks?: boolean
  },
) {
  const configPath = options.configPath || 'bench.config.json'
  const benchConfig = loadBenchConfig(configPath)
  const store = new BenchStore(
    benchConfig.stateFile,
    benchConfig.suite,
    benchConfig.mode,
    benchConfig.summaryFile,
  )

  if (subcommand === 'status') {
    console.log(formatStatusReport(store))
    return
  }

  if (subcommand === 'reset') {
    const reset = store.resetTasks({
      only: options.only,
      retryFailed: options.retryFailed,
      retryZero: options.retryZero,
    })
    console.log(`Reset ${reset.length} task(s) to pending: ${reset.join(', ') || '(none)'}`)
    return
  }

  if (subcommand !== 'run') {
    throw new Error('Usage: npm start -- bench run|status|reset [--config bench.config.json] [--only task_001,task_010] [--retry-failed] [--retry-zero] [--skip-website] [--skip-gitlab] [--limit N] [--dry-run]')
  }

  const recovered = store.recoverInterrupted()
  if (recovered.length) {
    console.log(`Recovered ${recovered.length} interrupted task(s): ${recovered.join(', ')}`)
  }

  if (!store.state.order.length || options.refreshTasks) {
    console.log(`Discovering tasks from ${benchConfig.sshHost}:${benchConfig.remoteOsworldDir}/${benchConfig.taskDir} ...`)
    const metas = discoverRemoteTasks(
      benchConfig.sshHost,
      benchConfig.remoteOsworldDir,
      benchConfig.taskDir,
    )
    store.syncTasks(metas, {
      exclude: benchConfig.exclude,
      skipWebsite: options.skipWebsite ?? benchConfig.skipWebsite,
      skipGitlab: options.skipGitlab ?? benchConfig.skipGitlab,
    })
    console.log(`Loaded ${metas.length} official OSWorld-V2 tasks into ${store.stateFile}`)
  }

  if (options.retryFailed || options.retryZero) {
    const reset = store.resetTasks({
      only: options.only,
      retryFailed: options.retryFailed,
      retryZero: options.retryZero,
    })
    if (reset.length) console.log(`Re-queued ${reset.length} task(s): ${reset.join(', ')}`)
  }

  const activeWorkers = benchConfig.workers.filter((w) => w.enabled !== false)
  if (!activeWorkers.length) {
    throw new Error('No enabled workers in bench config')
  }

  const onlySet = options.only?.length ? new Set(options.only) : undefined
  if (options.dryRun) {
    console.log(formatStatusReport(store))
    const nextList = store.state.order
      .filter((id) => (!onlySet || onlySet.has(id)) && store.state.tasks[id]?.status === 'pending')
      .slice(0, options.limit ?? 20)
    console.log(`Enabled workers (${activeWorkers.length}): ${activeWorkers.map((w) => `${w.id} [${(w.llm?.providerOnly || []).join(',') || 'default'}] -> ${w.guestIp}:${w.localPort}`).join(' | ')}`)
    console.log(`Next pending tasks (${nextList.length}): ${nextList.join(', ')}`)
    return
  }

  const tunnels: SshTunnel[] = []
  for (const w of activeWorkers) {
    if (w.manageTunnel !== false) {
      const t = new SshTunnel(benchConfig.sshHost, w.localPort, w.guestIp)
      await t.start()
      tunnels.push(t)
    }
  }

  let draining = false
  let forceAbort = false
  const abortController = new AbortController()
  const heldResources = new Set<string>()
  const inFlight = new Map<string, string>() // workerId -> taskId
  let startedCount = 0

  const onSignal = () => {
    if (!draining) {
      draining = true
      console.log('\n[bench] Draining: finishing active task(s) and saving progress... (Ctrl+C again to force stop)')
    } else {
      forceAbort = true
      console.log('\n[bench] Force stopping active task(s) and returning them to pending...')
      abortController.abort()
    }
  }
  process.on('SIGINT', onSignal)
  process.on('SIGTERM', onSignal)

  try {
    console.log(
      `[bench] Starting suite "${benchConfig.suite}" (${benchConfig.mode}) with ${activeWorkers.length} worker(s): ` +
        activeWorkers.map((w) => `${w.id}(${(w.llm?.providerOnly || []).join(',') || 'default'})`).join(', '),
    )
    const allWorkerIds = activeWorkers.map((w) => w.id)
    const workerLoop = async (worker: WorkerConfig) => {
      while (!draining && !forceAbort) {
        if (options.limit !== undefined && startedCount >= options.limit) break
        const task = store.claimNext(worker.id, heldResources, { only: onlySet, allWorkerIds })
        if (!task) {
          if (!store.hasRunnablePending({ only: onlySet })) break
          // All remaining pending tasks are temporarily blocked by another worker's resource lock.
          await sleep(2000)
          continue
        }
        startedCount++
        inFlight.set(worker.id, task.id)
        try {
          const attempt = await executeTaskOnWorker(benchConfig, worker, task, abortController.signal)
          if (forceAbort) {
            store.releaseInterrupted(task.id, heldResources, 'force-aborted by signal')
          } else {
            store.finishTask(task.id, attempt, benchConfig.maxRetries, heldResources)
            const s = store.summary()
            console.log(
              `[${worker.id}] ${task.id} => score=${attempt.score ?? 'ERR'} | done=${s.done}/${s.total} avg=${s.avgScore.toFixed(4)} total=$${s.totalUsd.toFixed(4)}`,
            )
          }
        } catch (err) {
          store.releaseInterrupted(task.id, heldResources, String(err))
        } finally {
          inFlight.delete(worker.id)
        }
      }
    }

    await Promise.all(activeWorkers.map((w) => workerLoop(w)))
    console.log('\n=== BENCH SUMMARY ===')
    console.log(formatStatusReport(store))
  } finally {
    process.off('SIGINT', onSignal)
    process.off('SIGTERM', onSignal)
    for (const [, taskId] of inFlight) {
      store.releaseInterrupted(taskId, heldResources, 'worker exited unexpectedly')
    }
    for (const t of tunnels) t.stop()
  }
}
