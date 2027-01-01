#!/usr/bin/env node
/**
 * Dual-Worker Sequential-Subset EmbodiedBench (EB-Manipulation) Suite Runner.
 *
 * Defaults tailored for full EB-Manipulation benchmark sweep:
 * - Model     : deepseek/deepseek-v4.1-flash-1214 (both Brain & Cerebellum)
 * - Seed      : 3407 (passed via LLM_SEED=3407; EB simulator episodes are deterministic by dataset index)
 * - Group     : E (derived + cross-frame tracker; 0 hidden simulator fields)
 * - Multiview : true (official front_rgb + wrist_rgb)
 * - Motion    : compact + ebRegisters=true, official 15-step limit
 * - Workers   : 2 parallel workers (WinPC WSL2 ports 18100 & 18101) pulling episodes one-by-one
 * - Behavior  : Automatically picks the FIRST unfinished subset in order:
 *                 base -> spatial -> common_sense -> complex -> visual
 *               Runs ONLY that subset to completion, stops both WinPC servers, and exits.
 *               Re-running the script automatically resumes interrupted/error episodes in the
 *               current subset, or advances to the next subset once the current one is 100% done.
 */

import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const REPO_ROOT = resolve(dirname(new URL(import.meta.url).pathname), '..')

const SUBSET_ORDER = ['base', 'spatial', 'common_sense', 'complex', 'visual']
const SUBSET_SIZES = {
  base: 48,
  spatial: 48,
  common_sense: 48,
  complex: 48,
  visual: 36,
}

const DEFAULT_MODEL = 'deepseek/deepseek-v4.1-flash-1214'
const DEFAULT_SEED = 3407
const DEFAULT_GROUP = 'E'
const DEFAULT_MOTION_MODE = 'compact'
const DEFAULT_WORKERS = 2
const DEFAULT_BASE_PORT = 18100
const DEFAULT_WALL_TIME_SEC = 360
const DEFAULT_DISCONNECT_RETRIES = 2
const DEFAULT_RESTART_EVERY = 16
const DEFAULT_SSH_HOST = process.env.BENCH_SSH_HOST || 'winpc'
const DEFAULT_WSL_DISTRO = process.env.BENCH_WSL_DISTRO || 'Ubuntu-20.04'
const DEFAULT_REMOTE_LAUNCHER = process.env.BENCH_EB_LAUNCHER || '/home/ubuntu/rua_eb_server/run_real.sh'
const DEFAULT_TOKEN = process.env.RUA_EB_TOKEN || 'eb-bench-token'

function printHelp() {
  console.log(`
Usage:
  node scripts/run-eb-suite-dual.mjs [options]

Default behavior (no flags needed):
  Runs the NEXT unfinished EB-Manipulation subset (base -> spatial -> common_sense -> complex -> visual)
  using 2 parallel workers (ports 18100 & 18101), Group E, --multiview, --motion-mode compact --eb-registers,
  official 15-step protocol, model=${DEFAULT_MODEL}, LLM_SEED=${DEFAULT_SEED}.
  Stops automatically when that single subset finishes; run again to advance to the next subset.
  If interrupted (Ctrl+C / crash), simply re-run to resume all interrupted/pending/error episodes.

Options:
  --agent <rua|single>       Agent runner: rua (default) or single (B++ zero-shot native tool baseline)
  --set <name>               Force a specific subset instead of auto-selecting next unfinished
  --subsets <a,b,...>        Override subset order (default: ${SUBSET_ORDER.join(',')})
  --model <name>             Model for Brain & Cerebellum (default: ${DEFAULT_MODEL})
  --seed <int>               LLM_SEED value (default: ${DEFAULT_SEED})
  --group <C|D|E>            EB capability group (default: ${DEFAULT_GROUP})
  --motion-mode <mode>       Motion mode: compact|native (default: ${DEFAULT_MOTION_MODE})
  --no-eb-registers          Disable per-turn local registers (default: enabled when compact)
  --no-multiview             Disable official multiview (default: enabled)
  --workers <int>            Number of parallel workers (default: ${DEFAULT_WORKERS})
  --base-port <int>          Starting port for workers (default: ${DEFAULT_BASE_PORT}; workers use basePort+i)
  --wall-time <sec>          Per-episode wall-clock timeout in seconds (default: ${DEFAULT_WALL_TIME_SEC})
  --restart-every <int>      Proactively restart each worker's CoppeliaSim every N episodes (default: ${DEFAULT_RESTART_EVERY})
  --disconnect-retries <int> Retries on server crash/disconnect only (default: ${DEFAULT_DISCONNECT_RETRIES})
  --tag <name>               Output file prefix tag (default: ds41f-E-mv-seed3407)
  --env-file <path>          Load env vars (LLM_API_KEY) from file (auto-checks .env and ../robotuse/.env)
  --retry-failed             Re-run previously failed episodes in the active subset
  --force                    Re-run all episodes (including passed) in the active subset
  --status                   Print overall 5-subset progress scoreboard and exit
  --help                     Show this help
`.trim())
}

const { values: args } = parseArgs({
  options: {
    agent: { type: 'string' },
    set: { type: 'string' },
    subsets: { type: 'string' },
    model: { type: 'string' },
    seed: { type: 'string' },
    group: { type: 'string' },
    'motion-mode': { type: 'string' },
    'eb-registers': { type: 'boolean', default: false },
    'no-eb-registers': { type: 'boolean', default: false },
    'no-multiview': { type: 'boolean', default: false },
    workers: { type: 'string' },
    'base-port': { type: 'string' },
    'wall-time': { type: 'string' },
    'restart-every': { type: 'string' },
    'disconnect-retries': { type: 'string' },
    tag: { type: 'string' },
    'env-file': { type: 'string' },
    'ssh-host': { type: 'string' },
    'wsl-distro': { type: 'string' },
    'remote-launcher': { type: 'string' },
    token: { type: 'string' },
    'retry-failed': { type: 'boolean', default: false },
    force: { type: 'boolean', default: false },
    status: { type: 'boolean', default: false },
    help: { type: 'boolean', default: false },
  },
})

if (args.help) {
  printHelp()
  process.exit(0)
}

function loadEnvFile(filePath) {
  const out = {}
  const content = readFileSync(filePath, 'utf8')
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const eq = line.indexOf('=')
    if (eq <= 0) continue
    const key = line.slice(0, eq).trim()
    let val = line.slice(eq + 1).trim()
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1)
    }
    out[key] = val
  }
  return out
}

function resolveEnvVars() {
  const candidates = args['env-file']
    ? [resolve(args['env-file'])]
    : [resolve(REPO_ROOT, '.env'), resolve(REPO_ROOT, '..', 'robotuse', '.env')]
  const merged = { ...process.env }
  for (const candidate of candidates) {
    if (!existsSync(candidate)) continue
    const parsed = loadEnvFile(candidate)
    for (const [k, v] of Object.entries(parsed)) {
      if (merged[k] === undefined || merged[k] === '') merged[k] = v
    }
    if (merged.LLM_API_KEY) break
  }
  return merged
}

const AGENT = (args.agent || 'rua').trim().toLowerCase()
if (!['rua', 'single'].includes(AGENT)) {
  throw new Error(`Invalid --agent '${args.agent}' (expected rua or single)`)
}
const MODEL = args.model || DEFAULT_MODEL
const SEED = args.seed !== undefined ? Number(args.seed) : DEFAULT_SEED
if (!Number.isSafeInteger(SEED) || SEED < 0) throw new Error(`Invalid --seed '${args.seed}'`)

const GROUP = (args.group || (AGENT === 'single' ? 'C' : DEFAULT_GROUP)).toUpperCase()
if (!['C', 'D', 'E'].includes(GROUP)) throw new Error(`Invalid --group '${GROUP}'`)
const MOTION_MODE = (args['motion-mode'] || (AGENT === 'single' ? 'native' : DEFAULT_MOTION_MODE)).toLowerCase()
if (!['native', 'compact'].includes(MOTION_MODE)) {
  throw new Error(`Invalid --motion-mode '${MOTION_MODE}' (expected compact or native)`)
}
const EB_REGISTERS =
  AGENT === 'single'
    ? Boolean(args['eb-registers'])
    : MOTION_MODE === 'compact' && !args['no-eb-registers']

if (AGENT === 'single') {
  if (GROUP !== 'C') {
    throw new Error(`Conflicting options: --agent single requires --group C (got '${GROUP}').`)
  }
  if (MOTION_MODE !== 'native') {
    throw new Error(`Conflicting options: --agent single requires --motion-mode native (got '${MOTION_MODE}').`)
  }
  if (EB_REGISTERS) {
    throw new Error('Conflicting options: --agent single forbids --eb-registers.')
  }
}
const MULTIVIEW = !args['no-multiview']
const WORKERS = args.workers ? Number(args.workers) : DEFAULT_WORKERS
if (!Number.isInteger(WORKERS) || WORKERS < 1 || WORKERS > 4) {
  throw new Error(`Invalid --workers '${args.workers}' (expected 1..4)`)
}
const BASE_PORT = args['base-port'] ? Number(args['base-port']) : DEFAULT_BASE_PORT
const WALL_TIME_SEC = args['wall-time'] ? Number(args['wall-time']) : DEFAULT_WALL_TIME_SEC
const RESTART_EVERY = args['restart-every'] !== undefined ? Number(args['restart-every']) : DEFAULT_RESTART_EVERY
const DISCONNECT_RETRIES = args['disconnect-retries'] ? Number(args['disconnect-retries']) : DEFAULT_DISCONNECT_RETRIES
const SSH_HOST = args['ssh-host'] || DEFAULT_SSH_HOST
const WSL_DISTRO = args['wsl-distro'] || DEFAULT_WSL_DISTRO
const REMOTE_LAUNCHER = args['remote-launcher'] || DEFAULT_REMOTE_LAUNCHER
const TOKEN = args.token || DEFAULT_TOKEN

const ACTIVE_SUBSETS = args.subsets
  ? args.subsets.split(',').map((s) => s.trim()).filter(Boolean)
  : SUBSET_ORDER
for (const s of ACTIVE_SUBSETS) {
  if (!Object.prototype.hasOwnProperty.call(SUBSET_SIZES, s)) {
    throw new Error(`Unknown subset '${s}'. Valid: ${SUBSET_ORDER.join(', ')}`)
  }
}

const MODEL_SHORT = MODEL === DEFAULT_MODEL ? 'ds41f' : MODEL.split('/').pop().replace(/[^a-zA-Z0-9._-]/g, '_')
const AGENT_TAG = AGENT === 'single' ? '-single' : ''
const MOTION_TAG = MOTION_MODE === 'compact' ? (EB_REGISTERS ? '-compact-reg' : '-compact') : '-native'
const TAG = args.tag || `${MODEL_SHORT}${AGENT_TAG}-${GROUP}${MOTION_TAG}${MULTIVIEW ? '-mv' : ''}-seed${SEED}`
const RUN_ENV = resolveEnvVars()

function subsetStatePath(subset) {
  return resolve(REPO_ROOT, 'benchmarks', `eb-suite-${TAG}-${subset}-state.json`)
}

function subsetReportPath(subset) {
  return resolve(REPO_ROOT, 'benchmarks', `eb-suite-${TAG}-${subset}-report.md`)
}

function suiteSummaryPath() {
  return resolve(REPO_ROOT, 'benchmarks', `eb-suite-${TAG}-summary.md`)
}

function tasksForSubset(subset) {
  return Array.from({ length: SUBSET_SIZES[subset] }, (_, i) => `${subset}:${i}`)
}

function loadSubsetState(subset) {
  const path = subsetStatePath(subset)
  if (existsSync(path)) {
    const parsed = JSON.parse(readFileSync(path, 'utf8'))
    const savedAgent = parsed.agent || 'rua'
    if (savedAgent !== AGENT) {
      throw new Error(
        `Resume agent mismatch in ${path}: state has agent='${savedAgent}', current run has agent='${AGENT}'. Use a distinct --tag.`
      )
    }
    parsed.results = parsed.results || {}
    return parsed
  }
  return {
    version: 1,
    tag: TAG,
    agent: AGENT,
    evalSet: subset,
    totalTasks: SUBSET_SIZES[subset],
    group: GROUP,
    motionMode: MOTION_MODE,
    ebRegisters: EB_REGISTERS,
    multiview: MULTIVIEW,
    maxSteps: 15,
    seed: SEED,
    brainModel: MODEL,
    cerebellumModel: MODEL,
    wallTimeSec: WALL_TIME_SEC,
    createdAt: new Date().toISOString(),
    results: {},
  }
}

function summarizeSubset(subset, state) {
  const tasks = tasksForSubset(subset)
  const rows = tasks.map((task) => state.results[task] || { task, status: 'pending' })
  const completed = rows.filter((r) => r.status === 'passed' || r.status === 'failed')
  const passed = rows.filter((r) => r.status === 'passed')
  const failed = rows.filter((r) => r.status === 'failed')
  const pendingOrInterrupted = rows.filter((r) => r.status !== 'passed' && r.status !== 'failed')
  const totalWallSec = completed.reduce((s, r) => s + (Number(r.wallSec) || 0), 0)
  const totalUsd = completed.reduce((s, r) => s + (Number(r.usd) || 0), 0)
  const totalSteps = completed.reduce((s, r) => s + (Number(r.steps) || 0), 0)
  const validActions = completed.reduce((s, r) => s + (Number(r.validActions) || 0), 0)
  const invalidActions = completed.reduce((s, r) => s + (Number(r.invalidActions) || 0), 0)
  const localRejects = completed.reduce((s, r) => s + (Number(r.localRejects) || 0), 0)
  const toolCalls = completed.reduce((s, r) => s + (Number(r.toolCalls) || 0), 0)
  const byVariation = {}
  for (const r of completed) {
    const v = r.taskVariation || 'unknown'
    if (!byVariation[v]) byVariation[v] = { total: 0, passed: 0, steps: 0, usd: 0 }
    byVariation[v].total += 1
    if (r.status === 'passed') byVariation[v].passed += 1
    byVariation[v].steps += Number(r.steps) || 0
    byVariation[v].usd += Number(r.usd) || 0
  }
  return {
    subset,
    rows,
    total: tasks.length,
    completed: completed.length,
    passed: passed.length,
    failed: failed.length,
    remaining: pendingOrInterrupted.length,
    done: pendingOrInterrupted.length === 0,
    totalWallSec,
    totalUsd,
    avgSteps: completed.length ? totalSteps / completed.length : 0,
    validActions,
    invalidActions,
    localRejects,
    toolCalls,
    byVariation,
  }
}

function writeSubsetReport(subset, state) {
  const s = summarizeSubset(subset, state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  const agentLabel = state.agent || AGENT
  const lines = [
    `# EB-Manipulation Suite Report — \`${subset}\` (${TAG})`,
    '',
    `- **Agent**: \`${agentLabel}\` | **Model**: \`${state.brainModel}\` | **Group**: \`${state.group}\` | **Multiview**: \`${state.multiview}\` | **Motion**: \`${state.motionMode}\` | **ebRegisters**: \`${state.ebRegisters}\` | **MaxSteps**: \`15\` | **LLM_SEED**: \`${state.seed}\``,
    `- **Progress**: **${s.completed}/${s.total}** completed (${s.remaining} remaining) | **Pass**: **${s.passed}/${s.completed} (${rate}%)** | Fail: ${s.failed}`,
    `- **Totals**: Sum Episode Wall=\`${(s.totalWallSec / 60).toFixed(1)} min\` | Avg Steps=\`${s.avgSteps.toFixed(2)}\` | Env Valid/Total=\`${s.validActions}/${s.validActions + s.invalidActions}\`${agentLabel === 'single' ? ` | ToolCalls=\`${s.toolCalls}\` | LocalRejects=\`${s.localRejects}\`` : ''} | Cost=\`$${s.totalUsd.toFixed(4)}\``,
    `- **Updated At**: ${state.updatedAt || new Date().toISOString()}`,
    '',
    '## Per-Variation Breakdown',
    '| Variation | Passed | Rate | Avg Steps | Total USD |',
    '|---|---:|---:|---:|---:|',
  ]
  for (const [v, st] of Object.entries(s.byVariation)) {
    lines.push(
      `| ${v} | ${st.passed}/${st.total} | ${((st.passed / st.total) * 100).toFixed(1)}% | ${(st.steps / st.total).toFixed(2)} | $${st.usd.toFixed(4)} |`
    )
  }
  lines.push(
    '',
    '## Episode Details',
    '| Task | Variation | Status | Score | Steps | Valid/Inv | Wall | USD | Reason | Run ID |',
    '|---|---|---|---:|---:|---:|---:|---:|---|---|',
  )
  for (const r of s.rows) {
    lines.push(
      `| \`${r.task}\` | ${r.taskVariation || '-'} | ${r.status} | ${r.score ?? '-'} | ${r.steps ?? '-'}/15 | ${r.validActions ?? '-'}/${r.invalidActions ?? '-'} | ${r.wallSec != null ? `${Math.round(r.wallSec)}s` : '-'} | ${r.usd != null ? `$${Number(r.usd).toFixed(4)}` : '-'} | ${r.reason || '-'} | \`${r.runId || '-'}\` |`
    )
  }
  const rp = subsetReportPath(subset)
  mkdirSync(dirname(rp), { recursive: true })
  writeFileSync(rp, lines.join('\n') + '\n', 'utf8')
}

function writeSuiteSummary() {
  const summaries = ACTIVE_SUBSETS.map((sub) => summarizeSubset(sub, loadSubsetState(sub)))
  const totTotal = summaries.reduce((a, s) => a + s.total, 0)
  const totCompleted = summaries.reduce((a, s) => a + s.completed, 0)
  const totPassed = summaries.reduce((a, s) => a + s.passed, 0)
  const totUsd = summaries.reduce((a, s) => a + s.totalUsd, 0)
  const totWall = summaries.reduce((a, s) => a + s.totalWallSec, 0)
  const rate = totCompleted ? ((totPassed / totCompleted) * 100).toFixed(1) : '0.0'
  const lines = [
    `# EB-Manipulation Full Suite Summary (${TAG})`,
    '',
    `- **Agent**: \`${AGENT}\` | **Model**: \`${MODEL}\` | **Group**: \`${GROUP}\` | **Motion**: \`${MOTION_MODE}\` | **ebRegisters**: \`${EB_REGISTERS}\` | **Multiview**: \`${MULTIVIEW}\` | **LLM_SEED**: \`${SEED}\` | **MaxSteps**: \`15\``,
    `- **Overall**: **${totCompleted}/${totTotal}** completed | **Pass**: **${totPassed}/${totCompleted} (${rate}%)** | Sum Wall=\`${(totWall / 60).toFixed(1)} min\` | Cost=\`$${totUsd.toFixed(4)}\``,
    `- **Updated At**: ${new Date().toISOString()}`,
    '',
    '| Subset | Progress | Passed | Rate | Avg Steps | Cost | Status |',
    '|---|---:|---:|---:|---:|---:|---|',
  ]
  for (const s of summaries) {
    const r = s.completed ? `${((s.passed / s.completed) * 100).toFixed(1)}%` : '—'
    const st = s.done ? 'DONE' : s.completed > 0 ? 'IN_PROGRESS' : 'PENDING'
    lines.push(
      `| \`${s.subset}\` | ${s.completed}/${s.total} | ${s.passed} | ${r} | ${s.avgSteps.toFixed(2)} | $${s.totalUsd.toFixed(4)} | ${st} |`
    )
  }
  const sp = suiteSummaryPath()
  mkdirSync(dirname(sp), { recursive: true })
  writeFileSync(sp, lines.join('\n') + '\n', 'utf8')
  return { summaries, totTotal, totCompleted, totPassed, totUsd, rate }
}

function saveSubsetState(subset, state) {
  const sp = subsetStatePath(subset)
  mkdirSync(dirname(sp), { recursive: true })
  state.updatedAt = new Date().toISOString()
  writeFileSync(sp, JSON.stringify(state, null, 2) + '\n', 'utf8')
  writeSubsetReport(subset, state)
  writeSuiteSummary()
}

function printSuiteScoreboard() {
  const { summaries, totTotal, totCompleted, totPassed, totUsd, rate } = writeSuiteSummary()
  console.log(`\n=== EB-Manipulation Suite (${TAG}) ===`)
  console.log(`Agent: ${AGENT} | Model: ${MODEL} | Group: ${GROUP} | Motion: ${MOTION_MODE} | ebRegisters: ${EB_REGISTERS} | Multiview: ${MULTIVIEW} | LLM_SEED: ${SEED}`)
  console.log(`Overall: ${totCompleted}/${totTotal} | PASS: ${totPassed}/${totCompleted} (${rate}%) | Cost: $${totUsd.toFixed(4)}`)
  for (const s of summaries) {
    const r = s.completed ? `${((s.passed / s.completed) * 100).toFixed(1)}%` : '0.0%'
    const badge = s.done ? '[DONE]' : s.completed > 0 ? `[${s.remaining} left]` : '[PENDING]'
    console.log(
      `  ${s.subset.padEnd(13)} ${String(s.completed).padStart(2)}/${s.total}  pass=${String(s.passed).padStart(2)} (${r.padStart(5)})  usd=$${s.totalUsd.toFixed(4)}  ${badge}`
    )
  }
  console.log(`Summary: ${suiteSummaryPath()}\n`)
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms))
}

function parseLastJson(stdout) {
  const trimmed = stdout.trim()
  if (!trimmed) return null
  try {
    return JSON.parse(trimmed)
  } catch {}
  const lines = trimmed.split(/\r?\n/).reverse()
  for (const line of lines) {
    const t = line.trim()
    if (!t.startsWith('{') || !t.endsWith('}')) continue
    try {
      return JSON.parse(t)
    } catch {}
  }
  return null
}

function classifyDisconnect(errText) {
  const t = String(errText || '')
  return /ECONNREFUSED|ECONNRESET|socket hang up|fetch failed|UND_ERR|EB_SERVER|HTTP_50[0234]|timeout.*reset|ConnectTimeout|Connection closed|broken pipe/i.test(t)
}

class DualWorkerSlot {
  constructor(workerId, port) {
    this.workerId = workerId
    this.port = port
    this.serverProc = null
    this.tunnelProc = null
    this.runProc = null
    this.owned = false
    this.episodesSinceStart = 0
    this.currentTask = null
  }

  killRemote() {
    spawnSync(
      'ssh',
      [
        '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8',
        SSH_HOST,
        `wsl -d ${WSL_DISTRO} -u ubuntu -- pkill -f "eb_server.server.*--port ${this.port}" || true`,
      ],
      { stdio: 'ignore', timeout: 12_000 }
    )
  }

  stopServer() {
    for (const proc of [this.tunnelProc, this.serverProc]) {
      if (proc && !proc.killed) {
        try {
          proc.kill('SIGTERM')
        } catch {}
      }
    }
    this.tunnelProc = null
    this.serverProc = null
    if (this.owned) {
      this.killRemote()
      this.owned = false
    }
  }

  abortAll() {
    if (this.runProc && !this.runProc.killed) {
      try {
        this.runProc.kill('SIGTERM')
      } catch {}
    }
    this.runProc = null
    this.stopServer()
  }

  async fetchHealth() {
    const res = await fetch(`http://127.0.0.1:${this.port}/health`, {
      headers: { Authorization: `Bearer ${TOKEN}` },
      signal: AbortSignal.timeout(4000),
    })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    return await res.json()
  }

  async ensureHealthy(forceRestart = false) {
    if (!forceRestart) {
      try {
        const h = await this.fetchHealth()
        if (h && h.ok && h.backend === 'eb_manipulation') return h
      } catch {}
    }

    console.log(`[W${this.workerId}:${this.port}] ${forceRestart ? 'Restarting' : 'Starting'} WinPC WSL2 eb_server...`)
    this.stopServer()
    this.killRemote()
    await sleep(1000)

    const remoteCmd = `wsl -d ${WSL_DISTRO} -u ubuntu -- xvfb-run -a ${REMOTE_LAUNCHER} --backend real --host 127.0.0.1 --port ${this.port} --token ${TOKEN}`
    this.serverProc = spawn(
      'ssh',
      ['-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=15', SSH_HOST, remoteCmd],
      { stdio: ['ignore', 'pipe', 'pipe'] }
    )
    this.owned = true
    let serverErr = ''
    this.serverProc.stderr.on('data', (d) => {
      serverErr = (serverErr + d.toString()).slice(-3000)
    })

    this.tunnelProc = spawn(
      'ssh',
      [
        '-o', 'BatchMode=yes',
        '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=15',
        '-N',
        '-L', `127.0.0.1:${this.port}:127.0.0.1:${this.port}`,
        SSH_HOST,
      ],
      { stdio: ['ignore', 'ignore', 'pipe'] }
    )
    let tunnelErr = ''
    this.tunnelProc.stderr.on('data', (d) => {
      tunnelErr = (tunnelErr + d.toString()).slice(-2000)
    })

    const deadline = Date.now() + 90_000
    while (Date.now() < deadline) {
      if (shuttingDown) throw new Error('Shutting down')
      if (this.serverProc.exitCode !== null) {
        throw new Error(`[W${this.workerId}] eb_server exited early (${this.serverProc.exitCode}): ${serverErr}`)
      }
      if (this.tunnelProc.exitCode !== null) {
        throw new Error(`[W${this.workerId}] SSH tunnel exited early (${this.tunnelProc.exitCode}): ${tunnelErr}`)
      }
      try {
        const h = await this.fetchHealth()
        if (h && h.ok && h.backend === 'eb_manipulation') {
          this.episodesSinceStart = 0
          console.log(`[W${this.workerId}:${this.port}] Ready (CoppeliaSim online).`)
          return h
        }
      } catch {}
      await sleep(1500)
    }
    throw new Error(`[W${this.workerId}] Timed out waiting for eb_server health on port ${this.port}.`)
  }

  runEpisodeCli(taskSpec) {
    return new Promise((resolvePromise) => {
      const startMs = Date.now()
      const env = {
        ...RUN_ENV,
        RUA_EB_TOKEN: TOKEN,
        MAX_WALL_TIME_SEC: String(WALL_TIME_SEC),
        LLM_MODEL: MODEL,
        BRAIN_MODEL: MODEL,
        CEREBELLUM_MODEL: MODEL,
        LLM_SEED: String(SEED),
      }
      const cliArgs = [
        '--import', 'tsx',
        'src/cli.ts',
        'eb',
        '--agent', AGENT,
        '--url', `http://127.0.0.1:${this.port}`,
        '--task', taskSpec,
        '--group', GROUP,
        '--motion-mode', MOTION_MODE,
        ...(EB_REGISTERS ? ['--eb-registers'] : []),
        ...(MULTIVIEW ? ['--multiview'] : []),
      ]
      const proc = spawn('node', cliArgs, {
        cwd: REPO_ROOT,
        env,
        stdio: ['ignore', 'pipe', 'pipe'],
      })
      this.runProc = proc
      let stdout = ''
      let stderr = ''
      proc.stdout.on('data', (c) => {
        stdout += c.toString()
      })
      proc.stderr.on('data', (c) => {
        stderr += c.toString()
      })

      const killTimer = setTimeout(() => {
        try {
          proc.kill('SIGTERM')
        } catch {}
        setTimeout(() => {
          try {
            proc.kill('SIGKILL')
          } catch {}
        }, 5000)
      }, (WALL_TIME_SEC + 90) * 1000)

      proc.on('close', (code, signal) => {
        clearTimeout(killTimer)
        this.runProc = null
        resolvePromise({
          code,
          signal,
          stdout,
          stderr,
          wallSec: (Date.now() - startMs) / 1000,
        })
      })
    })
  }
}

let shuttingDown = false
let activeSubset = null
let activeState = null
const workers = []

function handleShutdown(sig, exitCode) {
  if (shuttingDown) process.exit(exitCode)
  shuttingDown = true
  console.log(`\n[eb-suite] Caught ${sig} — stopping ${workers.length} workers and saving interrupted state...`)
  for (const w of workers) {
    if (w.currentTask && activeState) {
      const prev = activeState.results[w.currentTask]
      if (!prev || (prev.status !== 'passed' && prev.status !== 'failed')) {
        activeState.results[w.currentTask] = {
          ...(prev || {}),
          task: w.currentTask,
          status: 'interrupted',
          reason: `signal_${sig}`,
          updatedAt: new Date().toISOString(),
        }
      }
    }
    w.abortAll()
  }
  if (activeSubset && activeState) {
    saveSubsetState(activeSubset, activeState)
  }
  printSuiteScoreboard()
  process.exit(exitCode)
}

process.on('SIGINT', () => handleShutdown('SIGINT', 130))
process.on('SIGTERM', () => handleShutdown('SIGTERM', 143))

async function workerLoop(worker, subset, state, queue, totalInQueue) {
  // Stagger worker startups by 8s to avoid xvfb-run -a display allocation race
  if (worker.workerId > 1) {
    await sleep((worker.workerId - 1) * 8000)
  }
  if (shuttingDown) return

  await worker.ensureHealthy(false)

  while (!shuttingDown) {
    const taskSpec = queue.shift()
    if (!taskSpec) break

    worker.currentTask = taskSpec
    const prev = state.results[taskSpec]
    const attempts = (prev?.attempts || 0) + 1
    state.results[taskSpec] = {
      ...(prev || {}),
      task: taskSpec,
      status: 'in_progress',
      worker: worker.workerId,
      attempts,
      startedAt: new Date().toISOString(),
    }
    saveSubsetState(subset, state)

    let record = null
    for (let retry = 0; retry <= DISCONNECT_RETRIES; retry++) {
      if (shuttingDown) break
      const needRestart = RESTART_EVERY > 0 && worker.episodesSinceStart >= RESTART_EVERY
      try {
        await worker.ensureHealthy(needRestart || retry > 0)
      } catch (err) {
        if (retry < DISCONNECT_RETRIES && !shuttingDown) {
          console.error(`[W${worker.workerId}] Health error on ${taskSpec}: ${err.message}; retrying...`)
          await sleep(3000)
          continue
        }
        record = {
          task: taskSpec,
          group: GROUP,
          status: 'error',
          reason: `server_error: ${err.message}`,
          attempts,
          updatedAt: new Date().toISOString(),
        }
        break
      }

      console.log(`[W${worker.workerId}:${worker.port}] START ${taskSpec} (queue left=${queue.length}/${totalInQueue})`)
      const run = await worker.runEpisodeCli(taskSpec)
      if (shuttingDown) break

      const parsed = parseLastJson(run.stdout) || parseLastJson(run.stderr)
      const isErrorJson = Boolean(parsed && parsed.error && !parsed.result)
      const errText = isErrorJson ? parsed.error : run.stderr

      if ((!parsed || isErrorJson) && classifyDisconnect(errText) && retry < DISCONNECT_RETRIES) {
        console.warn(`[W${worker.workerId}] Disconnect on ${taskSpec} (retry ${retry + 1}/${DISCONNECT_RETRIES}); restarting server...`)
        await sleep(2000)
        continue
      }

      worker.episodesSinceStart += 1

      if (!parsed || isErrorJson) {
        record = {
          task: taskSpec,
          group: GROUP,
          status: 'error',
          wallSec: Number(run.wallSec.toFixed(1)),
          reason: String(errText || `exit_${run.code}`).slice(0, 300),
          runId: parsed?.runId,
          attempts,
          updatedAt: new Date().toISOString(),
        }
        break
      }

      const ev = parsed.evaluation || parsed.result?.evaluation || {}
      const evalRaw = ev.raw || {}
      const success = Boolean(ev.success)
      const audit = Array.isArray(parsed.auditLog) ? parsed.auditLog : []
      const validActions =
        typeof evalRaw.validActionCount === 'number'
          ? evalRaw.validActionCount
          : audit.filter((a) => a.decision === 'SENT' && a.actionSuccess !== false).length
      const invalidActions =
        typeof evalRaw.invalidActionCount === 'number'
          ? evalRaw.invalidActionCount
          : audit.filter((a) => a.decision === 'SENT' && a.actionSuccess === false).length
      const localRejects =
        typeof parsed.localRejects === 'number'
          ? parsed.localRejects
          : typeof parsed.result?.localRejects === 'number'
            ? parsed.result.localRejects
            : 0
      const toolCalls =
        typeof parsed.toolCalls === 'number'
          ? parsed.toolCalls
          : typeof parsed.result?.toolCalls === 'number'
            ? parsed.result.toolCalls
            : validActions + invalidActions
      const steps =
        typeof evalRaw.steps === 'number'
          ? evalRaw.steps
          : typeof ev.steps === 'number'
            ? ev.steps
            : validActions + invalidActions
      const score = typeof ev.score === 'number' ? ev.score : success ? 1 : 0
      const reason =
        ev.terminationReason ||
        parsed.result?.reason ||
        (success ? 'task_success' : 'failed')

      record = {
        task: taskSpec,
        agent: AGENT,
        group: GROUP,
        taskVariation: evalRaw.taskVariation || ev.taskVariation || '',
        instruction: evalRaw.instruction || parsed.task || '',
        status: success ? 'passed' : 'failed',
        score,
        success,
        steps,
        maxSteps: 15,
        validActions,
        invalidActions,
        ...(AGENT === 'single' && { toolCalls, localRejects }),
        ...(parsed.actualModel && { actualModel: parsed.actualModel }),
        ...(parsed.provider && { provider: parsed.provider }),
        reason,
        wakes: parsed.result?.wakes ?? parsed.wakes,
        wallSec: Number(run.wallSec.toFixed(1)),
        usd: Number(parsed.usd ?? 0),
        promptTokens: parsed.promptTokens ?? 0,
        completionTokens: parsed.completionTokens ?? 0,
        reasoningTokens: parsed.reasoningTokens ?? 0,
        cachedTokens: parsed.cachedTokens ?? 0,
        runId: parsed.runId,
        seed: SEED,
        worker: worker.workerId,
        attempts,
        updatedAt: new Date().toISOString(),
      }
      break
    }

    worker.currentTask = null
    if (shuttingDown) break
    if (record) {
      state.results[taskSpec] = record
      saveSubsetState(subset, state)
      const s = summarizeSubset(subset, state)
      console.log(
        `[W${worker.workerId}] DONE  ${taskSpec} (${record.taskVariation || '-'}) => ${record.status.toUpperCase()} ` +
          `steps=${record.steps ?? '-'}/15 wall=${Math.round(record.wallSec || 0)}s usd=$${Number(record.usd || 0).toFixed(4)} ` +
          `| ${subset}: ${s.passed}/${s.completed} (${s.remaining} left)`
      )
    }
  }
}

async function main() {
  if (args.status) {
    printSuiteScoreboard()
    return
  }

  if (!RUN_ENV.LLM_API_KEY) {
    console.error('[eb-suite] Missing LLM_API_KEY in .env or ../robotuse/.env.')
    process.exit(1)
  }

  // Pick target subset: explicit --set, or first subset in ACTIVE_SUBSETS that is not 100% done
  let targetSubset = args.set || null
  if (targetSubset) {
    if (!Object.prototype.hasOwnProperty.call(SUBSET_SIZES, targetSubset)) {
      throw new Error(`Invalid --set '${targetSubset}'`)
    }
  } else {
    for (const sub of ACTIVE_SUBSETS) {
      const st = loadSubsetState(sub)
      const sum = summarizeSubset(sub, st)
      if (!sum.done || args['retry-failed'] || args.force) {
        targetSubset = sub
        break
      }
    }
  }

  if (!targetSubset) {
    console.log('[eb-suite] All subsets are 100% completed!')
    printSuiteScoreboard()
    return
  }

  activeSubset = targetSubset
  activeState = loadSubsetState(targetSubset)
  const allTasks = tasksForSubset(targetSubset)
  const queue = allTasks.filter((task) => {
    const r = activeState.results[task]
    if (!r) return true
    if (args.force) return true
    if (args['retry-failed'] && r.status !== 'passed') return true
    // Automatically resume pending, in_progress (stale crash), interrupted, or error
    return r.status !== 'passed' && r.status !== 'failed'
  })

  if (!queue.length) {
    console.log(`[eb-suite] Subset '${targetSubset}' is already 100% completed. Run without --set to advance to the next subset.`)
    printSuiteScoreboard()
    return
  }

  const totalInQueue = queue.length
  const effectiveWorkers = Math.min(WORKERS, queue.length)

  console.log(
    `\n[eb-suite] Active subset: ${targetSubset} (${queue.length}/${allTasks.length} episodes to run) | ` +
      `workers=${effectiveWorkers} (ports ${Array.from({ length: effectiveWorkers }, (_, i) => BASE_PORT + i).join(',')})`
  )
  console.log(
    `[eb-suite] Agent=${AGENT} | Model=${MODEL} | Group=${GROUP} | Motion=${MOTION_MODE} | ebRegisters=${EB_REGISTERS} | Multiview=${MULTIVIEW} | MaxSteps=15 | LLM_SEED=${SEED} | wallTime=${WALL_TIME_SEC}s\n`
  )

  for (let i = 0; i < effectiveWorkers; i++) {
    workers.push(new DualWorkerSlot(i + 1, BASE_PORT + i))
  }

  try {
    await Promise.all(workers.map((w) => workerLoop(w, targetSubset, activeState, queue, totalInQueue)))
  } finally {
    for (const w of workers) {
      w.stopServer()
    }
  }

  const finalSum = summarizeSubset(targetSubset, activeState)
  printSuiteScoreboard()
  if (finalSum.done) {
    const nextIdx = ACTIVE_SUBSETS.indexOf(targetSubset) + 1
    const nextSubset = nextIdx > 0 && nextIdx < ACTIVE_SUBSETS.length ? ACTIVE_SUBSETS[nextIdx] : null
    console.log(
      `[eb-suite] Subset '${targetSubset}' FINISHED (${finalSum.passed}/${finalSum.total}) and stopped cleanly.` +
        (nextSubset ? ` Re-run the same command to start '${nextSubset}'.` : ' All subsets are now complete!')
    )
  } else {
    console.log(`[eb-suite] Subset '${targetSubset}' has ${finalSum.remaining} unfinished episode(s). Re-run to resume.`)
  }
}

main().catch((err) => {
  console.error('[eb-suite] Fatal error:', err)
  for (const w of workers) w.abortAll()
  process.exit(1)
})
