#!/usr/bin/env node
/**
 * Resumable EmbodiedBench (EB-Manipulation) Benchmark Runner for RUA.
 *
 * Modeled after scripts/run-maniskill3-bench.mjs:
 * - Runs official EB-Manipulation subset tasks (default: base:0..47, 48 episodes, Group E)
 * - Manages WinPC WSL2 eb_server (CoppeliaSim headless via xvfb-run) + SSH local tunnel
 * - Keeps eb_server warm across episodes and auto-restarts it on health failure or crash
 * - Persists per-episode progress to benchmarks/eb-<set>-group-<group>-state.json for resume/retry
 * - Generates a live Markdown summary report alongside the JSON state file
 * - Writes every episode into runs/<runId>/ for live & replay viewing on the RUA dashboard
 * - Handles Ctrl+C (SIGINT/SIGTERM) cleanly by saving state and stopping managed WinPC processes
 */

import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

const REPO_ROOT = resolve(dirname(new URL(import.meta.url).pathname), '..')

const SUBSET_SIZES = {
  base: 48,
  common_sense: 48,
  complex: 48,
  spatial: 48,
  visual: 36,
}

const DEFAULT_GROUP = 'E'
const DEFAULT_SET = 'base'
const DEFAULT_PORT = 18100
const DEFAULT_WALL_TIME_SEC = 240
const DEFAULT_DISCONNECT_RETRIES = 2
const DEFAULT_SSH_HOST = process.env.BENCH_SSH_HOST || 'winpc'
const DEFAULT_WSL_DISTRO = process.env.BENCH_WSL_DISTRO || 'Ubuntu-20.04'
const DEFAULT_REMOTE_LAUNCHER = process.env.BENCH_EB_LAUNCHER || '/home/ubuntu/rua_eb_server/run_real.sh'
const DEFAULT_TOKEN = process.env.RUA_EB_TOKEN || 'eb-bench-token'

function printHelp() {
  console.log(`
Usage:
  node scripts/run-eb-bench.mjs [options]

Options:
  --group <C|D|E>            EB capability group (default: ${DEFAULT_GROUP})
  --motion-mode <mode>       EB motion mode: native|compact (default: native)
  --eb-registers             Enable per-turn local registers & spatial compute (requires --motion-mode compact)
  --multiview                Enable official EB multiview (front_rgb + wrist_rgb side-by-side)
  --set <name>               Eval subset: base|common_sense|complex|spatial|visual (default: ${DEFAULT_SET})
  --indices <spec>           Index range/list within --set, e.g. "0-47" or "0,12,24,36" (default: all)
  --tasks <t1,t2,...>        Explicit task specs, e.g. "base:0,base:12,spatial:0" (overrides --set/--indices)
  --env-file <path>          Load env vars (LLM_API_KEY, models) from file (auto-checks .env and ../robotuse/.env)
  --model <name>             Override model for both Brain & Cerebellum
  --brain-model <name>       Override Brain model
  --cerebellum-model <name>  Override Cerebellum model
  --opcode-only              Run Cerebellum in opcode-only mode
  --wall-time <sec>          Wall-clock timeout per episode in seconds (default: ${DEFAULT_WALL_TIME_SEC})
  --disconnect-retries <int> Retries on disconnect/server crash only (default: ${DEFAULT_DISCONNECT_RETRIES}; never retries task failures)
  --retry-failed             Re-run episodes previously marked failed/error/interrupted
  --force                    Re-run even episodes already marked passed
  --keep-only-pass           Delete failed run directories from runs/ so dashboard only shows wins
  --port <int>               WinPC eb_server + local SSH tunnel port (default: ${DEFAULT_PORT})
  --token <str>              Bearer token for eb_server (env: RUA_EB_TOKEN)
  --ssh-host <host>          SSH host alias for WinPC (env: BENCH_SSH_HOST, default: ${DEFAULT_SSH_HOST})
  --wsl-distro <name>        WSL2 distro name on WinPC (env: BENCH_WSL_DISTRO, default: ${DEFAULT_WSL_DISTRO})
  --remote-launcher <path>   Remote launcher path inside WSL2 (env: BENCH_EB_LAUNCHER)
  --reuse-server             Reuse an already running eb_server at 127.0.0.1:<port> without restarting on exit
  --restart-every <int>      Proactively restart CoppeliaSim eb_server every N episodes (default: 16; 0 disables)
  --state <path>             State JSON path (default: benchmarks/eb-<set>-group-<group>-state.json)
  --report <path>            Markdown report path (default: benchmarks/eb-<set>-group-<group>-report.md)
  --status                   Print current scoreboard and exit without running
  --help                     Show this help
`.trim())
}

const { values: args } = parseArgs({
  options: {
    group: { type: 'string' },
    'motion-mode': { type: 'string' },
    'eb-registers': { type: 'boolean', default: false },
    multiview: { type: 'boolean', default: false },
    set: { type: 'string' },
    indices: { type: 'string' },
    tasks: { type: 'string' },
    'env-file': { type: 'string' },
    model: { type: 'string' },
    'brain-model': { type: 'string' },
    'cerebellum-model': { type: 'string' },
    'opcode-only': { type: 'boolean', default: false },
    'wall-time': { type: 'string' },
    'disconnect-retries': { type: 'string' },
    'retry-failed': { type: 'boolean', default: false },
    force: { type: 'boolean', default: false },
    'keep-only-pass': { type: 'boolean', default: false },
    port: { type: 'string' },
    token: { type: 'string' },
    'ssh-host': { type: 'string' },
    'wsl-distro': { type: 'string' },
    'remote-launcher': { type: 'string' },
    'reuse-server': { type: 'boolean', default: false },
    'restart-every': { type: 'string' },
    state: { type: 'string' },
    report: { type: 'string' },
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
  const candidates = []
  if (args['env-file']) {
    candidates.push(resolve(args['env-file']))
  } else {
    candidates.push(resolve(REPO_ROOT, '.env'))
    candidates.push(resolve(REPO_ROOT, '..', 'robotuse', '.env'))
  }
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

function parseIndices(spec, maxCount) {
  if (!spec) return Array.from({ length: maxCount }, (_, i) => i)
  const seen = new Set()
  const out = []
  for (const token of spec.split(',').map((s) => s.trim()).filter(Boolean)) {
    const rangeMatch = token.match(/^(\d+)-(\d+)$/)
    if (rangeMatch) {
      const start = Number(rangeMatch[1])
      const end = Number(rangeMatch[2])
      if (start > end || start < 0 || end >= maxCount) {
        throw new Error(`Invalid index range '${token}' for subset size ${maxCount}.`)
      }
      for (let i = start; i <= end; i++) {
        if (!seen.has(i)) {
          seen.add(i)
          out.push(i)
        }
      }
    } else if (/^\d+$/.test(token)) {
      const idx = Number(token)
      if (idx < 0 || idx >= maxCount) {
        throw new Error(`Index ${idx} out of range [0..${maxCount - 1}].`)
      }
      if (!seen.has(idx)) {
        seen.add(idx)
        out.push(idx)
      }
    } else {
      throw new Error(`Invalid index token '${token}'.`)
    }
  }
  return out
}

const GROUP = (args.group || DEFAULT_GROUP).toUpperCase()
if (!['C', 'D', 'E'].includes(GROUP)) {
  throw new Error(`Invalid --group '${GROUP}'. Expected C, D, or E.`)
}

const MOTION_MODE = (args['motion-mode'] || process.env.EB_MOTION_MODE || 'native').toLowerCase()
if (!['native', 'compact'].includes(MOTION_MODE)) {
  throw new Error(`Invalid --motion-mode '${MOTION_MODE}'. Expected native or compact.`)
}
const EB_REGISTERS = Boolean(args['eb-registers'])
const MULTIVIEW = Boolean(args.multiview)
if (EB_REGISTERS && MOTION_MODE !== 'compact') {
  throw new Error(`--eb-registers requires --motion-mode compact (got '${MOTION_MODE}').`)
}

const EVAL_SET = args.set || DEFAULT_SET
if (!Object.prototype.hasOwnProperty.call(SUBSET_SIZES, EVAL_SET)) {
  throw new Error(`Invalid --set '${EVAL_SET}'. Expected one of: ${Object.keys(SUBSET_SIZES).join(', ')}.`)
}

const PORT = args.port ? Number(args.port) : DEFAULT_PORT
const TOKEN = args.token || DEFAULT_TOKEN
const SSH_HOST = args['ssh-host'] || DEFAULT_SSH_HOST
const WSL_DISTRO = args['wsl-distro'] || DEFAULT_WSL_DISTRO
const REMOTE_LAUNCHER = args['remote-launcher'] || DEFAULT_REMOTE_LAUNCHER
const WALL_TIME_SEC = args['wall-time'] ? Number(args['wall-time']) : DEFAULT_WALL_TIME_SEC
const DISCONNECT_RETRIES = args['disconnect-retries'] ? Number(args['disconnect-retries']) : DEFAULT_DISCONNECT_RETRIES
const RESTART_EVERY = args['restart-every'] !== undefined ? Number(args['restart-every']) : 16
const REUSE_SERVER = Boolean(args['reuse-server'])
const OPCODE_ONLY = Boolean(args['opcode-only'])

const TASK_LIST = args.tasks
  ? [...new Set(args.tasks.split(',').map((s) => s.trim()).filter(Boolean))]
  : parseIndices(args.indices, SUBSET_SIZES[EVAL_SET]).map((i) => `${EVAL_SET}:${i}`)

const MOTION_SUFFIX =
  (MOTION_MODE === 'native' ? '' : EB_REGISTERS ? `-${MOTION_MODE}-reg` : `-${MOTION_MODE}`) +
  (MULTIVIEW ? '-mv' : '')
const STATE_PATH = args.state
  ? resolve(args.state)
  : resolve(REPO_ROOT, 'benchmarks', `eb-${EVAL_SET}-group-${GROUP}${MOTION_SUFFIX}-state.json`)
const REPORT_PATH = args.report
  ? resolve(args.report)
  : resolve(REPO_ROOT, 'benchmarks', `eb-${EVAL_SET}-group-${GROUP}${MOTION_SUFFIX}-report.md`)

const RUN_ENV = resolveEnvVars()
const BRAIN_MODEL = args['brain-model'] || args.model || RUN_ENV.BRAIN_MODEL || RUN_ENV.LLM_MODEL || 'default'
const CEREBELLUM_MODEL = args['cerebellum-model'] || args.model || RUN_ENV.CEREBELLUM_MODEL || RUN_ENV.LLM_MODEL || 'default'

function loadState() {
  if (existsSync(STATE_PATH)) {
    const parsed = JSON.parse(readFileSync(STATE_PATH, 'utf8'))
    parsed.results = parsed.results || {}
    return parsed
  }
  return {
    version: 1,
    group: GROUP,
    motionMode: MOTION_MODE,
    ebRegisters: EB_REGISTERS,
    multiview: MULTIVIEW,
    evalSet: EVAL_SET,
    totalTasks: TASK_LIST.length,
    brainModel: BRAIN_MODEL,
    cerebellumModel: CEREBELLUM_MODEL,
    opcodeOnly: OPCODE_ONLY,
    wallTimeSec: WALL_TIME_SEC,
    createdAt: new Date().toISOString(),
    results: {},
  }
}

function summarizeState(state) {
  const rows = TASK_LIST.map((task) => {
    const r = state.results[task]
    return r ? { task, ...r } : { task, status: 'pending' }
  })
  const completed = rows.filter((r) => r.status === 'passed' || r.status === 'failed' || r.status === 'error')
  const passed = rows.filter((r) => r.status === 'passed')
  const failed = rows.filter((r) => r.status === 'failed')
  const errors = rows.filter((r) => r.status === 'error' || r.status === 'interrupted')
  const totalUsd = completed.reduce((acc, r) => acc + (typeof r.usd === 'number' ? r.usd : 0), 0)
  const totalWallSec = completed.reduce((acc, r) => acc + (typeof r.wallSec === 'number' ? r.wallSec : 0), 0)
  const totalSteps = completed.reduce((acc, r) => acc + (typeof r.steps === 'number' ? r.steps : 0), 0)
  const validActions = completed.reduce((acc, r) => acc + (typeof r.validActions === 'number' ? r.validActions : 0), 0)
  const invalidActions = completed.reduce((acc, r) => acc + (typeof r.invalidActions === 'number' ? r.invalidActions : 0), 0)
  const byVariation = {}
  for (const r of completed) {
    const v = r.taskVariation || 'unknown'
    if (!byVariation[v]) byVariation[v] = { total: 0, passed: 0, steps: 0, usd: 0 }
    byVariation[v].total++
    if (r.status === 'passed') byVariation[v].passed++
    byVariation[v].steps += typeof r.steps === 'number' ? r.steps : 0
    byVariation[v].usd += typeof r.usd === 'number' ? r.usd : 0
  }
  return {
    rows,
    total: rows.length,
    completed: completed.length,
    passed: passed.length,
    failed: failed.length,
    errors: errors.length,
    totalUsd,
    totalWallSec,
    avgSteps: completed.length ? totalSteps / completed.length : 0,
    validActions,
    invalidActions,
    byVariation,
  }
}

function writeReport(state) {
  const s = summarizeState(state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  const lines = [
    `# EmbodiedBench (EB-Manipulation) Benchmark Report — ${EVAL_SET} · Group ${GROUP} (${state.motionMode || MOTION_MODE})`,
    '',
    `- **Models**: Brain=\`${state.brainModel}\`, Cerebellum=\`${state.cerebellumModel}\`, opcodeOnly=\`${state.opcodeOnly}\`, motionMode=\`${state.motionMode || MOTION_MODE}\`, ebRegisters=\`${Boolean(state.ebRegisters ?? EB_REGISTERS)}\`, multiview=\`${Boolean(state.multiview ?? MULTIVIEW)}\``,
    `- **Progress**: **${s.completed}/${s.total}** completed | **Pass**: **${s.passed}/${s.completed} (${rate}%)** | Fail: ${s.failed} | Error/Interrupted: ${s.errors}`,
    `- **Totals**: Wall=\`${(s.totalWallSec / 60).toFixed(1)} min\` | Avg Steps=\`${s.avgSteps.toFixed(2)}\` | Valid Actions=\`${s.validActions}/${s.validActions + s.invalidActions}\` | Cost=\`$${s.totalUsd.toFixed(4)}\``,
    `- **Updated At**: ${state.updatedAt || new Date().toISOString()}`,
    '',
    '## Per-Variation Breakdown',
    '| Variation | Passed | Rate | Avg Steps | Total USD |',
    '|---|---:|---:|---:|---:|',
  ]
  for (const [v, stats] of Object.entries(s.byVariation)) {
    lines.push(
      `| ${v} | ${stats.passed}/${stats.total} | ${((stats.passed / stats.total) * 100).toFixed(1)}% | ${(stats.steps / stats.total).toFixed(2)} | $${stats.usd.toFixed(4)} |`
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
      `| \`${r.task}\` | ${r.taskVariation || '-'} | ${r.status} | ${r.score ?? '-'} | ${r.steps ?? '-'}/${r.maxSteps ?? 15} | ${r.validActions ?? '-'}/${r.invalidActions ?? '-'} | ${r.wallSec != null ? `${Math.round(r.wallSec)}s` : '-'} | ${r.usd != null ? `$${Number(r.usd).toFixed(4)}` : '-'} | ${r.reason || '-'} | \`${r.runId || '-'}\` |`
    )
  }
  mkdirSync(dirname(REPORT_PATH), { recursive: true })
  writeFileSync(REPORT_PATH, lines.join('\n') + '\n', 'utf8')
}

function saveState(state) {
  mkdirSync(dirname(STATE_PATH), { recursive: true })
  state.updatedAt = new Date().toISOString()
  writeFileSync(STATE_PATH, JSON.stringify(state, null, 2) + '\n', 'utf8')
  writeReport(state)
}

function printScoreboard(state) {
  const s = summarizeState(state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  console.log(
    `\n=== EB-Manipulation Scoreboard [${EVAL_SET} · Group ${GROUP}] (${s.passed}/${s.completed} passed = ${rate}%, ${s.completed}/${s.total} done, $${s.totalUsd.toFixed(4)}) ===`
  )
  console.log(
    `${'Task'.padEnd(12)} ${'Variation'.padEnd(22)} ${'Status'.padEnd(11)} ${'Score'.padStart(5)}  ${'Steps'.padStart(5)}  ${'Wall'.padStart(6)}  ${'Cost'.padStart(8)}  Reason`
  )
  console.log('-'.repeat(92))
  for (const r of s.rows) {
    console.log(
      `${r.task.padEnd(12)} ${String(r.taskVariation || '-').slice(0, 22).padEnd(22)} ${String(r.status).padEnd(11)} ${String(r.score ?? '-').padStart(5)}  ${String(r.steps ?? '-').padStart(5)}  ${(r.wallSec != null ? `${Math.round(r.wallSec)}s` : '-').padStart(6)}  ${(r.usd != null ? `$${Number(r.usd).toFixed(4)}` : '-').padStart(8)}  ${r.reason || ''}`
    )
  }
  if (Object.keys(s.byVariation).length > 0) {
    console.log('\nBy Variation:')
    for (const [v, stats] of Object.entries(s.byVariation)) {
      console.log(
        `  - ${v.padEnd(24)} ${stats.passed}/${stats.total} (${((stats.passed / stats.total) * 100).toFixed(1)}%)  avgSteps=${(stats.steps / stats.total).toFixed(2)}  usd=$${stats.usd.toFixed(4)}`
      )
    }
  }
  console.log(`State:  ${STATE_PATH}`)
  console.log(`Report: ${REPORT_PATH}\n`)
}

const state = loadState()
saveState(state)

if (args.status) {
  printScoreboard(state)
  process.exit(0)
}

if (!RUN_ENV.LLM_API_KEY) {
  console.error('[eb-bench] Missing LLM_API_KEY. Set it in .env, ../robotuse/.env, or pass --env-file <path>.')
  process.exit(1)
}

// Active child processes for clean teardown on SIGINT / SIGTERM
let activeServerProc = null
let activeTunnelProc = null
let activeRunProc = null
let managedServerOwned = false
let shuttingDown = false
let episodesSinceServerStart = 0

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms))
}

function killRemoteEbServer() {
  spawnSync(
    'ssh',
    [
      '-o', 'BatchMode=yes',
      '-o', 'ConnectTimeout=8',
      SSH_HOST,
      `wsl -d ${WSL_DISTRO} -- pkill -f "eb_server.server.*--port ${PORT}" || true`,
    ],
    { stdio: 'ignore', timeout: 12_000 }
  )
}

function stopManagedServer() {
  for (const proc of [activeTunnelProc, activeServerProc]) {
    if (proc && !proc.killed) {
      try {
        proc.kill('SIGTERM')
      } catch {}
    }
  }
  activeTunnelProc = null
  activeServerProc = null
  if (managedServerOwned) {
    killRemoteEbServer()
    managedServerOwned = false
  }
}

function cleanupAll() {
  if (activeRunProc && !activeRunProc.killed) {
    try {
      activeRunProc.kill('SIGTERM')
    } catch {}
  }
  activeRunProc = null
  stopManagedServer()
}

process.on('SIGINT', () => {
  if (shuttingDown) process.exit(130)
  shuttingDown = true
  console.log('\n[eb-bench] Caught SIGINT — saving state and cleaning up...')
  cleanupAll()
  saveState(state)
  printScoreboard(state)
  process.exit(130)
})

process.on('SIGTERM', () => {
  if (shuttingDown) process.exit(143)
  shuttingDown = true
  console.log('\n[eb-bench] Caught SIGTERM — saving state and cleaning up...')
  cleanupAll()
  saveState(state)
  process.exit(143)
})

async function fetchHealth() {
  const res = await fetch(`http://127.0.0.1:${PORT}/health`, {
    headers: { Authorization: `Bearer ${TOKEN}` },
    signal: AbortSignal.timeout(4000),
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return await res.json()
}

async function ensureServerHealthy(forceRestart = false) {
  if (!forceRestart) {
    try {
      const h = await fetchHealth()
      if (h && h.ok && h.backend === 'eb_manipulation') {
        return h
      }
    } catch {
      // Need to start or restart
    }
  }

  if (REUSE_SERVER && !forceRestart) {
    throw new Error(`--reuse-server was set, but eb_server at http://127.0.0.1:${PORT}/health is not reachable.`)
  }

  console.log(`[eb-bench] ${forceRestart ? 'Restarting' : 'Starting'} WinPC WSL2 eb_server on port ${PORT}...`)
  stopManagedServer()
  killRemoteEbServer()
  await sleep(1000)

  const remoteCmd = `wsl -d ${WSL_DISTRO} -- xvfb-run -a ${REMOTE_LAUNCHER} --backend real --host 127.0.0.1 --port ${PORT} --token ${TOKEN}`
  activeServerProc = spawn('ssh', ['-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=15', SSH_HOST, remoteCmd], {
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  managedServerOwned = true
  let serverErr = ''
  activeServerProc.stderr.on('data', (d) => {
    serverErr += d.toString()
    if (serverErr.length > 4000) serverErr = serverErr.slice(-4000)
  })

  activeTunnelProc = spawn(
    'ssh',
    [
      '-o', 'BatchMode=yes',
      '-o', 'ExitOnForwardFailure=yes',
      '-o', 'ServerAliveInterval=15',
      '-N',
      '-L', `${PORT}:127.0.0.1:${PORT}`,
      SSH_HOST,
    ],
    { stdio: 'ignore' }
  )

  const deadline = Date.now() + 90_000
  while (Date.now() < deadline) {
    if (shuttingDown) throw new Error('interrupted')
    try {
      const h = await fetchHealth()
      if (h && h.ok && h.backend === 'eb_manipulation') {
        episodesSinceServerStart = 0
        console.log(`[eb-bench] WinPC eb_server healthy (backend=${h.backend}, commit=${h.upstreamCommit}).`)
        return h
      }
    } catch {}
    await sleep(1000)
  }
  throw new Error(`WinPC eb_server failed to become healthy within 90s. ${serverErr.slice(-400)}`)
}

function runEbEpisodeOnce(taskSpec) {
  return new Promise((resolvePromise) => {
    const env = {
      ...RUN_ENV,
      MAX_WALL_TIME_SEC: String(WALL_TIME_SEC),
      RUA_EB_TOKEN: TOKEN,
      ...(args['brain-model'] || args.model ? { BRAIN_MODEL } : {}),
      ...(args['cerebellum-model'] || args.model ? { CEREBELLUM_MODEL } : {}),
    }
    const cliArgs = [
      '--import', 'tsx',
      'src/cli.ts',
      'eb',
      '--url', `http://127.0.0.1:${PORT}`,
      '--task', taskSpec,
      '--group', GROUP,
      '--motion-mode', MOTION_MODE,
      ...(EB_REGISTERS ? ['--eb-registers'] : []),
      ...(MULTIVIEW ? ['--multiview'] : []),
      ...(OPCODE_ONLY ? ['--opcode-only'] : []),
    ]
    const proc = spawn('node', cliArgs, {
      cwd: REPO_ROOT,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    activeRunProc = proc

    let stdout = ''
    let stderr = ''
    proc.stdout.on('data', (chunk) => {
      stdout += chunk.toString()
    })
    proc.stderr.on('data', (chunk) => {
      const s = chunk.toString()
      stderr += s
      process.stderr.write(s)
    })

    proc.on('close', (code, signal) => {
      activeRunProc = null
      let parsed = null
      for (const line of stdout.split('\n').reverse()) {
        const trimmed = line.trim()
        if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
          try {
            parsed = JSON.parse(trimmed)
            break
          } catch {}
        }
      }
      resolvePromise({ code, signal, parsed, stdout, stderr })
    })
  })
}

async function runSingleTask(taskSpec, indexInQueue, queueTotal) {
  const maxAttempts = Math.max(1, DISCONNECT_RETRIES + 1)
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    if (shuttingDown) return

    const needProactiveRestart =
      !REUSE_SERVER && RESTART_EVERY > 0 && episodesSinceServerStart >= RESTART_EVERY
    console.log(
      `\n[eb-bench ${indexInQueue}/${queueTotal}] >>> ${taskSpec} (group=${GROUP}, attempt ${attempt}/${maxAttempts})`
    )

    state.results[taskSpec] = {
      ...(state.results[taskSpec] || {}),
      task: taskSpec,
      group: GROUP,
      status: 'running',
      attempt,
      updatedAt: new Date().toISOString(),
    }
    saveState(state)

    const t0 = Date.now()
    try {
      await ensureServerHealthy(needProactiveRestart || attempt > 1)
      const outcome = await runEbEpisodeOnce(taskSpec)
      episodesSinceServerStart++

      const parsed = outcome.parsed
      const evalObj = parsed?.evaluation || parsed?.result?.evaluation
      const evalRaw = evalObj?.raw || {}
      const wallSec = (Date.now() - t0) / 1000
      const runId = parsed?.runId || null
      const usd = typeof parsed?.usd === 'number' ? parsed.usd : null
      const steps = typeof evalRaw.steps === 'number' ? evalRaw.steps : null
      const maxSteps = typeof evalRaw.maxSteps === 'number' ? evalRaw.maxSteps : 15
      const validActions = typeof evalRaw.validActionCount === 'number' ? evalRaw.validActionCount : null
      const invalidActions = typeof evalRaw.invalidActionCount === 'number' ? evalRaw.invalidActionCount : null
      const taskVariation = evalRaw.taskVariation || null
      const instruction = evalRaw.instruction || parsed?.task || null
      const episodeId = parsed?.result?.episodeId || evalRaw.episodeId || null

      // Valid evaluation completed (episode established and scored)
      if (parsed && episodeId && evalObj && typeof evalObj.success === 'boolean') {
        const success = evalObj.success === true
        const score = typeof evalObj.score === 'number' ? evalObj.score : (success ? 1 : 0)
        const reason = success
          ? (evalObj.terminationReason || 'task_success')
          : (parsed?.result?.reason || evalObj.terminationReason || `exit_${outcome.code}`)

        if (!success && args['keep-only-pass'] && runId) {
          const failedDir = resolve(REPO_ROOT, 'runs', runId)
          if (existsSync(failedDir)) rmSync(failedDir, { recursive: true, force: true })
        }

        state.results[taskSpec] = {
          task: taskSpec,
          group: GROUP,
          taskVariation,
          instruction,
          status: success ? 'passed' : 'failed',
          score,
          success,
          steps,
          maxSteps,
          validActions,
          invalidActions,
          reason,
          wakes: parsed?.result?.wakes ?? null,
          wallSec: Math.round(wallSec * 10) / 10,
          usd,
          promptTokens: parsed?.promptTokens ?? null,
          completionTokens: parsed?.completionTokens ?? null,
          reasoningTokens: parsed?.reasoningTokens ?? null,
          cachedTokens: parsed?.cachedTokens ?? null,
          runId: (!success && args['keep-only-pass']) ? null : runId,
          attempts: attempt,
          updatedAt: new Date().toISOString(),
        }
        saveState(state)

        const s = summarizeState(state)
        const tag = success ? 'PASS' : 'FAIL'
        console.log(
          `[eb-bench] ${tag} ${taskSpec} (${taskVariation || '-'}) | steps=${steps ?? '?'}/${maxSteps} | wall=${wallSec.toFixed(1)}s | usd=${usd != null ? '$' + usd.toFixed(4) : '?'} | reason=${reason} | running=${s.passed}/${s.completed} (${((s.passed / s.completed) * 100).toFixed(1)}%)`
        )
        return
      }

      // Abnormal exit / transport disconnect without valid episode evaluation -> retryable
      const reason = parsed?.result?.reason || parsed?.error || `exit_${outcome.code}`
      console.log(
        `[eb-bench] DISCONNECT/ERROR ${taskSpec} (attempt ${attempt}/${maxAttempts}) | reason=${reason} | wall=${wallSec.toFixed(1)}s`
      )
      state.results[taskSpec] = {
        task: taskSpec,
        group: GROUP,
        taskVariation,
        status: 'error',
        score: 0,
        success: false,
        steps,
        reason: String(reason).slice(0, 240),
        wallSec: Math.round(wallSec * 10) / 10,
        usd,
        runId,
        attempts: attempt,
        updatedAt: new Date().toISOString(),
      }
      saveState(state)
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      console.error(`[eb-bench] DISCONNECT/ERROR ${taskSpec} (attempt ${attempt}/${maxAttempts}): ${msg}`)
      state.results[taskSpec] = {
        ...(state.results[taskSpec] || {}),
        task: taskSpec,
        group: GROUP,
        status: shuttingDown ? 'interrupted' : 'error',
        reason: msg.slice(0, 240),
        attempts: attempt,
        updatedAt: new Date().toISOString(),
      }
      saveState(state)
      if (shuttingDown) return
    }

    if (attempt < maxAttempts) {
      console.log(`[eb-bench] Reconnecting & retrying ${taskSpec} in 5s...`)
      await sleep(5000)
    }
  }
}

async function main() {
  const queue = TASK_LIST.filter((taskSpec) => {
    const prev = state.results[taskSpec]
    if (!prev) return true
    if (args.force) return true
    if (prev.status === 'passed') return false
    if (prev.status === 'failed' && !args['retry-failed'] && !args.tasks) return false
    return true
  })

  if (!queue.length) {
    console.log('[eb-bench] Nothing to run (all selected episodes already completed). Use --retry-failed or --force to re-run.')
    printScoreboard(state)
    return
  }

  console.log(
    `[eb-bench] Starting ${queue.length}/${TASK_LIST.length} episodes | set=${EVAL_SET} | group=${GROUP} | motionMode=${MOTION_MODE} | ebRegisters=${EB_REGISTERS} | multiview=${MULTIVIEW} | wallTime=${WALL_TIME_SEC}s | port=${PORT}`
  )
  console.log(`[eb-bench] Brain=${BRAIN_MODEL} | Cerebellum=${CEREBELLUM_MODEL} | restartEvery=${RESTART_EVERY}`)

  try {
    for (let i = 0; i < queue.length; i++) {
      if (shuttingDown) break
      await runSingleTask(queue[i], i + 1, queue.length)
    }
  } finally {
    stopManagedServer()
  }

  printScoreboard(state)
}

main().catch((err) => {
  cleanupAll()
  console.error('[eb-bench] Fatal:', err)
  process.exit(1)
})
