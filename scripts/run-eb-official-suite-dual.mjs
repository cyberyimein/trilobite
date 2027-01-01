#!/usr/bin/env node
/**
 * Dual-Worker Sequential-Subset Official EmbodiedBench (Group B: ManipPlanner) Suite Runner.
 *
 * Control-group counterpart to scripts/run-eb-suite-dual.mjs:
 * - Framework : Official EmbodiedBench ManipPlanner (Group B, unmodified upstream ~/EmbodiedBench)
 * - Model     : deepseek/deepseek-v4.1-flash-1214
 * - Seed      : 3407 (passed as OpenAI/OpenRouter `seed: 3407`)
 * - n_shots   : 10 (official paper default: loads 2..8 in-context demos per variation;
 *               0-shot is NOT used because official system prompt omits top-down Euler convention)
 * - Multiview : true (official front_rgb + wrist_rgb, matching RUA dual-view sweep)
 * - MaxSteps  : 15 (official EBManEnv default)
 * - Workers   : 2 parallel workers on WinPC WSL2 pulling episodes one-by-one from the active subset
 * - Behavior  : Automatically picks the FIRST unfinished subset in order:
 *                 base -> spatial -> common_sense -> complex -> visual
 *               Runs ONLY that subset to completion, stops both WinPC workers, and exits.
 *               Re-running the script resumes interrupted/error episodes in the current subset,
 *               or advances to the next subset once the current one is 100% done.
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
const DEFAULT_N_SHOTS = 10
const DEFAULT_WORKERS = 2
const DEFAULT_RESTART_EVERY = 16
const DEFAULT_EPISODE_TIMEOUT_SEC = 360
const DEFAULT_SSH_HOST = process.env.BENCH_SSH_HOST || 'winpc'
const DEFAULT_WSL_DISTRO = process.env.BENCH_WSL_DISTRO || 'Ubuntu-20.04'
const REMOTE_WORKER_PATH = '/home/ubuntu/rua_eb_server/eb_official_worker.py'
const REMOTE_LAUNCHER_PATH = '/home/ubuntu/rua_eb_server/run_official_worker.sh'

function printHelp() {
  console.log(`
Usage:
  node scripts/run-eb-official-suite-dual.mjs [options]

Default behavior (no flags needed):
  Runs the NEXT unfinished EB-Manipulation subset (base -> spatial -> common_sense -> complex -> visual)
  using Official EmbodiedBench ManipPlanner (Group B), 2 parallel workers, n_shots=${DEFAULT_N_SHOTS},
  multiview=true, official 15-step limit, model=${DEFAULT_MODEL}, seed=${DEFAULT_SEED}.
  Stops automatically when that single subset finishes; run again to advance to the next subset.
  If interrupted (Ctrl+C / crash), simply re-run to resume all interrupted/pending/error episodes.

Options:
  --set <name>               Force a specific subset instead of auto-selecting next unfinished
  --subsets <a,b,...>        Override subset order (default: ${SUBSET_ORDER.join(',')})
  --model <name>             Model name (default: ${DEFAULT_MODEL})
  --seed <int>               OpenRouter seed (default: ${DEFAULT_SEED})
  --n-shots <int>            Official in-context examples per variation (default: ${DEFAULT_N_SHOTS}; NOTE: 0-shot fails on official prompt)
  --no-multiview             Disable official multiview (default: enabled)
  --reasoning-effort <lvl>   Optional OpenRouter reasoning effort (default: model default)
  --workers <int>            Number of parallel workers (default: ${DEFAULT_WORKERS})
  --restart-every <int>      Proactively restart each worker's CoppeliaSim every N episodes (default: ${DEFAULT_RESTART_EVERY})
  --wall-time <sec>          Per-episode timeout in seconds (default: ${DEFAULT_EPISODE_TIMEOUT_SEC})
  --tag <name>               Output file prefix tag (default: ds41f-B-shot10-mv-seed3407)
  --env-file <path>          Load env vars (LLM_API_KEY) from file (auto-checks .env and ../robotuse/.env)
  --retry-failed             Re-run previously failed episodes in the active subset
  --force                    Re-run all episodes (including passed) in the active subset
  --status                   Print overall 5-subset progress scoreboard and exit
  --help                     Show this help
`.trim())
}

const { values: args } = parseArgs({
  options: {
    set: { type: 'string' },
    subsets: { type: 'string' },
    model: { type: 'string' },
    seed: { type: 'string' },
    'n-shots': { type: 'string' },
    'no-multiview': { type: 'boolean', default: false },
    'reasoning-effort': { type: 'string' },
    workers: { type: 'string' },
    'restart-every': { type: 'string' },
    'wall-time': { type: 'string' },
    tag: { type: 'string' },
    'env-file': { type: 'string' },
    'ssh-host': { type: 'string' },
    'wsl-distro': { type: 'string' },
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

const MODEL = args.model || DEFAULT_MODEL
const SEED = args.seed !== undefined ? Number(args.seed) : DEFAULT_SEED
if (!Number.isSafeInteger(SEED) || SEED < 0) throw new Error(`Invalid --seed '${args.seed}'`)
const N_SHOTS = args['n-shots'] !== undefined ? Number(args['n-shots']) : DEFAULT_N_SHOTS
if (!Number.isInteger(N_SHOTS) || N_SHOTS < 0) throw new Error(`Invalid --n-shots '${args['n-shots']}'`)
const MULTIVIEW = !args['no-multiview']
const REASONING_EFFORT = args['reasoning-effort'] || ''
const WORKERS = args.workers ? Number(args.workers) : DEFAULT_WORKERS
if (!Number.isInteger(WORKERS) || WORKERS < 1 || WORKERS > 4) {
  throw new Error(`Invalid --workers '${args.workers}' (expected 1..4)`)
}
const RESTART_EVERY = args['restart-every'] !== undefined ? Number(args['restart-every']) : DEFAULT_RESTART_EVERY
const EPISODE_TIMEOUT_SEC = args['wall-time'] ? Number(args['wall-time']) : DEFAULT_EPISODE_TIMEOUT_SEC
const SSH_HOST = args['ssh-host'] || DEFAULT_SSH_HOST
const WSL_DISTRO = args['wsl-distro'] || DEFAULT_WSL_DISTRO

const ACTIVE_SUBSETS = args.subsets
  ? args.subsets.split(',').map((s) => s.trim()).filter(Boolean)
  : SUBSET_ORDER
for (const s of ACTIVE_SUBSETS) {
  if (!Object.prototype.hasOwnProperty.call(SUBSET_SIZES, s)) {
    throw new Error(`Unknown subset '${s}'. Valid: ${SUBSET_ORDER.join(', ')}`)
  }
}

const MODEL_SHORT = MODEL === DEFAULT_MODEL ? 'ds41f' : MODEL.split('/').pop().replace(/[^a-zA-Z0-9._-]/g, '_')
const TAG =
  args.tag ||
  `${MODEL_SHORT}-B-shot${N_SHOTS}${MULTIVIEW ? '-mv' : ''}${REASONING_EFFORT ? `-r_${REASONING_EFFORT}` : ''}-seed${SEED}`

const RUN_ENV = resolveEnvVars()
const API_KEY = RUN_ENV.LLM_API_KEY || RUN_ENV.OPENAI_API_KEY || ''
const BASE_URL = RUN_ENV.LLM_BASE_URL || RUN_ENV.OPENAI_BASE_URL || 'https://openrouter.ai/api/v1'

function subsetStatePath(subset) {
  return resolve(REPO_ROOT, 'benchmarks', `eb-official-suite-${TAG}-${subset}-state.json`)
}

function subsetReportPath(subset) {
  return resolve(REPO_ROOT, 'benchmarks', `eb-official-suite-${TAG}-${subset}-report.md`)
}

function suiteSummaryPath() {
  return resolve(REPO_ROOT, 'benchmarks', `eb-official-suite-${TAG}-summary.md`)
}

function indicesForSubset(subset) {
  return Array.from({ length: SUBSET_SIZES[subset] }, (_, i) => i)
}

function loadSubsetState(subset) {
  const path = subsetStatePath(subset)
  if (existsSync(path)) {
    const parsed = JSON.parse(readFileSync(path, 'utf8'))
    parsed.results = parsed.results || {}
    return parsed
  }
  return {
    version: 1,
    tag: TAG,
    runner: 'official_eb_manip_planner',
    group: 'B',
    evalSet: subset,
    totalTasks: SUBSET_SIZES[subset],
    modelName: MODEL,
    nShots: N_SHOTS,
    multiview: MULTIVIEW,
    reasoningEffort: REASONING_EFFORT || 'default',
    maxSteps: 15,
    seed: SEED,
    createdAt: new Date().toISOString(),
    results: {},
  }
}

function summarizeSubset(subset, state) {
  const indices = indicesForSubset(subset)
  const rows = indices.map((idx) => {
    const task = `${subset}:${idx}`
    return state.results[task] || { task, episodeIndex: idx, status: 'pending' }
  })
  const completed = rows.filter((r) => r.status === 'passed' || r.status === 'failed')
  const passed = rows.filter((r) => r.status === 'passed')
  const failed = rows.filter((r) => r.status === 'failed')
  const remaining = rows.filter((r) => r.status !== 'passed' && r.status !== 'failed')
  const totalWallSec = completed.reduce((s, r) => s + (Number(r.wallSec) || 0), 0)
  const totalUsd = completed.reduce((s, r) => s + (Number(r.usd) || 0), 0)
  const totalSteps = completed.reduce((s, r) => s + (Number(r.steps) || 0), 0)
  const totalPlannerSteps = completed.reduce((s, r) => s + (Number(r.plannerSteps) || 0), 0)
  const validActions = completed.reduce((s, r) => s + (Number(r.validActions) || 0), 0)
  const invalidActions = completed.reduce((s, r) => s + (Number(r.invalidActions) || 0), 0)
  const formatErrors = completed.reduce((s, r) => s + (Number(r.plannerOutputError) > 0 ? 1 : 0), 0)
  const byVariation = {}
  for (const r of completed) {
    const v = r.taskVariation || 'unknown'
    if (!byVariation[v]) byVariation[v] = { total: 0, passed: 0, steps: 0, plannerSteps: 0, usd: 0 }
    byVariation[v].total += 1
    if (r.status === 'passed') byVariation[v].passed += 1
    byVariation[v].steps += Number(r.steps) || 0
    byVariation[v].plannerSteps += Number(r.plannerSteps) || 0
    byVariation[v].usd += Number(r.usd) || 0
  }
  return {
    subset,
    rows,
    total: indices.length,
    completed: completed.length,
    passed: passed.length,
    failed: failed.length,
    remaining: remaining.length,
    done: remaining.length === 0,
    totalWallSec,
    totalUsd,
    avgSteps: completed.length ? totalSteps / completed.length : 0,
    avgPlannerSteps: completed.length ? totalPlannerSteps / completed.length : 0,
    validActions,
    invalidActions,
    formatErrors,
    byVariation,
  }
}

function writeSubsetReport(subset, state) {
  const s = summarizeSubset(subset, state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  const lines = [
    `# Official EB ManipPlanner (Group B) Suite Report — \`${subset}\` (${TAG})`,
    '',
    `- **Model**: \`${state.modelName}\` | **Group**: \`B (Official ManipPlanner)\` | **n_shots**: \`${state.nShots}\` | **Multiview**: \`${state.multiview}\` | **MaxSteps**: \`15\` | **Seed**: \`${state.seed}\` | **Reasoning**: \`${state.reasoningEffort}\``,
    `- **Progress**: **${s.completed}/${s.total}** completed (${s.remaining} remaining) | **Pass**: **${s.passed}/${s.completed} (${rate}%)** | Fail: ${s.failed}`,
    `- **Totals**: Sum Episode Wall=\`${(s.totalWallSec / 60).toFixed(1)} min\` | Avg Steps=\`${s.avgSteps.toFixed(2)}\` | Avg Planner Calls=\`${s.avgPlannerSteps.toFixed(2)}\` | Valid Actions=\`${s.validActions}/${s.validActions + s.invalidActions}\` | Format Errors=\`${s.formatErrors}\` | Cost=\`$${s.totalUsd.toFixed(4)}\``,
    `- **Updated At**: ${state.updatedAt || new Date().toISOString()}`,
    '',
    '## Per-Variation Breakdown',
    '| Variation | Passed | Rate | Avg Steps | Avg Planner Calls | Total USD |',
    '|---|---:|---:|---:|---:|---:|',
  ]
  for (const [v, st] of Object.entries(s.byVariation)) {
    lines.push(
      `| ${v} | ${st.passed}/${st.total} | ${((st.passed / st.total) * 100).toFixed(1)}% | ${(st.steps / st.total).toFixed(2)} | ${(st.plannerSteps / st.total).toFixed(2)} | $${st.usd.toFixed(4)} |`
    )
  }
  lines.push(
    '',
    '## Episode Details',
    '| Task | Variation | Status | Score | Steps | Planner Calls | Valid/Inv | Wall | USD | Reason |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|---|',
  )
  for (const r of s.rows) {
    lines.push(
      `| \`${r.task}\` | ${r.taskVariation || '-'} | ${r.status} | ${r.score ?? '-'} | ${r.steps ?? '-'}/15 | ${r.plannerSteps ?? '-'} | ${r.validActions ?? '-'}/${r.invalidActions ?? '-'} | ${r.wallSec != null ? `${Math.round(r.wallSec)}s` : '-'} | ${r.usd != null ? `$${Number(r.usd).toFixed(4)}` : '-'} | ${r.reason || '-'} |`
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
    `# Official EB ManipPlanner (Group B) Full Suite Summary (${TAG})`,
    '',
    `- **Model**: \`${MODEL}\` | **Group**: \`B (Official ManipPlanner)\` | **n_shots**: \`${N_SHOTS}\` | **Multiview**: \`${MULTIVIEW}\` | **Seed**: \`${SEED}\` | **MaxSteps**: \`15\``,
    `- **Overall**: **${totCompleted}/${totTotal}** completed | **Pass**: **${totPassed}/${totCompleted} (${rate}%)** | Sum Wall=\`${(totWall / 60).toFixed(1)} min\` | Cost=\`$${totUsd.toFixed(4)}\``,
    `- **Updated At**: ${new Date().toISOString()}`,
    '',
    '| Subset | Progress | Passed | Rate | Avg Steps | Avg Planner Calls | Cost | Status |',
    '|---|---:|---:|---:|---:|---:|---:|---|',
  ]
  for (const s of summaries) {
    const r = s.completed ? `${((s.passed / s.completed) * 100).toFixed(1)}%` : '—'
    const st = s.done ? 'DONE' : s.completed > 0 ? 'IN_PROGRESS' : 'PENDING'
    lines.push(
      `| \`${s.subset}\` | ${s.completed}/${s.total} | ${s.passed} | ${r} | ${s.avgSteps.toFixed(2)} | ${s.avgPlannerSteps.toFixed(2)} | $${s.totalUsd.toFixed(4)} | ${st} |`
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
  console.log(`\n=== Official EB ManipPlanner Suite (Group B · ${TAG}) ===`)
  console.log(`Model: ${MODEL} | n_shots: ${N_SHOTS} | Multiview: ${MULTIVIEW} | Seed: ${SEED}`)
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

function uploadWorker() {
  const localWorker = resolve(REPO_ROOT, 'scripts', 'eb-official-worker.py')
  const content = readFileSync(localWorker)
  const res = spawnSync(
    'ssh',
    [SSH_HOST, `wsl -d ${WSL_DISTRO} -u ubuntu -- tee ${REMOTE_WORKER_PATH}`],
    { input: content, encoding: 'utf8', stdio: ['pipe', 'ignore', 'pipe'] }
  )
  if (res.status !== 0) {
    throw new Error(`Failed to upload worker to WinPC WSL2: ${res.stderr}`)
  }
  const launcher = [
    '#!/usr/bin/env bash',
    'set -euo pipefail',
    'source "$HOME/EmbodiedBench/activate_eb_man.sh"',
    'cd "$HOME/EmbodiedBench"',
    `exec xvfb-run -a python -u ${REMOTE_WORKER_PATH} "$@"`,
    '',
  ].join('\n')
  const res2 = spawnSync(
    'ssh',
    [SSH_HOST, `wsl -d ${WSL_DISTRO} -u ubuntu -- tee ${REMOTE_LAUNCHER_PATH}`],
    { input: launcher, encoding: 'utf8', stdio: ['pipe', 'ignore', 'pipe'] }
  )
  if (res2.status !== 0) {
    throw new Error(`Failed to upload launcher to WinPC WSL2: ${res2.stderr}`)
  }
  const res3 = spawnSync(
    'ssh',
    [SSH_HOST, `wsl -d ${WSL_DISTRO} -u ubuntu -- chmod +x ${REMOTE_LAUNCHER_PATH} ${REMOTE_WORKER_PATH}`],
    { encoding: 'utf8' }
  )
  if (res3.status !== 0) {
    throw new Error(`Failed to chmod remote launcher: ${res3.stderr}`)
  }
}

class OfficialWorkerSlot {
  constructor(workerId, subset) {
    this.workerId = workerId
    this.subset = subset
    this.workerTag = `off_${TAG}_w${workerId}`.replace(/[^a-zA-Z0-9_-]/g, '_')
    this.proc = null
    this.ready = false
    this.episodesSinceStart = 0
    this.currentTask = null
    this.buf = ''
    this.stderrTail = ''
    this.pendingResolve = null
    this.pendingReject = null
    this.readyResolve = null
    this.readyReject = null
  }

  killRemote() {
    spawnSync(
      'ssh',
      [
        '-o', 'BatchMode=yes',
        '-o', 'ConnectTimeout=8',
        SSH_HOST,
        `wsl -d ${WSL_DISTRO} -u ubuntu -- pkill -f "eb_official_worker.py.*--worker-tag ${this.workerTag}" || true`,
      ],
      { stdio: 'ignore', timeout: 12_000 }
    )
  }

  stop() {
    if (this.proc && !this.proc.killed) {
      try {
        this.proc.stdin.write('QUIT\n')
        this.proc.stdin.end()
      } catch {}
      try {
        this.proc.kill('SIGTERM')
      } catch {}
    }
    this.proc = null
    this.ready = false
    this.killRemote()
  }

  async ensureStarted(forceRestart = false) {
    if (this.proc && this.ready && !forceRestart) return
    this.stop()
    await sleep(800)

    console.log(`[B-W${this.workerId}] ${forceRestart ? 'Restarting' : 'Starting'} official ManipPlanner worker (${this.subset})...`)
    const proc = spawn(
      'ssh',
      [
        '-o', 'BatchMode=yes',
        '-o', 'ServerAliveInterval=15',
        SSH_HOST,
        `wsl -d ${WSL_DISTRO} -u ubuntu -- ${REMOTE_LAUNCHER_PATH} --stream --worker-tag ${this.workerTag}`,
      ],
      { stdio: ['pipe', 'pipe', 'pipe'] }
    )
    this.proc = proc
    this.ready = false
    this.buf = ''
    this.stderrTail = ''

    const readyPromise = new Promise((res, rej) => {
      this.readyResolve = res
      this.readyReject = rej
    })

    proc.stdout.on('data', (chunk) => {
      this.buf += chunk.toString('utf8')
      let nl
      while ((nl = this.buf.indexOf('\n')) !== -1) {
        const line = this.buf.slice(0, nl).trim()
        this.buf = this.buf.slice(nl + 1)
        if (line === 'READY') {
          this.ready = true
          this.episodesSinceStart = 0
          if (this.readyResolve) {
            const r = this.readyResolve
            this.readyResolve = null
            this.readyReject = null
            r()
          }
        } else if (line.startsWith('RESULT_JSON:')) {
          const rec = JSON.parse(line.slice('RESULT_JSON:'.length))
          if (this.pendingResolve) {
            const r = this.pendingResolve
            this.pendingResolve = null
            this.pendingReject = null
            r(rec)
          }
        }
      }
    })

    proc.stderr.on('data', (chunk) => {
      this.stderrTail = (this.stderrTail + chunk.toString('utf8')).slice(-2500)
    })

    proc.on('close', (code) => {
      this.ready = false
      this.proc = null
      const err = new Error(`Worker B-W${this.workerId} exited (code=${code}): ${this.stderrTail.slice(-600)}`)
      if (this.readyReject) {
        const rej = this.readyReject
        this.readyResolve = null
        this.readyReject = null
        rej(err)
      }
      if (this.pendingReject) {
        const rej = this.pendingReject
        this.pendingResolve = null
        this.pendingReject = null
        rej(err)
      }
    })

    const initCfg = {
      api_key: API_KEY,
      base_url: BASE_URL,
      eval_set: this.subset,
      model_name: MODEL,
      resolution: 500,
      detection_box: 1,
      multiview: MULTIVIEW ? 1 : 0,
      n_shots: N_SHOTS,
      chat_history: 0,
      language_only: 0,
      multistep: 0,
      visual_icl: 0,
      reasoning_effort: REASONING_EFFORT || null,
      seed: SEED,
      log_path: `/tmp/${this.workerTag}_${this.subset}`,
      stream_mode: true,
    }
    proc.stdin.write(JSON.stringify(initCfg) + '\n')

    let timer
    try {
      await Promise.race([
        readyPromise,
        new Promise((_, rej) => {
          timer = setTimeout(() => rej(new Error(`Worker B-W${this.workerId} timed out waiting for READY`)), 90_000)
        }),
      ])
    } finally {
      clearTimeout(timer)
    }
    console.log(`[B-W${this.workerId}] Ready (CoppeliaSim + ManipPlanner online).`)
  }

  async runEpisode(idx) {
    const needRestart = RESTART_EVERY > 0 && this.episodesSinceStart >= RESTART_EVERY
    await this.ensureStarted(needRestart)
    const p = new Promise((res, rej) => {
      this.pendingResolve = res
      this.pendingReject = rej
    })
    this.proc.stdin.write(`NEXT_EP:${idx}\n`)
    let timer
    try {
      const rec = await Promise.race([
        p,
        new Promise((_, rej) => {
          timer = setTimeout(() => {
            this.stop()
            rej(new Error(`episode_timeout_${EPISODE_TIMEOUT_SEC}s`))
          }, EPISODE_TIMEOUT_SEC * 1000)
        }),
      ])
      this.episodesSinceStart += 1
      return rec
    } finally {
      clearTimeout(timer)
    }
  }
}

let shuttingDown = false
let activeSubset = null
let activeState = null
const workers = []

function handleShutdown(sig, exitCode) {
  if (shuttingDown) process.exit(exitCode)
  shuttingDown = true
  console.log(`\n[eb-official-suite] Caught ${sig} — stopping ${workers.length} workers and saving interrupted state...`)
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
    w.stop()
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
  if (worker.workerId > 1) {
    await sleep((worker.workerId - 1) * 8000)
  }
  if (shuttingDown) return

  await worker.ensureStarted(false)

  while (!shuttingDown) {
    const idx = queue.shift()
    if (idx === undefined) break
    const taskSpec = `${subset}:${idx}`
    worker.currentTask = taskSpec

    const prev = state.results[taskSpec]
    const attempts = (prev?.attempts || 0) + 1
    state.results[taskSpec] = {
      ...(prev || {}),
      task: taskSpec,
      episodeIndex: idx,
      status: 'in_progress',
      worker: worker.workerId,
      attempts,
      startedAt: new Date().toISOString(),
    }
    saveSubsetState(subset, state)

    console.log(`[B-W${worker.workerId}] START ${taskSpec} (queue left=${queue.length}/${totalInQueue})`)
    let rec = null
    for (let retry = 0; retry <= 1; retry++) {
      if (shuttingDown) break
      try {
        rec = await worker.runEpisode(idx)
        rec.worker = worker.workerId
        rec.attempts = attempts
        rec.updatedAt = new Date().toISOString()
        break
      } catch (err) {
        if (shuttingDown) break
        const isTimeout = /episode_timeout_/.test(err.message)
        if (!isTimeout && retry === 0) {
          console.warn(`[B-W${worker.workerId}] Worker crashed on ${taskSpec} (${err.message}); restarting once...`)
          await sleep(2000)
          continue
        }
        rec = {
          task: taskSpec,
          episodeIndex: idx,
          status: isTimeout ? 'failed' : 'error',
          score: 0,
          wallSec: isTimeout ? EPISODE_TIMEOUT_SEC : 0,
          usd: 0,
          reason: err.message,
          worker: worker.workerId,
          attempts,
          updatedAt: new Date().toISOString(),
        }
        break
      }
    }

    worker.currentTask = null
    if (shuttingDown) break
    if (rec) {
      state.results[taskSpec] = rec
      saveSubsetState(subset, state)
      const s = summarizeSubset(subset, state)
      console.log(
        `[B-W${worker.workerId}] DONE  ${taskSpec} (${rec.taskVariation || '-'}) => ${rec.status.toUpperCase()} ` +
          `steps=${rec.steps ?? '-'}/15 calls=${rec.plannerSteps ?? '-'} wall=${Math.round(rec.wallSec || 0)}s usd=$${Number(rec.usd || 0).toFixed(4)} ` +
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

  if (!API_KEY) {
    console.error('[eb-official-suite] Missing LLM_API_KEY / OPENAI_API_KEY in .env or ../robotuse/.env.')
    process.exit(1)
  }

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
    console.log('[eb-official-suite] All subsets are 100% completed!')
    printSuiteScoreboard()
    return
  }

  activeSubset = targetSubset
  activeState = loadSubsetState(targetSubset)
  const allIndices = indicesForSubset(targetSubset)
  const queue = allIndices.filter((idx) => {
    const r = activeState.results[`${targetSubset}:${idx}`]
    if (!r) return true
    if (args.force) return true
    if (args['retry-failed'] && r.status !== 'passed') return true
    return r.status !== 'passed' && r.status !== 'failed'
  })

  if (!queue.length) {
    console.log(`[eb-official-suite] Subset '${targetSubset}' is already 100% completed. Run without --set to advance.`)
    printSuiteScoreboard()
    return
  }

  const totalInQueue = queue.length
  const effectiveWorkers = Math.min(WORKERS, queue.length)

  console.log(
    `\n[eb-official-suite] Uploading worker and starting Group B (Official ManipPlanner) on '${targetSubset}' ` +
      `(${queue.length}/${allIndices.length} episodes, workers=${effectiveWorkers})`
  )
  console.log(
    `[eb-official-suite] Model=${MODEL} | n_shots=${N_SHOTS} | Multiview=${MULTIVIEW} | MaxSteps=15 | Seed=${SEED} | wallTime=${EPISODE_TIMEOUT_SEC}s\n`
  )
  uploadWorker()

  for (let i = 0; i < effectiveWorkers; i++) {
    workers.push(new OfficialWorkerSlot(i + 1, targetSubset))
  }

  try {
    await Promise.all(workers.map((w) => workerLoop(w, targetSubset, activeState, queue, totalInQueue)))
  } finally {
    for (const w of workers) {
      w.stop()
    }
  }

  const finalSum = summarizeSubset(targetSubset, activeState)
  printSuiteScoreboard()
  if (finalSum.done) {
    const nextIdx = ACTIVE_SUBSETS.indexOf(targetSubset) + 1
    const nextSubset = nextIdx > 0 && nextIdx < ACTIVE_SUBSETS.length ? ACTIVE_SUBSETS[nextIdx] : null
    console.log(
      `[eb-official-suite] Subset '${targetSubset}' FINISHED (${finalSum.passed}/${finalSum.total}) and stopped cleanly.` +
        (nextSubset ? ` Re-run the same command to start '${nextSubset}'.` : ' All subsets are now complete!')
    )
  } else {
    console.log(`[eb-official-suite] Subset '${targetSubset}' has ${finalSum.remaining} unfinished episode(s). Re-run to resume.`)
  }
}

main().catch((err) => {
  console.error('[eb-official-suite] Fatal error:', err)
  for (const w of workers) w.stop()
  process.exit(1)
})
