#!/usr/bin/env node
/**
 * Resumable Official EmbodiedBench (EB-Manipulation) Single-Model ManipPlanner Baseline Runner.
 *
 * Runs upstream EmbodiedBench `ManipPlanner` + `EBManEnv` verbatim on WinPC WSL2
 * (via scripts/eb-official-worker.py) for an apples-to-apples comparison against RUA.
 *
 * - Persists per-episode progress to benchmarks/eb-official-<set>-<suffix>-state.json
 * - Generates a live Markdown summary report alongside the JSON state file
 * - Passes API key via stdin JSON to WSL2 (never written to disk or visible in process args)
 * - Proactively restarts CoppeliaSim between chunks (default: 12 episodes/chunk)
 */

import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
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

const DEFAULT_SSH_HOST = process.env.BENCH_SSH_HOST || 'winpc'
const DEFAULT_WSL_DISTRO = process.env.BENCH_WSL_DISTRO || 'Ubuntu-20.04'
const REMOTE_WORKER_PATH = '/home/ubuntu/rua_eb_server/eb_official_worker.py'
const REMOTE_LAUNCHER_PATH = '/home/ubuntu/rua_eb_server/run_official_worker.sh'

function printHelp() {
  console.log(`
Usage:
  node scripts/run-eb-official-baseline.mjs [options]

Options:
  --set <name>               Eval subset: base|common_sense|complex|spatial|visual (default: base)
  --indices <spec>           Index range/list, e.g. "12-35" or "12,24" (default: 12-35)
  --model <name>             Model name (default: LLM_MODEL from .env)
  --n-shots <int>            Official in-context examples per variation (default: 10; 0 for zero-shot)
  --multiview                Enable official multiview (front_rgb + wrist_rgb)
  --reasoning-effort <lvl>   Optional OpenRouter reasoning effort (e.g. medium, high, xhigh; default: model default)
  --chunk-size <int>         Episodes per CoppeliaSim process restart (default: 12)
  --env-file <path>          Load env vars from file (auto-checks .env and ../robotuse/.env)
  --retry-failed             Re-run episodes previously marked failed/error
  --force                    Re-run even episodes already marked passed
  --state <path>             Custom state JSON path
  --report <path>            Custom Markdown report path
  --status                   Print current scoreboard and exit
  --help                     Show this help
`.trim())
}

const { values: args } = parseArgs({
  options: {
    set: { type: 'string' },
    indices: { type: 'string' },
    model: { type: 'string' },
    'n-shots': { type: 'string' },
    multiview: { type: 'boolean', default: false },
    'reasoning-effort': { type: 'string' },
    'chunk-size': { type: 'string' },
    'env-file': { type: 'string' },
    'ssh-host': { type: 'string' },
    'wsl-distro': { type: 'string' },
    'retry-failed': { type: 'boolean', default: false },
    force: { type: 'boolean', default: false },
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

function parseIndices(spec, maxCount) {
  const seen = new Set()
  const out = []
  for (const token of spec.split(',').map((s) => s.trim()).filter(Boolean)) {
    const rangeMatch = token.match(/^(\d+)-(\d+)$/)
    if (rangeMatch) {
      const start = Number(rangeMatch[1])
      const end = Number(rangeMatch[2])
      for (let i = start; i <= end; i++) {
        if (i < 0 || i >= maxCount) throw new Error(`Index ${i} out of range 0..${maxCount - 1}`)
        if (!seen.has(i)) {
          seen.add(i)
          out.push(i)
        }
      }
    } else {
      const idx = Number(token)
      if (!Number.isInteger(idx) || idx < 0 || idx >= maxCount) {
        throw new Error(`Invalid index '${token}' (expected 0..${maxCount - 1})`)
      }
      if (!seen.has(idx)) {
        seen.add(idx)
        out.push(idx)
      }
    }
  }
  return out
}

const EVAL_SET = args.set || 'base'
if (!Object.prototype.hasOwnProperty.call(SUBSET_SIZES, EVAL_SET)) {
  throw new Error(`Invalid --set '${EVAL_SET}'.`)
}
const INDICES_SPEC = args.indices || '12-35'
const INDICES = parseIndices(INDICES_SPEC, SUBSET_SIZES[EVAL_SET])
const N_SHOTS = args['n-shots'] !== undefined ? Number(args['n-shots']) : 10
const MULTIVIEW = Boolean(args.multiview)
const REASONING_EFFORT = args['reasoning-effort'] || ''
const CHUNK_SIZE = args['chunk-size'] ? Number(args['chunk-size']) : 12
const SSH_HOST = args['ssh-host'] || DEFAULT_SSH_HOST
const WSL_DISTRO = args['wsl-distro'] || DEFAULT_WSL_DISTRO

const RUN_ENV = resolveEnvVars()
const MODEL_NAME = args.model || RUN_ENV.LLM_MODEL || 'openai/gpt-6-luna'
const API_KEY = RUN_ENV.LLM_API_KEY || RUN_ENV.OPENAI_API_KEY || ''
const BASE_URL = RUN_ENV.LLM_BASE_URL || RUN_ENV.OPENAI_BASE_URL || 'https://openrouter.ai/api/v1'

const SUFFIX =
  `${EVAL_SET}${INDICES_SPEC.replace(/[^0-9a-zA-Z-]/g, '_')}` +
  `-shot${N_SHOTS}` +
  (MULTIVIEW ? '-mv' : '') +
  (REASONING_EFFORT ? `-r_${REASONING_EFFORT}` : '')

const STATE_PATH = args.state
  ? resolve(args.state)
  : resolve(REPO_ROOT, 'benchmarks', `eb-official-${SUFFIX}-state.json`)
const REPORT_PATH = args.report
  ? resolve(args.report)
  : resolve(REPO_ROOT, 'benchmarks', `eb-official-${SUFFIX}-report.md`)

function loadState() {
  if (existsSync(STATE_PATH)) {
    const parsed = JSON.parse(readFileSync(STATE_PATH, 'utf8'))
    parsed.results = parsed.results || {}
    return parsed
  }
  return {
    version: 1,
    runner: 'official_eb_manip_planner',
    evalSet: EVAL_SET,
    indices: INDICES,
    modelName: MODEL_NAME,
    nShots: N_SHOTS,
    multiview: MULTIVIEW,
    reasoningEffort: REASONING_EFFORT || 'default',
    createdAt: new Date().toISOString(),
    results: {},
  }
}

function summarize(state) {
  const rows = INDICES.map((idx) => {
    const task = `${EVAL_SET}:${idx}`
    return state.results[task] || { task, episodeIndex: idx, status: 'pending' }
  })
  const completed = rows.filter((r) => r.status === 'passed' || r.status === 'failed')
  const passed = rows.filter((r) => r.status === 'passed')
  const failed = rows.filter((r) => r.status === 'failed')
  const errors = rows.filter((r) => r.status === 'error')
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
    rows,
    total: INDICES.length,
    completed: completed.length,
    passed: passed.length,
    failed: failed.length,
    errors: errors.length,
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

function writeReport(state) {
  const s = summarize(state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  const lines = [
    `# Official EmbodiedBench ManipPlanner Baseline — ${EVAL_SET} (${INDICES_SPEC})`,
    '',
    `- **Model**: \`${state.modelName}\` | **n_shots**: \`${state.nShots}\` | **multiview**: \`${state.multiview}\` | **reasoningEffort**: \`${state.reasoningEffort}\``,
    `- **Progress**: **${s.completed}/${s.total}** completed | **Pass**: **${s.passed}/${s.completed} (${rate}%)** | Fail: ${s.failed} | Error: ${s.errors}`,
    `- **Totals**: Wall=\`${(s.totalWallSec / 60).toFixed(1)} min\` | Avg Steps=\`${s.avgSteps.toFixed(2)}\` | Avg Planner Calls=\`${s.avgPlannerSteps.toFixed(2)}\` | Valid Actions=\`${s.validActions}/${s.validActions + s.invalidActions}\` | Format Errors=\`${s.formatErrors}\` | Cost=\`$${s.totalUsd.toFixed(4)}\``,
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
  const s = summarize(state)
  const rate = s.completed ? ((s.passed / s.completed) * 100).toFixed(1) : '0.0'
  console.log(`\n=== Official EB ManipPlanner (${MODEL_NAME} | n_shots=${N_SHOTS} | multiview=${MULTIVIEW}) ===`)
  console.log(`Progress: ${s.completed}/${s.total} | PASS: ${s.passed}/${s.completed} (${rate}%) | Fail: ${s.failed} | Error: ${s.errors}`)
  console.log(`Wall: ${(s.totalWallSec / 60).toFixed(1)}m | Avg Steps: ${s.avgSteps.toFixed(2)} | Avg Planner Calls: ${s.avgPlannerSteps.toFixed(2)} | Cost: $${s.totalUsd.toFixed(4)}`)
  for (const [v, st] of Object.entries(s.byVariation)) {
    console.log(`  - ${v}: ${st.passed}/${st.total} (${((st.passed / st.total) * 100).toFixed(1)}%)`)
  }
  console.log(`State : ${STATE_PATH}`)
  console.log(`Report: ${REPORT_PATH}\n`)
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
    `exec xvfb-run -a python -u ${REMOTE_WORKER_PATH}`,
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

let activeProc = null
let shuttingDown = false

function cleanupRemote() {
  spawnSync(
    'ssh',
    [SSH_HOST, `wsl -d ${WSL_DISTRO} -u ubuntu -- pkill -f eb_official_worker.py`],
    { stdio: 'ignore' }
  )
}

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    if (shuttingDown) process.exit(130)
    shuttingDown = true
    console.log(`\n[eb-official] Caught ${sig}, stopping remote worker...`)
    if (activeProc) {
      try {
        activeProc.kill('SIGTERM')
      } catch {}
    }
    cleanupRemote()
    process.exit(130)
  })
}

function runChunk(chunkIndices, state) {
  return new Promise((resolvePromise, rejectPromise) => {
    const cfg = {
      api_key: API_KEY,
      base_url: BASE_URL,
      eval_set: EVAL_SET,
      indices: chunkIndices,
      model_name: MODEL_NAME,
      resolution: 500,
      detection_box: 1,
      multiview: MULTIVIEW ? 1 : 0,
      n_shots: N_SHOTS,
      chat_history: 0,
      language_only: 0,
      multistep: 0,
      visual_icl: 0,
      reasoning_effort: REASONING_EFFORT || null,
      log_path: `/tmp/eb_official_${SUFFIX}`,
    }

    const proc = spawn(
      'ssh',
      [SSH_HOST, `wsl -d ${WSL_DISTRO} -u ubuntu -- ${REMOTE_LAUNCHER_PATH}`],
      { stdio: ['pipe', 'pipe', 'pipe'] }
    )
    activeProc = proc

    proc.stdin.write(JSON.stringify(cfg))
    proc.stdin.end()

    let buf = ''
    proc.stdout.on('data', (chunk) => {
      buf += chunk.toString('utf8')
      let nl
      while ((nl = buf.indexOf('\n')) !== -1) {
        const line = buf.slice(0, nl).trim()
        buf = buf.slice(nl + 1)
        if (line.startsWith('RESULT_JSON:')) {
          const rec = JSON.parse(line.slice('RESULT_JSON:'.length))
          state.results[rec.task] = rec
          saveState(state)
          const s = summarize(state)
          console.log(
            `[eb-official ${s.completed}/${s.total}] ${rec.task} (${rec.taskVariation || '-'}) => ${rec.status.toUpperCase()} ` +
              `steps=${rec.steps ?? '-'}/15 calls=${rec.plannerSteps ?? '-'} wall=${Math.round(rec.wallSec || 0)}s usd=$${Number(rec.usd || 0).toFixed(4)} ` +
              `| running=${s.passed}/${s.completed}`
          )
        }
      }
    })

    let stderrTail = ''
    proc.stderr.on('data', (chunk) => {
      stderrTail = (stderrTail + chunk.toString('utf8')).slice(-2000)
    })

    proc.on('close', (code) => {
      if (code !== 0) {
        console.error(`[eb-official] Chunk exited with code ${code}. Stderr tail:\n${stderrTail}`)
      }
      resolvePromise(code)
    })
    proc.on('error', rejectPromise)
  })
}

async function main() {
  const state = loadState()
  if (args.status) {
    printScoreboard(state)
    return
  }
  if (!API_KEY) {
    throw new Error('Missing LLM_API_KEY / OPENAI_API_KEY in environment or .env')
  }

  const queue = INDICES.filter((idx) => {
    const r = state.results[`${EVAL_SET}:${idx}`]
    if (!r) return true
    if (args.force) return true
    if (args['retry-failed'] && r.status !== 'passed') return true
    return r.status !== 'passed' && r.status !== 'failed'
  })

  if (!queue.length) {
    console.log('[eb-official] Nothing to run (all selected episodes already completed). Use --retry-failed or --force to re-run.')
    printScoreboard(state)
    return
  }

  console.log(
    `[eb-official] Uploading worker and starting ${queue.length}/${INDICES.length} episodes | ` +
      `set=${EVAL_SET} | model=${MODEL_NAME} | n_shots=${N_SHOTS} | multiview=${MULTIVIEW} | chunkSize=${CHUNK_SIZE}`
  )
  uploadWorker()

  for (let i = 0; i < queue.length; i += CHUNK_SIZE) {
    const chunk = queue.slice(i, i + CHUNK_SIZE)
    console.log(`[eb-official] Running chunk (${chunk.length} episodes): ${chunk.join(',')}`)
    await runChunk(chunk, state)
  }

  printScoreboard(state)
}

main().catch((err) => {
  console.error('[eb-official] Fatal error:', err)
  process.exit(1)
})
