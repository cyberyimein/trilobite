import { parseArgs } from 'node:util'
import { setTimeout as sleep } from 'node:timers/promises'
import { runBenchCli } from './bench.ts'
import { config } from './config.ts'
import { DashboardServer } from './dashboard.ts'
import { MockDesktopEnv, OSWorldEnv } from './env.ts'
import { OpenRouter, type Model } from './llm.ts'
import { mode1 } from './mode1-agent.ts'
import { mode2 } from './mode2-agent.ts'
import { Trace } from './trace.ts'

function mockModel(): Model {
  let turn = 0
  return {
    async chat() {
      const first = turn++ === 0
      return {
        tool_calls: [
          {
            id: String(turn),
            type: 'function',
            function: { name: first ? 'move' : 'finish', arguments: first ? '{"x":250,"y":300}' : '{}' },
          },
        ],
      }
    },
    async chatStream(_messages, { signal, onDelta }) {
      if (turn++ === 0) {
        onDelta('move 250,300\n')
        await sleep(40, undefined, { signal })
        onDelta('sync\n')
      } else onDelta('done\n')
      return {}
    },
  }
}

function parsePort(raw?: string): number | undefined {
  if (raw === undefined) return undefined
  const value = Number(raw)
  if (!Number.isSafeInteger(value) || value < 0 || value > 65535) throw Error('Invalid --port')
  return value
}

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    mock: { type: 'boolean' },
    ui: { type: 'boolean' },
    port: { type: 'string' },
    task: { type: 'string', multiple: true },
    config: { type: 'string' },
    only: { type: 'string' },
    'retry-failed': { type: 'boolean' },
    'retry-zero': { type: 'boolean' },
    'skip-website': { type: 'boolean' },
    'skip-gitlab': { type: 'boolean' },
    limit: { type: 'string' },
    'dry-run': { type: 'boolean' },
    'refresh-tasks': { type: 'boolean' },
  },
})
const [command, ...words] = positionals
const port = parsePort(values.port)

if (command === 'bench') {
  const sub = words[0] || 'status'
  const only = values.only
    ? values.only
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    : undefined
  const limit = values.limit !== undefined ? Number(values.limit) : undefined
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) {
    throw Error('Invalid --limit')
  }
  await runBenchCli(sub, {
    configPath: values.config,
    only,
    retryFailed: values['retry-failed'],
    retryZero: values['retry-zero'],
    skipWebsite: values['skip-website'],
    skipGitlab: values['skip-gitlab'],
    limit,
    dryRun: values['dry-run'],
    refreshTasks: values['refresh-tasks'],
  })
  process.exit(0)
}

if (command === 'dashboard') {
  const dashboard = new DashboardServer({ port })
  const { url } = await dashboard.start()
  console.log('Dashboard: ' + url)
  await new Promise<void>((resolve) => {
    const shutdown = () => {
      process.off('SIGINT', shutdown)
      process.off('SIGTERM', shutdown)
      resolve()
    }
    process.on('SIGINT', shutdown)
    process.on('SIGTERM', shutdown)
  })
  await dashboard.close()
  process.exit(0)
}

const tasks = values.task ?? []
if (words.length) tasks.push(words.join(' '))
if (!tasks.length && values.mock) tasks.push('Move the cursor to 250,300')
if (!['mode1', 'mode2', 'compare'].includes(command) || !tasks.length) {
  console.error(
    'Usage: npm start -- mode1|mode2|compare [--mock] [--ui] [--port 3456] --task "..." [--task "..."]\n' +
      '       npm start -- dashboard [--port 3456]\n' +
      '       npm start -- bench run|status|reset [--config bench.config.json] [--only task_001,task_010] [--retry-failed] [--retry-zero] [--skip-website] [--skip-gitlab] [--limit N] [--dry-run]',
  )
  process.exit(1)
}
if (!values.mock && !config.key) throw Error('Set LLM_API_KEY or use --mock')

let dashboard: DashboardServer | undefined
if (values.ui) {
  dashboard = new DashboardServer({ port })
  const { url } = await dashboard.start()
  console.log('Dashboard: ' + url)
}

try {
  for (const task of tasks) {
    for (const mode of command === 'compare' ? ['mode1', 'mode2'] : [command]) {
      const env = values.mock ? new MockDesktopEnv() : new OSWorldEnv()
      const model = values.mock ? mockModel() : new OpenRouter()
      const trace = new Trace(mode, task, dashboard ? (ev) => dashboard.publish(ev) : undefined)
      try {
        const result = await (mode === 'mode1' ? mode1 : mode2)(task, env, model, trace)
        const metrics = trace.summary()
        const evaluation = await env.evaluate(AbortSignal.timeout(10000))
        const summary = { runId: trace.id, mode, task, result, evaluation, ...metrics }
        trace.event('summary', summary)
        console.log(JSON.stringify(summary))
      } catch (error) {
        const failure = { runId: trace.id, mode, task, error: String(error), ...trace.summary() }
        trace.event('error', failure)
        console.error(JSON.stringify(failure))
        process.exitCode = 1
      }
    }
  }
} finally {
  if (dashboard) await dashboard.close()
}
