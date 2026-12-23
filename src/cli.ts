import { parseArgs } from 'node:util'
import { setTimeout as sleep } from 'node:timers/promises'
import { runBenchCli } from './bench.ts'
import { config } from './config.ts'
import { DashboardServer } from './dashboard.ts'
import { MockDesktopEnv, OSWorldEnv } from './env.ts'
import { OpenRouter, type Model } from './llm.ts'
import { mode1 } from './mode1-agent.ts'
import { mode2 } from './mode2-agent.ts'
import { RuaAgent } from './rua-agent.ts'
import { createMockRuaRunner, runRuaAblation, type AblationVariant } from './rua-bench.ts'
import { ManiSkillRobotEnv, MockRobotEnv } from './robot-env.ts'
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

function mockRuaBrainModel(): Model {
  let turn = 0
  return {
    async chat() {
      turn++
      if (turn === 1) {
        const kinds = ['ALIGN', 'GRASP', 'TRANSPORT']
        const goals = kinds.map((kind, index) => ({
          goalId: 'mock-G' + (index + 1),
          kind,
          objective: 'Complete the ' + kind.toLowerCase() + ' stage safely.',
          visualAnchor: 'The task object and the robot gripper.',
          approachHint: 'any',
          constraints: { maxStepCm: 8, speedScale: 0.6, holdProfile: 'normal', keepLevel: true },
          successCriteria: 'The stage is visually complete.',
          abortConditions: ['The object becomes occluded.'],
          timeoutMs: 15000,
        }))
        return { content: JSON.stringify({ diagnosis: 'The mock environment is ready for a three-stage pick and place plan.', queue_op: 'REPLACE_ALL', request_recovery: false, goals }) }
      }
      return { content: JSON.stringify({ diagnosis: 'The goal queue is complete.', queue_op: 'TASK_DONE', request_recovery: false, goals: [] }) }
    },
    async chatStream(_messages, { onDelta }) {
      onDelta('done\n')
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
    tasks: { type: 'string' },
    seeds: { type: 'string' },
    config: { type: 'string' },
    only: { type: 'string' },
    'retry-failed': { type: 'boolean' },
    'retry-zero': { type: 'boolean' },
    'skip-website': { type: 'boolean' },
    'skip-gitlab': { type: 'boolean' },
    limit: { type: 'string' },
    'dry-run': { type: 'boolean' },
    'refresh-tasks': { type: 'boolean' },
    'opcode-only': { type: 'boolean' },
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

if (command === 'rua-bench') {
  if (!values.mock) throw Error('Use --mock for the offline Rua ablation runner.')
  const tasks = values.tasks
    ? values.tasks.split(',').map((task) => task.trim()).filter(Boolean)
    : values.task?.length
      ? values.task
      : ['PickCube-v1', 'StackCube-v1']
  const seedTokens = values.seeds === undefined
    ? undefined
    : values.seeds.split(',').map((seed) => seed.trim())
  if (seedTokens?.some((seed) => seed.length === 0)) throw Error('Provide comma-separated integer seeds without empty seed tokens.')
  const seeds = seedTokens ? seedTokens.map((seed) => Number(seed)) : [1, 2, 3]
  if (!tasks.length) throw Error('Provide at least one task with --tasks.')
  if (!seeds.length || seeds.some((seed) => !Number.isSafeInteger(seed))) {
    throw Error('Provide comma-separated integer seeds with --seeds.')
  }
  const variants: AblationVariant[] = [
    { name: 'single-brain', architecture: 'single_brain', clockMode: 'paused', observationMode: 'obs_and_opcode', protocol: 'standard' },
    { name: 'dual-brain-no-reflex', architecture: 'dual_brain_no_reflex', clockMode: 'paused', observationMode: 'obs_and_opcode', protocol: 'standard' },
    { name: 'dual-brain-basic-reflex', architecture: 'dual_brain_basic_reflex', clockMode: 'paused', observationMode: 'obs_and_opcode', protocol: 'standard' },
    { name: 'dual-brain-full-reflex', architecture: 'dual_brain_full_reflex', clockMode: 'paused', observationMode: 'obs_and_opcode', protocol: 'standard' },
    { name: 'dual-brain-full-reflex-opcode-only', architecture: 'dual_brain_full_reflex', opcodeOnly: true, clockMode: 'paused', observationMode: 'opcode_only', protocol: 'custom' },
  ]
  const summary = await runRuaAblation({ tasks, seeds, variants }, createMockRuaRunner())
  console.log(JSON.stringify(summary))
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

if (command === 'rua') {
  const environmentTask = values.task?.[0] ?? config.maniskillTask
  const prompt = words.join(' ') || 'Pick up the object and place it in the target area.'
  if (!values.mock && !config.key) throw Error('Set LLM_API_KEY or use --mock')
  let dashboard: DashboardServer | undefined
  if (values.ui) {
    dashboard = new DashboardServer({ port })
    const { url } = await dashboard.start()
    console.log('Dashboard: ' + url)
  }
  const env = values.mock ? new MockRobotEnv() : new ManiSkillRobotEnv()
  const trace = new Trace('rua', prompt, dashboard ? (event) => dashboard?.publish(event) : undefined)
  const agent = new RuaAgent({
    env,
    brainModel: values.mock ? mockRuaBrainModel() : new OpenRouter(config.brain),
    cerebellumModel: values.mock ? mockRuaBrainModel() : new OpenRouter(config.cerebellum),
    trace,
    opcodeOnly: values['opcode-only'],
  })
  try {
    const result = await agent.run(prompt, environmentTask)
    const summary = {
      runId: trace.id,
      task: prompt,
      environmentTask,
      result,
      ...(result.evaluation && { evaluation: result.evaluation }),
      ...trace.summary(),
    }
    trace.event('summary', summary)
    console.log(JSON.stringify(summary))
    if (result.status === 'failed') process.exitCode = 1
  } catch (error) {
    const failure = { runId: trace.id, task: prompt, environmentTask, error: String(error), ...trace.summary() }
    trace.event('error', failure)
    console.error(JSON.stringify(failure))
    process.exitCode = 1
  } finally {
    await env.close()
    if (dashboard) await dashboard.close()
  }
  process.exit(process.exitCode ?? 0)
}

const tasks = values.task ?? []
if (words.length) tasks.push(words.join(' '))
if (!tasks.length && values.mock) tasks.push('Move the cursor to 250,300')
if (!['mode1', 'mode2', 'compare'].includes(command) || !tasks.length) {
  console.error(
    'Usage: npm start -- mode1|mode2|compare [--mock] [--ui] [--port 3456] --task "..." [--task "..."]\n' +
      '       npm start -- dashboard [--port 3456]\n' +
      '       npm start -- rua [--mock] [--ui] [--task PickCube-v1] [--opcode-only] [prompt]\n' +
      '       npm start -- rua-bench --mock [--tasks PickCube-v1,StackCube-v1] [--seeds 1,2,3]\n' +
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
