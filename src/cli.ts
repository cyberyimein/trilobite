import { parseArgs } from 'node:util'
import { config } from './config/config.ts'
import { DashboardServer, spawnDashboardChild, type DashboardChildHandle } from '../dashboard/server/index.ts'
import { OpenRouter, type Model } from './models/llm.ts'
import { RuaAgent } from './runtime/rua-agent.ts'
import { DualArmAgent, HttpDualArmEnvAdapter } from './runtime/dual-arm-coordinator.ts'
import { createMockRuaRunner, runRuaAblation, type AblationVariant } from './benchmark/rua-bench.ts'
import { ManiSkillRobotEnv, MockRobotEnv } from './transport/robot-env.ts'
import { Trace } from './observability/trace.ts'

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
        return {
          content: JSON.stringify({
            diagnosis: 'The mock environment is ready for a three-stage pick and place plan.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals,
          }),
        }
      }
      return {
        content: JSON.stringify({
          diagnosis: 'The goal queue is complete.',
          queue_op: 'TASK_DONE',
          request_recovery: false,
          goals: [],
        }),
      }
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

function printUsage() {
  console.error(
    'Usage:\n' +
      '  npm start -- rua [--mock] [--ui] [--port 3456] [--task PickCube-v1] [--opcode-only] [prompt]\n' +
      '  npm start -- rua-dual [--task TwoRobotStackCube-v1] [prompt]\n' +
      '  npm start -- rua-bench --mock [--tasks PickCube-v1,StackCube-v1] [--seeds 1,2,3]\n' +
      '  npm start -- dashboard [--port 3456]',
  )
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
    'opcode-only': { type: 'boolean' },
  },
})
const [command, ...words] = positionals
const port = parsePort(values.port)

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

if (command === 'rua-dual') {
  const environmentTask = values.task?.[0] ?? 'TwoRobotStackCube-v1'
  const prompt = words.join(' ') || 'Use the right arm to place the green cube on the target region, then use the left arm to stack the blue cube on top of the green cube.'
  if (!config.key) throw Error('Set LLM_API_KEY in .env')
  let dashboard: DashboardChildHandle | undefined
  if (values.ui) {
    dashboard = await spawnDashboardChild({ port })
    if (dashboard) console.log('Dashboard: ' + dashboard.url)
  }
  const trace = new Trace('rua', prompt)
  const env = new HttpDualArmEnvAdapter(config.maniskillUrl)
  const agent = new DualArmAgent({
    env,
    brainModel: new OpenRouter(config.brain),
    cerebellumModel: new OpenRouter(config.cerebellum),
    trace,
  })
  try {
    const result = await agent.run(prompt, 0)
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
    await dashboard?.close()
  }
  process.exit(process.exitCode ?? 0)
}

if (command === 'rua') {
  const environmentTask = values.task?.[0] ?? config.maniskillTask
  const prompt = words.join(' ') || 'Pick up the object and place it in the target area.'
  if (!values.mock && !config.key) throw Error('Set LLM_API_KEY or use --mock')
  let dashboard: DashboardChildHandle | undefined
  if (values.ui) {
    dashboard = await spawnDashboardChild({ port })
    if (dashboard) console.log('Dashboard: ' + dashboard.url)
  }
  const env = values.mock ? new MockRobotEnv() : new ManiSkillRobotEnv()
  const trace = new Trace('rua', prompt)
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

if (command) console.error('Unknown command: ' + command)
printUsage()
process.exit(1)
