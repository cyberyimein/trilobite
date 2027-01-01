import { parseArgs } from 'node:util'
import { config } from './config/config.ts'
import { DashboardServer, spawnDashboardChild, type DashboardChildHandle } from '../dashboard/server/index.ts'
import { OpenRouter, type Model } from './models/llm.ts'
import { RuaAgent } from './runtime/rua-agent.ts'
import { SingleAgent } from './runtime/single-agent.ts'
import { createMockRuaRunner, runRuaAblation, type AblationVariant } from './benchmark/rua-bench.ts'
import {
  createLiveEbEpisodeRunner,
  DEFAULT_EB_EXECUTION_POLICY,
  expandEbSets,
  parseEbGroups,
  parseEbInstanceList,
  resolveEbRunGroup,
  runEbBenchmark,
  type EbBackendKind,
} from './benchmark/eb-bench.ts'
import { ManiSkillRobotEnv, MockRobotEnv } from './transport/robot-env.ts'
import { EmbodiedBenchRobotEnv } from './transport/embodiedbench/index.ts'
import {
  createEbRuaAgent,
  DEFAULT_EB_MOTION_MODE,
  getEbPromptVersion,
  type EbMotionMode,
} from './embodiment/eb-harness.ts'
import { createEbSingleAgentAdapter } from './embodiment/eb-single-adapter.ts'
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
      '  npm start -- rua [--mock] [--ui] [--port 3456] [--task PickCube-v1] [--seed 42] [--opcode-only] [prompt]\n' +
      '  npm start -- eb [--url http://127.0.0.1:8100] [--task base:0] [--group C|D|E | --eb-derived --eb-estimated] [--ui] [--port 3456] [--opcode-only] [prompt]\n' +
      '  npm start -- eb-bench [--url http://127.0.0.1:8100] [--groups C,E] [--instances base:0,spatial:0 | --sets base,spatial --per-set 2] [--out artifacts/eb-bench] [--resume] [--save-frames] [--save-video] [--opcode-only]\n' +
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
    url: { type: 'string' },
    task: { type: 'string', multiple: true },
    tasks: { type: 'string' },
    seed: { type: 'string' },
    seeds: { type: 'string' },
    'opcode-only': { type: 'boolean' },
    agent: { type: 'string' },
    group: { type: 'string' },
    'eb-derived': { type: 'boolean' },
    'eb-estimated': { type: 'boolean' },
    'motion-mode': { type: 'string' },
    'eb-registers': { type: 'boolean' },
    multiview: { type: 'boolean' },
    groups: { type: 'string' },
    instances: { type: 'string' },
    sets: { type: 'string' },
    indices: { type: 'string' },
    'per-set': { type: 'string' },
    out: { type: 'string' },
    resume: { type: 'boolean' },
    'save-frames': { type: 'boolean' },
    'save-video': { type: 'boolean' },
    'timeout-sec': { type: 'string' },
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

if (command === 'rua') {
  const environmentTask = values.task?.[0] ?? config.maniskillTask
  const seed = values.seed === undefined ? undefined : Number(values.seed)
  if (values.seed !== undefined && (!/^\d+$/.test(values.seed) || seed! > 0xffffffff)) {
    throw Error('Use a seed from 0 to 4294967295 with --seed.')
  }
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
    seed,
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

if (command === 'eb-bench') {
  if (!config.key) throw Error('Set LLM_API_KEY in .env to run eb-bench.')
  const groups = parseEbGroups(values.groups)
  const instances = values.instances
    ? parseEbInstanceList(values.instances)
    : (() => {
        const sets = (values.sets ?? 'base,spatial').split(',').map((s) => s.trim()).filter(Boolean)
        const indices = values.indices
          ? values.indices.split(',').map((n) => Number(n.trim()))
          : Array.from({ length: Number(values['per-set'] ?? '2') }, (_, i) => i)
        return expandEbSets(sets, indices)
      })()
  const outDir = values.out ?? `artifacts/eb-bench-${new Date().toISOString().replace(/[:.]/g, '-')}`
  const timeoutSec = values['timeout-sec'] ? Number(values['timeout-sec']) : 240
  if (!Number.isFinite(timeoutSec) || timeoutSec < 10) throw Error('Invalid --timeout-sec')

  const baseUrl = values.url ?? process.env.EB_SERVER_URL ?? 'http://127.0.0.1:8100'
  const token = process.env.RUA_EB_TOKEN
  let backendKind: EbBackendKind = 'unknown'
  try {
    const probeEnv = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const health = await probeEnv.health()
    await probeEnv.close()
    if (health.backend === 'eb_manipulation' || health.backend === 'mock') {
      backendKind = health.backend
    }
  } catch {
    backendKind = 'unknown'
  }

  const rawMotionMode = (values['motion-mode'] ?? process.env.EB_MOTION_MODE ?? DEFAULT_EB_MOTION_MODE).trim().toLowerCase()
  if (rawMotionMode !== 'native' && rawMotionMode !== 'compact') {
    throw Error(`Invalid --motion-mode '${rawMotionMode}'. Expected 'native' or 'compact'.`)
  }
  const ebMotionMode: EbMotionMode = rawMotionMode
  const ebRegisters = values['eb-registers'] === true
  const multiview = values.multiview === true
  if (ebRegisters && ebMotionMode !== 'compact') {
    throw Error("Invalid options: --eb-registers requires --motion-mode compact (got 'native').")
  }

  const runner = createLiveEbEpisodeRunner({
    baseUrl,
    token,
    multiview,
    opcodeOnly: values['opcode-only'] === true,
    ebMotionMode,
    ebRegisters,
    timeoutMs: Math.round(timeoutSec * 1000),
    createBrainModel: () => new OpenRouter(config.brain),
    createCerebellumModel: () => new OpenRouter(config.cerebellum),
  })

  const summary = await runEbBenchmark(
    {
      groups,
      instances,
      outDir,
      resume: values.resume === true,
      saveFrames: values['save-frames'] === true,
      saveVideo: values['save-video'] === true,
      metadata: {
        backendKind,
        resolution: 500,
        detectionBox: true,
        multiview,
        maxSteps: 15,
        brainModel: config.brain.model,
        cerebellumModel: config.cerebellum.model,
        brainReasoningEffort: config.brain.reasoningEffort,
        cerebellumReasoningEffort: config.cerebellum.reasoningEffort,
        opcodeOnly: values['opcode-only'] === true,
        ebMotionMode,
        ebRegisters,
        timeoutMs: Math.round(timeoutSec * 1000),
        promptVersion: getEbPromptVersion(),
        executionPolicy: DEFAULT_EB_EXECUTION_POLICY,
      },
      onEpisodeDone: (rec, progress) => {
        console.error(
          `[eb-bench ${progress.completed}/${progress.total}] group=${rec.group} task=${rec.taskSpec} (${rec.taskVariation}) ` +
            `success=${rec.success} steps=${rec.steps}/${rec.maxSteps} cat=${rec.failureCategory} wall=${(rec.wallMs / 1000).toFixed(1)}s usd=$${rec.usd.toFixed(4)}`,
        )
      },
    },
    runner,
  )

  console.log(
    JSON.stringify({
      outDir,
      reportPath: `${outDir}/report.md`,
      summaryPath: `${outDir}/summary.json`,
      groups: summary.groups,
      pairedComparisons: summary.pairedComparisons,
    }),
  )
  process.exit(0)
}

if (command === 'eb') {
  const environmentTask = values.task?.[0] ?? 'base:0'
  const prompt = words.join(' ')
  const agentMode = (values.agent ?? 'rua').trim().toLowerCase()
  if (agentMode !== 'rua' && agentMode !== 'single') {
    throw Error(`Invalid --agent '${values.agent}'. Expected 'rua' or 'single'.`)
  }
  if (!config.key) throw Error('Set LLM_API_KEY in .env to run eb with live models.')
  let dashboard: DashboardChildHandle | undefined
  if (values.ui) {
    dashboard = await spawnDashboardChild({ port })
    if (dashboard) console.log('Dashboard: ' + dashboard.url)
  }
  const multiview = values.multiview === true

  if (agentMode === 'single') {
    if (values.group && values.group.trim().toUpperCase() !== 'C') {
      throw Error(`Invalid options: --agent single requires Group C (got --group '${values.group}').`)
    }
    if (values['eb-derived'] === true || values['eb-estimated'] === true) {
      throw Error('Invalid options: --agent single forbids --eb-derived and --eb-estimated (strict Group C only).')
    }
    if (values['motion-mode'] && values['motion-mode'].trim().toLowerCase() !== 'native') {
      throw Error(`Invalid options: --agent single requires --motion-mode native (got '${values['motion-mode']}').`)
    }
    if (values['eb-registers'] === true) {
      throw Error('Invalid options: --agent single forbids --eb-registers.')
    }
    const env = new EmbodiedBenchRobotEnv({
      baseUrl: values.url ?? process.env.EB_SERVER_URL ?? 'http://127.0.0.1:8100',
      token: process.env.RUA_EB_TOKEN,
      multiview,
      capabilityOptions: { allowDerived: false, allowEstimated: false, multiview },
      motionMode: 'native',
    })
    const trace = new Trace('eb', prompt || environmentTask)
    const adapter = createEbSingleAgentAdapter(env.capabilities)
    const singleAgent = new SingleAgent({
      env,
      model: new OpenRouter(config.brain),
      adapter,
      trace,
      timeoutMs: config.timeout,
    })
    try {
      const result = await singleAgent.run(prompt, environmentTask)
      const summary = {
        runId: trace.id,
        body: 'eb-manipulation',
        agent: 'single',
        ebGroup: 'C',
        ebMotionMode: 'native',
        ebRegisters: false,
        multiview,
        capabilities: { allowDerived: false, allowEstimated: false },
        task: prompt || ((env.latestObservation?.instruction) ?? environmentTask),
        environmentTask,
        toolCalls: result.toolCalls,
        localRejects: result.localRejects,
        envValidActions: result.envValidActions,
        envInvalidActions: result.envInvalidActions,
        ...(result.actualModel && { actualModel: result.actualModel }),
        ...(result.provider && { provider: result.provider }),
        result,
        ...(result.evaluation && { evaluation: result.evaluation }),
        auditLog: env.auditLog,
        ...trace.summary(),
      }
      trace.event('summary', summary)
      console.log(JSON.stringify(summary))
      if (result.status === 'failed') process.exitCode = 1
    } catch (error) {
      const failure = {
        runId: trace.id,
        body: 'eb-manipulation',
        agent: 'single',
        environmentTask,
        error: String(error),
        ...trace.summary(),
      }
      trace.event('error', failure)
      console.error(JSON.stringify(failure))
      process.exitCode = 1
    } finally {
      await env.close()
      if (dashboard) await dashboard.close()
    }
    process.exit(process.exitCode ?? 0)
  }

  const { ebGroup, allowDerived, allowEstimated } = resolveEbRunGroup({
    group: values.group,
    allowDerived: values['eb-derived'] === true,
    allowEstimated: values['eb-estimated'] === true,
  })
  const rawMotionMode = (values['motion-mode'] ?? process.env.EB_MOTION_MODE ?? DEFAULT_EB_MOTION_MODE).trim().toLowerCase()
  if (rawMotionMode !== 'native' && rawMotionMode !== 'compact') {
    throw Error(`Invalid --motion-mode '${rawMotionMode}'. Expected 'native' or 'compact'.`)
  }
  const ebMotionMode: EbMotionMode = rawMotionMode
  const ebRegisters = values['eb-registers'] === true
  if (ebRegisters && ebMotionMode !== 'compact') {
    throw Error("Invalid options: --eb-registers requires --motion-mode compact (got 'native').")
  }
  const env = new EmbodiedBenchRobotEnv({
    baseUrl: values.url ?? process.env.EB_SERVER_URL ?? 'http://127.0.0.1:8100',
    token: process.env.RUA_EB_TOKEN,
    multiview,
    capabilityOptions: { allowDerived, allowEstimated, multiview },
    motionMode: ebMotionMode,
  })
  const trace = new Trace('eb', prompt || environmentTask)
  const agent = createEbRuaAgent({
    env,
    brainModel: new OpenRouter(config.brain),
    cerebellumModel: new OpenRouter(config.cerebellum),
    trace,
    opcodeOnly: values['opcode-only'],
    ebMotionMode,
    ebRegisters,
  })
  try {
    const result = await agent.run(prompt, environmentTask)
    const summary = {
      runId: trace.id,
      body: 'eb-manipulation',
      agent: 'rua',
      ebGroup,
      ebMotionMode,
      ebRegisters,
      multiview,
      capabilities: { allowDerived, allowEstimated },
      task: prompt || ((env.latestObservation?.instruction) ?? environmentTask),
      environmentTask,
      result,
      ...(result.evaluation && { evaluation: result.evaluation }),
      auditLog: env.auditLog,
      ...trace.summary(),
    }
    trace.event('summary', summary)
    console.log(JSON.stringify(summary))
    if (result.status === 'failed') process.exitCode = 1
  } catch (error) {
    const failure = { runId: trace.id, body: 'eb-manipulation', environmentTask, error: String(error), ...trace.summary() }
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
