import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { spawnSync } from 'node:child_process'
import { Brain } from '../src/brain/agent.ts'
import { getRunDetail } from '../dashboard/server/index.ts'
import { runRuaAblation, type AblationConfig, type AblationVariant } from '../src/benchmark/rua-bench.ts'
import { RuaAgent } from '../src/runtime/rua-agent.ts'
import { MockRobotEnv } from '../src/transport/robot-env.ts'
import { Trace } from '../src/observability/trace.ts'

test('Trace records layered inference, robot telemetry, and §8.3 summaries', async () => {
  const trace = new Trace()
  await trace.inferLayer('brain', async () => ({
    usage: {
      prompt_tokens: 100,
      completion_tokens: 10,
      completion_tokens_details: { reasoning_tokens: 2 },
      prompt_tokens_details: { cached_tokens: 25 },
      cost: 0.01,
    },
    ttftMs: 40,
    totalMs: 120,
  }), { images: 2 })
  await trace.inferLayer('cerebellum', async () => ({ totalMs: 50 }), { images: 1 })
  await trace.inferLayer('cerebellum', async () => ({
    usage: { prompt_tokens: 20, completion_tokens: 4, cost: 0.002 },
    totalMs: 55,
  }), { images: 1 })

  trace.robotAction({ id: 1, op: 'move_delta', status: 'COMPLETED', obsAgeMs: 10 })
  trace.robotAction({ id: 2, op: 'move_delta', status: 'COMPLETED', obsAgeMs: 20 })
  trace.robotAction({ id: 3, op: 'move_delta', status: 'STALE', obsAgeMs: 30, staleRejected: true })
  trace.reflex({ code: 'SLIP_COMPENSATING', severity: 'MINOR', selfRecovered: true, latencyMs: 8 })
  trace.reflex({ code: 'COLLISION', severity: 'CRITICAL', locked: true, lockId: 'lock-1' })
  trace.robotClock({ wallTimeMs: 100, simulationTimeMs: 200, physicsSteps: 20, controlSteps: 4 })
  trace.robotActionSubmitError({ id: 4, op: 'move_delta', error: 'submit failed before receipt' })

  const summary = trace.robotSummary()
  assert.equal(summary.brain.promptTokens, 100)
  assert.equal(summary.brain.completionTokens, 10)
  assert.equal(summary.brain.reasoningTokens, 2)
  assert.equal(summary.brain.cachedTokens, 25)
  assert.equal(summary.brain.images, 2)
  assert.equal(summary.brain.usd, 0.01)
  assert.equal(summary.brain.usageCoverage, 1)
  assert.equal(summary.brain.cacheReadRatio, 0.25)
  assert.equal(summary.cerebellum.usageCoverage, 0.5)
  assert.equal(summary.cerebellum.cacheReadRatio, null)
  assert.equal(summary.obsAgeP50Ms, 20)
  assert.equal(summary.obsAgeP95Ms, 30)
  assert.equal(summary.totalSubmittedActions, 3)
  assert.equal(summary.submitErrors, 1)
  assert.equal(summary.staleRejectedActions, 1)
  assert.deepEqual(summary.reflex, { interventions: 2, selfRecovered: 1, escalations: 1 })
  assert.equal(summary.clock.measuredRate, 2)
})

test('Trace keeps omitted usage fields unknown and tracks field-level coverage', async () => {
  const trace = new Trace()
  await trace.inferLayer('brain', async () => ({ usage: { prompt_tokens: 100 } }))

  const summary = trace.robotSummary().brain
  assert.equal(summary.promptTokens, 100)
  assert.equal(summary.completionTokens, null)
  assert.equal(summary.reasoningTokens, null)
  assert.equal(summary.cachedTokens, null)
  assert.equal(summary.usd, null)
  assert.equal(summary.usageCoverage, 1)
  assert.equal(summary.costCoverage, 0)
  assert.equal(summary.promptTokenCalls, 1)
  assert.equal(summary.completionTokenCalls, 0)
  assert.equal(summary.costCalls, 0)
})

test('Brain image usage counts only image parts in the final request', async () => {
  let requestImageCount = 0
  const brain = new Brain({
    async chat(messages) {
      const images = messages.reduce((total, message) => total + (
        Array.isArray(message.content)
          ? message.content.filter((part) => part.type === 'image_url').length
          : 0
      ), 0)
      requestImageCount += images
      return {
        content: JSON.stringify({ diagnosis: 'Complete the test episode.', queue_op: 'TASK_DONE', request_recovery: false, goals: [] }),
      }
    },
  })
  const trace = new Trace()
  brain.reset('Count image parts.')

  for (let wake = 0; wake < 7; wake++) {
    const turn = await trace.inferLayer('brain', () => brain.plan({
      episodeId: 'image-count-test',
      epoch: wake,
      events: [],
      highResSnapshot: { type: 'snapshot', baseRgb: 'base-image', mosaicJpegB64: 'unused-fallback-mosaic' },
    }))
    brain.commitTurn(turn.rawText, turn.factsPatch)
  }

  assert.equal(trace.robotSummary().brain.images, requestImageCount)
  assert.ok(trace.robotSummary().brain.images < 24)
})

test('getRunDetail extracts persisted Rua lanes, sensor samples, and robot summary', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-detail-'))
  const id = '2026-12-23T01-00-00.000Z_rua_PickCube'
  const runDir = join(root, id)
  mkdirSync(join(runDir, 'frames'), { recursive: true })
  const robotSummary = {
    brain: { promptTokens: 10, completionTokens: 4, reasoningTokens: 1, cachedTokens: 5, images: 2, usd: 0.01, usageCoverage: 1, cacheReadRatio: 0.5 },
    cerebellum: { promptTokens: 20, completionTokens: 6, reasoningTokens: 0, cachedTokens: 0, images: 1, usd: 0.02, usageCoverage: 1, cacheReadRatio: 0 },
    obsAgeP50Ms: 12,
    obsAgeP95Ms: 22,
    staleRejectedActions: 1,
    totalSubmittedActions: 3,
    reflex: { interventions: 2, selfRecovered: 1, escalations: 0 },
    clock: { wallTimeMs: 100, simulationTimeMs: 200, physicsSteps: 20, controlSteps: 4, measuredRate: 2 },
  }
  const events = [
    { t: 0, event: 'start', mode: 'rua', task: 'PickCube' },
    { t: 10, event: 'inference_start', layer: 'brain', spanId: 'brain-1' },
    { t: 80, event: 'usage', layer: 'brain', spanId: 'brain-1', ttftMs: 20, totalMs: 70, promptTokens: 10, completionTokens: 4, reasoningTokens: 1, cachedTokens: 5, usd: 0.01, images: 2, usagePresent: true },
    { t: 90, event: 'inference_end', layer: 'brain', spanId: 'brain-1' },
    { t: 100, event: 'inference_start', layer: 'cerebellum', spanId: 'cerebellum-1' },
    { t: 130, event: 'usage', layer: 'cerebellum', spanId: 'cerebellum-1', ttftMs: 12, totalMs: 30, promptTokens: 20, completionTokens: 6, reasoningTokens: 0, cachedTokens: 0, usd: 0.02, images: 1, usagePresent: true },
    { t: 140, event: 'inference_end', layer: 'cerebellum', spanId: 'cerebellum-1' },
    { t: 145, event: 'robot_reflex', code: 'GRIP_HOLD', severity: 'MINOR', selfRecovered: true },
    { t: 150, event: 'robot_sensor', observationId: 4, holdState: 'HOLDING', contactState: 'FREE', zCm: 14, centerDepthCm: 8, activeReflexes: ['GRASP_HOLD'], locked: false },
    { t: 160, event: 'robot_summary', summary: robotSummary },
    { t: 170, event: 'summary', mode: 'rua', task: 'PickCube', wallMs: 170 },
  ]
  writeFileSync(join(runDir, 'trace.jsonl'), events.map((event) => JSON.stringify(event)).join('\n') + '\n')

  const detail = await getRunDetail(root, id)
  assert.ok(detail)
  assert.equal(detail.tracks.brain.length, 1)
  assert.equal(detail.tracks.brain[0].ttftMs, 20)
  assert.equal(detail.tracks.cerebellum.length, 1)
  assert.equal(detail.tracks.reflex.length, 1)
  assert.deepEqual(detail.sensorSeries, [
    { t: 150, observationId: 4, holdState: 'HOLDING', contactState: 'FREE', zCm: 14, centerDepthCm: 8, activeReflexes: ['GRASP_HOLD'], locked: false },
  ])
  assert.deepEqual(detail.robotSummary, robotSummary)
})

test('RuaAgent traces Brain and Cerebellum calls, submitted actions, sensors, and outcome', async () => {
  const traceEvents: Array<Record<string, unknown>> = []
  const trace = new Trace(undefined, '', (event) => traceEvents.push(event))
  const goal = {
    goalId: 'trace-G1',
    kind: 'APPROACH',
    objective: 'Move to the test waypoint.',
    visualAnchor: 'The robot end effector.',
    constraints: { maxStepCm: 8, speedScale: 0.6 },
    successCriteria: 'The move is complete.',
    abortConditions: ['The action is rejected.'],
    timeoutMs: 5000,
  }
  let brainTurn = 0
  let cerebellumTurn = 0
  const agent = new RuaAgent({
    env: new MockRobotEnv(),
    brainModel: {
      async chat() {
        brainTurn++
        return brainTurn === 1
          ? {
              content: JSON.stringify({ diagnosis: 'Install one test goal.', queue_op: 'REPLACE_ALL', request_recovery: false, goals: [goal] }),
              usage: { prompt_tokens: 30, completion_tokens: 20, reasoning_tokens: 4, prompt_tokens_details: { cached_tokens: 10 }, cost: 0.003 },
              ttftMs: 12,
              totalMs: 25,
            }
          : { content: JSON.stringify({ diagnosis: 'The episode is complete.', queue_op: 'TASK_DONE', request_recovery: false, goals: [] }) }
      },
    },
    cerebellumModel: {
      async chatStream(_messages, { onDelta }) {
        cerebellumTurn++
        onDelta(cerebellumTurn === 1 ? 'move_delta 1 0 0\ndone\n' : 'done\n')
        return {
          usage: { prompt_tokens: 15, completion_tokens: 5, prompt_tokens_details: { cached_tokens: 5 }, cost: 0.001 },
          ttftMs: 8,
          totalMs: 15,
        }
      },
    },
    trace,
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })

  const result = await agent.run('Move to the test waypoint.', 'PickCube-v1')
  assert.equal(result.status, 'done', result.reason)
  assert.ok(traceEvents.some((event) => event.event === 'brain_wake'))
  assert.ok(traceEvents.some((event) => event.event === 'inference_start' && event.layer === 'brain'))
  assert.ok(traceEvents.some((event) => event.event === 'inference_start' && event.layer === 'cerebellum'))
  assert.ok(traceEvents.some((event) => event.event === 'robot_action'))
  assert.ok(traceEvents.some((event) => event.event === 'robot_sensor'))
  assert.ok(traceEvents.some((event) => event.event === 'robot_outcome'))
  assert.ok(traceEvents.some((event) => event.event === 'robot_summary'))
  assert.equal(trace.robotSummary().brain.promptTokens, 30)
  assert.equal(trace.robotSummary().cerebellum.promptTokens, 15)
})

test('runRuaAblation preserves paired failures, charges failed spend, and separates protocols', async () => {
  const variants: AblationVariant[] = [
    { name: 'full-reflex', architecture: 'dual_brain_full_reflex', clockMode: 'paused', observationMode: 'obs_and_opcode', protocol: 'standard' },
    { name: 'basic-reflex', architecture: 'dual_brain_basic_reflex', opcodeOnly: true, clockMode: 'real_time', observationMode: 'opcode_only', protocol: 'custom' },
  ]
  const config: AblationConfig = { tasks: ['PickCube-v1', 'StackCube-v1'], seeds: [1, 2], variants }
  const calls: Array<{ variant: string; task: string; seed: number }> = []
  const summary = await runRuaAblation(config, async ({ variant, task, seed }) => {
    calls.push({ variant: variant.name, task, seed })
    const success = variant.name === 'full-reflex' && seed === 1
    return {
      success,
      wallMs: 100 + seed,
      usd: variant.name === 'full-reflex' ? seed / 10 : 0.05,
      brainWakes: 2,
      dropCount: success ? 0 : 1,
      observationMissingCount: seed === 2 ? 1 : 0,
      observationCount: 2,
      ttfaMs: 40 + seed,
      promptTokens: 100,
      cachedTokens: 25,
    }
  })

  const pairs = config.tasks.flatMap((task) => config.seeds.map((seed) => `${task}:${seed}`)).sort()
  for (const variant of variants) {
    const variantCalls = calls.filter((call) => call.variant === variant.name)
    assert.deepEqual(variantCalls.map((call) => `${call.task}:${call.seed}`).sort(), pairs)
  }
  assert.equal(summary.episodes.length, 8)
  assert.equal(summary.episodes.filter((episode) => !episode.success).length, 6)
  assert.deepEqual(summary.episodes[0].config, config)
  const full = summary.variants.find((variant) => variant.name === 'full-reflex')
  assert.ok(full)
  assert.equal(full.successCount, 2)
  assert.equal(full.totalEpisodes, 4)
  assert.ok(Math.abs(full.usdPerSuccess! - 0.3) < 1e-12)
  assert.equal(full.zeroSuccess, false)
  assert.equal(full.obsMissingRate, 0.25)
  assert.equal(full.cacheReadRatio, 0.25)
  const basic = summary.variants.find((variant) => variant.name === 'basic-reflex')
  assert.ok(basic)
  assert.equal(basic.successCount, 0)
  assert.equal(basic.usdPerSuccess, null)
  assert.equal(basic.zeroSuccess, true)
  assert.equal(summary.byProtocol.standard.length, 1)
  assert.equal(summary.byProtocol.custom.length, 1)
})

test('runRuaAblation retains elapsed time and known partial spend for thrown episodes', async () => {
  const variant: AblationVariant = {
    name: 'full-reflex',
    architecture: 'dual_brain_full_reflex',
    clockMode: 'paused',
    observationMode: 'obs_and_opcode',
    protocol: 'standard',
  }
  const summary = await runRuaAblation({ tasks: ['PickCube-v1'], seeds: [1, 2], variants: [variant] }, async ({ seed }) => {
    await new Promise((resolve) => setTimeout(resolve, seed === 1 ? 15 : 8))
    const error = new Error('episode failed') as Error & { usd?: number }
    if (seed === 1) error.usd = 0.04
    throw error
  })

  assert.ok(summary.episodes[0].wallMs >= 10)
  assert.equal(summary.episodes[0].usd, 0.04)
  assert.equal(summary.episodes[0].costIncomplete, false)
  assert.ok(summary.episodes[1].wallMs >= 5)
  assert.equal(summary.episodes[1].usd, null)
  assert.equal(summary.episodes[1].costIncomplete, true)
  assert.equal(summary.variants[0].costIncomplete, true)
  assert.equal(summary.variants[0].usdPerSuccess, null)
})

test('runRuaAblation preserves an explicit null cache ratio', async () => {
  const variant: AblationVariant = {
    name: 'full-reflex',
    architecture: 'dual_brain_full_reflex',
    clockMode: 'paused',
    observationMode: 'obs_and_opcode',
    protocol: 'standard',
  }
  const summary = await runRuaAblation({ tasks: ['PickCube-v1'], seeds: [1], variants: [variant] }, () => ({
    success: true,
    wallMs: 10,
    usd: 0,
    promptTokens: 100,
    cachedTokens: null,
    cacheReadRatio: null,
  }))

  assert.equal(summary.episodes[0].cacheReadRatio, null)
  assert.equal(summary.variants[0].cacheReadRatio, null)
})

test('rua-bench rejects empty seed tokens before numeric conversion', () => {
  const result = spawnSync(process.execPath, [
    '--import', 'tsx', 'src/cli.ts', 'rua-bench', '--mock', '--seeds', '1,,2',
  ], { encoding: 'utf8' })
  assert.notEqual(result.status, 0)
  assert.match(result.stderr, /empty seed/i)
})
