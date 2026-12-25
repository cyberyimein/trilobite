import { MockRobotEnv } from '../transport/robot-env.ts'
import { Trace, type RobotSummary } from '../observability/trace.ts'

export type AblationVariant = {
  name: string
  architecture: 'single_brain' | 'dual_brain_no_reflex' | 'dual_brain_basic_reflex' | 'dual_brain_full_reflex'
  opcodeOnly?: boolean
  clockMode: string
  observationMode: string
  protocol: 'standard' | 'custom'
}

export type AblationConfig = {
  tasks: string[]
  seeds: number[]
  variants: AblationVariant[]
}

export type EpisodeRunInput = {
  task: string
  seed: number
  variant: AblationVariant
  config: AblationConfig
}

export type EpisodeRunResult = {
  success: boolean
  wallMs?: number
  usd?: number | null
  brainWakes?: number
  dropCount?: number
  observationMissingCount?: number
  observationCount?: number
  ttfaMs?: number | null
  promptTokens?: number | null
  cachedTokens?: number | null
  cacheReadRatio?: number | null
  terminationReason?: string
  falseDone?: boolean
  robotSummary?: RobotSummary
}

export type AblationRunner = (input: EpisodeRunInput) => Promise<EpisodeRunResult> | EpisodeRunResult

export type EpisodeRecord = {
  task: string
  seed: number
  variant: AblationVariant
  config: AblationConfig
  success: boolean
  wallMs: number
  usd: number | null
  costIncomplete: boolean
  brainWakes: number
  dropCount: number
  observationMissingCount: number
  observationCount: number
  ttfaMs: number | null
  promptTokens: number | null
  cachedTokens: number | null
  cacheReadRatio: number | null
  terminationReason?: string
  falseDone: boolean
  error?: string
}

export type AblationVariantSummary = {
  name: string
  architecture: AblationVariant['architecture']
  opcodeOnly?: boolean
  clockMode: string
  observationMode: string
  protocol: AblationVariant['protocol']
  successCount: number
  totalEpisodes: number
  successRate: number
  wallMsPerSuccess: number | null
  usdPerSuccess: number | null
  costIncomplete: boolean
  zeroSuccess: boolean
  brainWakesMean: number
  dropCountTotal: number
  obsMissingRate: number | null
  ttfaP50Ms: number | null
  cacheReadRatio: number | null
}

export type AblationSummary = {
  config: AblationConfig
  episodes: EpisodeRecord[]
  variants: AblationVariantSummary[]
  byProtocol: Record<'standard' | 'custom', AblationVariantSummary[]>
}

function validateConfig(config: AblationConfig) {
  if (!Array.isArray(config.tasks) || !config.tasks.length || config.tasks.some((task) => !task.trim())) {
    throw new Error('Ablation config requires at least one task.')
  }
  if (!Array.isArray(config.seeds) || !config.seeds.length || config.seeds.some((seed) => !Number.isSafeInteger(seed))) {
    throw new Error('Ablation config requires integer seeds.')
  }
  if (!Array.isArray(config.variants) || !config.variants.length) {
    throw new Error('Ablation config requires at least one variant.')
  }
  if (new Set(config.variants.map((variant) => variant.name)).size !== config.variants.length) {
    throw new Error('Ablation variant names must be unique.')
  }
}

function episodeRecord(
  result: EpisodeRunResult,
  config: AblationConfig,
  variant: AblationVariant,
  task: string,
  seed: number,
  elapsedWallMs: number,
): EpisodeRecord {
  const robotSummary = result.robotSummary
  const promptTokens = result.promptTokens !== undefined
    ? nullableNonNegative(result.promptTokens)
    : sumLayerMetric(robotSummary, 'promptTokens')
  const cachedTokens = result.cachedTokens !== undefined
    ? nullableNonNegative(result.cachedTokens)
    : sumLayerMetric(robotSummary, 'cachedTokens')
  const usd = result.usd !== undefined
    ? nullableNonNegative(result.usd)
    : sumLayerMetric(robotSummary, 'usd')
  let inferredCacheRatio = result.cacheReadRatio
  if (inferredCacheRatio === undefined) {
    inferredCacheRatio = result.cachedTokens !== undefined && result.cachedTokens !== null &&
      result.promptTokens !== undefined && result.promptTokens !== null && result.promptTokens > 0
      ? result.cachedTokens / result.promptTokens
      : null
  }
  return {
    task,
    seed,
    variant: { ...variant },
    config: {
      tasks: [...config.tasks],
      seeds: [...config.seeds],
      variants: config.variants.map((item) => ({ ...item })),
    },
    success: result.success,
    wallMs: finiteNonNegative(result.wallMs ?? elapsedWallMs),
    usd,
    costIncomplete: usd === null,
    brainWakes: finiteNonNegative(result.brainWakes),
    dropCount: finiteNonNegative(result.dropCount),
    observationMissingCount: finiteNonNegative(result.observationMissingCount ?? robotSummary?.observationMissingCount),
    observationCount: finiteNonNegative(result.observationCount ?? robotSummary?.observationCount),
    ttfaMs: typeof result.ttfaMs === 'number' && Number.isFinite(result.ttfaMs) ? result.ttfaMs : null,
    promptTokens,
    cachedTokens,
    cacheReadRatio: inferredCacheRatio,
    ...(result.terminationReason && { terminationReason: result.terminationReason }),
    falseDone: result.falseDone ?? false,
  }
}

function finiteNonNegative(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0
}

function nullableNonNegative(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : null
}

function sumLayerMetric(summary: RobotSummary | undefined, field: 'promptTokens' | 'cachedTokens' | 'usd'): number | null {
  if (!summary) return null
  const layers = [summary.brain, summary.cerebellum].filter((layer) => layer.calls > 0)
  if (!layers.length || layers.some((layer) => layer[field] === null)) return null
  return layers.reduce((total, layer) => total + (layer[field] ?? 0), 0)
}

function percentile(values: number[], fraction: number) {
  if (!values.length) return null
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.max(0, Math.ceil(fraction * sorted.length) - 1)]
}

function summarizeVariant(variant: AblationVariant, episodes: EpisodeRecord[]): AblationVariantSummary {
  const totalEpisodes = episodes.length
  const successCount = episodes.filter((episode) => episode.success).length
  const zeroSuccess = successCount === 0
  const totalWallMs = episodes.reduce((total, episode) => total + episode.wallMs, 0)
  const totalUsd = episodes.reduce((total, episode) => total + (episode.usd ?? 0), 0)
  const costIncomplete = episodes.some((episode) => episode.costIncomplete)
  const observations = episodes.reduce((total, episode) => total + episode.observationCount, 0)
  const missingObservations = episodes.reduce((total, episode) => total + episode.observationMissingCount, 0)
  const cacheAvailable = episodes.every((episode) => episode.promptTokens === 0 || (
    episode.promptTokens !== null && episode.cachedTokens !== null && episode.cacheReadRatio !== null
  ))
  const totalPromptTokens = episodes.reduce((total, episode) => total + (episode.promptTokens ?? 0), 0)
  const totalCachedTokens = episodes.reduce((total, episode) => total + (episode.cachedTokens ?? 0), 0)

  return {
    name: variant.name,
    architecture: variant.architecture,
    ...(variant.opcodeOnly !== undefined && { opcodeOnly: variant.opcodeOnly }),
    clockMode: variant.clockMode,
    observationMode: variant.observationMode,
    protocol: variant.protocol,
    successCount,
    totalEpisodes,
    successRate: totalEpisodes ? successCount / totalEpisodes : 0,
    wallMsPerSuccess: zeroSuccess ? null : totalWallMs / successCount,
    usdPerSuccess: zeroSuccess || costIncomplete ? null : totalUsd / successCount,
    costIncomplete,
    zeroSuccess,
    brainWakesMean: totalEpisodes
      ? episodes.reduce((total, episode) => total + episode.brainWakes, 0) / totalEpisodes
      : 0,
    dropCountTotal: episodes.reduce((total, episode) => total + episode.dropCount, 0),
    obsMissingRate: observations ? missingObservations / observations : null,
    ttfaP50Ms: percentile(episodes.flatMap((episode) => episode.ttfaMs === null ? [] : [episode.ttfaMs]), 0.5),
    cacheReadRatio: totalPromptTokens > 0 && cacheAvailable ? totalCachedTokens / totalPromptTokens : null,
  }
}

export async function runRuaAblation(config: AblationConfig, runner: AblationRunner): Promise<AblationSummary> {
  validateConfig(config)
  const savedConfig: AblationConfig = {
    tasks: [...config.tasks],
    seeds: [...config.seeds],
    variants: config.variants.map((variant) => ({ ...variant })),
  }
  const episodes: EpisodeRecord[] = []

  for (const variant of savedConfig.variants) {
    for (const task of savedConfig.tasks) {
      for (const seed of savedConfig.seeds) {
        const started = performance.now()
        try {
          const result = await runner({ task, seed, variant, config: savedConfig })
          episodes.push(episodeRecord(result, savedConfig, variant, task, seed, performance.now() - started))
        } catch (error) {
          const wallMs = performance.now() - started
          const usd = errorSpend(error)
          episodes.push({
            task,
            seed,
            variant: { ...variant },
            config: {
              tasks: [...savedConfig.tasks],
              seeds: [...savedConfig.seeds],
              variants: savedConfig.variants.map((item) => ({ ...item })),
            },
            success: false,
            wallMs,
            usd,
            costIncomplete: usd === null,
            brainWakes: 0,
            dropCount: 0,
            observationMissingCount: 0,
            observationCount: 0,
            ttfaMs: null,
            promptTokens: null,
            cachedTokens: null,
            cacheReadRatio: null,
            falseDone: false,
            error: String(error),
          })
        }
      }
    }
  }

  const variants = savedConfig.variants.map((variant) => summarizeVariant(
    variant,
    episodes.filter((episode) => episode.variant.name === variant.name),
  ))
  return {
    config: savedConfig,
    episodes,
    variants,
    byProtocol: {
      standard: variants.filter((variant) => variant.protocol === 'standard'),
      custom: variants.filter((variant) => variant.protocol === 'custom'),
    },
  }
}

function errorSpend(error: unknown): number | null {
  if (!error || typeof error !== 'object' || !('usd' in error)) return null
  return nullableNonNegative(error.usd)
}

function stableHash(value: string) {
  let hash = 2166136261
  for (let index = 0; index < value.length; index++) {
    hash ^= value.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return hash >>> 0
}

function makeGoal(episodeId: string, variant: AblationVariant) {
  return {
    goalId: 'mock-' + variant.name,
    epoch: 1,
    kind: 'APPROACH' as const,
    objective: 'Move to a stable waypoint for the offline benchmark episode.',
    visualAnchor: 'The robot end effector.',
    constraints: { maxStepCm: 8, speedScale: 0.6, holdProfile: 'normal' as const, keepLevel: true },
    successCriteria: 'The deterministic benchmark episode completes.',
    abortConditions: ['The mock action is rejected.'],
    timeoutMs: 5000,
    episodeId,
  }
}

/** Creates a deterministic offline runner that exercises MockRobotEnv and emits valid trace metrics. */
export function createMockRuaRunner(): AblationRunner {
  return async ({ task, seed, variant }) => {
    const env = new MockRobotEnv()
    const trace = new Trace()
    try {
      const reset = await env.reset(task)
      const frame = env.latestTelemetry ?? reset.observation
      if (frame) {
        trace.robotSensor({
          observationId: frame.observationId,
          captureMonoMs: frame.captureMonoMs,
          physicsStep: frame.physicsStep,
          holdState: frame.sensor.holdState,
          contactState: frame.sensor.contactState,
          zCm: Array.isArray(frame.sensor.eePosCm) ? frame.sensor.eePosCm[2] : undefined,
          centerDepthCm: typeof frame.sensor.centerDepthCm === 'number' ? frame.sensor.centerDepthCm : undefined,
          activeReflexes: Array.isArray(frame.sensor.activeReflexes) ? frame.sensor.activeReflexes : undefined,
          locked: frame.sensor.reflexLocked === true,
        })
      }

      const brainPrompt = 80 + seed % 17
      const brainCached = Math.floor(brainPrompt / 4)
      const cerebellumPrompt = 32 + seed % 11
      const cerebellumCached = Math.floor(cerebellumPrompt / 2)
      const brainCost = variant.architecture === 'single_brain' ? 0.0008 : 0.0012
      const cerebellumCost = variant.architecture === 'single_brain' ? 0 : 0.0004
      await trace.inferLayer('brain', async () => ({
        usage: {
          prompt_tokens: brainPrompt,
          completion_tokens: 20,
          reasoning_tokens: 8,
          prompt_tokens_details: { cached_tokens: brainCached },
          cost: brainCost,
        },
        ttftMs: 120 + seed % 20,
        totalMs: 350 + seed % 40,
      }), { images: variant.observationMode === 'oracle' ? 0 : 2 })
      if (variant.architecture !== 'single_brain') {
        await trace.inferLayer('cerebellum', async () => ({
          usage: {
            prompt_tokens: cerebellumPrompt,
            completion_tokens: 8,
            prompt_tokens_details: { cached_tokens: cerebellumCached },
            cost: cerebellumCost,
          },
          ttftMs: 45 + seed % 15,
          totalMs: 110 + seed % 25,
        }), { images: variant.opcodeOnly ? 1 : 2 })
      }

      const goal = makeGoal(reset.episodeId, variant)
      await env.syncGoal(goal, 1)
      const actionFrame = env.latestTelemetry
      if (!actionFrame) throw new Error('Mock environment did not publish telemetry after goal synchronization.')
      const action = {
        type: 'opcode' as const,
        episodeId: reset.episodeId,
        epoch: 1,
        goalId: goal.goalId,
        batchId: 'mock-' + seed,
        id: 1,
        observationId: actionFrame.observationId,
        validForMs: 1000,
        dependsOn: [],
        op: 'move_delta',
        args: [0.5, 0, 0],
      }
      const submitted = await env.submitOpcode(action)
      const obsAgeMs = submitted.receipt.startedMonoMs !== undefined && submitted.receipt.actionCaptureMonoMs !== undefined
        ? submitted.receipt.startedMonoMs - submitted.receipt.actionCaptureMonoMs
        : undefined
      trace.robotAction({
        id: action.id,
        op: action.op,
        status: submitted.receipt.status,
        obsAgeMs,
        staleRejected: submitted.receipt.status === 'STALE',
      })
      const score = stableHash(task + ':' + seed + ':' + variant.architecture) % 100
      const thresholds = {
        single_brain: 42,
        dual_brain_no_reflex: 54,
        dual_brain_basic_reflex: 67,
        dual_brain_full_reflex: 82,
      }
      const success = submitted.receipt.status === 'COMPLETED' && score < thresholds[variant.architecture]
      const wallMs = 500 + seed * 7 + stableHash(task + ':' + variant.name) % 31
      trace.robotClock({
        wallTimeMs: wallMs,
        simulationTimeMs: 50,
        physicsSteps: 10,
        controlSteps: 2,
      })
      trace.robotOutcome({
        success,
        terminationReason: success ? 'completed' : 'mock_episode_failed',
        dropCount: success ? 0 : 1,
        observationMissingCount: 0,
      })
      const robotSummary = trace.robotSummary()
      const brainPromptTokens = robotSummary.brain.promptTokens ?? 0
      const cerebellumPromptTokens = robotSummary.cerebellum.promptTokens ?? 0
      const brainCachedTokens = robotSummary.brain.cachedTokens ?? 0
      const cerebellumCachedTokens = robotSummary.cerebellum.cachedTokens ?? 0
      return {
        success,
        wallMs,
        usd: (robotSummary.brain.usd ?? 0) + (robotSummary.cerebellum.usd ?? 0),
        brainWakes: 1,
        dropCount: success ? 0 : 1,
        observationMissingCount: 0,
        observationCount: variant.architecture === 'single_brain' ? 0 : 1,
        ttfaMs: 45 + seed % 15,
        promptTokens: brainPromptTokens + cerebellumPromptTokens,
        cachedTokens: brainCachedTokens + cerebellumCachedTokens,
        cacheReadRatio: cerebellumPromptTokens || brainPromptTokens
          ? (brainCachedTokens + cerebellumCachedTokens) /
            (brainPromptTokens + cerebellumPromptTokens)
          : null,
        terminationReason: success ? 'completed' : 'mock_episode_failed',
        falseDone: false,
        robotSummary,
      }
    } finally {
      await env.close()
    }
  }
}

export const mockRuaRunner = createMockRuaRunner
