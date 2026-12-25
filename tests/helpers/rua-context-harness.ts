import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { RuaAgent } from '../../src/runtime/rua-agent.ts'
import type { BrainModel } from '../../src/brain/agent.ts'
import { getBrainConfig, type BrainConfig } from '../../src/brain/context.ts'
import { getCerebellumConfig, type CerebellumConfig } from '../../src/cerebellum/context.ts'
import type { Message, Model } from '../../src/models/llm.ts'
import type { RobotEnv, SubmitResult } from '../../src/transport/robot-env.ts'
import type {
  ActionReceipt,
  EvaluateResult,
  Goal,
  GoalAck,
  HighResSnapshot,
  PreemptAck,
  PreemptRequest,
  RecoveryAck,
  ResetResponse,
  RobotAction,
  SpatialMemoryAck,
  SpatialMemoryPatch,
  TelemetryFrame,
} from '../../src/contracts/robot-types.ts'

export type ScenarioAssetSpec = {
  mediaType: string
  seed: string
}

export type ResolvedAsset = {
  name: string
  mediaType: string
  bytes: Buffer
  base64: string
  dataUrl: string
  sha256: string
}

export type ScenarioFrameSpec = TelemetryFrame & {
  mosaicAsset?: string
}

export type ScenarioSnapshotSpec = {
  observationId: number
  captureMonoMs: number
  physicsStep?: number
  baseAsset?: string
  wristAsset?: string
  sideAsset?: string
  baseHeightAsset?: string
  mosaicAsset?: string
}

export type ScenarioActionResultSpec = {
  expectOp: string
  receipt: Omit<ActionReceipt, 'episodeId' | 'epoch' | 'goalId' | 'id' | 'actionObservationId' | 'validForMs'>
  telemetry: ScenarioFrameSpec
}

export type ContextFixtureScenario = {
  scenarioId: string
  description: string
  episodeId: string
  task: string
  environmentTask: string
  envOverrides: {
    observationMode: 'vision' | 'sensors' | 'oracle'
    opcodeOnly: boolean
  }
  modelParams: {
    brain: Record<string, unknown>
    cerebellum: Record<string, unknown>
  }
  captureTargets: {
    brainCallIndex: number
    brainCapturePoint: string
    cerebellumCallIndex: number
    cerebellumCapturePoint: string
  }
  assets: Record<string, ScenarioAssetSpec>
  reset: ResetResponse & { observation: ScenarioFrameSpec }
  goalSyncObservations: Record<string, ScenarioFrameSpec>
  actionResults: ScenarioActionResultSpec[]
  highResSnapshots: ScenarioSnapshotSpec[]
  brainResponses: Record<string, unknown>[]
  cerebellumResponses: string[]
}

export type CapturedModelCall = {
  role: 'brain' | 'cerebellum'
  scenarioId: string
  episodeId: string
  capturePoint: string
  observationMode: string
  params: Record<string, unknown>
  messages: Message[]
}

export type AssetIndex = {
  byName: Map<string, ResolvedAsset>
  byDataUrl: Map<string, ResolvedAsset>
}

export const FIXTURE_DIR = resolve(process.cwd(), 'fixtures/rua/context')
export const SCENARIO_PATH = resolve(FIXTURE_DIR, 'scenario.json')
export const BRAIN_FIXTURE_PATH = resolve(FIXTURE_DIR, 'brain.md')
export const CEREBELLUM_FIXTURE_PATH = resolve(FIXTURE_DIR, 'cerebellum.md')

export function loadScenario(path = SCENARIO_PATH): ContextFixtureScenario {
  return JSON.parse(readFileSync(path, 'utf8')) as ContextFixtureScenario
}

/**
 * Deterministically synthesizes a minimal valid-marker JPEG byte sequence from a fixed seed.
 * Structure: SOI (FF D8) + COM (FF FE) + 2-byte big-endian length + UTF-8 seed payload + EOI (FF D9).
 */
export function buildAssetIndex(assets: Record<string, ScenarioAssetSpec>): AssetIndex {
  const byName = new Map<string, ResolvedAsset>()
  const byDataUrl = new Map<string, ResolvedAsset>()
  for (const [name, spec] of Object.entries(assets)) {
    const payload = Buffer.from(spec.seed, 'utf8')
    const len = payload.length + 2
    const header = Buffer.from([0xff, 0xd8, 0xff, 0xfe, (len >> 8) & 0xff, len & 0xff])
    const footer = Buffer.from([0xff, 0xd9])
    const bytes = Buffer.concat([header, payload, footer])
    const base64 = bytes.toString('base64')
    const dataUrl = `data:${spec.mediaType};base64,${base64}`
    const sha256 = createHash('sha256').update(bytes).digest('hex')
    const resolved: ResolvedAsset = { name, mediaType: spec.mediaType, bytes, base64, dataUrl, sha256 }
    byName.set(name, resolved)
    byDataUrl.set(dataUrl, resolved)
  }
  return { byName, byDataUrl }
}

function hydrateFrame(spec: ScenarioFrameSpec, assets: AssetIndex): TelemetryFrame {
  const { mosaicAsset, ...rest } = structuredClone(spec)
  const frame: TelemetryFrame = { ...rest }
  if (mosaicAsset) {
    const asset = assets.byName.get(mosaicAsset)
    if (!asset) throw new Error(`Unknown mosaic asset: ${mosaicAsset}`)
    frame.mosaicJpegB64 = asset.base64
  }
  return frame
}

function hydrateSnapshot(spec: ScenarioSnapshotSpec, episodeId: string, assets: AssetIndex): HighResSnapshot {
  const getB64 = (name?: string) => {
    if (!name) return undefined
    const asset = assets.byName.get(name)
    if (!asset) throw new Error(`Unknown snapshot asset: ${name}`)
    return asset.base64
  }
  return {
    type: 'snapshot',
    episodeId,
    observationId: spec.observationId,
    captureMonoMs: spec.captureMonoMs,
    ...(spec.physicsStep !== undefined && { physicsStep: spec.physicsStep }),
    ...(spec.baseAsset && { baseRgb: getB64(spec.baseAsset) }),
    ...(spec.wristAsset && { wristRgb: getB64(spec.wristAsset) }),
    ...(spec.sideAsset && { sideRgb: getB64(spec.sideAsset) }),
    ...(spec.baseHeightAsset && { baseHeightRgb: getB64(spec.baseHeightAsset) }),
    ...(spec.mosaicAsset && { mosaicJpegB64: getB64(spec.mosaicAsset) }),
  }
}

class ScenarioRobotEnv implements RobotEnv {
  private currentFrame?: TelemetryFrame
  private telemetryListeners = new Set<(frame: TelemetryFrame) => void>()
  private snapshotIdx = 0
  private actionIdx = 0
  private pendingTimers: ReturnType<typeof setTimeout>[] = []

  constructor(
    private readonly scenario: ContextFixtureScenario,
    private readonly assets: AssetIndex,
  ) {}

  get latestTelemetry() {
    return this.currentFrame
  }

  async reset(): Promise<ResetResponse> {
    const { observation, ...meta } = structuredClone(this.scenario.reset)
    const hydratedObs = hydrateFrame(observation, this.assets)
    this.currentFrame = hydratedObs
    return { ...meta, observation: hydratedObs }
  }

  async syncGoal(goal: Goal, goalSeq: number): Promise<GoalAck> {
    const nextSpec = this.scenario.goalSyncObservations[goal.goalId]
    if (nextSpec) {
      const nextFrame = hydrateFrame(nextSpec, this.assets)
      // Deliver new epoch telemetry asynchronously after syncGoal ack, matching WebSocket transport.
      const timer = setTimeout(() => {
        this.currentFrame = nextFrame
        for (const listener of this.telemetryListeners) listener(nextFrame)
      }, 0)
      this.pendingTimers.push(timer)
    }
    return {
      episodeId: this.scenario.episodeId,
      epoch: goal.epoch,
      goalSeq,
      goalId: goal.goalId,
      locked: false,
    }
  }

  async syncSpatialMemory(episodeId: string, _patch: SpatialMemoryPatch): Promise<SpatialMemoryAck> {
    return { type: 'spatial_memory_ack', episodeId, ok: true, spatialMemory: [] }
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    const spec = this.scenario.actionResults[this.actionIdx]
    if (!spec) throw new Error(`Unexpected submitOpcode #${this.actionIdx}: ${action.op}`)
    if (action.op !== spec.expectOp) {
      throw new Error(`Expected opcode ${spec.expectOp} at index ${this.actionIdx}, got ${action.op}`)
    }
    this.actionIdx++
    const telemetry = hydrateFrame(spec.telemetry, this.assets)
    this.currentFrame = telemetry
    const receipt: ActionReceipt = {
      ...structuredClone(spec.receipt),
      episodeId: action.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      id: action.id,
      actionObservationId: action.observationId,
      validForMs: action.validForMs,
    }
    return { receipt, telemetry }
  }

  async requestRecovery(episodeId: string, requestId: string, lockId: string): Promise<RecoveryAck> {
    return { episodeId, requestId, lockId, approved: true, locked: false }
  }

  async preempt(req: PreemptRequest): Promise<PreemptAck> {
    return { ...req, type: 'preempt_ack', cancelled: true }
  }

  async highResSnapshot(): Promise<HighResSnapshot> {
    const idx = Math.min(this.snapshotIdx, this.scenario.highResSnapshots.length - 1)
    this.snapshotIdx++
    return hydrateSnapshot(this.scenario.highResSnapshots[idx], this.scenario.episodeId, this.assets)
  }

  async evaluate(): Promise<EvaluateResult> {
    return { success: true, score: 1, terminated: true, truncated: false }
  }

  async health(): Promise<Record<string, unknown>> {
    return { ok: true }
  }

  close() {
    for (const timer of this.pendingTimers) clearTimeout(timer)
    this.pendingTimers = []
    this.telemetryListeners.clear()
  }

  subscribeTelemetry(listener: (frame: TelemetryFrame) => void): () => void {
    this.telemetryListeners.add(listener)
    return () => {
      this.telemetryListeners.delete(listener)
    }
  }
}

export async function replayScenario(
  scenario: ContextFixtureScenario,
  overrides?: { brainConfig?: BrainConfig; cerebellumConfig?: CerebellumConfig },
) {
  const brainCfg = overrides?.brainConfig ?? getBrainConfig()
  const cerebCfg = overrides?.cerebellumConfig ?? getCerebellumConfig()
  const assets = buildAssetIndex(scenario.assets)
  const env = new ScenarioRobotEnv(scenario, assets)
  const brainCaptures: CapturedModelCall[] = []
  const cerebellumCaptures: CapturedModelCall[] = []

  let brainIdx = 0
  const brainModel: BrainModel = {
    async chat(messages, tools) {
      // Immediately deep-clone messages and non-sensitive resolved parameters before any mutation/compaction.
      brainCaptures.push({
        role: 'brain',
        scenarioId: scenario.scenarioId,
        episodeId: scenario.episodeId,
        capturePoint:
          brainIdx === scenario.captureTargets.brainCallIndex
            ? scenario.captureTargets.brainCapturePoint
            : `wake#${brainIdx + 1}`,
        observationMode: scenario.envOverrides.observationMode,
        params: {
          callMethod: 'chat',
          model: scenario.modelParams.brain.model,
          cache: scenario.modelParams.brain.cache,
          reasoningEffort: brainCfg.model.reasoningEffort,
          maxTokens: brainCfg.model.maxTokens,
          toolsCount: tools.length,
        },
        messages: structuredClone(messages),
      })
      const responseObj = scenario.brainResponses[Math.min(brainIdx, scenario.brainResponses.length - 1)]
      brainIdx++
      return { content: JSON.stringify(responseObj) }
    },
  }

  let cerebellumIdx = 0
  const cerebellumModel: Pick<Model, 'chatStream'> = {
    async chatStream(messages, { onDelta }) {
      // Immediately deep-clone messages and non-sensitive resolved parameters before assistant append or compaction.
      cerebellumCaptures.push({
        role: 'cerebellum',
        scenarioId: scenario.scenarioId,
        episodeId: scenario.episodeId,
        capturePoint:
          cerebellumIdx === scenario.captureTargets.cerebellumCallIndex
            ? scenario.captureTargets.cerebellumCapturePoint
            : `frame#${cerebellumIdx + 1}`,
        observationMode: scenario.envOverrides.observationMode,
        params: {
          callMethod: 'chatStream',
          model: scenario.modelParams.cerebellum.model,
          cache: scenario.modelParams.cerebellum.cache,
          reasoningEffort: cerebCfg.model.reasoningEffort,
          maxTokens: cerebCfg.model.maxTokens,
          opcodeOnly: scenario.envOverrides.opcodeOnly,
          compactAfterFrames: cerebCfg.context.compactAfterFrames,
        },
        messages: structuredClone(messages),
      })
      const text = scenario.cerebellumResponses[Math.min(cerebellumIdx, scenario.cerebellumResponses.length - 1)]
      cerebellumIdx++
      onDelta(text)
      return { usage: { prompt_tokens: 1000, completion_tokens: 40 } }
    },
  }

  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel,
    observationMode: scenario.envOverrides.observationMode,
    opcodeOnly: scenario.envOverrides.opcodeOnly,
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 5000,
    closeEnvOnFinish: true,
  })

  const result = await agent.run(scenario.task, scenario.environmentTask)
  const brainCapture = brainCaptures[scenario.captureTargets.brainCallIndex]
  const cerebellumCapture = cerebellumCaptures[scenario.captureTargets.cerebellumCallIndex]
  if (!brainCapture) {
    throw new Error(
      `Missing target brain capture at index ${scenario.captureTargets.brainCallIndex} (captured ${brainCaptures.length})`,
    )
  }
  if (!cerebellumCapture) {
    throw new Error(
      `Missing target cerebellum capture at index ${scenario.captureTargets.cerebellumCallIndex} (captured ${cerebellumCaptures.length})`,
    )
  }

  return {
    result,
    assets,
    brainCapture,
    cerebellumCapture,
    allBrainCaptures: brainCaptures,
    allCerebellumCaptures: cerebellumCaptures,
  }
}

function safeFence(text: string): string {
  const matches = text.match(/`+/g)
  const maxRun = matches ? Math.max(...matches.map((m) => m.length)) : 0
  return '`'.repeat(Math.max(4, maxRun + 1))
}

function resolveImageInfo(url: string, assets: AssetIndex) {
  const known = assets.byDataUrl.get(url)
  if (known) {
    return {
      asset: known.name,
      mediaType: known.mediaType,
      bytes: known.bytes.byteLength,
      sha256: known.sha256,
      rawBytes: known.bytes,
    }
  }
  const match = url.match(/^data:([^;]+);base64,(.*)$/)
  if (!match) {
    throw new Error(`Unexpected non-data image URL in fixture capture: ${url.slice(0, 64)}`)
  }
  const rawBytes = Buffer.from(match[2], 'base64')
  const sha256 = createHash('sha256').update(rawBytes).digest('hex')
  return {
    asset: 'unnamed_image',
    mediaType: match[1],
    bytes: rawBytes.byteLength,
    sha256,
    rawBytes,
  }
}

export function renderContextMarkdown(capture: CapturedModelCall, assets: AssetIndex): string {
  const title = capture.role === 'brain' ? 'Brain' : 'Cerebellum'
  const lines: string[] = [
    `# RUA Context Fixture — ${title}`,
    '',
    '## Scenario',
    `- scenarioId: \`${capture.scenarioId}\``,
    `- episodeId: \`${capture.episodeId}\``,
    `- role: \`${capture.role}\``,
    `- capturePoint: \`${capture.capturePoint}\``,
    `- observationMode: \`${capture.observationMode}\``,
    '',
    '## Resolved Model Parameters (Non-Sensitive)',
  ]

  for (const key of Object.keys(capture.params).sort()) {
    lines.push(`- ${key}: \`${JSON.stringify(capture.params[key])}\``)
  }

  lines.push('', `## Messages (${capture.messages.length})`)

  capture.messages.forEach((msg, msgIndex) => {
    lines.push('', `### Message ${msgIndex} (\`${msg.role}\`)`)
    if (typeof msg.content === 'string') {
      const fence = safeFence(msg.content)
      lines.push(
        `- kind: \`string\``,
        `- utf8Bytes: \`${Buffer.byteLength(msg.content, 'utf8')}\``,
        `- trailingNewline: \`${msg.content.endsWith('\n')}\``,
        `${fence}text`,
        msg.content,
        fence,
      )
    } else if (Array.isArray(msg.content)) {
      lines.push(`- kind: \`parts\``, `- partCount: \`${msg.content.length}\``)
      msg.content.forEach((part, partIndex) => {
        if (part.type === 'text') {
          const fence = safeFence(part.text)
          lines.push(
            '',
            `#### Part ${partIndex} (\`text\`)`,
            `- utf8Bytes: \`${Buffer.byteLength(part.text, 'utf8')}\``,
            `- trailingNewline: \`${part.text.endsWith('\n')}\``,
            `${fence}text`,
            part.text,
            fence,
          )
        } else if (part.type === 'image_url') {
          const info = resolveImageInfo(part.image_url.url, assets)
          lines.push(
            '',
            `#### Part ${partIndex} (\`image_url\`)`,
            `- asset: \`${info.asset}\``,
            `- mediaType: \`${info.mediaType}\``,
            `- bytes: \`${info.bytes}\``,
            `- sha256: \`${info.sha256}\``,
          )
        }
      })
    } else {
      lines.push(`- kind: \`null\``)
    }
  })

  lines.push('')
  return lines.join('\n')
}

export type RawNormalizedPart =
  | { type: 'text'; text: string; utf8Bytes: number }
  | { type: 'image_url'; asset: string; mediaType: string; bytes: number; sha256: string; rawBytes: Buffer }

export type RawNormalizedMessage = {
  role: Message['role']
  contentKind: 'string' | 'parts' | 'null'
  text?: string
  utf8Bytes?: number
  parts?: RawNormalizedPart[]
}

export type RawNormalizedCapture = {
  role: 'brain' | 'cerebellum'
  params: Record<string, unknown>
  messages: RawNormalizedMessage[]
}

export function extractRawStructure(capture: CapturedModelCall, assets: AssetIndex): RawNormalizedCapture {
  return {
    role: capture.role,
    params: structuredClone(capture.params),
    messages: capture.messages.map((msg): RawNormalizedMessage => {
      if (typeof msg.content === 'string') {
        return {
          role: msg.role,
          contentKind: 'string',
          text: msg.content,
          utf8Bytes: Buffer.byteLength(msg.content, 'utf8'),
        }
      }
      if (Array.isArray(msg.content)) {
        return {
          role: msg.role,
          contentKind: 'parts',
          parts: msg.content.map((part): RawNormalizedPart => {
            if (part.type === 'text') {
              return { type: 'text', text: part.text, utf8Bytes: Buffer.byteLength(part.text, 'utf8') }
            }
            const info = resolveImageInfo(part.image_url.url, assets)
            return {
              type: 'image_url',
              asset: info.asset,
              mediaType: info.mediaType,
              bytes: info.bytes,
              sha256: info.sha256,
              rawBytes: info.rawBytes,
            }
          }),
        }
      }
      return { role: msg.role, contentKind: 'null' }
    }),
  }
}
