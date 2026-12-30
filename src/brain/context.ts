import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import sharp from 'sharp'
import { filterSensorByBodyConfig, getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import { compactEpochMessages, pruneOldImages, type Message } from '../models/llm.ts'
import { mergeFacts } from './facts.ts'
import {
  assembleOrderedFragments,
  assertExactKeys,
  assertNonEmptyString,
  assertRecord,
  assertStringList,
  getSharedPrompts,
  substitutePlaceholders,
  type SharedPromptFragments,
} from '../config/prompt-loader.ts'
import {
  getBrainConfig,
  loadBrainConfig,
  parseBrainConfig,
  type BrainConfig,
} from '../config/role-config.ts'
import {
  EXPLORE_TILE_SIZE_PX,
  REGION_MAX_SIDE_PX,
  REGION_MIN_SIDE_PX,
  pixelMaxCoord,
} from '../contracts/robot-opcode.ts'
import type { EmbodimentAdapter } from '../contracts/embodiment-adapter.ts'
import type { HighResSnapshot, SensorPacket, TelemetryFrame } from '../contracts/robot-types.ts'
import type { WakeBundle } from '../runtime/wake-manager.ts'
import { deepFreeze, parseYaml } from '../config/yaml.ts'

export { getBrainConfig, loadBrainConfig, parseBrainConfig, type BrainConfig }

/** Maximum Brain model turns per EXPLORE session (distinct from PC EXPLORE_MAX_ACTIONS). */
export const EXPLORE_MAX_MODEL_TURNS = 12

export type BrainPrompts = Readonly<{
  systemPrompt: string
  jsonRepairTemplate: string
  exploreStepInstructions: string
  exploreReviewInstruction: string
  dualArmSystemExtension: string
  dualArmTaskBanner: string
}>

export type BrainEnvironment = {
  arms?: readonly ('left' | 'right')[]
  episodeId?: string
  task?: string
  clock?: Record<string, unknown>
  observationMode?: string
  workspace?: Record<string, unknown>
  calibration?: Record<string, unknown>
  physicsHz?: number
  controlHz?: number
  maxSteps?: number
  clockMode?: string
  timeScale?: number
  taskGoalCm?: number[]
  [key: string]: unknown
}

export type PendingBrainTurn = { userMessage: Message; compactedMessages?: Message[] }
type ImagePart = { type: 'image_url'; image_url: { url: string } }
type TextPart = { type: 'text'; text: string }

export function parseBrainPrompts(
  source: string,
  shared: SharedPromptFragments = getSharedPrompts(),
  filename = 'src/brain/prompts.yaml',
): BrainPrompts {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['systemOrder', 'fragments', 'templates'], filename)

  const systemOrder = assertStringList(root.systemOrder, `${filename}.systemOrder`)
  const fragments = assertRecord(root.fragments, `${filename}.fragments`)
  assertExactKeys(fragments, ['planner'], `${filename}.fragments`)
  const planner = assertNonEmptyString(fragments.planner, `${filename}.fragments.planner`)

  const systemPrompt = assembleOrderedFragments(
    systemOrder,
    shared,
    { planner },
    `${filename}.systemOrder`,
  )

  const templates = assertRecord(root.templates, `${filename}.templates`)
  assertExactKeys(
    templates,
    [
      'jsonRepair',
      'exploreStepInstructions',
      'exploreReviewInstruction',
      'dualArmSystemExtension',
      'dualArmTaskBanner',
    ],
    `${filename}.templates`,
  )
  const jsonRepairTemplate = assertNonEmptyString(templates.jsonRepair, `${filename}.templates.jsonRepair`)
  // Validate jsonRepair placeholder once at load time
  substitutePlaceholders(jsonRepairTemplate, { errorMessage: 'validation_check' }, `${filename}.templates.jsonRepair`)

  const rawExploreStep = assertNonEmptyString(
    templates.exploreStepInstructions,
    `${filename}.templates.exploreStepInstructions`,
  )
  const exploreStepInstructions = substitutePlaceholders(
    rawExploreStep,
    { regionMinSidePx: REGION_MIN_SIDE_PX, regionMaxSidePx: REGION_MAX_SIDE_PX },
    `${filename}.templates.exploreStepInstructions`,
  )

  const exploreReviewInstruction = assertNonEmptyString(
    templates.exploreReviewInstruction,
    `${filename}.templates.exploreReviewInstruction`,
  )
  const dualArmSystemExtension = assertNonEmptyString(
    templates.dualArmSystemExtension,
    `${filename}.templates.dualArmSystemExtension`,
  )
  const dualArmTaskBanner = assertNonEmptyString(
    templates.dualArmTaskBanner,
    `${filename}.templates.dualArmTaskBanner`,
  )

  return deepFreeze({
    systemPrompt,
    jsonRepairTemplate,
    exploreStepInstructions,
    exploreReviewInstruction,
    dualArmSystemExtension,
    dualArmTaskBanner,
  })
}

let cachedBrainPrompts: BrainPrompts | undefined

export function loadBrainPrompts(
  url: URL = new URL('./prompts.yaml', import.meta.url),
  shared: SharedPromptFragments = getSharedPrompts(),
): BrainPrompts {
  const path = fileURLToPath(url)
  return parseBrainPrompts(readFileSync(path, 'utf8'), shared, path)
}

export function getBrainPrompts(): BrainPrompts {
  if (!cachedBrainPrompts) cachedBrainPrompts = loadBrainPrompts()
  return cachedBrainPrompts
}

export function formatFactsLedger(facts: string[]) {
  return facts.length ? facts.join('\n') : ''
}

export function formatBrainJsonRepairPrompt(errorMessage: string, prompts: BrainPrompts = getBrainPrompts()): string {
  return prompts.jsonRepairTemplate.replaceAll('{{errorMessage}}', errorMessage)
}

export function formatExploreStepPrompt(
  params: {
    sessionId: string
    step: number
    maxSteps: number
    objective: string
    observationId: number
    sensor?: SensorPacket
    collectedMeasurements: Array<Record<string, unknown>>
    collectedActions: Array<Record<string, unknown>>
  },
  prompts: BrainPrompts = getBrainPrompts(),
): string {
  const hdMaxPx = pixelMaxCoord(EXPLORE_TILE_SIZE_PX)
  return [
    `EXPLORE session ${params.sessionId} (step ${params.step}/${params.maxSteps}, native ${EXPLORE_TILE_SIZE_PX}x${EXPLORE_TILE_SIZE_PX} HD, pixels u,v in 0..${hdMaxPx} per tile).`,
    `Objective: ${params.objective}`,
    `Current observationId=${params.observationId}, pose=${JSON.stringify(params.sensor?.eePosCm)}, rpy=${JSON.stringify(params.sensor?.eeRpyDeg)}, tcpSurfaceZCm=${JSON.stringify(params.sensor?.tcpSurfaceZCm ?? 'unknown')}, tcpClearanceCm=${JSON.stringify(params.sensor?.tcpClearanceCm ?? 'unknown')}`,
    params.collectedMeasurements.length ? `Measurements so far: ${JSON.stringify(params.collectedMeasurements.slice(-6))}` : '',
    params.collectedActions.length ? `Last action: ${JSON.stringify(params.collectedActions.at(-1))}` : '',
    prompts.exploreStepInstructions,
  ]
    .filter(Boolean)
    .join('\n')
}

export function formatExploreReviewPrompt(
  params: {
    sessionId: string
    returnResult?: string
    sceneCheck?: string
    objective: string
    collectedMeasurements: Array<Record<string, unknown>>
    collectedActions: Array<Record<string, unknown>>
  },
  prompts: BrainPrompts = getBrainPrompts(),
): string {
  return [
    `EXPLORE REVIEWING for session ${params.sessionId} (returnResult=${params.returnResult}, sceneCheck=${params.sceneCheck}).`,
    `Objective: ${params.objective}`,
    `PC verified measurements: ${JSON.stringify(params.collectedMeasurements)}`,
    `PC verified actions: ${JSON.stringify(params.collectedActions)}`,
    prompts.exploreReviewInstruction,
  ].join('\n')
}

/**
 * Pure role-level memory selection for Brain.
 * Only narrows already-authorized sensor fields; never adds unauthorized fields or mutates input.
 */
export function selectBrainSensorMemory(
  sensor: SensorPacket | undefined,
  memoryConfig: BrainConfig['memory'],
): SensorPacket | undefined {
  if (!sensor || (memoryConfig.includeBodyMemory && memoryConfig.includeSpatialMemory)) {
    return sensor
  }
  const selected: SensorPacket = { ...sensor }
  if (!memoryConfig.includeBodyMemory) delete selected.bodyMemory
  if (!memoryConfig.includeSpatialMemory) delete selected.spatialMemory
  return selected
}

export function compactKeyframeSensor(sensor: TelemetryFrame['sensor'] | undefined) {
  if (!sensor || typeof sensor !== 'object') return sensor
  const {
    bodyMemory: _bm,
    spatialMemory: _sm,
    localHeightmap: _hm,
    reflexState: _rs,
    reflexMetrics: _rm,
    depthGridCm: _dg,
    lastRegion: _region,
    recentRegions: _regions,
    graspDepth: _grasp,
    lastPathCheck: _path,
    ...compact
  } = sensor
  return compact
}

export function cloneMessage(message: Message): Message {
  if (!Array.isArray(message.content)) return { ...message }
  return {
    ...message,
    content: message.content.map((part) =>
      part.type === 'image_url' ? { ...part, image_url: { ...part.image_url } } : { ...part },
    ),
  }
}

export function countImageParts(messages: Message[]) {
  return messages.reduce((count, message) => {
    if (!Array.isArray(message.content)) return count
    return count + message.content.filter((part) => part.type === 'image_url').length
  }, 0)
}

async function imageUrl(
  value: unknown,
  fallbackWidth: number,
  fallbackHeight: number,
  mime = 'image/jpeg',
): Promise<string | undefined> {
  if (typeof value === 'string' && value) return value.startsWith('data:image/') ? value : `data:${mime};base64,` + value
  if (value instanceof Uint8Array) {
    const channels =
      value.byteLength === fallbackWidth * fallbackHeight * 3
        ? 3
        : value.byteLength === fallbackWidth * fallbackHeight * 4
          ? 4
          : undefined
    if (channels) {
      const image = await sharp(Buffer.from(value), {
        raw: { width: fallbackWidth, height: fallbackHeight, channels },
      })
        .jpeg({ quality: 85 })
        .toBuffer()
      return 'data:image/jpeg;base64,' + image.toString('base64')
    }
    return 'data:image/jpeg;base64,' + Buffer.from(value).toString('base64')
  }
  if (!Array.isArray(value) || !value.length) return undefined
  let rows: unknown = value
  while (Array.isArray(rows) && rows.length === 1 && Array.isArray(rows[0]) && Array.isArray(rows[0][0])) rows = rows[0]
  if (!Array.isArray(rows) || !rows.length || !Array.isArray(rows[0]) || !rows[0].length) return undefined
  const height = rows.length
  const width = rows[0].length
  const firstPixel = rows[0][0]
  const channels = Array.isArray(firstPixel) ? firstPixel.length : 1
  if (channels < 1 || channels > 4) return undefined
  const values: number[] = []
  for (const row of rows) {
    if (!Array.isArray(row) || row.length !== width) return undefined
    for (const pixel of row) {
      const valuesForPixel = Array.isArray(pixel) ? pixel : [pixel]
      if (valuesForPixel.length !== channels || !valuesForPixel.every((part) => typeof part === 'number' && Number.isFinite(part)))
        return undefined
      values.push(...(valuesForPixel as number[]))
    }
  }
  const image = await sharp(Buffer.from(values), {
    raw: { width: width || fallbackWidth, height: height || fallbackHeight, channels: channels as 1 | 2 | 3 | 4 },
  })
    .jpeg({ quality: 85 })
    .toBuffer()
  return 'data:image/jpeg;base64,' + image.toString('base64')
}

async function addSnapshotImages(
  parts: Array<TextPart | ImagePart>,
  snapshot: HighResSnapshot | undefined,
  describeImage?: EmbodimentAdapter['describeImage'],
) {
  if (!snapshot) return
  if (describeImage) {
    const desc = describeImage({ sensor: snapshot.sensor, imageSize: snapshot.observation?.imageSize })
    const url = await imageUrl(snapshot.baseRgb ?? snapshot.mosaicJpegB64, 500, 500, desc.mime ?? 'image/jpeg')
    if (url) {
      parts.push({ type: 'text', text: desc.label ?? 'High-resolution view:' })
      parts.push({ type: 'image_url', image_url: { url } })
    }
    return
  }
  const snapArm =
    snapshot.observation?.armId === 'left' || snapshot.observation?.armId === 'right'
      ? snapshot.observation.armId
      : undefined
  const wristLabel = snapArm ? `${snapArm} wrist camera (active arm: ${snapArm})` : 'wrist camera'
  const views: Array<[string, unknown, number, number]> = [
    ['base camera', snapshot.baseRgb, 640, 480],
    [wristLabel, snapshot.wristRgb, 512, 512],
    ['side camera', snapshot.sideRgb, 640, 480],
  ]
  if (!views.some(([, image]) => image !== undefined) && snapshot.mosaicJpegB64) {
    views.push(['multi-view camera mosaic', snapshot.mosaicJpegB64, 512, 256])
  }
  if (snapshot.baseHeightRgb !== undefined) {
    views.push([
      'fixed base-camera height map Z in base frame (cm: 0=navy tabletop, 5=cyan, 10=green, 15=yellow, 20+=red, black=unknown, contour lines every 4 cm)',
      snapshot.baseHeightRgb,
      256,
      304,
    ])
  }
  for (const [name, raw, width, height] of views) {
    const url = await imageUrl(raw, width, height)
    if (!url) continue
    parts.push({ type: 'text', text: 'High-resolution view: ' + name + '.' })
    parts.push({ type: 'image_url', image_url: { url } })
  }
}

export async function addFrameImage(
  parts: Array<TextPart | ImagePart>,
  frame: TelemetryFrame,
  describeImage?: EmbodimentAdapter['describeImage'],
) {
  const mime = describeImage?.(frame).mime ?? 'image/jpeg'
  const url = frame.mosaicJpegB64
    ? await imageUrl(frame.mosaicJpegB64, 512, 256, mime)
    : frame.mosaicJpeg
      ? await imageUrl(frame.mosaicJpeg, 512, 256, mime)
      : undefined
  if (url) parts.push({ type: 'image_url', image_url: { url } })
}

export class BrainContext {
  private messages: Message[] = []
  private factsLedger: string[] = []
  private committedGoalIds = new Set<string>()
  private wakesSinceCompaction = 0
  private brainEpoch = 0
  private generationValue = 0
  private pendingTurns = new Map<string, PendingBrainTurn[]>()

  constructor(
    readonly config: BrainConfig = getBrainConfig(),
    readonly prompts: BrainPrompts = getBrainPrompts(),
    readonly bodyConfig: BodyConfig = getBodyConfig(),
    readonly embodiment?: EmbodimentAdapter,
  ) {}

  get brainMessages() {
    return this.messages.slice()
  }

  get facts() {
    return [...this.factsLedger]
  }

  get epoch() {
    return this.brainEpoch
  }

  get generation() {
    return this.generationValue
  }

  get committedIds() {
    return new Set(this.committedGoalIds)
  }

  get isInitialized() {
    return this.messages.length >= 2
  }

  reset(task: string, environment: BrainEnvironment = {}) {
    this.generationValue++
    this.brainEpoch = 0
    this.wakesSinceCompaction = 0
    this.factsLedger = []
    this.committedGoalIds.clear()
    this.pendingTurns.clear()
    const dualArm = environment.arms?.includes('left') && environment.arms.includes('right')
    const systemPrompt = dualArm
      ? this.prompts.systemPrompt + '\n' + this.prompts.dualArmSystemExtension
      : this.prompts.systemPrompt
    const effectiveTask = dualArm
      ? `${task}\n${this.prompts.dualArmTaskBanner}`
      : task
    const fixedMetadata = this.embodiment?.formatBrainResetMetadata
      ? this.embodiment.formatBrainResetMetadata(environment)
      : {
          episodeId: environment.episodeId,
          task: environment.task,
          arms: environment.arms,
          clock: environment.clock ?? {},
          observationMode: environment.observationMode ?? 'sensors',
          physicsHz: environment.physicsHz,
          controlHz: environment.controlHz,
          maxSteps: environment.maxSteps,
          clockMode: environment.clockMode,
          timeScale: environment.timeScale,
          workspace: environment.workspace ?? {},
          calibration: environment.calibration ?? {},
          ...(environment.taskGoalCm !== undefined && { taskGoalCm: environment.taskGoalCm }),
        }
    this.messages = [
      { role: 'system', content: systemPrompt },
      {
        role: 'user',
        content: 'Task: ' + effectiveTask + '\nFixed environment metadata: ' + JSON.stringify(fixedMetadata),
      },
    ]
  }

  async preparePlanCall(wakeBundle: WakeBundle): Promise<{
    userMessage: Message
    callMessages: Message[]
    compactedMessages?: Message[]
    imageCount: number
  }> {
    this.wakesSinceCompaction++
    const userParts: Array<TextPart | ImagePart> = [{ type: 'text', text: this.formatWakeBundle(wakeBundle) }]
    await addSnapshotImages(userParts, wakeBundle.highResSnapshot, this.embodiment?.describeImage)
    for (const frame of wakeBundle.causalKeyframes ?? []) {
      const keyframePayload = this.embodiment?.formatBrainKeyframe
        ? this.embodiment.formatBrainKeyframe(frame)
        : {
            ...(frame.armId ? { armId: frame.armId } : {}),
            captureMonoMs: frame.captureMonoMs,
            sensor: compactKeyframeSensor(frame.sensor),
            rawSummary: frame.rawSummary,
          }
      userParts.push({
        type: 'text',
        text: 'Causal keyframe #' + frame.observationId + ': ' + JSON.stringify(keyframePayload),
      })
      await addFrameImage(userParts, frame, this.embodiment?.describeImage)
    }
    const userMessage: Message = { role: 'user', content: userParts }
    const callMessages = [...this.messages.map(cloneMessage), userMessage]
    let compactedMessages: Message[] | undefined
    const initialImageCount = countImageParts(callMessages)
    if (
      this.wakesSinceCompaction > this.config.context.compactAfterWakes ||
      initialImageCount > this.config.context.compactAboveImages
    ) {
      compactEpochMessages(callMessages, formatFactsLedger(this.factsLedger), this.config.context.keepRecentUserTurns)
      pruneOldImages(callMessages)
      compactedMessages = callMessages
    }
    return {
      userMessage,
      callMessages,
      ...(compactedMessages && { compactedMessages }),
      imageCount: countImageParts(callMessages),
    }
  }

  stagePendingTurn(rawText: string, pending: PendingBrainTurn) {
    const list = this.pendingTurns.get(rawText) ?? []
    list.push(pending)
    this.pendingTurns.set(rawText, list)
  }

  commitTurn(rawText: string, factsPatch: string[], goalIds: string[]) {
    const pendingTurns = this.pendingTurns.get(rawText)
    const pending = pendingTurns?.shift()
    if (!pending) throw new Error('Cannot commit a Brain turn that is not pending.')
    if (!pendingTurns?.length) this.pendingTurns.delete(rawText)
    if (pending.compactedMessages) {
      this.messages = [...pending.compactedMessages]
      this.wakesSinceCompaction = 0
      this.brainEpoch++
    } else {
      this.messages.push(pending.userMessage)
    }
    this.factsLedger = mergeFacts(this.factsLedger, factsPatch)
    for (const goalId of goalIds) this.committedGoalIds.add(goalId)
    this.messages.push({ role: 'assistant', content: rawText })
  }

  discardTurn(rawText: string) {
    const pendingTurns = this.pendingTurns.get(rawText)
    if (!pendingTurns?.length) return false
    pendingTurns.shift()
    if (!pendingTurns.length) this.pendingTurns.delete(rawText)
    return true
  }

  async appendDirectUser(promptText: string, frame: TelemetryFrame | undefined): Promise<Message[]> {
    const userParts: Array<TextPart | ImagePart> = [{ type: 'text', text: promptText }]
    if (frame) await addFrameImage(userParts, frame)
    this.messages.push({ role: 'user', content: userParts })
    return this.messages
  }

  appendDirectAssistant(content: string) {
    this.messages.push({ role: 'assistant', content })
  }

  mergeDirectFacts(factsPatch: string[]) {
    if (factsPatch.length) this.factsLedger = mergeFacts(this.factsLedger, factsPatch)
  }

  formatWakeBundle(bundle: WakeBundle) {
    if (this.embodiment?.formatBrainWakeBundle) {
      return this.embodiment.formatBrainWakeBundle(bundle, this.committedGoalIds)
    }
    const events = bundle.events.map((event) => ({
      code: event.code,
      priority: event.priority,
      detail: event.detail,
      lockId: event.lockId,
    }))
    const latestSensor = filterSensorByBodyConfig(
      selectBrainSensorMemory(bundle.latestSensor, this.config.memory),
      this.bodyConfig,
    )
    return [
      'WakeBundle',
      'Episode: ' + String(bundle.episodeId ?? 'unknown'),
      'Plan epoch: ' + String(bundle.epoch ?? 0),
      ...(this.committedGoalIds.size
        ? ['Previously used goalIds (must use fresh unique IDs): ' + [...this.committedGoalIds].join(', ')]
        : []),
      'Events: ' + JSON.stringify(events),
      'Diagnosis context: ' +
        JSON.stringify({
          latestSensor,
          rawSummary: bundle.rawSummary,
          recentCerebellumObservations: bundle.recentCerebellumObservations ?? [],
          ...(bundle.recentMeasurements?.length ? { recentMeasurements: bundle.recentMeasurements } : {}),
          ...(bundle.recentRegions?.length ? { recentRegions: bundle.recentRegions } : {}),
          ...(bundle.exploreSummaries?.length ? { exploreSummaries: bundle.exploreSummaries } : {}),
          ...(bundle.motionPreview ? { motionPreview: bundle.motionPreview } : {}),
          snapshotError: bundle.snapshotError,
        }),
    ].join('\n')
  }
}
