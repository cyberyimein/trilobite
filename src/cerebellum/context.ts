import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import { pruneOldImages, type Message } from '../models/llm.ts'
import { formatSensorPacket } from '../perception/format.ts'
import {
  assembleOrderedFragments,
  assertExactKeys,
  assertNonEmptyString,
  assertRecord,
  assertStringList,
  getSharedPrompts,
  type SharedPromptFragments,
} from '../config/prompt-loader.ts'
import {
  getCerebellumConfig,
  loadCerebellumConfig,
  parseCerebellumConfig,
  type CerebellumConfig,
} from '../config/role-config.ts'
import type { EmbodimentAdapter } from '../contracts/embodiment-adapter.ts'
import type { Goal, TelemetryFrame } from '../contracts/robot-types.ts'
import { deepFreeze, parseYaml } from '../config/yaml.ts'

export { getCerebellumConfig, loadCerebellumConfig, parseCerebellumConfig, type CerebellumConfig }

export type CerebellumPrompts = Readonly<{
  systemPrompt: string
  opcodeOnlySystemPrompt: string
}>

type ImagePart = { type: 'image_url'; image_url: { url: string } }

export function parseCerebellumPrompts(
  source: string,
  shared: SharedPromptFragments = getSharedPrompts(),
  filename = 'src/cerebellum/prompts.yaml',
): CerebellumPrompts {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['systemOrder', 'opcodeOnlySystemOrder', 'fragments'], filename)

  const systemOrder = assertStringList(root.systemOrder, `${filename}.systemOrder`)
  const opcodeOnlySystemOrder = assertStringList(root.opcodeOnlySystemOrder, `${filename}.opcodeOnlySystemOrder`)

  const fragments = assertRecord(root.fragments, `${filename}.fragments`)
  assertExactKeys(fragments, ['defaultBody', 'opcodeOnlyBody', 'controlRules'], `${filename}.fragments`)
  const roleFragments = {
    defaultBody: assertNonEmptyString(fragments.defaultBody, `${filename}.fragments.defaultBody`),
    opcodeOnlyBody: assertNonEmptyString(fragments.opcodeOnlyBody, `${filename}.fragments.opcodeOnlyBody`),
    controlRules: assertNonEmptyString(fragments.controlRules, `${filename}.fragments.controlRules`),
  }

  const systemPrompt = assembleOrderedFragments(systemOrder, shared, roleFragments, `${filename}.systemOrder`)
  const opcodeOnlySystemPrompt = assembleOrderedFragments(
    opcodeOnlySystemOrder,
    shared,
    roleFragments,
    `${filename}.opcodeOnlySystemOrder`,
  )

  return deepFreeze({ systemPrompt, opcodeOnlySystemPrompt })
}

let cachedCerebellumPrompts: CerebellumPrompts | undefined

export function loadCerebellumPrompts(
  url: URL = new URL('./prompts.yaml', import.meta.url),
  shared: SharedPromptFragments = getSharedPrompts(),
): CerebellumPrompts {
  const path = fileURLToPath(url)
  return parseCerebellumPrompts(readFileSync(path, 'utf8'), shared, path)
}

export function getCerebellumPrompts(): CerebellumPrompts {
  if (!cachedCerebellumPrompts) cachedCerebellumPrompts = loadCerebellumPrompts()
  return cachedCerebellumPrompts
}

/**
 * Pure role-level memory selection for Cerebellum.
 * Only narrows already-authorized frame sensor fields; never adds unauthorized fields or mutates input.
 */
export function selectCerebellumFrameMemory(
  frame: TelemetryFrame,
  memoryConfig: CerebellumConfig['memory'],
): TelemetryFrame {
  if (memoryConfig.includeBodyMemory && memoryConfig.includeSpatialMemory) {
    return frame
  }
  const sensor = { ...frame.sensor }
  if (!memoryConfig.includeBodyMemory) delete sensor.bodyMemory
  if (!memoryConfig.includeSpatialMemory) delete sensor.spatialMemory
  return { ...frame, sensor }
}

export class CerebellumContext {
  private messages: Message[] = []
  private goalKey = ''
  private frameCount = 0
  private readonly systemPrompt: string
  private readonly compactAfterFrames: number
  private readonly embodiment?: EmbodimentAdapter

  constructor(
    readonly config: CerebellumConfig = getCerebellumConfig(),
    readonly prompts: CerebellumPrompts = getCerebellumPrompts(),
    options: { opcodeOnly?: boolean; compactAfterFrames?: number; bodyConfig?: BodyConfig; embodiment?: EmbodimentAdapter } = {},
  ) {
    this.systemPrompt = options.opcodeOnly ? prompts.opcodeOnlySystemPrompt : prompts.systemPrompt
    this.compactAfterFrames = options.compactAfterFrames ?? config.context.compactAfterFrames
    this.bodyConfig = options.bodyConfig ?? getBodyConfig()
    this.embodiment = options.embodiment
  }

  readonly bodyConfig: BodyConfig

  get conversation() {
    return this.messages
  }

  get currentGoalKey() {
    return this.goalKey
  }

  reset() {
    this.messages = []
    this.goalKey = ''
    this.frameCount = 0
  }

  ensureGoal(goal: Goal) {
    const key = goal.epoch + ':' + goal.goalId
    if (key === this.goalKey) return
    this.goalKey = key
    this.frameCount = 0
    const facts = (goal.relevantFacts ?? []).slice(0, this.config.memory.relevantFactsLimit)
    const brief = this.embodiment?.formatCerebellumGoalBrief
      ? this.embodiment.formatCerebellumGoalBrief(goal, facts)
      : {
          ActiveGoal: {
            goalId: goal.goalId,
            ...(goal.armId === 'left' || goal.armId === 'right' ? { armId: goal.armId } : {}),
            epoch: goal.epoch,
            kind: goal.kind,
            objective: goal.objective,
            visualAnchor: goal.visualAnchor,
            relevantFacts: facts,
            approxTargetCm: goal.approxTargetCm,
            approachHint: goal.approachHint,
            constraints: goal.constraints,
            successCriteria: goal.successCriteria,
          },
        }
    this.messages = [
      { role: 'system', content: this.systemPrompt },
      { role: 'user', content: 'Active Goal:\n' + JSON.stringify(brief) },
    ]
  }

  pushFrame(frame: TelemetryFrame): Message[] {
    const selectedFrame = selectCerebellumFrameMemory(frame, this.config.memory)
    const packetText = this.embodiment?.formatCerebellumObservation
      ? this.embodiment.formatCerebellumObservation(selectedFrame)
      : formatSensorPacket(selectedFrame, this.bodyConfig)
    const parts: Array<{ type: 'text'; text: string } | ImagePart> = [{ type: 'text', text: packetText }]
    const image =
      selectedFrame.mosaicJpegB64 ??
      (selectedFrame.mosaicJpeg ? Buffer.from(selectedFrame.mosaicJpeg).toString('base64') : undefined)
    if (image) {
      const mime = this.embodiment?.describeImage?.(selectedFrame).mime ?? 'image/jpeg'
      const url = image.startsWith('data:image/') ? image : `data:${mime};base64,` + image
      parts.push({ type: 'image_url', image_url: { url } })
    }
    this.messages.push({ role: 'user', content: parts })
    return this.messages
  }

  rollbackLastUserMessage() {
    this.messages.pop()
  }

  commitAssistantAndCompact(rawText: string) {
    this.messages.push({ role: 'assistant', content: rawText })
    this.frameCount++
    if (this.frameCount > this.compactAfterFrames) this.compact()
  }

  private compact() {
    const prefix = this.messages.slice(0, 2)
    const rest = this.messages.slice(2)
    const userIndices: number[] = []
    for (let i = 0; i < rest.length; i++) {
      if (rest[i].role === 'user') userIndices.push(i)
    }
    const keepTurns = this.config.context.keepRecentTurns
    const keepFrom = userIndices.length > keepTurns ? userIndices[userIndices.length - keepTurns] : 0
    this.messages = [...prefix, ...rest.slice(keepFrom)]
    pruneOldImages(this.messages, this.config.context.imageLimit)
  }
}
