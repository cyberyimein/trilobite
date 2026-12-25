import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { getBodyConfig, type BodyConfig } from '../body-config.ts'
import { pruneOldImages, type Message } from '../llm.ts'
import { formatSensorPacket } from '../perception.ts'
import {
  assembleOrderedFragments,
  assertBoolean,
  assertExactKeys,
  assertNonEmptyString,
  assertNonNegativeInteger,
  assertPositiveInteger,
  assertRecord,
  assertStringList,
  getSharedPrompts,
  type SharedPromptFragments,
} from '../prompt-loader.ts'
import type { Goal, TelemetryFrame } from '../robot-types.ts'
import { deepFreeze, parseYaml } from '../yaml.ts'

export type CerebellumConfig = Readonly<{
  model: Readonly<{
    reasoningEffort: string
    maxTokens: number
  }>
  memory: Readonly<{
    includeBodyMemory: boolean
    includeSpatialMemory: boolean
    relevantFactsLimit: number
  }>
  context: Readonly<{
    compactAfterFrames: number
    keepRecentTurns: number
    imageLimit: number
  }>
}>

export type CerebellumPrompts = Readonly<{
  systemPrompt: string
  opcodeOnlySystemPrompt: string
}>

type ImagePart = { type: 'image_url'; image_url: { url: string } }

export function parseCerebellumConfig(source: string, filename = 'src/cerebellum/config.yaml'): CerebellumConfig {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['model', 'memory', 'context'], filename)

  const model = assertRecord(root.model, `${filename}.model`)
  assertExactKeys(model, ['reasoningEffort', 'maxTokens'], `${filename}.model`)
  const reasoningEffort = assertNonEmptyString(model.reasoningEffort, `${filename}.model.reasoningEffort`)
  const maxTokens = assertPositiveInteger(model.maxTokens, `${filename}.model.maxTokens`)

  const memory = assertRecord(root.memory, `${filename}.memory`)
  assertExactKeys(memory, ['includeBodyMemory', 'includeSpatialMemory', 'relevantFactsLimit'], `${filename}.memory`)
  const includeBodyMemory = assertBoolean(memory.includeBodyMemory, `${filename}.memory.includeBodyMemory`)
  const includeSpatialMemory = assertBoolean(memory.includeSpatialMemory, `${filename}.memory.includeSpatialMemory`)
  const relevantFactsLimit = assertNonNegativeInteger(memory.relevantFactsLimit, `${filename}.memory.relevantFactsLimit`)

  const context = assertRecord(root.context, `${filename}.context`)
  assertExactKeys(context, ['compactAfterFrames', 'keepRecentTurns', 'imageLimit'], `${filename}.context`)
  const compactAfterFrames = assertPositiveInteger(context.compactAfterFrames, `${filename}.context.compactAfterFrames`)
  const keepRecentTurns = assertPositiveInteger(context.keepRecentTurns, `${filename}.context.keepRecentTurns`)
  const imageLimit = assertNonNegativeInteger(context.imageLimit, `${filename}.context.imageLimit`)

  return deepFreeze({
    model: { reasoningEffort, maxTokens },
    memory: { includeBodyMemory, includeSpatialMemory, relevantFactsLimit },
    context: { compactAfterFrames, keepRecentTurns, imageLimit },
  })
}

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

let cachedCerebellumConfig: CerebellumConfig | undefined
let cachedCerebellumPrompts: CerebellumPrompts | undefined

export function loadCerebellumConfig(url: URL = new URL('./config.yaml', import.meta.url)): CerebellumConfig {
  const path = fileURLToPath(url)
  return parseCerebellumConfig(readFileSync(path, 'utf8'), path)
}

export function getCerebellumConfig(): CerebellumConfig {
  if (!cachedCerebellumConfig) cachedCerebellumConfig = loadCerebellumConfig()
  return cachedCerebellumConfig
}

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

  constructor(
    readonly config: CerebellumConfig = getCerebellumConfig(),
    readonly prompts: CerebellumPrompts = getCerebellumPrompts(),
    options: { opcodeOnly?: boolean; compactAfterFrames?: number; bodyConfig?: BodyConfig } = {},
  ) {
    this.systemPrompt = options.opcodeOnly ? prompts.opcodeOnlySystemPrompt : prompts.systemPrompt
    this.compactAfterFrames = options.compactAfterFrames ?? config.context.compactAfterFrames
    this.bodyConfig = options.bodyConfig ?? getBodyConfig()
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
    const brief = {
      ActiveGoal: {
        goalId: goal.goalId,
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
    const parts: Array<{ type: 'text'; text: string } | ImagePart> = [
      { type: 'text', text: formatSensorPacket(selectedFrame, this.bodyConfig) },
    ]
    const image =
      selectedFrame.mosaicJpegB64 ??
      (selectedFrame.mosaicJpeg ? Buffer.from(selectedFrame.mosaicJpeg).toString('base64') : undefined)
    if (image) {
      parts.push({ type: 'image_url', image_url: { url: 'data:image/jpeg;base64,' + image } })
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
