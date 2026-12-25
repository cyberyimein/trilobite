import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import {
  assertBoolean,
  assertExactKeys,
  assertNonEmptyString,
  assertNonNegativeInteger,
  assertPositiveInteger,
  assertRecord,
} from './prompt-loader.ts'
import { deepFreeze, parseYaml } from './yaml.ts'

export type BrainConfig = Readonly<{
  model: Readonly<{
    reasoningEffort: string
    maxTokens: number
  }>
  memory: Readonly<{
    includeBodyMemory: boolean
    includeSpatialMemory: boolean
  }>
  context: Readonly<{
    compactAfterWakes: number
    compactAboveImages: number
    keepRecentUserTurns: number
  }>
}>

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

export function parseBrainConfig(source: string, filename = 'src/brain/config.yaml'): BrainConfig {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['model', 'memory', 'context'], filename)

  const model = assertRecord(root.model, `${filename}.model`)
  assertExactKeys(model, ['reasoningEffort', 'maxTokens'], `${filename}.model`)
  const reasoningEffort = assertNonEmptyString(model.reasoningEffort, `${filename}.model.reasoningEffort`)
  const maxTokens = assertPositiveInteger(model.maxTokens, `${filename}.model.maxTokens`)

  const memory = assertRecord(root.memory, `${filename}.memory`)
  assertExactKeys(memory, ['includeBodyMemory', 'includeSpatialMemory'], `${filename}.memory`)
  const includeBodyMemory = assertBoolean(memory.includeBodyMemory, `${filename}.memory.includeBodyMemory`)
  const includeSpatialMemory = assertBoolean(memory.includeSpatialMemory, `${filename}.memory.includeSpatialMemory`)

  const context = assertRecord(root.context, `${filename}.context`)
  assertExactKeys(context, ['compactAfterWakes', 'compactAboveImages', 'keepRecentUserTurns'], `${filename}.context`)
  const compactAfterWakes = assertPositiveInteger(context.compactAfterWakes, `${filename}.context.compactAfterWakes`)
  const compactAboveImages = assertPositiveInteger(context.compactAboveImages, `${filename}.context.compactAboveImages`)
  const keepRecentUserTurns = assertPositiveInteger(context.keepRecentUserTurns, `${filename}.context.keepRecentUserTurns`)

  return deepFreeze({
    model: { reasoningEffort, maxTokens },
    memory: { includeBodyMemory, includeSpatialMemory },
    context: { compactAfterWakes, compactAboveImages, keepRecentUserTurns },
  })
}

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

let cachedBrainConfig: BrainConfig | undefined
let cachedCerebellumConfig: CerebellumConfig | undefined

export function loadBrainConfig(url: URL = new URL('../brain/config.yaml', import.meta.url)): BrainConfig {
  const path = fileURLToPath(url)
  return parseBrainConfig(readFileSync(path, 'utf8'), path)
}

export function getBrainConfig(): BrainConfig {
  if (!cachedBrainConfig) cachedBrainConfig = loadBrainConfig()
  return cachedBrainConfig
}

export function loadCerebellumConfig(url: URL = new URL('../cerebellum/config.yaml', import.meta.url)): CerebellumConfig {
  const path = fileURLToPath(url)
  return parseCerebellumConfig(readFileSync(path, 'utf8'), path)
}

export function getCerebellumConfig(): CerebellumConfig {
  if (!cachedCerebellumConfig) cachedCerebellumConfig = loadCerebellumConfig()
  return cachedCerebellumConfig
}
