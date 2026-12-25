import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { getBodyConfig, type BodyConfig } from './body-config.ts'
import { REGION_MAX_SIDE_PX, REGION_MIN_SIDE_PX } from '../contracts/robot-opcode.ts'
import { deepFreeze, parseYaml } from './yaml.ts'

export type SharedPromptFragments = Readonly<{
  robotCapabilities: string
  opcodeReference: string
}>

export function assertRecord(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(`Invalid YAML schema: ${label} must be a mapping.`)
  }
  return value as Record<string, unknown>
}

export function assertExactKeys(obj: Record<string, unknown>, allowed: readonly string[], label: string) {
  const allowedSet = new Set(allowed)
  for (const key of Object.keys(obj)) {
    if (!allowedSet.has(key)) {
      throw new Error(`Invalid YAML schema: unknown field '${key}' in ${label}.`)
    }
  }
  for (const key of allowed) {
    if (!Object.prototype.hasOwnProperty.call(obj, key)) {
      throw new Error(`Invalid YAML schema: missing required field '${key}' in ${label}.`)
    }
  }
}

export function assertNonEmptyString(value: unknown, label: string): string {
  if (typeof value !== 'string' || !value.trim()) {
    throw new Error(`Invalid YAML schema: ${label} must be a non-empty string.`)
  }
  return value
}

export function assertBoolean(value: unknown, label: string): boolean {
  if (typeof value !== 'boolean') {
    throw new Error(`Invalid YAML schema: ${label} must be a boolean.`)
  }
  return value
}

export function assertPositiveInteger(value: unknown, label: string, min = 1): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min) {
    throw new Error(`Invalid YAML schema: ${label} must be an integer >= ${min}.`)
  }
  return value
}

export function assertNonNegativeInteger(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Invalid YAML schema: ${label} must be a non-negative integer.`)
  }
  return value
}

export function assertStringList(value: unknown, label: string): string[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error(`Invalid YAML schema: ${label} must be a non-empty list of strings.`)
  }
  return value.map((item, idx) => assertNonEmptyString(item, `${label}[${idx}]`))
}

export function substitutePlaceholders(
  template: string,
  values: Record<string, string | number>,
  label: string,
): string {
  const required = Object.keys(values)
  for (const key of required) {
    const token = `{{${key}}}`
    if (!template.includes(token)) {
      throw new Error(`Invalid YAML prompt: ${label} is missing required placeholder ${token}.`)
    }
  }
  let out = template
  for (const [key, val] of Object.entries(values)) {
    out = out.replaceAll(`{{${key}}}`, String(val))
  }
  const leftover = out.match(/\{\{[^}]+\}\}/)
  if (leftover) {
    throw new Error(`Invalid YAML prompt: ${label} contains unknown placeholder ${leftover[0]}.`)
  }
  return out
}

export function assembleOrderedFragments(
  order: readonly string[],
  shared: Record<string, string>,
  role: Record<string, string>,
  label: string,
): string {
  const resolved = order.map((ref) => {
    if (ref.startsWith('shared.')) {
      const key = ref.slice('shared.'.length)
      if (!Object.prototype.hasOwnProperty.call(shared, key)) {
        throw new Error(`Invalid YAML prompt: ${label} references missing shared fragment '${ref}'.`)
      }
      return shared[key]
    }
    if (ref.startsWith('role.')) {
      const key = ref.slice('role.'.length)
      if (!Object.prototype.hasOwnProperty.call(role, key)) {
        throw new Error(`Invalid YAML prompt: ${label} references missing role fragment '${ref}'.`)
      }
      return role[key]
    }
    throw new Error(`Invalid YAML prompt: ${label} fragment reference '${ref}' must start with 'shared.' or 'role.'.`)
  })
  return resolved.join('\n\n')
}

export type SharedPromptVisibility = {
  includeBodyMemory?: boolean
  includeSpatialMemory?: boolean
}

export function parseSharedPrompts(
  source: string,
  filename = 'src/config/prompts.yaml',
  bodyConfig: BodyConfig = getBodyConfig(),
  visibility: SharedPromptVisibility = {},
): SharedPromptFragments {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['fragments'], filename)
  const fragments = assertRecord(root.fragments, `${filename}.fragments`)
  assertExactKeys(
    fragments,
    [
      'robotCapabilities',
      'graspDepthCapabilityEnabled',
      'graspDepthCapabilityDisabled',
      'bodyMemoryCapability',
      'spatialMemoryCapability',
      'opcodeReference',
    ],
    `${filename}.fragments`,
  )
  const rawCapabilities = assertNonEmptyString(fragments.robotCapabilities, `${filename}.fragments.robotCapabilities`)
  const capEnabled = assertNonEmptyString(
    fragments.graspDepthCapabilityEnabled,
    `${filename}.fragments.graspDepthCapabilityEnabled`,
  )
  const capDisabled = assertNonEmptyString(
    fragments.graspDepthCapabilityDisabled,
    `${filename}.fragments.graspDepthCapabilityDisabled`,
  )
  const bodyCap = assertNonEmptyString(fragments.bodyMemoryCapability, `${filename}.fragments.bodyMemoryCapability`)
  const spatialCap = assertNonEmptyString(
    fragments.spatialMemoryCapability,
    `${filename}.fragments.spatialMemoryCapability`,
  )
  const includeBody = visibility.includeBodyMemory !== false
  const includeSpatial = visibility.includeSpatialMemory !== false
  const robotCapabilities = substitutePlaceholders(
    rawCapabilities,
    {
      graspDepthCapability: bodyConfig.advisory.fingerDescentClearance ? capEnabled : capDisabled,
      bodyMemoryCapability: includeBody ? '\n  - ' + bodyCap : '',
      spatialMemoryCapability: includeSpatial ? '\n  - ' + spatialCap : '',
    },
    `${filename}.fragments.robotCapabilities`,
  )
  const rawOpcodeReference = assertNonEmptyString(fragments.opcodeReference, `${filename}.fragments.opcodeReference`)
  const opcodeReference = substitutePlaceholders(
    rawOpcodeReference,
    { regionMinSidePx: REGION_MIN_SIDE_PX, regionMaxSidePx: REGION_MAX_SIDE_PX },
    `${filename}.fragments.opcodeReference`,
  )
  return deepFreeze({ robotCapabilities, opcodeReference })
}

let cachedSharedPrompts: SharedPromptFragments | undefined

export function loadSharedPrompts(
  url: URL = new URL('./prompts.yaml', import.meta.url),
  bodyConfig: BodyConfig = getBodyConfig(),
  visibility: SharedPromptVisibility = {},
): SharedPromptFragments {
  const path = fileURLToPath(url)
  return parseSharedPrompts(readFileSync(path, 'utf8'), path, bodyConfig, visibility)
}

export function getSharedPrompts(): SharedPromptFragments {
  if (!cachedSharedPrompts) {
    cachedSharedPrompts = loadSharedPrompts()
  }
  return cachedSharedPrompts
}
