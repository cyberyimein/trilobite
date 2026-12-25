import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import type { SensorPacket } from '../contracts/robot-types.ts'
import { deepFreeze } from './yaml.ts'

export type BodyConfig = Readonly<{
  advisory: Readonly<{
    fingerDescentClearance: boolean
  }>
}>

export function parseBodyConfig(raw: unknown, filename = 'contracts/body.json'): BodyConfig {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error(`Invalid body config (${filename}): root must be a JSON object.`)
  }
  const root = raw as Record<string, unknown>
  for (const key of Object.keys(root)) {
    if (key !== 'advisory') {
      throw new Error(`Invalid body config (${filename}): unknown top-level key '${key}'.`)
    }
  }
  if (!root.advisory || typeof root.advisory !== 'object' || Array.isArray(root.advisory)) {
    throw new Error(`Invalid body config (${filename}): missing 'advisory' object.`)
  }
  const advisory = root.advisory as Record<string, unknown>
  for (const key of Object.keys(advisory)) {
    if (key !== 'fingerDescentClearance') {
      throw new Error(`Invalid body config (${filename}): unknown advisory key '${key}'.`)
    }
  }
  if (!Object.prototype.hasOwnProperty.call(advisory, 'fingerDescentClearance')) {
    throw new Error(`Invalid body config (${filename}): missing 'advisory.fingerDescentClearance'.`)
  }
  if (typeof advisory.fingerDescentClearance !== 'boolean') {
    throw new Error(`Invalid body config (${filename}): 'advisory.fingerDescentClearance' must be a boolean.`)
  }
  return deepFreeze({
    advisory: {
      fingerDescentClearance: advisory.fingerDescentClearance,
    },
  })
}

export function loadBodyConfig(url: URL = new URL('../../contracts/body.json', import.meta.url)): BodyConfig {
  const path = fileURLToPath(url)
  const text = readFileSync(path, 'utf8')
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch (err) {
    throw new Error(`Malformed JSON in body config (${path}): ${String(err)}`)
  }
  return parseBodyConfig(parsed, path)
}

let cachedBodyConfig: BodyConfig | undefined

export function getBodyConfig(): BodyConfig {
  if (!cachedBodyConfig) cachedBodyConfig = loadBodyConfig()
  return cachedBodyConfig
}

/**
 * Pure sensor filter for disabled optional body capabilities.
 * When fingerDescentClearance is disabled, omits left/right advisory finger readings and lastPathCheck
 * while preserving central surface height and required protocol fields.
 */
export function filterSensorByBodyConfig(
  sensor: SensorPacket | undefined,
  bodyConfig: BodyConfig = getBodyConfig(),
): SensorPacket | undefined {
  if (!sensor || bodyConfig.advisory.fingerDescentClearance) return sensor
  const next: SensorPacket = { ...sensor }
  delete next.lastPathCheck
  if (next.graspDepth && typeof next.graspDepth === 'object') {
    const g = next.graspDepth
    next.graspDepth = {
      observationId: g.observationId,
      leftClearanceCm: null,
      rightClearanceCm: null,
      centerSurfaceZCm: g.centerSurfaceZCm,
      ...(g.reason !== undefined && { reason: g.reason }),
    }
  }
  return next
}
