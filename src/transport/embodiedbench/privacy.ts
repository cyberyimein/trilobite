/**
 * Strict allowlist sanitizer for EmbodiedBench observations and RUA TelemetryFrame projection.
 *
 * Invariant (docs/RUA_EMBODIMENT_ADAPTATION.md §3):
 * - Always construct brand-new objects from an explicit allowlist of permitted fields.
 * - Never forward raw environment objects or unknown keys into TelemetryFrame / Brain / Cerebellum.
 * - Mutating any hidden field (depth, mask, misc, object_informations, task_success, reward, oracle)
 *   while holding permitted fields constant produces byte-identical sanitized observations and frames.
 */

import type { TelemetryFrame } from '../../contracts/robot-types.ts'
import {
  EB_VALID_EVAL_SETS,
  type EbEvalSet,
} from './action-codec.ts'
import { EB_DEFAULT_CAPABILITIES, type EbCapabilitiesManifest } from './capabilities.ts'
import type { EbEnhancementsPayload } from './enhancements.ts'

export type EbPublicObservation = Readonly<{
  protocolVersion: string
  upstreamCommit: string
  episodeId: string
  observationId: number
  step: number
  maxSteps: number
  evalSet: EbEvalSet
  episodeIndex: number
  taskVariation: string
  instruction: string
  resolution: number
  multiview?: boolean
  frontRgbB64: string
  imageFormat: string
  annotations: Readonly<{
    xyzAxes: boolean
    detectionBoxes: boolean
  }>
  avgObjCoord: Readonly<Record<string, readonly [number, number, number]>>
  coordMeta: Readonly<{
    frame: 'eb_voxel'
    unit: 'cell'
    source: 'native'
    numberingScope: 'single_frame_sorted_by_y'
  }>
  captureMonoMs: number
  terminated: boolean
  truncated: boolean
  actionSuccess?: boolean
  envFeedback?: string
}>

export const EB_FORBIDDEN_DECISION_KEYS = Object.freeze([
  'front_depth',
  'wrist_depth',
  'left_shoulder_depth',
  'right_shoulder_depth',
  'overhead_depth',
  'front_mask',
  'wrist_mask',
  'left_shoulder_mask',
  'right_shoulder_mask',
  'overhead_mask',
  'front_point_cloud',
  'wrist_point_cloud',
  'misc',
  'object_informations',
  'object_information',
  'joint_positions',
  'joint_velocities',
  'joint_forces',
  'gripper_pose',
  'gripper_open',
  'gripper_touch_forces',
  'state',
  'task_success',
  'taskSuccess',
  'reward',
  'oracle',
  'hidden',
] as const)

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function requireString(obj: Record<string, unknown>, key: string): string {
  const val = obj[key]
  if (typeof val !== 'string') {
    throw new Error(`EB observation missing required string field '${key}'.`)
  }
  return val
}

function requireFiniteNumber(obj: Record<string, unknown>, key: string): number {
  const val = obj[key]
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error(`EB observation missing required finite number field '${key}'.`)
  }
  return val
}

const REWARD_SENTENCE_RE =
  /\s*The current reward obtained is\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?\.?/gi

export function sanitizeEbEnvFeedback(raw: string): string {
  return raw.replace(REWARD_SENTENCE_RE, '').trim()
}

function sanitizeAvgObjCoord(raw: unknown): Readonly<Record<string, readonly [number, number, number]>> {
  if (raw === undefined || raw === null) return Object.freeze({})
  if (!isRecord(raw)) {
    throw new Error('EB observation avgObjCoord must be an object map.')
  }
  const clean: Record<string, readonly [number, number, number]> = {}
  for (const [label, coord] of Object.entries(raw)) {
    if (!Array.isArray(coord) || coord.length !== 3) {
      throw new Error(`EB observation avgObjCoord['${label}'] must be a 3-element tuple.`)
    }
    const xyz: number[] = []
    for (const c of coord) {
      // Observed object voxel projections may legitimately fall outside [0, 99]
      // when an object is displaced near/past the table edge; strict [0, 99]
      // bounds apply to commanded actions only.
      if (typeof c !== 'number' || !Number.isInteger(c)) {
        throw new Error(`EB observation avgObjCoord['${label}'] contains invalid voxel index ${JSON.stringify(c)}.`)
      }
      xyz.push(c)
    }
    clean[label] = Object.freeze([xyz[0], xyz[1], xyz[2]] as const)
  }
  return Object.freeze(clean)
}

/**
 * Construct a clean, frozen EbPublicObservation using ONLY whitelisted fields.
 * All hidden / extra keys on `raw` are completely ignored and never copied.
 */
export function sanitizeEbObservation(raw: unknown): EbPublicObservation {
  if (!isRecord(raw)) {
    throw new Error('EB observation payload must be a JSON object.')
  }
  const evalSet = requireString(raw, 'evalSet') as EbEvalSet
  if (!EB_VALID_EVAL_SETS.includes(evalSet)) {
    throw new Error(`EB observation has unsupported evalSet '${evalSet}'.`)
  }

  const rawAnnotations = isRecord(raw.annotations) ? raw.annotations : {}
  const base: {
    protocolVersion: string
    upstreamCommit: string
    episodeId: string
    observationId: number
    step: number
    maxSteps: number
    evalSet: EbEvalSet
    episodeIndex: number
    taskVariation: string
    instruction: string
    resolution: number
    multiview?: boolean
    frontRgbB64: string
    imageFormat: string
    annotations: Readonly<{ xyzAxes: boolean; detectionBoxes: boolean }>
    avgObjCoord: Readonly<Record<string, readonly [number, number, number]>>
    coordMeta: Readonly<{
      frame: 'eb_voxel'
      unit: 'cell'
      source: 'native'
      numberingScope: 'single_frame_sorted_by_y'
    }>
    captureMonoMs: number
    terminated: boolean
    truncated: boolean
    actionSuccess?: boolean
    envFeedback?: string
  } = {
    protocolVersion: typeof raw.protocolVersion === 'string' ? raw.protocolVersion : 'eb-man-v1',
    upstreamCommit: typeof raw.upstreamCommit === 'string' ? raw.upstreamCommit : '9be4e980',
    episodeId: requireString(raw, 'episodeId'),
    observationId: requireFiniteNumber(raw, 'observationId'),
    step: requireFiniteNumber(raw, 'step'),
    maxSteps: requireFiniteNumber(raw, 'maxSteps'),
    evalSet,
    episodeIndex: requireFiniteNumber(raw, 'episodeIndex'),
    taskVariation: requireString(raw, 'taskVariation'),
    instruction: requireString(raw, 'instruction'),
    resolution: requireFiniteNumber(raw, 'resolution'),
    frontRgbB64: requireString(raw, 'frontRgbB64'),
    imageFormat: typeof raw.imageFormat === 'string' ? raw.imageFormat : 'jpeg',
    annotations: Object.freeze({
      xyzAxes: Boolean(rawAnnotations.xyzAxes ?? true),
      detectionBoxes: Boolean(rawAnnotations.detectionBoxes ?? true),
    }),
    avgObjCoord: sanitizeAvgObjCoord(raw.avgObjCoord),
    coordMeta: Object.freeze({
      frame: 'eb_voxel' as const,
      unit: 'cell' as const,
      source: 'native' as const,
      numberingScope: 'single_frame_sorted_by_y' as const,
    }),
    captureMonoMs: requireFiniteNumber(raw, 'captureMonoMs'),
    terminated: raw.terminated === true,
    truncated: raw.truncated === true,
  }

  if (raw.multiview === true) {
    base.multiview = true
  }
  if (typeof raw.actionSuccess === 'boolean') {
    base.actionSuccess = raw.actionSuccess
  }
  if (typeof raw.envFeedback === 'string') {
    base.envFeedback = sanitizeEbEnvFeedback(raw.envFeedback)
  }
  return Object.freeze(base)
}

/**
 * Project a sanitized EbPublicObservation onto a RUA TelemetryFrame without fabricating
 * any unavailable ManiSkill telemetry (TCP pose, velocity, contact force, hold state, etc.).
 */
export function ebObservationToTelemetryFrame(
  obs: EbPublicObservation,
  context: {
    epoch: number
    goalId: string
    capabilities?: EbCapabilitiesManifest
    transportObservationId?: number
    receivedMonoMs?: number
    enhancements?: EbEnhancementsPayload
    lastCommandedTarget?: Readonly<{
      step: number
      action: readonly number[]
      relativeRefValid: boolean
      invalidReason?: string
    }>
  },
): TelemetryFrame {
  const manifest = context.capabilities ?? EB_DEFAULT_CAPABILITIES
  const enhancements = context.enhancements
  return {
    episodeId: obs.episodeId,
    epoch: context.epoch,
    goalId: context.goalId,
    observationId: context.transportObservationId ?? obs.observationId,
    captureMonoMs: context.receivedMonoMs ?? obs.captureMonoMs,
    imageSize: obs.resolution,
    mosaicJpegB64: obs.frontRgbB64,
    sensor: {
      // Explicitly mark absent ManiSkill sensors as 'unknown' — NEVER fabricate numbers
      eePosCm: 'unknown',
      eeRpyDeg: 'unknown',
      eeVelCmS: 'unknown',
      holdState: 'unknown',
      holdProfile: 'unknown',
      gripWidthCm: 'unknown',
      contactState: 'unknown',
      contactForceN: 'unknown',
      contactDir: 'unknown',
      contactSurface: 'unknown',
      activeReflexes: [],
      reflexLocked: false,
      signals: obs.terminated
        ? ['eb_turn_based', 'episode_terminated']
        : obs.truncated
          ? ['eb_turn_based', 'episode_truncated']
          : ['eb_turn_based'],
      eb: {
        body: manifest.body,
        evalSet: obs.evalSet,
        episodeIndex: obs.episodeIndex,
        taskVariation: obs.taskVariation,
        instruction: obs.instruction,
        step: obs.step,
        maxSteps: obs.maxSteps,
        ebObservationId: obs.observationId,
        resolution: obs.resolution,
        ...(obs.multiview && { multiview: true }),
        serverCaptureMonoMs: obs.captureMonoMs,
        terminated: obs.terminated,
        truncated: obs.truncated,
        imageFormat: obs.imageFormat,
        annotations: obs.annotations,
        avgObjCoord: obs.avgObjCoord,
        coordMeta: obs.coordMeta,
        ...(obs.actionSuccess !== undefined && { actionSuccess: obs.actionSuccess }),
        ...(obs.envFeedback !== undefined && { envFeedback: obs.envFeedback }),
        capabilities: manifest.capabilities,
        allowedOpcodes: manifest.allowedOpcodes,
        ...(context.lastCommandedTarget && {
          lastCommandedTarget: {
            source: 'commanded_target',
            step: context.lastCommandedTarget.step,
            action: [...context.lastCommandedTarget.action],
            relativeRefValid: context.lastCommandedTarget.relativeRefValid,
            ...(context.lastCommandedTarget.invalidReason && {
              invalidReason: context.lastCommandedTarget.invalidReason,
            }),
          },
        }),
        ...(enhancements?.derived && { derived: enhancements.derived }),
        ...(enhancements?.estimated && { estimated: enhancements.estimated }),
      },
    },
  }
}
