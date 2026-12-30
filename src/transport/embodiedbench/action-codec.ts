/**
 * EmbodiedBench (EB-Manipulation) 7-DoF discrete action codec, validator, and quantizer.
 *
 * Verified against EmbodiedBench@9be4e980 (embodiedbench/envs/eb_manipulation/eb_man_utils.py):
 * - SCENE_BOUNDS = [-0.3, -0.5, 0.6, 0.7, 0.5, 1.6] meters
 * - VOXEL_SIZE = 100 -> integer indices X, Y, Z in [0, 99], 1 cm per cell, mapped to cell center (+0.5 cm)
 * - ROTATION_RESOLUTION = 3 deg -> integer indices Roll, Pitch, Yaw in [0, 120], deg = idx * 3 - 180, 'xyz' Euler
 * - Gripper in {0, 1}: 0 = CLOSED, 1 = OPEN
 * - Max steps per episode = 15
 */

import type { RobotAction } from '../../contracts/robot-types.ts'
import { EB_DEFAULT_CAPABILITIES, type EbCapabilitiesManifest } from './capabilities.ts'

export const EB_SCENE_BOUNDS = Object.freeze([-0.3, -0.5, 0.6, 0.7, 0.5, 1.6] as const)
export const EB_VOXEL_SIZE = 100
export const EB_POS_MIN_INDEX = 0
export const EB_POS_MAX_INDEX = EB_VOXEL_SIZE - 1 // 99
export const EB_CELL_WIDTH_M = 0.01
export const EB_CELL_HALF_WIDTH_M = EB_CELL_WIDTH_M / 2 // 0.005 m = 0.5 cm

export const EB_ROTATION_RESOLUTION_DEG = 3
export const EB_ROT_MIN_INDEX = 0
export const EB_ROT_MAX_INDEX = 120 // 0 -> -180 deg, 60 -> 0 deg, 120 -> +180 deg
export const EB_ROT_HALF_STEP_DEG = EB_ROTATION_RESOLUTION_DEG / 2 // 1.5 deg

export const EB_GRIPPER_CLOSED = 0 as const
export const EB_GRIPPER_OPEN = 1 as const

export const EB_MAX_EPISODE_STEPS = 15
export const EB_DEFAULT_RESOLUTION = 500
export const EB_SUPPORTED_RESOLUTIONS = Object.freeze([300, 500, 700] as const)

export const EB_VALID_EVAL_SETS = Object.freeze([
  'base',
  'common_sense',
  'complex',
  'spatial',
  'visual',
] as const)

export type EbEvalSet = (typeof EB_VALID_EVAL_SETS)[number]

export type DiscreteAction7D = readonly [number, number, number, number, number, number, 0 | 1]

export type EbActionRejectionCode =
  | 'UNSUPPORTED_OPCODE'
  | 'UNSUPPORTED_SPEED_PARAM'
  | 'MISSING_EVIDENCE_TCP_POSE'
  | 'INVALID_ACTION_LENGTH'
  | 'INVALID_ACTION_TYPE'
  | 'POSITION_INDEX_OUT_OF_RANGE'
  | 'ROTATION_INDEX_OUT_OF_RANGE'
  | 'INVALID_GRIPPER_VALUE'
  | 'EPISODE_TERMINATED'
  | 'STEP_BUDGET_EXHAUSTED'
  | 'EPISODE_MISMATCH'

export type EbActionValidationResult =
  | { ok: true; action: DiscreteAction7D }
  | { ok: false; code: EbActionRejectionCode; message: string }

export type EbContinuousPose = Readonly<{
  worldPosM: readonly [number, number, number]
  eulerXyzDeg: readonly [number, number, number]
  gripperState: 'CLOSED' | 'OPEN'
  cellHalfWidthM: number
  rotHalfStepDeg: number
}>

export type AngleQuantization = Readonly<{
  index: number
  quantizedDeg: number
  residualDeg: number
  normalizedInputDeg: number
}>

export type PoseQuantizationResult =
  | {
      ok: true
      action: DiscreteAction7D
      worldPosCellCenterM: readonly [number, number, number]
      posResidualM: readonly [number, number, number]
      rotResidualDeg: readonly [number, number, number]
    }
  | {
      ok: false
      code: 'POSITION_INDEX_OUT_OF_RANGE' | 'INVALID_ACTION_TYPE' | 'INVALID_GRIPPER_VALUE'
      message: string
    }

const AXIS_NAMES = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper'] as const

function isStrictInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && Number.isInteger(value)
}

export function validateDiscreteAction7D(raw: unknown): EbActionValidationResult {
  if (!Array.isArray(raw) || raw.length !== 7) {
    return {
      ok: false,
      code: 'INVALID_ACTION_LENGTH',
      message: `EB discrete action must be a 7-element integer tuple [X, Y, Z, Roll, Pitch, Yaw, Gripper], got ${JSON.stringify(raw)}.`,
    }
  }

  for (let i = 0; i < 7; i++) {
    if (!isStrictInteger(raw[i])) {
      return {
        ok: false,
        code: 'INVALID_ACTION_TYPE',
        message: `Action component '${AXIS_NAMES[i]}' must be a finite integer, got ${JSON.stringify(raw[i])}.`,
      }
    }
  }

  const values = raw as number[]
  for (let i = 0; i < 3; i++) {
    if (values[i] < EB_POS_MIN_INDEX || values[i] > EB_POS_MAX_INDEX) {
      return {
        ok: false,
        code: 'POSITION_INDEX_OUT_OF_RANGE',
        message: `Position index '${AXIS_NAMES[i]}'=${values[i]} out of range [${EB_POS_MIN_INDEX}, ${EB_POS_MAX_INDEX}].`,
      }
    }
  }

  for (let i = 3; i < 6; i++) {
    if (values[i] < EB_ROT_MIN_INDEX || values[i] > EB_ROT_MAX_INDEX) {
      return {
        ok: false,
        code: 'ROTATION_INDEX_OUT_OF_RANGE',
        message: `Rotation index '${AXIS_NAMES[i]}'=${values[i]} out of range [${EB_ROT_MIN_INDEX}, ${EB_ROT_MAX_INDEX}].`,
      }
    }
  }

  if (values[6] !== EB_GRIPPER_CLOSED && values[6] !== EB_GRIPPER_OPEN) {
    return {
      ok: false,
      code: 'INVALID_GRIPPER_VALUE',
      message: `Gripper value ${values[6]} must be 0 (CLOSED) or 1 (OPEN).`,
    }
  }

  return {
    ok: true,
    action: Object.freeze([
      values[0],
      values[1],
      values[2],
      values[3],
      values[4],
      values[5],
      values[6] as 0 | 1,
    ] as const),
  }
}

/**
 * Decode a RUA RobotAction into an EB 7-DoF discrete action, strictly enforcing
 * the capability manifest and refusing ManiSkill-only or unsupported parameters.
 */
export function decodeRobotActionForEb(
  action: Pick<RobotAction, 'op' | 'args'>,
  manifest: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
): EbActionValidationResult {
  const op = String(action.op).trim()
  const args = Array.isArray(action.args) ? action.args : []

  // Explicit diagnostics for common ManiSkill opcodes (docs/RUA_EMBODIMENT_ADAPTATION.md §4)
  if ((op === 'move_delta' || op === 'move_ee' || op === 'move_to') && args.length >= 4) {
    return {
      ok: false,
      code: 'UNSUPPORTED_SPEED_PARAM',
      message: `Opcode '${op}' specifies speedScale (${JSON.stringify(args[3])}), which EmbodiedBench cannot execute; refusing instead of silently dropping speed.`,
    }
  }
  if (op === 'move_delta' || op === 'move_ee' || op === 'rotate' || op === 'descend' || op === 'insert') {
    return {
      ok: false,
      code: 'MISSING_EVIDENCE_TCP_POSE',
      message: `Incremental opcode '${op}' is unavailable in EmbodiedBench without verified measuredTcpPose; use native 'eb_act X Y Z Roll Pitch Yaw Gripper'.`,
    }
  }

  if (!manifest.allowedOpcodes.includes(op)) {
    return {
      ok: false,
      code: 'UNSUPPORTED_OPCODE',
      message: `Opcode '${op}' is not permitted for body '${manifest.body}' (allowed: ${manifest.allowedOpcodes.join(', ')}).`,
    }
  }

  if (op === 'eb_act') {
    return validateDiscreteAction7D(args)
  }

  return {
    ok: false,
    code: 'UNSUPPORTED_OPCODE',
    message: `No EB encoder registered for opcode '${op}'.`,
  }
}

export function discreteActionToContinuousPose(action: DiscreteAction7D): EbContinuousPose {
  const [x, y, z, roll, pitch, yaw, gripper] = action
  const rx = (EB_SCENE_BOUNDS[3] - EB_SCENE_BOUNDS[0]) / EB_VOXEL_SIZE
  const ry = (EB_SCENE_BOUNDS[4] - EB_SCENE_BOUNDS[1]) / EB_VOXEL_SIZE
  const rz = (EB_SCENE_BOUNDS[5] - EB_SCENE_BOUNDS[2]) / EB_VOXEL_SIZE
  return Object.freeze({
    worldPosM: Object.freeze([
      Number((EB_SCENE_BOUNDS[0] + rx * x + rx / 2).toFixed(6)),
      Number((EB_SCENE_BOUNDS[1] + ry * y + ry / 2).toFixed(6)),
      Number((EB_SCENE_BOUNDS[2] + rz * z + rz / 2).toFixed(6)),
    ] as const),
    eulerXyzDeg: Object.freeze([
      roll * EB_ROTATION_RESOLUTION_DEG - 180,
      pitch * EB_ROTATION_RESOLUTION_DEG - 180,
      yaw * EB_ROTATION_RESOLUTION_DEG - 180,
    ] as const),
    gripperState: gripper === EB_GRIPPER_OPEN ? 'OPEN' : 'CLOSED',
    cellHalfWidthM: EB_CELL_HALF_WIDTH_M,
    rotHalfStepDeg: EB_ROT_HALF_STEP_DEG,
  })
}

/**
 * Normalize an angle in degrees into [-180, 180].
 * Preserves +180 and -180 endpoints cleanly.
 */
export function normalizeAngleDeg(deg: number): number {
  if (!Number.isFinite(deg)) {
    throw new RangeError(`Angle must be finite, got ${deg}.`)
  }
  if (deg === 180) return 180
  if (deg === -180) return -180
  let wrapped = ((deg + 180) % 360 + 360) % 360 - 180
  if (Object.is(wrapped, -0)) wrapped = 0
  return wrapped
}

/**
 * Quantize an arbitrary angle in degrees into EB discrete index [0..120] (3 deg steps).
 * Properly handles wrap-around across +/-180 deg.
 */
export function quantizeAngleDegToIndex(deg: number): AngleQuantization {
  const normalized = normalizeAngleDeg(deg)
  const rawIdx = Math.round((normalized + 180) / EB_ROTATION_RESOLUTION_DEG)
  const index = Math.max(EB_ROT_MIN_INDEX, Math.min(EB_ROT_MAX_INDEX, rawIdx))
  const quantizedDeg = index * EB_ROTATION_RESOLUTION_DEG - 180
  let residualDeg = quantizedDeg - normalized
  // Shortest signed angular residual in [-180, 180]
  if (residualDeg > 180) residualDeg -= 360
  if (residualDeg < -180) residualDeg += 360
  if (Object.is(residualDeg, -0)) residualDeg = 0
  return Object.freeze({
    index,
    quantizedDeg,
    residualDeg: Number(residualDeg.toFixed(6)),
    normalizedInputDeg: Number(normalized.toFixed(6)),
  })
}

/**
 * Quantize a world pose (meters, extrinsic xyz degrees, binary gripper) into an EB 7-DoF discrete action,
 * reporting exact quantization residuals. Refuses out-of-bounds world coordinates rather than silently clamping.
 */
export function quantizeWorldPoseToDiscrete7D(
  worldPosM: readonly [number, number, number],
  eulerXyzDeg: readonly [number, number, number],
  gripper: 0 | 1,
): PoseQuantizationResult {
  if (gripper !== 0 && gripper !== 1) {
    return {
      ok: false,
      code: 'INVALID_GRIPPER_VALUE',
      message: `Gripper must be 0 (CLOSED) or 1 (OPEN), got ${String(gripper)}.`,
    }
  }
  for (const v of [...worldPosM, ...eulerXyzDeg]) {
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      return {
        ok: false,
        code: 'INVALID_ACTION_TYPE',
        message: 'World pose components must be finite numbers.',
      }
    }
  }

  const posIndices: number[] = []
  const posCellCenterM: number[] = []
  const posResidualM: number[] = []
  for (let i = 0; i < 3; i++) {
    const minB = EB_SCENE_BOUNDS[i]
    const maxB = EB_SCENE_BOUNDS[i + 3]
    const val = worldPosM[i]
    if (val < minB || val > maxB) {
      return {
        ok: false,
        code: 'POSITION_INDEX_OUT_OF_RANGE',
        message: `World coordinate '${AXIS_NAMES[i]}'=${val}m is outside SCENE_BOUNDS [${minB}, ${maxB}].`,
      }
    }
    const res = (maxB - minB) / EB_VOXEL_SIZE
    const idx = Math.min(EB_POS_MAX_INDEX, Math.max(EB_POS_MIN_INDEX, Math.floor((val - minB) / (res + 1e-12))))
    const center = minB + res * idx + res / 2
    posIndices.push(idx)
    posCellCenterM.push(Number(center.toFixed(6)))
    posResidualM.push(Number((center - val).toFixed(6)))
  }

  const r = quantizeAngleDegToIndex(eulerXyzDeg[0])
  const p = quantizeAngleDegToIndex(eulerXyzDeg[1])
  const yw = quantizeAngleDegToIndex(eulerXyzDeg[2])

  return {
    ok: true,
    action: Object.freeze([
      posIndices[0],
      posIndices[1],
      posIndices[2],
      r.index,
      p.index,
      yw.index,
      gripper,
    ] as const),
    worldPosCellCenterM: Object.freeze([posCellCenterM[0], posCellCenterM[1], posCellCenterM[2]] as const),
    posResidualM: Object.freeze([posResidualM[0], posResidualM[1], posResidualM[2]] as const),
    rotResidualDeg: Object.freeze([r.residualDeg, p.residualDeg, yw.residualDeg] as const),
  }
}

function sameDiscreteAngleIndex(a: number, b: number): boolean {
  if (a === b) return true
  // 0 (-180 deg) and 120 (+180 deg) represent the identical orientation modulo 360 deg.
  return (a === 0 && b === EB_ROT_MAX_INDEX) || (a === EB_ROT_MAX_INDEX && b === 0)
}

/**
 * Returns true if two discrete 7-DoF actions map to the exact same quantized pose & gripper command
 * (including -180 deg == +180 deg wrap-around equivalence).
 */
export function isDiscreteActionIndistinguishable(a: DiscreteAction7D, b: DiscreteAction7D): boolean {
  return (
    a[0] === b[0] &&
    a[1] === b[1] &&
    a[2] === b[2] &&
    sameDiscreteAngleIndex(a[3], b[3]) &&
    sameDiscreteAngleIndex(a[4], b[4]) &&
    sameDiscreteAngleIndex(a[5], b[5]) &&
    a[6] === b[6]
  )
}

export type ParsedEbTaskSpec = Readonly<{
  evalSet: EbEvalSet
  episodeIndex: number
}>

/**
 * Parse task strings such as "base:0", "spatial:12", or "base" into { evalSet, episodeIndex }.
 */
export function parseEbTaskSpec(task?: string, fallbackEvalSet: EbEvalSet = 'base', fallbackIndex = 0): ParsedEbTaskSpec {
  if (!task || !task.trim()) {
    return Object.freeze({ evalSet: fallbackEvalSet, episodeIndex: fallbackIndex })
  }
  const trimmed = task.trim()
  const [rawSet, rawIdx] = trimmed.split(':')
  const evalSet = rawSet as EbEvalSet
  if (!EB_VALID_EVAL_SETS.includes(evalSet)) {
    throw new Error(`Invalid EmbodiedBench evalSet '${rawSet}'. Valid sets: ${EB_VALID_EVAL_SETS.join(', ')}.`)
  }
  if (rawIdx === undefined || rawIdx === '') {
    return Object.freeze({ evalSet, episodeIndex: fallbackIndex })
  }
  const idx = Number(rawIdx)
  if (!Number.isInteger(idx) || idx < 0) {
    throw new Error(`Invalid EmbodiedBench episodeIndex '${rawIdx}' in task '${task}'.`)
  }
  return Object.freeze({ evalSet, episodeIndex: idx })
}
