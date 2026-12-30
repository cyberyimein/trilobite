/**
 * Pure EB-Manipulation motion instruction parser & compiler (docs/RUA_EB_MOTION_PLAN.md).
 *
 * Design invariants:
 * - Default mode is `native` (only `eb_act`); `compact` adds `move_to` and `move_delta` while
 *   keeping `eb_act` as native passthrough.
 * - Parse stage ONLY checks syntax and emits raw RobotOpcode intents — NEVER pre-computes
 *   relative targets from earlier unexecuted lines in the same LLM response.
 * - Compilation runs line-by-line at execution time against the environment's per-episode
 *   `lastAcceptedTarget` (commanded target, NEVER measured TCP or holding state).
 * - Out-of-range coordinates, non-multiple-of-3 yaw angles, invalid gripper keywords, or
 *   missing/invalid relative references are strictly rejected locally (no clamping, no rounding).
 */

import type { EmbodimentOpcodeParseResult } from '../contracts/embodiment-adapter.ts'
import type { RobotAction } from '../contracts/robot-types.ts'
import {
  EB_POS_MAX_INDEX,
  EB_POS_MIN_INDEX,
  validateDiscreteAction7D,
  type DiscreteAction7D,
  type EbActionRejectionCode,
} from '../transport/embodiedbench/action-codec.ts'

export type EbMotionMode = 'native' | 'compact'

export const DEFAULT_EB_MOTION_MODE: EbMotionMode = 'native'

export const EB_TOPDOWN_ROLL_IDX = 0
export const EB_TOPDOWN_PITCH_IDX = 60
export const EB_YAW_ZERO_IDX = 60
export const EB_YAW_MIN_DEG = -180
export const EB_YAW_MAX_DEG = 180
export const EB_YAW_STEP_DEG = 3

export type EbCommandedTargetState = Readonly<{
  episodeId: string
  step: number
  action: DiscreteAction7D
  /** Whether `move_delta` may use this target as a relative reference. */
  relativeRefValid: boolean
  /** Human-readable reason when `relativeRefValid` is false. */
  invalidReason?: string
}>

export type EbMotionRejectionCode =
  | EbActionRejectionCode
  | 'COMPACT_MOTION_DISABLED'
  | 'INVALID_GRIPPER_KEYWORD'
  | 'INVALID_YAW_DEG'
  | 'MISSING_RELATIVE_REFERENCE'
  | 'INVALID_RELATIVE_REFERENCE'

export type EbMotionCompileResult =
  | Readonly<{
      ok: true
      action: DiscreteAction7D
      referenceStep?: number
      compiledFrom: 'eb_act' | 'move_to' | 'move_delta'
    }>
  | Readonly<{
      ok: false
      code: EbMotionRejectionCode
      message: string
      referenceStep?: number
    }>

const STRICT_INT_TOKEN = /^[+-]?\d+$/

export function parseEbGripperKeyword(raw: unknown): 0 | 1 | undefined {
  if (raw === 'open') return 1
  if (raw === 'close') return 0
  return undefined
}

/**
 * Convert absolute yaw in degrees (integer in [-180, 180], exact multiple of 3) to discrete EB
 * yaw index in [0, 120] via `60 + yaw_deg / 3`. Never rounds or clamps.
 */
export function compileYawDegToIndex(rawYaw: unknown): { ok: true; index: number } | { ok: false; message: string } {
  if (typeof rawYaw !== 'number' || !Number.isInteger(rawYaw)) {
    return { ok: false, message: `yaw_deg must be an integer, got ${JSON.stringify(rawYaw)}.` }
  }
  if (rawYaw < EB_YAW_MIN_DEG || rawYaw > EB_YAW_MAX_DEG) {
    return {
      ok: false,
      message: `yaw_deg ${rawYaw} out of range [${EB_YAW_MIN_DEG}, ${EB_YAW_MAX_DEG}].`,
    }
  }
  if (rawYaw % EB_YAW_STEP_DEG !== 0) {
    return {
      ok: false,
      message: `yaw_deg ${rawYaw} must be an exact multiple of ${EB_YAW_STEP_DEG} degrees (no rounding).`,
    }
  }
  return { ok: true, index: EB_YAW_ZERO_IDX + rawYaw / EB_YAW_STEP_DEG }
}

/**
 * Syntax-only line parser for EB compact motion commands (`move_to`, `move_delta`).
 * Does NOT read or mutate runtime target state.
 */
export function parseEbCompactMotionLine(line: string): EmbodimentOpcodeParseResult {
  const parts = line.trim().split(/\s+/)
  const lowerName = (parts[0] ?? '').toLowerCase()

  if (lowerName === 'move_to') {
    if (parts.length !== 5 && parts.length !== 6) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (expected: move_to X Y Z open|close [yaw_deg])`,
      }
    }
    const [xTok, yTok, zTok, gripTok, yawTok] = parts.slice(1)
    if (!STRICT_INT_TOKEN.test(xTok!) || !STRICT_INT_TOKEN.test(yTok!) || !STRICT_INT_TOKEN.test(zTok!)) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (X, Y, Z must be integers in [${EB_POS_MIN_INDEX}, ${EB_POS_MAX_INDEX}])`,
      }
    }
    const x = Number(xTok)
    const y = Number(yTok)
    const z = Number(zTok)
    if (
      x < EB_POS_MIN_INDEX || x > EB_POS_MAX_INDEX ||
      y < EB_POS_MIN_INDEX || y > EB_POS_MAX_INDEX ||
      z < EB_POS_MIN_INDEX || z > EB_POS_MAX_INDEX
    ) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (X, Y, Z out of range [${EB_POS_MIN_INDEX}, ${EB_POS_MAX_INDEX}])`,
      }
    }
    const grip = parseEbGripperKeyword(gripTok)
    if (grip === undefined) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (gripper must be 'open' or 'close')`,
      }
    }
    const args: (number | string)[] = [x, y, z, gripTok!]
    if (yawTok !== undefined) {
      if (!STRICT_INT_TOKEN.test(yawTok)) {
        return {
          kind: 'invalid',
          message: `Invalid robot opcode: ${line} (yaw_deg must be an integer multiple of 3 in [-180, 180])`,
        }
      }
      const yawDeg = Number(yawTok)
      const yawCheck = compileYawDegToIndex(yawDeg)
      if (!yawCheck.ok) {
        return { kind: 'invalid', message: `Invalid robot opcode: ${line} (${yawCheck.message})` }
      }
      args.push(yawDeg)
    }
    return { kind: 'action', action: { op: 'move_to', args } }
  }

  if (lowerName === 'move_delta') {
    if (parts.length !== 5) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (expected: move_delta dX dY dZ open|close)`,
      }
    }
    const [dxTok, dyTok, dzTok, gripTok] = parts.slice(1)
    if (!STRICT_INT_TOKEN.test(dxTok!) || !STRICT_INT_TOKEN.test(dyTok!) || !STRICT_INT_TOKEN.test(dzTok!)) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (dX, dY, dZ must be integers)`,
      }
    }
    const grip = parseEbGripperKeyword(gripTok)
    if (grip === undefined) {
      return {
        kind: 'invalid',
        message: `Invalid robot opcode: ${line} (gripper must be 'open' or 'close')`,
      }
    }
    return {
      kind: 'action',
      action: { op: 'move_delta', args: [Number(dxTok), Number(dyTok), Number(dzTok), gripTok!] },
    }
  }

  return { kind: 'not_opcode' }
}

/**
 * Compile a single RobotAction (`eb_act`, `move_to`, or `move_delta`) into a validated
 * 7-DoF discrete EB action using the current episode's `lastAcceptedTarget`.
 */
export function compileEbMotionAction(
  action: Pick<RobotAction, 'op' | 'args'>,
  context: {
    motionMode: EbMotionMode
    episodeId: string
    lastTarget?: EbCommandedTargetState
  },
): EbMotionCompileResult {
  const op = action.op.toLowerCase()

  if (op === 'eb_act') {
    const checked = validateDiscreteAction7D(action.args)
    if (!checked.ok) {
      return { ok: false, code: checked.code, message: checked.message }
    }
    return { ok: true, action: checked.action, compiledFrom: 'eb_act' }
  }

  if (op !== 'move_to' && op !== 'move_delta') {
    return {
      ok: false,
      code: 'UNSUPPORTED_OPCODE',
      message: `Opcode '${action.op}' is unsupported in EB-Manipulation (${context.motionMode} mode).`,
    }
  }

  if (context.motionMode !== 'compact') {
    return {
      ok: false,
      code: 'COMPACT_MOTION_DISABLED',
      message: `Opcode '${action.op}' requires ebMotionMode='compact' (current mode is '${context.motionMode}'); use eb_act.`,
    }
  }

  if (op === 'move_to') {
    if (action.args.length !== 4 && action.args.length !== 5) {
      return {
        ok: false,
        code: 'INVALID_ACTION_LENGTH',
        message: `move_to expects 4 or 5 arguments (X Y Z open|close [yaw_deg]), got ${action.args.length}.`,
      }
    }
    const [x, y, z, gripRaw, yawRaw] = action.args
    const gripper = parseEbGripperKeyword(gripRaw)
    if (gripper === undefined) {
      return {
        ok: false,
        code: 'INVALID_GRIPPER_KEYWORD',
        message: `move_to gripper must be 'open' or 'close', got ${JSON.stringify(gripRaw)}.`,
      }
    }
    let yawIdx = EB_YAW_ZERO_IDX
    if (yawRaw !== undefined) {
      const yawCheck = compileYawDegToIndex(yawRaw)
      if (!yawCheck.ok) {
        return { ok: false, code: 'INVALID_YAW_DEG', message: yawCheck.message }
      }
      yawIdx = yawCheck.index
    }
    const checked = validateDiscreteAction7D([x, y, z, EB_TOPDOWN_ROLL_IDX, EB_TOPDOWN_PITCH_IDX, yawIdx, gripper])
    if (!checked.ok) {
      return { ok: false, code: checked.code, message: checked.message }
    }
    return { ok: true, action: checked.action, compiledFrom: 'move_to' }
  }

  // move_delta dX dY dZ open|close
  if (action.args.length !== 4) {
    return {
      ok: false,
      code: 'INVALID_ACTION_LENGTH',
      message: `move_delta expects 4 arguments (dX dY dZ open|close), got ${action.args.length}.`,
    }
  }
  const [dx, dy, dz, gripRaw] = action.args
  if (
    typeof dx !== 'number' || !Number.isInteger(dx) ||
    typeof dy !== 'number' || !Number.isInteger(dy) ||
    typeof dz !== 'number' || !Number.isInteger(dz)
  ) {
    return {
      ok: false,
      code: 'INVALID_ACTION_TYPE',
      message: `move_delta offsets must be integers, got [${JSON.stringify(dx)}, ${JSON.stringify(dy)}, ${JSON.stringify(dz)}].`,
    }
  }
  const gripper = parseEbGripperKeyword(gripRaw)
  if (gripper === undefined) {
    return {
      ok: false,
      code: 'INVALID_GRIPPER_KEYWORD',
      message: `move_delta gripper must be 'open' or 'close', got ${JSON.stringify(gripRaw)}.`,
    }
  }

  const ref = context.lastTarget
  if (!ref || ref.episodeId !== context.episodeId) {
    return {
      ok: false,
      code: 'MISSING_RELATIVE_REFERENCE',
      message:
        'move_delta cannot execute without a prior accepted target in this episode; emit an absolute move_to or eb_act first.',
    }
  }
  if (!ref.relativeRefValid) {
    return {
      ok: false,
      code: 'INVALID_RELATIVE_REFERENCE',
      referenceStep: ref.step,
      message:
        `move_delta reference from step ${ref.step} is invalid (${ref.invalidReason ?? 'unavailable'}); emit an absolute move_to or eb_act instead.`,
    }
  }

  const [rx, ry, rz, rRoll, rPitch, rYaw] = ref.action
  const target = [rx + dx, ry + dy, rz + dz, rRoll, rPitch, rYaw, gripper]
  const checked = validateDiscreteAction7D(target)
  if (!checked.ok) {
    return {
      ok: false,
      code: checked.code,
      referenceStep: ref.step,
      message: `move_delta [${dx}, ${dy}, ${dz}] from step ${ref.step} target [${rx}, ${ry}, ${rz}] failed: ${checked.message}`,
    }
  }
  return {
    ok: true,
    action: checked.action,
    referenceStep: ref.step,
    compiledFrom: 'move_delta',
  }
}

/**
 * Pure state transition for `lastAcceptedTarget` after a `/step` receipt returns.
 *
 * Rules (docs/RUA_EB_MOTION_PLAN.md §状态与执行边界):
 * - Only updates on valid receipt (`actionSuccess === true`) for the same episode.
 * - On `actionSuccess === false`, preserves the last record for diagnostics but sets
 *   `relativeRefValid = false` so subsequent `move_delta` is rejected until an absolute move succeeds.
 * - In `stack` tasks, opening the gripper (`gripper === 1`) triggers EBManEnv's internal +3 cm
 *   lift stability check; mark `relativeRefValid = false` until the next successful absolute closed action.
 */
export function updateCommandedTargetAfterStep(params: {
  previous?: EbCommandedTargetState
  episodeId: string
  step: number
  sentAction: DiscreteAction7D
  actionSuccess: boolean
  taskVariation: string
}): EbCommandedTargetState | undefined {
  const { previous, episodeId, step, sentAction, actionSuccess, taskVariation } = params

  if (!actionSuccess) {
    if (!previous || previous.episodeId !== episodeId) return undefined
    return Object.freeze({
      ...previous,
      relativeRefValid: false,
      invalidReason: `action_failed_at_step_${step}`,
    })
  }

  const isStackTask = taskVariation.toLowerCase().includes('stack')
  const isOpen = sentAction[6] === 1
  if (isStackTask && isOpen) {
    return Object.freeze({
      episodeId,
      step,
      action: Object.freeze([...sentAction]) as DiscreteAction7D,
      relativeRefValid: false,
      invalidReason: 'stack_open_auto_lift_unknown_pose',
    })
  }

  return Object.freeze({
    episodeId,
    step,
    action: Object.freeze([...sentAction]) as DiscreteAction7D,
    relativeRefValid: true,
  })
}
