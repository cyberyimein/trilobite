/**
 * EmbodiedBench (EB-Manipulation) B++ Single-Agent Adapter.
 *
 * Strict Group C, zero-shot, native 7-DoF function-calling interface:
 * - Single tool: `eb_act(x, y, z, roll, pitch, yaw, gripper)` (all 7 integers required, no extra keys).
 * - Reuses `validateDiscreteAction7D` from `action-codec.ts`; NEVER auto-fixes or fills default poses.
 * - Zero task demonstrations, zero task strategies, zero grasp/release height heuristics.
 * - Strictly excludes all D/E derived & estimated fields, compact motion, registers, and hidden state.
 */

import type { ActionReceipt, ResetResponse, TelemetryFrame } from '../contracts/robot-types.ts'
import type { Call, Message } from '../models/llm.ts'
import type {
  SingleAgentAdapter,
  SingleAgentObservationState,
  SingleAgentToolParseResult,
} from '../runtime/single-agent.ts'
import {
  EB_MAX_EPISODE_STEPS,
  EB_POS_MAX_INDEX,
  EB_POS_MIN_INDEX,
  EB_ROT_MAX_INDEX,
  EB_ROT_MIN_INDEX,
  validateDiscreteAction7D,
} from '../transport/embodiedbench/action-codec.ts'
import {
  EB_DEFAULT_CAPABILITIES,
  isCapabilityUsable,
  type EbCapabilitiesManifest,
} from '../transport/embodiedbench/capabilities.ts'

const REQUIRED_KEYS = ['x', 'y', 'z', 'roll', 'pitch', 'yaw', 'gripper'] as const
const ALLOWED_KEY_SET = new Set<string>(REQUIRED_KEYS)

export const EB_SINGLE_AGENT_TOOL = Object.freeze({
  type: 'function',
  function: {
    name: 'eb_act',
    description:
      'Execute one 7-DoF discrete Franka Panda gripper action in EB-Manipulation. All 7 integer fields are required.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        x: {
          type: 'integer',
          minimum: EB_POS_MIN_INDEX,
          maximum: EB_POS_MAX_INDEX,
          description: 'Discrete X voxel index in [0, 99] (1 cm per cell).',
        },
        y: {
          type: 'integer',
          minimum: EB_POS_MIN_INDEX,
          maximum: EB_POS_MAX_INDEX,
          description: 'Discrete Y voxel index in [0, 99] (1 cm per cell).',
        },
        z: {
          type: 'integer',
          minimum: EB_POS_MIN_INDEX,
          maximum: EB_POS_MAX_INDEX,
          description: 'Discrete Z voxel index in [0, 99] (1 cm per cell).',
        },
        roll: {
          type: 'integer',
          minimum: EB_ROT_MIN_INDEX,
          maximum: EB_ROT_MAX_INDEX,
          description: 'Discrete Roll index in [0, 120] (angle in deg = index * 3 - 180).',
        },
        pitch: {
          type: 'integer',
          minimum: EB_ROT_MIN_INDEX,
          maximum: EB_ROT_MAX_INDEX,
          description: 'Discrete Pitch index in [0, 120] (angle in deg = index * 3 - 180).',
        },
        yaw: {
          type: 'integer',
          minimum: EB_ROT_MIN_INDEX,
          maximum: EB_ROT_MAX_INDEX,
          description: 'Discrete Yaw index in [0, 120] (angle in deg = index * 3 - 180).',
        },
        gripper: {
          type: 'integer',
          enum: [0, 1],
          description: 'Gripper state: 0 = closed, 1 = open.',
        },
      },
      required: [...REQUIRED_KEYS],
    },
  },
})

type RawEbSensor = {
  instruction?: string
  avgObjCoord?: Record<string, number[]>
  step?: number
  maxSteps?: number
  terminated?: boolean
  truncated?: boolean
  actionSuccess?: boolean | null
  envFeedback?: string
  imageFormat?: string
}

function readNativeEbSensor(frame: TelemetryFrame): RawEbSensor {
  const eb = frame.sensor.eb
  if (!eb || typeof eb !== 'object') return {}
  return eb as RawEbSensor
}

function formatNativeObjectCoords(avgObjCoord?: Record<string, number[]>): string {
  if (!avgObjCoord || typeof avgObjCoord !== 'object') return '{}'
  const entries = Object.entries(avgObjCoord).sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
  const clean: Record<string, number[]> = {}
  for (const [label, coord] of entries) {
    if (Array.isArray(coord) && coord.length === 3) {
      clean[label] = [coord[0], coord[1], coord[2]]
    }
  }
  return JSON.stringify(clean)
}

function imageMime(imageFormat?: string): string {
  return imageFormat === 'png' ? 'image/png' : 'image/jpeg'
}

export function assertGroupCCapabilities(capabilities: EbCapabilitiesManifest): void {
  const forbidden: string[] = []
  if (isCapabilityUsable(capabilities, 'relativeVector')) forbidden.push('relativeVector')
  if (isCapabilityUsable(capabilities, 'quantizationResidual')) forbidden.push('quantizationResidual')
  if (isCapabilityUsable(capabilities, 'trackedObjectPose')) forbidden.push('trackedObjectPose')
  if (isCapabilityUsable(capabilities, 'estimatedHoldState')) forbidden.push('estimatedHoldState')
  if (forbidden.length > 0) {
    throw new Error(
      `B++ single agent requires strict Group C native observation only; forbidden capabilities enabled: ${forbidden.join(', ')}.`,
    )
  }
}

export function parseEbActToolCall(call: Call): SingleAgentToolParseResult {
  const name = call.function?.name
  if (name !== 'eb_act') {
    return {
      ok: false,
      code: 'UNKNOWN_TOOL',
      message: `Unknown tool '${String(name)}'. Only 'eb_act' is available.`,
    }
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(call.function.arguments || '')
  } catch (err) {
    return {
      ok: false,
      code: 'INVALID_TOOL_JSON',
      message: `Tool arguments for 'eb_act' must be valid JSON: ${err instanceof Error ? err.message : String(err)}`,
    }
  }

  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    return {
      ok: false,
      code: 'INVALID_TOOL_ARGS',
      message: `Tool arguments for 'eb_act' must be a JSON object with keys ${REQUIRED_KEYS.join(', ')}.`,
    }
  }

  const obj = parsed as Record<string, unknown>
  const keys = Object.keys(obj)
  const extraKeys = keys.filter((k) => !ALLOWED_KEY_SET.has(k))
  if (extraKeys.length > 0) {
    return {
      ok: false,
      code: 'EXTRA_TOOL_FIELDS',
      message: `Unexpected field(s) in 'eb_act': ${extraKeys.join(', ')}. Allowed fields are strictly: ${REQUIRED_KEYS.join(', ')}.`,
    }
  }

  const missingKeys = REQUIRED_KEYS.filter((k) => !(k in obj))
  if (missingKeys.length > 0) {
    return {
      ok: false,
      code: 'MISSING_TOOL_FIELDS',
      message: `Missing required field(s) in 'eb_act': ${missingKeys.join(', ')}. All 7 integer fields are required.`,
    }
  }

  const tuple = [obj.x, obj.y, obj.z, obj.roll, obj.pitch, obj.yaw, obj.gripper]
  const validated = validateDiscreteAction7D(tuple)
  if (!validated.ok) {
    return {
      ok: false,
      code: validated.code,
      message: validated.message,
    }
  }

  return {
    ok: true,
    action: {
      op: 'eb_act',
      args: [...validated.action],
    },
  }
}

export function createEbSingleAgentAdapter(
  capabilities: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
): SingleAgentAdapter {
  assertGroupCCapabilities(capabilities)
  const hasWrist = isCapabilityUsable(capabilities, 'wristImage')

  return {
    id: 'eb-manipulation-single',
    tools: [EB_SINGLE_AGENT_TOOL],
    chatOptions: {
      toolChoice: 'required',
      parallelToolCalls: false,
    },

    buildSystemPrompt(): string {
      const viewDescription = hasWrist
        ? '- Visual input: side-by-side image where LEFT is the front camera (annotated with red XYZ axes on the table and numbered object bounding boxes) and RIGHT is the wrist camera mounted on the gripper.'
        : '- Visual input: front camera image annotated with red XYZ axes on the table and numbered object bounding boxes.'

      return [
        'You control a Franka Panda robotic arm with a parallel-jaw gripper in EB-Manipulation.',
        'At each turn, inspect the current visual observation and object coordinates, reason concisely, and invoke the native tool `eb_act` exactly once.',
        '',
        '## Environment Interface',
        viewDescription,
        '- Coordinate system: red XYZ axes drawn on the table define the 3D discrete voxel grid. The X-Y plane is the tabletop and Z is height above the table.',
        '- Position (`x`, `y`, `z`): integers in [0, 99], where each unit is 1 cm.',
        '- Orientation (`roll`, `pitch`, `yaw`): discrete Euler XYZ angle indices in [0, 120], where angle_deg = index * 3 - 180 (0 -> -180 deg, 60 -> 0 deg, 120 -> +180 deg).',
        '- Standard top-down grasp pose: `roll=0, pitch=60, yaw=60` points the gripper straight downward. Keep `roll=0, pitch=60` for standard vertical top-down manipulation, and adjust `yaw` only when rotating around the vertical axis to align with an object or opening.',
        '- Gripper (`gripper`): integer 0 = closed, 1 = open.',
        '- Object coordinates: provided as `{"object 1": [X, Y, Z], ...}` ordered by ascending Y. IMPORTANT: object labels (`object 1`, `object 2`, ...) are re-assigned by ascending Y on every step and may change after objects move.',
        '- Tool execution: call `eb_act` with all 7 required integer fields and no extra fields. Call at most one tool per turn.',
        '- Action feedback: `actionSuccess: true` (or "Last action is valid") only means the simulator accepted and executed the commanded gripper pose — it does NOT guarantee the task succeeded or an object was grasped/placed as intended. Always inspect the new image and updated object coordinates after each step.',
        '- Episode termination: the simulator automatically ends the episode upon task success or when the 15-step budget is exhausted.',
        '',
        '## General Execution Discipline (15-Step Budget)',
        '- Every tool call costs 1 of your 15 total steps. Be decisive and avoid wasting steps on unnecessary intermediate waypoints.',
        '- Follow a clean phase progression: move directly above the target with gripper open -> descend and close to grasp -> lift clear of tabletop objects -> move directly above the destination -> descend and release (or sweep across the target region when wiping).',
        '- Do NOT oscillate +/-1 cm in place over the same spot. Once aligned above the target or destination, commit immediately to the next phase (descend/grasp/release).',
        hasWrist
          ? '- Use the RIGHT wrist camera to verify centering over the target, confirm whether the object is actually held between the jaws after closing, and check rotational alignment before releasing.'
          : '- After grasping or releasing, verify from the updated image and object coordinates whether the object actually moved as intended before proceeding.',
        '- Stay committed to the target object and destination required by the instruction unless visual evidence clearly shows a mistake; if a grasp or placement fails, adjust cleanly rather than repeating the exact same failed pose.',
      ].join('\n')
    },

    buildInitialUserMessage(reset: ResetResponse, frame: TelemetryFrame): Message {
      const eb = readNativeEbSensor(frame)
      const step = eb.step ?? 0
      const maxSteps = eb.maxSteps ?? reset.maxSteps ?? EB_MAX_EPISODE_STEPS
      const remaining = Math.max(0, maxSteps - step)
      const instruction = eb.instruction || reset.task || ''
      const coords = formatNativeObjectCoords(eb.avgObjCoord)
      const text = [
        `Task: ${instruction}`,
        `Step: ${step}/${maxSteps} (remaining: ${remaining})`,
        `Object coordinates: ${coords}`,
        'Call `eb_act` with one 7-DoF discrete action.',
      ].join('\n')

      const parts: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = [
        { type: 'text', text },
      ]
      if (frame.mosaicJpegB64) {
        parts.push({
          type: 'image_url',
          image_url: { url: `data:${imageMime(eb.imageFormat)};base64,${frame.mosaicJpegB64}` },
        })
      }
      return { role: 'user', content: parts }
    },

    buildToolResultContent(receipt: ActionReceipt, frame: TelemetryFrame): string {
      const eb = readNativeEbSensor(frame)
      const step = eb.step ?? 0
      const maxSteps = eb.maxSteps ?? EB_MAX_EPISODE_STEPS
      const remaining = Math.max(0, maxSteps - step)
      const accepted = receipt.status === 'COMPLETED'
      return JSON.stringify({
        accepted,
        status: receipt.status,
        note: receipt.note ?? (accepted ? 'EB_STEP_VALID' : 'EB_PLANNING_FAILED'),
        actionSuccess: eb.actionSuccess ?? accepted,
        envFeedback: eb.envFeedback ?? receipt.detail ?? '',
        step,
        maxSteps,
        remainingSteps: remaining,
        terminated: eb.terminated === true,
        truncated: eb.truncated === true,
      })
    },

    buildObservationUserMessage(frame: TelemetryFrame): Message {
      const eb = readNativeEbSensor(frame)
      const step = eb.step ?? 0
      const maxSteps = eb.maxSteps ?? EB_MAX_EPISODE_STEPS
      const remaining = Math.max(0, maxSteps - step)
      const coords = formatNativeObjectCoords(eb.avgObjCoord)
      const text = [
        `Step: ${step}/${maxSteps} (remaining: ${remaining})`,
        `Object coordinates: ${coords}`,
        'Inspect the updated image and coordinates, then call `eb_act` once for the next step.',
      ].join('\n')

      const parts: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = [
        { type: 'text', text },
      ]
      if (frame.mosaicJpegB64) {
        parts.push({
          type: 'image_url',
          image_url: { url: `data:${imageMime(eb.imageFormat)};base64,${frame.mosaicJpegB64}` },
        })
      }
      return { role: 'user', content: parts }
    },

    parseToolCall(call: Call): SingleAgentToolParseResult {
      return parseEbActToolCall(call)
    },

    extractState(frame: TelemetryFrame, reset: ResetResponse): SingleAgentObservationState {
      const eb = readNativeEbSensor(frame)
      const step = eb.step ?? 0
      const maxSteps = eb.maxSteps ?? reset.maxSteps ?? EB_MAX_EPISODE_STEPS
      const terminated = eb.terminated === true
      const truncated = eb.truncated === true
      return {
        terminated,
        truncated,
        step,
        maxSteps,
        remainingSteps: Math.max(0, maxSteps - step),
      }
    },

    describeFrame(frame: TelemetryFrame): string {
      const eb = readNativeEbSensor(frame)
      return `eb_single step=${eb.step ?? 0}/${eb.maxSteps ?? EB_MAX_EPISODE_STEPS}`
    },
  }
}
