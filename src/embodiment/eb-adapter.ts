/**
 * Pure EmbodiedBench (EB-Manipulation) EmbodimentAdapter implementation.
 *
 * Encapsulates ALL EB-specific rules:
 * - Single-source-of-truth 7-DoF opcode parsing backed by `validateDiscreteAction7D`
 * - Capability conflict checking & strict projection (never leaks disabled derived/estimated fields)
 * - EB Goal/Plan validation (forbids armId, approachHint, approxTargetCm, successChecks, ManiSkill constraints & queue_ops)
 * - Dynamic observation packet, Brain wake/keyframe compaction, image description, and step-based keyframe keying
 * - Zero dependency on RuaAgent, Brain, or Cerebellum classes (breaks circular imports).
 */

import type {
  EmbodimentAdapter,
  EmbodimentBrainPlanInput,
  EmbodimentOpcodeParseResult,
  EmbodimentTerminationState,
} from '../contracts/embodiment-adapter.ts'
import type { Goal, ObservationMode, ResetResponse, SensorPacket, TelemetryFrame } from '../contracts/robot-types.ts'
import { validateDiscreteAction7D } from '../transport/embodiedbench/action-codec.ts'
import {
  EB_DEFAULT_CAPABILITIES,
  isCapabilityUsable,
  type EbCapabilitiesManifest,
  type EbCapabilityKey,
} from '../transport/embodiedbench/capabilities.ts'
import type { EbDerivedSnapshot } from '../transport/embodiedbench/enhancements.ts'
import type { EbEstimatedSnapshot } from '../transport/embodiedbench/tracker.ts'
import {
  DEFAULT_EB_MOTION_MODE,
  parseEbCompactMotionLine,
  type EbMotionMode,
} from './eb-motion.ts'
import {
  EbRegisterTurnSession,
  freezeObjectsSnapshot,
} from './eb-registers.ts'

export type EbTelemetryPayload = {
  body: 'eb-manipulation'
  evalSet: string
  episodeIndex: number
  taskVariation: string
  instruction: string
  step: number
  maxSteps: number
  ebObservationId?: number
  resolution?: number
  multiview?: boolean
  terminated: boolean
  truncated: boolean
  imageFormat?: string
  annotations?: { xyzAxes: boolean; detectionBoxes: boolean }
  avgObjCoord: Record<string, readonly [number, number, number]>
  coordMeta?: {
    frame: string
    unit: string
    source: string
    numberingScope: string
  }
  actionSuccess?: boolean
  envFeedback?: string
  capabilities?: Record<string, string>
  allowedOpcodes?: readonly string[]
  lastCommandedTarget?: {
    source: 'commanded_target'
    step: number
    action: readonly number[]
    relativeRefValid: boolean
    invalidReason?: string
  }
  derived?: EbDerivedSnapshot
  estimated?: EbEstimatedSnapshot
}

export class EbCapabilityConflictError extends Error {
  readonly conflicts: readonly string[]

  constructor(conflicts: readonly string[]) {
    super(`EB capability configuration conflict: ${conflicts.join('; ')}.`)
    this.name = 'EbCapabilityConflictError'
    this.conflicts = Object.freeze([...conflicts])
  }
}

export function isEbTelemetryFrame(frame: TelemetryFrame | undefined): boolean {
  const eb = frame?.sensor?.eb
  return !!eb && typeof eb === 'object' && (eb as Record<string, unknown>).body === 'eb-manipulation'
}

export function extractEbPayload(frame: TelemetryFrame | undefined): EbTelemetryPayload | undefined {
  if (!isEbTelemetryFrame(frame)) return undefined
  return frame!.sensor.eb as EbTelemetryPayload
}

/**
 * Validates that environment capabilities, requested role capabilities, and observationMode
 * are mutually consistent BEFORE the first model call (R3).
 */
export function resolveEffectiveEbConfig(params: {
  envCapabilities: EbCapabilitiesManifest
  requestedCapabilities?: EbCapabilitiesManifest
  observationMode?: ObservationMode
}): Readonly<{
  capabilities: EbCapabilitiesManifest
  allowDerived: boolean
  allowEstimated: boolean
}> {
  const { envCapabilities, requestedCapabilities, observationMode } = params
  const conflicts: string[] = []

  if (observationMode && observationMode !== 'sensors') {
    conflicts.push(
      `OBSERVATION_MODE='${observationMode}' is unsupported for eb-manipulation (only 'sensors' native public EB mode is permitted; cannot fall back to ManiSkill vision/oracle packets)`,
    )
  }

  if (requestedCapabilities) {
    const keys = Object.keys(envCapabilities.capabilities) as EbCapabilityKey[]
    for (const key of keys) {
      const envSrc = envCapabilities.capabilities[key]
      const reqSrc = requestedCapabilities.capabilities[key]
      if (envSrc !== reqSrc) {
        conflicts.push(`capability '${key}': env=${envSrc} vs requested=${reqSrc}`)
      }
    }
  }

  if (conflicts.length > 0) {
    throw new EbCapabilityConflictError(conflicts)
  }

  const effective = envCapabilities
  return Object.freeze({
    capabilities: effective,
    allowDerived:
      isCapabilityUsable(effective, 'relativeVector') || isCapabilityUsable(effective, 'quantizationResidual'),
    allowEstimated:
      isCapabilityUsable(effective, 'trackedObjectPose') || isCapabilityUsable(effective, 'estimatedHoldState'),
  })
}

const KNOWN_DISALLOWED_MANISKILL_OPCODES = new Set([
  'align_pixel',
  'measure_pixel',
  'move_delta',
  'move_ee',
  'move_to',
  'rotate',
  'orient',
  'descend',
  'insert',
  'grip',
  'home',
])

const STRICT_INT_TOKEN = /^[+-]?\d+$/

/**
 * Single-source-of-truth EB opcode line parser backed directly by `validateDiscreteAction7D`
 * (and `parseEbCompactMotionLine` when `motionMode === 'compact'`).
 */
export function parseEbOpcodeLine(
  line: string,
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
): EmbodimentOpcodeParseResult {
  const parts = line.trim().split(/\s+/)
  const name = parts[0] ?? ''
  const lowerName = name.toLowerCase()
  if (lowerName === 'eb_act') {
    const rawArgs = parts.slice(1)
    const parsedArgs: unknown[] = rawArgs.map((tok) => (STRICT_INT_TOKEN.test(tok) ? Number(tok) : tok))
    const checked = validateDiscreteAction7D(parsedArgs)
    if (!checked.ok) {
      return { kind: 'invalid', message: `Invalid robot opcode: ${line} (${checked.code}: ${checked.message})` }
    }
    return { kind: 'action', action: { op: 'eb_act', args: [...checked.action] } }
  }
  if (motionMode === 'compact' && (lowerName === 'move_to' || lowerName === 'move_delta')) {
    return parseEbCompactMotionLine(line)
  }
  if (KNOWN_DISALLOWED_MANISKILL_OPCODES.has(lowerName)) {
    return { kind: 'invalid', message: `Invalid robot opcode: ${line}` }
  }
  return { kind: 'not_opcode' }
}

export function isAmbiguousEbObservation(
  text: string,
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
  ebRegisters = false,
): boolean {
  const opPattern =
    motionMode === 'compact'
      ? ebRegisters
        ? '(?:eb_act|move_to|move_delta|add|sub|mul|offset|diff|translate|wait|done|alert)'
        : '(?:eb_act|move_to|move_delta|wait|done|alert)'
      : '(?:eb_act|wait|done|alert)'
  const negated = new RegExp(
    `\\b(?:do\\s+not|don['’]t|never)\\s+(?:(?:execute|run|call|issue|send|use)\\s+)?(?:the\\s+)?(?:opcode\\s+)?${opPattern}\\b`,
    'i',
  )
  const example = new RegExp(
    `\\b(?:example|for example|e\\.g\\.)\\s*[:\\-]?\\s*(?:the\\s+)?(?:opcode\\s+)?${opPattern}\\b`,
    'i',
  )
  const quoted = new RegExp(`["'\`][^\\n]*\\b${opPattern}\\b[^\\n]*["'\`]`, 'i')
  return negated.test(text) || example.test(text) || quoted.test(text)
}

const EB_ALLOWED_QUEUE_OPS = new Set(['REPLACE_ALL', 'PREEMPT_INSERT', 'APPEND', 'TASK_DONE', 'TASK_FAIL'])

/**
 * Strict EB Brain plan & Goal contract validator (R3 & R4).
 * Rejects ManiSkill queue_ops, armId, approachHint, approxTargetCm, successChecks, and ManiSkill constraints
 * so Brain's built-in JSON repair loop fixes them before GoalQueue/syncGoal ever sees them.
 */
export function validateEbBrainPlan(plan: EmbodimentBrainPlanInput): void {
  if (!EB_ALLOWED_QUEUE_OPS.has(plan.queue_op)) {
    throw new Error(`Invalid Brain response: queue_op '${plan.queue_op}' is unavailable in eb-manipulation.`)
  }
  if (plan.request_recovery) {
    throw new Error('Invalid Brain response: request_recovery is unavailable in eb-manipulation (must be false).')
  }
  if (plan.spatial_memory_patch !== undefined) {
    throw new Error('Invalid Brain response: spatial_memory_patch is unavailable in eb-manipulation baseline.')
  }
  if (plan.explore_objective !== undefined || plan.preview_candidates !== undefined) {
    throw new Error('Invalid Brain response: explore_objective and preview_candidates are unavailable in eb-manipulation.')
  }
  for (const goal of plan.goals) {
    if (goal.armId !== undefined) {
      throw new Error(
        `Invalid Brain response: goal ${goal.goalId} armId '${goal.armId}' is not supported in single-arm eb-manipulation.`,
      )
    }
    if (goal.approachHint !== undefined) {
      throw new Error(
        `Invalid Brain response: goal ${goal.goalId} approachHint '${goal.approachHint}' is not supported in eb-manipulation; specify orientation in objective.`,
      )
    }
    if (goal.approxTargetCm !== undefined) {
      throw new Error(
        `Invalid Brain response: goal ${goal.goalId} approxTargetCm is not supported in eb-manipulation; put voxel [X, Y, Z] coordinates in objective.`,
      )
    }
    if (goal.successChecks?.length) {
      throw new Error(`Invalid Brain response: goal ${goal.goalId} successChecks are not supported in eb-manipulation.`)
    }
    if (Object.keys(goal.constraints ?? {}).length > 0) {
      throw new Error(
        `Invalid Brain response: goal ${goal.goalId} constraints must be {} in eb-manipulation (unsupported ManiSkill constraints: ${Object.keys(goal.constraints).join(', ')}).`,
      )
    }
  }
}

/**
 * Capability-gated EB observation packet formatter for L1 Cerebellum.
 * Strictly respects `capabilities` so disabled derived/estimated fields NEVER appear even if present on frame.
 */
export function formatEbSensorPacket(
  frame: TelemetryFrame,
  capabilities: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
): string {
  const eb = extractEbPayload(frame)
  if (!eb) {
    return `[EB_OBSERVATION #${frame.observationId} epoch=${frame.epoch} goal=${frame.goalId}]\nSTATUS: unavailable`
  }

  const allowDerived =
    isCapabilityUsable(capabilities, 'relativeVector') || isCapabilityUsable(capabilities, 'quantizationResidual')
  const allowEstimated =
    isCapabilityUsable(capabilities, 'trackedObjectPose') || isCapabilityUsable(capabilities, 'estimatedHoldState')

  const remaining = Math.max(0, eb.maxSteps - eb.step)
  const status = eb.terminated ? 'terminated' : eb.truncated ? 'truncated' : 'active'
  const lines: string[] = [
    `[EB_OBSERVATION #${eb.ebObservationId ?? eb.step} step=${eb.step}/${eb.maxSteps} remaining=${remaining} epoch=${frame.epoch} goal=${frame.goalId} status=${status}]`,
    `TASK_VARIATION: ${eb.taskVariation}`,
    `INSTRUCTION: ${eb.instruction}`,
  ]

  const entries = Object.entries(eb.avgObjCoord ?? {})
  if (entries.length > 0) {
    lines.push('OBJECTS (eb_voxel [0..99], re-numbered by ascending Y each frame):')
    for (const [label, coord] of entries) {
      lines.push(`  ${label}: [${coord[0]}, ${coord[1]}, ${coord[2]}]`)
    }
  } else {
    lines.push('OBJECTS: none detected')
  }

  const lastAction = frame.sensor.lastAction
  if (lastAction && typeof lastAction === 'object') {
    const argsStr = Array.isArray(lastAction.args) && lastAction.args.length ? ' ' + lastAction.args.join(' ') : ''
    const noteStr = lastAction.note ? ` (${lastAction.note})` : ''
    lines.push(`LAST_ACTION: ${lastAction.op}${argsStr} -> ${lastAction.status}${noteStr}`)
  }

  if (eb.actionSuccess !== undefined) {
    lines.push(`ACTION_SUCCESS: ${eb.actionSuccess}`)
  }
  if (eb.envFeedback) {
    lines.push(`ENV_FEEDBACK: ${eb.envFeedback}`)
  }

  if (eb.lastCommandedTarget) {
    const lt = eb.lastCommandedTarget
    const refTag = lt.relativeRefValid
      ? 'relativeRef=valid'
      : `relativeRef=invalid(${lt.invalidReason ?? 'unavailable'})`
    const yawDeg = typeof lt.action[5] === 'number' ? (lt.action[5] - 60) * 3 : undefined
    const yawDegNote = yawDeg !== undefined ? `, yaw_deg=${yawDeg}` : ''
    lines.push(
      `LAST_COMMANDED_TARGET (commanded target at step ${lt.step}, NOT measured TCP or holding; ${refTag}${yawDegNote}): [${lt.action.join(', ')}]`,
    )
  }

  if (allowDerived && eb.derived) {
    const d = eb.derived
    lines.push('DERIVED (source=derived, deterministic; ±0.01m pairwise uncertainty):')
    if (d.relativeVectors.length > 0) {
      for (const pair of d.relativeVectors.slice(0, 6)) {
        lines.push(`  ${pair.from}->${pair.to}: Δ=[${pair.deltaCells.join(',')}] dist=${pair.distCells}c`)
      }
    }
    if (d.lastActionAnalysis) {
      const la = d.lastActionAnalysis
      const repeatTag = la.indistinguishableFromPrevious ? ' INDISTINGUISHABLE_FROM_PREVIOUS' : ''
      const deltaStr = la.deltaFromPreviousCells ? ` Δprev=[${la.deltaFromPreviousCells.join(',')}]` : ''
      lines.push(`  LAST_SENT (validity=${la.validity}): grip=${la.continuousPose.gripperState}${deltaStr}${repeatTag}`)
    }
  }

  if (allowEstimated && eb.estimated) {
    const e = eb.estimated
    lines.push('ESTIMATED (source=estimated, unverified hypotheses — no force/TCP sensors):')
    for (const tr of e.trackedObjects) {
      const labelTag =
        tr.currentLabel === null
          ? `OCCLUDED(missing=${tr.missingFrames}, last=${tr.previousLabel ?? 'none'})`
          : tr.labelChanged
            ? `${tr.currentLabel} [ID_DRIFT from ${tr.previousLabel}]`
            : tr.currentLabel
      lines.push(
        `  ${tr.trackId} (${labelTag}, validity=${tr.validity}): [${tr.coord.join(',')}] Δstep=[${tr.displacementFromPrevStepCells.join(',')}] Δreset=[${tr.displacementFromResetCells.join(',')}]`,
      )
    }
    const h = e.holdHypothesis
    const trackSuffix = h.candidateTrackId ? ` track=${h.candidateTrackId}` : ''
    lines.push(
      `  HOLD_HYPOTHESIS (source=estimated, validity=${h.validity}, conf=${h.confidence}): ${h.state}${trackSuffix} — ${h.evidence.join('; ')}`,
    )
    const cmd = e.commandedPoseHypothesis
    if (cmd.lastValidAction) {
      lines.push(
        `  LAST_VALID_COMMANDED (source=estimated, validity=${cmd.validity}, NOT measured TCP): [${cmd.lastValidAction.join(',')}] at step ${cmd.lastValidStep}`,
      )
    }
  }

  return lines.join('\n')
}

/**
 * Capability-gated compact EB state projection for Brain wake bundles and historical keyframes.
 */
export function compactEbForBrain(
  rawEb: unknown,
  options: { historical?: boolean; capabilities?: EbCapabilitiesManifest } = {},
): Record<string, unknown> | undefined {
  if (!rawEb || typeof rawEb !== 'object' || Array.isArray(rawEb)) return undefined
  const eb = rawEb as EbTelemetryPayload
  if (options.historical) {
    return {
      step: eb.step,
      avgObjCoord: eb.avgObjCoord,
      ...(eb.actionSuccess !== undefined && { actionSuccess: eb.actionSuccess }),
      ...(eb.envFeedback !== undefined && { envFeedback: eb.envFeedback }),
      terminated: eb.terminated,
      truncated: eb.truncated,
    }
  }

  const caps = options.capabilities
  const allowDerived = caps
    ? isCapabilityUsable(caps, 'relativeVector') || isCapabilityUsable(caps, 'quantizationResidual')
    : true
  const allowEstimated = caps
    ? isCapabilityUsable(caps, 'trackedObjectPose') || isCapabilityUsable(caps, 'estimatedHoldState')
    : true

  const out: Record<string, unknown> = {
    evalSet: eb.evalSet,
    episodeIndex: eb.episodeIndex,
    taskVariation: eb.taskVariation,
    instruction: eb.instruction,
    step: eb.step,
    maxSteps: eb.maxSteps,
    remainingSteps: Math.max(0, eb.maxSteps - eb.step),
    terminated: eb.terminated,
    truncated: eb.truncated,
    avgObjCoord: eb.avgObjCoord,
    ...(eb.actionSuccess !== undefined && { actionSuccess: eb.actionSuccess }),
    ...(eb.envFeedback !== undefined && { envFeedback: eb.envFeedback }),
  }

  if (allowDerived && eb.derived) {
    out.derived = {
      source: 'derived',
      uncertaintyMeters: 0.01,
      nearestPairs: eb.derived.relativeVectors.slice(0, 6).map((p) => ({
        pair: `${p.from}->${p.to}`,
        deltaCells: p.deltaCells,
        distCells: p.distCells,
      })),
      ...(eb.derived.lastActionAnalysis
        ? {
            lastSent: {
              action: eb.derived.lastActionAnalysis.sentAction,
              validity: eb.derived.lastActionAnalysis.validity,
              indistinguishableFromPrevious: eb.derived.lastActionAnalysis.indistinguishableFromPrevious,
              deltaFromPreviousCells: eb.derived.lastActionAnalysis.deltaFromPreviousCells,
            },
          }
        : {}),
    }
  }

  if (allowEstimated && eb.estimated) {
    out.estimated = {
      source: 'estimated',
      trackedObjects: eb.estimated.trackedObjects.map((t) => ({
        id: t.trackId,
        label: t.currentLabel,
        ...(t.labelChanged && t.previousLabel ? { driftedFrom: t.previousLabel } : {}),
        coord: t.coord,
        dStep: t.displacementFromPrevStepCells,
        dReset: t.displacementFromResetCells,
        validity: t.validity,
        ...(t.missingFrames > 0 ? { missingFrames: t.missingFrames } : {}),
      })),
      holdHypothesis: {
        state: eb.estimated.holdHypothesis.state,
        conf: eb.estimated.holdHypothesis.confidence,
        validity: eb.estimated.holdHypothesis.validity,
        track: eb.estimated.holdHypothesis.candidateTrackId,
        evidence: eb.estimated.holdHypothesis.evidence,
      },
      commandedPoseHypothesis: {
        lastValidAction: eb.estimated.commandedPoseHypothesis.lastValidAction,
        lastValidStep: eb.estimated.commandedPoseHypothesis.lastValidStep,
        validity: eb.estimated.commandedPoseHypothesis.validity,
        neverMeasured: true,
      },
    }
  }

  return out
}

function describeEbImage(source: { sensor?: SensorPacket; imageSize?: number }) {
  const eb = source.sensor?.eb as EbTelemetryPayload | undefined
  const mime = eb?.imageFormat === 'png' ? 'image/png' : 'image/jpeg'
  const res = eb?.resolution ?? source.imageSize ?? 500
  const annotParts: string[] = []
  if (eb?.annotations?.xyzAxes !== false) annotParts.push('world XYZ axes')
  if (eb?.annotations?.detectionBoxes !== false) annotParts.push('numbered object boxes')
  const annotStr = annotParts.length ? ` annotated with ${annotParts.join(' and ')}` : ''
  if (eb?.multiview) {
    return {
      mime,
      label: `Side-by-side multiview (${res * 2}x${res}): LEFT = front camera (${res}x${res}${annotStr}), RIGHT = downward-facing wrist camera (${res}x${res}):`,
    }
  }
  return {
    mime,
    label: `Front camera view (${res}x${res}${annotStr}):`,
  }
}

export function createEbEmbodimentAdapter(
  capabilities: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
  options: { motionMode?: EbMotionMode; ebRegisters?: boolean } = {},
): EmbodimentAdapter {
  const motionMode = options.motionMode ?? DEFAULT_EB_MOTION_MODE
  const ebRegisters = options.ebRegisters === true
  if (ebRegisters && motionMode !== 'compact') {
    throw new EbCapabilityConflictError([
      `ebRegisters=true requires ebMotionMode='compact' (got '${motionMode}').`,
    ])
  }
  const allowDerived =
    isCapabilityUsable(capabilities, 'relativeVector') || isCapabilityUsable(capabilities, 'quantizationResidual')
  const allowEstimated =
    isCapabilityUsable(capabilities, 'trackedObjectPose') || isCapabilityUsable(capabilities, 'estimatedHoldState')

  const createTurnOpcodeParser = ebRegisters
    ? (frame: TelemetryFrame) => {
        const snapshot = freezeObjectsSnapshot(extractEbPayload(frame)?.avgObjCoord)
        const session = new EbRegisterTurnSession({ objects: snapshot })
        return (line: string): EmbodimentOpcodeParseResult => {
          const res = session.parseLine(line)
          if (res.kind !== 'not_opcode') return res
          const fallback = parseEbOpcodeLine(line, 'compact')
          if (fallback.kind === 'action') {
            const budget = session.consumeNativeMotionBudget(line)
            if (!budget.ok) return { kind: 'invalid', message: budget.message }
          }
          return fallback
        }
      }
    : undefined

  return Object.freeze({
    parseOpcodeLine: (line: string) => parseEbOpcodeLine(line, motionMode),
    ...(createTurnOpcodeParser && { createTurnOpcodeParser }),
    isAmbiguousObservation: (text: string) => isAmbiguousEbObservation(text, motionMode, ebRegisters),
    validateBrainPlan: validateEbBrainPlan,
    formatCerebellumObservation: (frame: TelemetryFrame) => formatEbSensorPacket(frame, capabilities),
    formatCerebellumGoalBrief: (goal: Goal, relevantFacts: readonly string[]) => ({
      ActiveGoal: {
        goalId: goal.goalId,
        epoch: goal.epoch,
        kind: goal.kind,
        objective: goal.objective,
        visualAnchor: goal.visualAnchor,
        ...(relevantFacts.length ? { relevantFacts } : {}),
        successCriteria: goal.successCriteria,
        ...(goal.abortConditions.length ? { abortConditions: goal.abortConditions } : {}),
      },
    }),
    formatBrainResetMetadata: (environment: Record<string, unknown>) => ({
      body: capabilities.body,
      episodeId: environment.episodeId,
      task: environment.task,
      maxSteps: environment.maxSteps,
      clock: environment.clock ?? {},
      ...(environment.eb ? { eb: environment.eb } : {}),
    }),
    formatBrainWakeBundle: (bundle, committedGoalIds) => {
      const events = bundle.events.map((event) => ({
        code: event.code,
        priority: event.priority,
        detail: event.detail,
        lockId: event.lockId,
      }))
      return [
        'WakeBundle',
        'Episode: ' + String(bundle.episodeId ?? 'unknown'),
        'Plan epoch: ' + String(bundle.epoch ?? 0),
        ...(committedGoalIds.size
          ? ['Previously used goalIds (must use fresh unique IDs): ' + [...committedGoalIds].join(', ')]
          : []),
        'Events: ' + JSON.stringify(events),
        'Diagnosis context: ' +
          JSON.stringify({
            eb: compactEbForBrain(bundle.latestSensor?.eb, { capabilities }),
            ...(Array.isArray(bundle.recentActionHistory) && bundle.recentActionHistory.length
              ? { recentActionHistory: bundle.recentActionHistory }
              : {}),
            recentCerebellumObservations: bundle.recentCerebellumObservations ?? [],
            ...(bundle.snapshotError ? { snapshotError: bundle.snapshotError } : {}),
          }),
      ].join('\n')
    },
    formatBrainKeyframe: (frame: TelemetryFrame) => ({
      captureMonoMs: frame.captureMonoMs,
      eb: compactEbForBrain(frame.sensor?.eb, { historical: true, capabilities }),
    }),
    describeImage: describeEbImage,
    filterTelemetry: (frame: TelemetryFrame) => {
      const eb = extractEbPayload(frame)
      if (!eb) return { ...frame, sensor: { ...frame.sensor } }
      const filteredEb: Record<string, unknown> = { ...eb }
      if (!allowDerived) delete filteredEb.derived
      if (!allowEstimated) delete filteredEb.estimated
      return {
        ...frame,
        sensor: {
          ...frame.sensor,
          eb: filteredEb,
        },
      }
    },
    keyframeStepKey: (frame: TelemetryFrame) => {
      const eb = extractEbPayload(frame)
      return eb ? eb.step : undefined
    },
    extractTerminationState: (frame: TelemetryFrame): EmbodimentTerminationState | undefined => {
      const eb = extractEbPayload(frame)
      if (!eb) return undefined
      return {
        terminated: eb.terminated === true,
        truncated: eb.truncated === true,
        step: eb.step,
        maxSteps: eb.maxSteps,
        ...(eb.actionSuccess !== undefined && { actionSuccess: eb.actionSuccess }),
        ...(eb.envFeedback !== undefined && { feedback: eb.envFeedback }),
      }
    },
    extractDefaultTask: (reset: ResetResponse) => {
      const resetEb = (reset as Record<string, unknown>).eb as { instruction?: unknown } | undefined
      return typeof resetEb?.instruction === 'string' ? resetEb.instruction : undefined
    },
    onPrematureTaskDone: ({ latestFrame, bounceCount }) => {
      const eb = extractEbPayload(latestFrame)
      if (!eb) return { intercept: false }
      const notTerminated = eb.terminated !== true && eb.truncated !== true && eb.step < eb.maxSteps
      if (notTerminated && bounceCount < 2) {
        return {
          intercept: true,
          wakeCode: 'EB_NOT_TERMINATED',
          detail:
            `The EB-Manipulation simulator has NOT terminated (step ${eb.step}/${eb.maxSteps}, terminated=false). ` +
            'In EB-Manipulation, the environment auto-terminates on true settled task success. ' +
            'Diagnose what is still unsatisfied (e.g., wrong container shade/color, top block not centered/settled on bottom block, gripper still closed, or incomplete wipe stroke) and issue a corrective Goal instead of TASK_DONE.',
        }
      }
      return { intercept: false }
    },
    disableLookahead: true,
  })
}
