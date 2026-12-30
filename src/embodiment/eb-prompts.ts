/**
 * Pure EB-Manipulation YAML prompt loader and capability-gated prompt builders.
 * Zero dependency on RuaAgent or runtime modules.
 */

import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { assertExactKeys, assertNonEmptyString, assertRecord, substitutePlaceholders } from '../config/prompt-loader.ts'
import { deepFreeze, parseYaml } from '../config/yaml.ts'
import type { BrainPrompts } from '../brain/context.ts'
import type { CerebellumPrompts } from '../cerebellum/context.ts'
import {
  EB_DEFAULT_CAPABILITIES,
  isCapabilityUsable,
  type EbCapabilitiesManifest,
} from '../transport/embodiedbench/capabilities.ts'
import { DEFAULT_EB_MOTION_MODE, type EbMotionMode } from './eb-motion.ts'

export function parseEbBrainPrompts(
  source: string,
  filename = 'src/embodiment/eb-brain-prompts.yaml',
): BrainPrompts {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(root, ['systemPrompt', 'templates'], filename)
  const systemPrompt = assertNonEmptyString(root.systemPrompt, `${filename}.systemPrompt`)
  const templates = assertRecord(root.templates, `${filename}.templates`)
  assertExactKeys(templates, ['jsonRepair'], `${filename}.templates`)
  const jsonRepairTemplate = assertNonEmptyString(templates.jsonRepair, `${filename}.templates.jsonRepair`)
  substitutePlaceholders(jsonRepairTemplate, { errorMessage: 'validation_check' }, `${filename}.templates.jsonRepair`)

  return deepFreeze({
    systemPrompt,
    jsonRepairTemplate,
    exploreStepInstructions: '',
    exploreReviewInstruction: '',
    dualArmSystemExtension: '',
    dualArmTaskBanner: '',
  })
}

export type EbCerebellumPromptBundle = Readonly<{
  native: CerebellumPrompts
  compact: CerebellumPrompts
  compactRegisters: CerebellumPrompts
}>

export function parseEbCerebellumPrompts(
  source: string,
  filename = 'src/embodiment/eb-cerebellum-prompts.yaml',
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
  ebRegisters = false,
): CerebellumPrompts {
  const bundle = parseEbCerebellumPromptBundle(source, filename)
  if (motionMode === 'compact') {
    return ebRegisters ? bundle.compactRegisters : bundle.compact
  }
  return bundle.native
}

export function parseEbCerebellumPromptBundle(
  source: string,
  filename = 'src/embodiment/eb-cerebellum-prompts.yaml',
): EbCerebellumPromptBundle {
  const root = assertRecord(parseYaml(source, filename), filename)
  assertExactKeys(
    root,
    [
      'defaultSystemPrompt',
      'opcodeOnlySystemPrompt',
      'compactSystemPrompt',
      'compactOpcodeOnlySystemPrompt',
      'compactRegistersSystemPrompt',
      'compactRegistersOpcodeOnlySystemPrompt',
    ],
    filename,
  )
  const systemPrompt = assertNonEmptyString(root.defaultSystemPrompt, `${filename}.defaultSystemPrompt`)
  const opcodeOnlySystemPrompt = assertNonEmptyString(
    root.opcodeOnlySystemPrompt,
    `${filename}.opcodeOnlySystemPrompt`,
  )
  const compactSystemPrompt = assertNonEmptyString(root.compactSystemPrompt, `${filename}.compactSystemPrompt`)
  const compactOpcodeOnlySystemPrompt = assertNonEmptyString(
    root.compactOpcodeOnlySystemPrompt,
    `${filename}.compactOpcodeOnlySystemPrompt`,
  )
  const compactRegistersSystemPrompt = assertNonEmptyString(
    root.compactRegistersSystemPrompt,
    `${filename}.compactRegistersSystemPrompt`,
  )
  const compactRegistersOpcodeOnlySystemPrompt = assertNonEmptyString(
    root.compactRegistersOpcodeOnlySystemPrompt,
    `${filename}.compactRegistersOpcodeOnlySystemPrompt`,
  )
  return deepFreeze({
    native: { systemPrompt, opcodeOnlySystemPrompt },
    compact: { systemPrompt: compactSystemPrompt, opcodeOnlySystemPrompt: compactOpcodeOnlySystemPrompt },
    compactRegisters: {
      systemPrompt: compactRegistersSystemPrompt,
      opcodeOnlySystemPrompt: compactRegistersOpcodeOnlySystemPrompt,
    },
  })
}

let cachedEbBrainPrompts: BrainPrompts | undefined
let cachedEbCerebellumPromptBundle: EbCerebellumPromptBundle | undefined
let cachedEbPromptVersion: string | undefined

export function getEbPromptVersion(): string {
  if (!cachedEbPromptVersion) {
    const brainRaw = readFileSync(fileURLToPath(new URL('./eb-brain-prompts.yaml', import.meta.url)), 'utf8')
    const cerebRaw = readFileSync(fileURLToPath(new URL('./eb-cerebellum-prompts.yaml', import.meta.url)), 'utf8')
    const hash = createHash('sha256').update(brainRaw).update('\n---\n').update(cerebRaw).digest('hex').slice(0, 12)
    cachedEbPromptVersion = `eb-prompts-${hash}`
  }
  return cachedEbPromptVersion
}

export function loadEbBrainPrompts(
  url: URL = new URL('./eb-brain-prompts.yaml', import.meta.url),
): BrainPrompts {
  const path = fileURLToPath(url)
  return parseEbBrainPrompts(readFileSync(path, 'utf8'), path)
}

export function getEbBrainPrompts(): BrainPrompts {
  if (!cachedEbBrainPrompts) cachedEbBrainPrompts = loadEbBrainPrompts()
  return cachedEbBrainPrompts
}

export function loadEbCerebellumPrompts(
  url: URL = new URL('./eb-cerebellum-prompts.yaml', import.meta.url),
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
  ebRegisters = false,
): CerebellumPrompts {
  const path = fileURLToPath(url)
  return parseEbCerebellumPrompts(readFileSync(path, 'utf8'), path, motionMode, ebRegisters)
}

export function getEbCerebellumPrompts(
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
  ebRegisters = false,
): CerebellumPrompts {
  if (!cachedEbCerebellumPromptBundle) {
    const path = fileURLToPath(new URL('./eb-cerebellum-prompts.yaml', import.meta.url))
    cachedEbCerebellumPromptBundle = parseEbCerebellumPromptBundle(readFileSync(path, 'utf8'), path)
  }
  if (motionMode === 'compact') {
    return ebRegisters ? cachedEbCerebellumPromptBundle.compactRegisters : cachedEbCerebellumPromptBundle.compact
  }
  return cachedEbCerebellumPromptBundle.native
}

const DERIVED_BRAIN_ADDENDUM = [
  '',
  'Optional Derived Evidence Enabled (source=derived):',
  '- `eb.derived` provides deterministic pairwise relative vectors between currently visible objects (in exact `eb_voxel` cells, ±0.01 m pairwise physical uncertainty) and quantization analysis of the last sent discrete action.',
  '- Use `indistinguishableFromPrevious` to avoid repeating equivalent discrete commands.',
].join('\n')

const ESTIMATED_BRAIN_ADDENDUM = [
  '',
  'Optional State Estimation Enabled (source=estimated — hypotheses only, never measured ground truth):',
  '- `eb.estimated.trackedObjects` assigns persistent cross-frame IDs (`track_1..N`) to help resolve per-step Y-axis `object k` re-numbering drift and flags occluded objects with `validity: "missing" | "stale"`.',
  '- `eb.estimated.holdHypothesis` infers grasp status (`LIKELY_OPEN`, `CANDIDATE_GRASP`, `LIKELY_HOLDING`, `CONFLICTING`, `UNKNOWN`) from co-motion; treat `CONFLICTING` (object stayed on table while gripper lifted) as a strong signal to re-grasp, and always verify visually.',
  '- `eb.estimated.commandedPoseHypothesis` records the last valid commanded pose (`neverMeasured: true`); never mistake it for real TCP telemetry.',
].join('\n')

const DERIVED_CEREBELLUM_ADDENDUM = [
  '',
  'Derived Evidence Available (source=derived):',
  '- `DERIVED` lists exact pairwise voxel deltas between current objects (±0.01 m uncertainty) and highlights `INDISTINGUISHABLE_FROM_PREVIOUS` repeats—never repeat an indistinguishable action.',
].join('\n')

const ESTIMATED_CEREBELLUM_ADDENDUM = [
  '',
  'State Estimation Available (source=estimated — unverified hypotheses, always verify visually):',
  '- `ESTIMATED` tracks persistent `track_k` IDs across Y-axis `object k` swaps (`[ID_DRIFT]`) and flags occluded tracks.',
  '- Check `HOLD_HYPOTHESIS`: if `CONFLICTING` (object stayed at table height during lift), immediately open and re-grasp lower/closer rather than transporting an empty gripper.',
].join('\n')

const COMPACT_BRAIN_ADDENDUM = [
  '',
  'Compact Motion Mode Active (`ebMotionMode=compact`):',
  '- Cerebellum executes `move_to X Y Z open|close [yaw_deg]` where optional `yaw_deg` is in DEGREES (`-180..180`, multiple of 3; `0` = default straight top-down), NOT the native `[0..120]` index.',
  '- In `Goal.objective`, do NOT write raw index `Yaw=60` (passing `60` as `yaw_deg` rotates +60 deg!). Omit yaw for default top-down (`0 deg`) or state explicit degrees (e.g., `yaw=0 deg`, `yaw=+30 deg`, `yaw=-36 deg`).',
].join('\n')

const MULTIVIEW_BRAIN_ADDENDUM = [
  '',
  'Official Multiview Camera Enabled (`multiview=true`):',
  '- Each image is a side-by-side 2-panel composite: LEFT = front camera (with world XYZ axes and numbered boxes), RIGHT = downward-facing wrist camera mounted on the gripper.',
  '- Use the RIGHT wrist view to verify exact X-Y centering over targets/stack bases, gripper jaw closure on objects, and orientation/yaw alignment with shape-sorter openings.',
].join('\n')

const MULTIVIEW_CEREBELLUM_ADDENDUM = [
  '',
  'Official Multiview Camera Enabled (`multiview=true`):',
  '- Each image is side-by-side: LEFT = annotated front camera, RIGHT = downward-facing wrist camera mounted on the gripper.',
  '- Use the RIGHT wrist view to check exact centering over targets/stack bases, whether an object is actually inside the jaws, and rotational alignment with openings.',
].join('\n')

export function buildEbBrainPromptsForCapabilities(
  capabilities: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
  base: BrainPrompts = getEbBrainPrompts(),
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
): BrainPrompts {
  const hasDerived =
    isCapabilityUsable(capabilities, 'relativeVector') || isCapabilityUsable(capabilities, 'quantizationResidual')
  const hasEstimated =
    isCapabilityUsable(capabilities, 'trackedObjectPose') || isCapabilityUsable(capabilities, 'estimatedHoldState')
  const hasWrist = isCapabilityUsable(capabilities, 'wristImage')
  const isCompact = motionMode === 'compact'
  if (!hasDerived && !hasEstimated && !hasWrist && !isCompact) return base
  const suffix = [
    hasWrist ? MULTIVIEW_BRAIN_ADDENDUM : '',
    hasDerived ? DERIVED_BRAIN_ADDENDUM : '',
    hasEstimated ? ESTIMATED_BRAIN_ADDENDUM : '',
    isCompact ? COMPACT_BRAIN_ADDENDUM : '',
  ].join('')
  return deepFreeze({
    ...base,
    systemPrompt: base.systemPrompt + suffix,
  })
}

export function buildEbCerebellumPromptsForCapabilities(
  capabilities: EbCapabilitiesManifest = EB_DEFAULT_CAPABILITIES,
  base?: CerebellumPrompts,
  motionMode: EbMotionMode = DEFAULT_EB_MOTION_MODE,
  ebRegisters = false,
): CerebellumPrompts {
  const useRegisters = ebRegisters && motionMode === 'compact'
  const resolvedBase = base ?? getEbCerebellumPrompts(motionMode, useRegisters)
  const hasDerived =
    isCapabilityUsable(capabilities, 'relativeVector') || isCapabilityUsable(capabilities, 'quantizationResidual')
  const hasEstimated =
    isCapabilityUsable(capabilities, 'trackedObjectPose') || isCapabilityUsable(capabilities, 'estimatedHoldState')
  const hasWrist = isCapabilityUsable(capabilities, 'wristImage')
  if (!hasDerived && !hasEstimated && !hasWrist) return resolvedBase
  const sharedSuffix = [
    hasWrist ? MULTIVIEW_CEREBELLUM_ADDENDUM : '',
    hasDerived ? DERIVED_CEREBELLUM_ADDENDUM : '',
    hasEstimated ? ESTIMATED_CEREBELLUM_ADDENDUM : '',
  ].join('')
  return deepFreeze({
    systemPrompt: resolvedBase.systemPrompt + sharedSuffix,
    opcodeOnlySystemPrompt: resolvedBase.opcodeOnlySystemPrompt + sharedSuffix,
  })
}
