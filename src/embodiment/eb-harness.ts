/**
 * EmbodiedBench (EB-Manipulation) assembly factory & barrel exports.
 *
 * ONLY this file depends on RuaAgent; pure EB prompts (eb-prompts.ts) and the pure EB
 * EmbodimentAdapter (eb-adapter.ts) have zero reverse dependency on runtime/roles.
 */

import type { BrainModel } from '../brain/agent.ts'
import type { BrainPrompts } from '../brain/context.ts'
import type { CerebellumPrompts } from '../cerebellum/context.ts'
import { config } from '../config/config.ts'
import type { ObservationMode } from '../contracts/robot-types.ts'
import type { Model } from '../models/llm.ts'
import type { Trace } from '../observability/trace.ts'
import { RuaAgent, type RuaAgentOptions } from '../runtime/rua-agent.ts'
import {
  EmbodiedBenchRobotEnv,
  type EbCapabilitiesManifest,
} from '../transport/embodiedbench/index.ts'
import {
  createEbEmbodimentAdapter,
  EbCapabilityConflictError,
  resolveEffectiveEbConfig,
} from './eb-adapter.ts'
import type { EbMotionMode } from './eb-motion.ts'
import {
  buildEbBrainPromptsForCapabilities,
  buildEbCerebellumPromptsForCapabilities,
} from './eb-prompts.ts'

export * from './eb-prompts.ts'
export * from './eb-adapter.ts'
export * from './eb-motion.ts'
export * from './eb-registers.ts'

export type CreateEbRuaAgentOptions = Omit<
  RuaAgentOptions,
  'env' | 'embodiment' | 'brainPrompts' | 'cerebellumPrompts'
> & {
  env: EmbodiedBenchRobotEnv
  brainModel: BrainModel
  cerebellumModel: Pick<Model, 'chatStream'>
  brainPrompts?: BrainPrompts
  cerebellumPrompts?: CerebellumPrompts
  capabilities?: EbCapabilitiesManifest
  ebMotionMode?: EbMotionMode
  ebRegisters?: boolean
  trace?: Trace
}

/**
 * Factory assembling a RuaAgent for EmbodiedBench (EB-Manipulation):
 * 1. Validates effective capabilities, motionMode & OBSERVATION_MODE (throws EbCapabilityConflictError on mismatch).
 * 2. Builds capability-gated EB prompts and pure EmbodimentAdapter.
 * 3. Injects adapter into shared RuaAgent without body-name branches in core modules.
 */
export function createEbRuaAgent(options: CreateEbRuaAgentOptions): RuaAgent {
  const effectiveObservationMode = (options.observationMode ??
    (process.env.OBSERVATION_MODE?.trim() as ObservationMode | undefined) ??
    config.observationMode) as ObservationMode
  const { capabilities } = resolveEffectiveEbConfig({
    envCapabilities: options.env.capabilities,
    requestedCapabilities: options.capabilities,
    observationMode: effectiveObservationMode,
  })
  const motionMode = options.ebMotionMode ?? options.env.motionMode
  const ebRegisters = options.ebRegisters === true
  if (options.ebMotionMode && options.ebMotionMode !== options.env.motionMode) {
    throw new EbCapabilityConflictError([
      `ebMotionMode conflict: env=${options.env.motionMode} vs requested=${options.ebMotionMode}`,
    ])
  }
  if (ebRegisters && motionMode !== 'compact') {
    throw new EbCapabilityConflictError([
      `ebRegisters=true requires ebMotionMode='compact' (current mode is '${motionMode}').`,
    ])
  }
  const embodiment = createEbEmbodimentAdapter(capabilities, { motionMode, ebRegisters })
  return new RuaAgent({
    ...options,
    env: options.env,
    observationMode: effectiveObservationMode,
    embodiment,
    brainPrompts:
      options.brainPrompts ?? buildEbBrainPromptsForCapabilities(capabilities, undefined, motionMode),
    cerebellumPrompts:
      options.cerebellumPrompts ??
      buildEbCerebellumPromptsForCapabilities(capabilities, undefined, motionMode, ebRegisters),
    coalesceMs: options.coalesceMs ?? { P0: 0, P1: 20, P2: 20 },
  })
}
