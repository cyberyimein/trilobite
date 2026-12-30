/**
 * Shared EmbodimentAdapter contract decoupling RUA's core intelligence & runtime
 * (Brain, Cerebellum, PerceptionRouter, DecisionScheduler, RuaAgent) from specific robot bodies.
 *
 * Adding a new embodiment requires implementing an adapter + RobotEnv + prompts and wiring them
 * at the assembly entry point — without adding body-name branches or backend-private field reads
 * inside shared core modules.
 */

import type { RobotOpcode } from './robot-opcode.ts'
import type { Goal, ResetResponse, SensorPacket, TelemetryFrame } from './robot-types.ts'
import type { WakeBundle } from '../runtime/wake-manager.ts'

export type EmbodimentComputedValue =
  | Readonly<{ kind: 'scalar'; value: number }>
  | Readonly<{ kind: 'point'; value: readonly [number, number, number] }>
  | Readonly<{ kind: 'vector'; value: readonly [number, number, number] }>

export type EmbodimentOpcodeParseResult =
  | { kind: 'action'; action: RobotOpcode }
  | { kind: 'computed'; destination: string; result: EmbodimentComputedValue }
  | { kind: 'invalid'; message?: string }
  | { kind: 'not_opcode' }

export type EmbodimentOpcodeLineParser = (line: string) => EmbodimentOpcodeParseResult

export type EmbodimentBrainPlanInput = Readonly<{
  queue_op: string
  request_recovery: boolean
  spatial_memory_patch?: unknown
  explore_objective?: string
  preview_candidates?: unknown
  goals: readonly Goal[]
}>

export type EmbodimentPlanValidator = (plan: EmbodimentBrainPlanInput) => void

export type EmbodimentTerminationState = Readonly<{
  terminated: boolean
  truncated: boolean
  step?: number
  maxSteps?: number
  actionSuccess?: boolean
  feedback?: string
}>

export type EmbodimentImageDescriptor = Readonly<{
  label?: string
  mime?: string
}>

export type EmbodimentAdapter = Readonly<{
  /** Body-specific single-line opcode parser (shared parser handles streaming lines, fences, quotes, control words). */
  parseOpcodeLine?: EmbodimentOpcodeLineParser
  /** Optional per-turn opcode parser factory instantiated fresh per Cerebellum.run() with that turn's frame snapshot. */
  createTurnOpcodeParser?: (frame: TelemetryFrame) => EmbodimentOpcodeLineParser
  /** Body-specific ambiguous observation detector (e.g. negated opcode directives on line 1). */
  isAmbiguousObservation?: (text: string) => boolean
  /** Body-specific Brain plan & Goal validator (runs after shared schema checks; throw Error('Invalid Brain response: ...')). */
  validateBrainPlan?: EmbodimentPlanValidator
  /** Pure formatter turning a TelemetryFrame into Cerebellum's text observation packet. */
  formatCerebellumObservation?: (frame: TelemetryFrame) => string
  /** Pure formatter building Cerebellum's ActiveGoal brief JSON payload. */
  formatCerebellumGoalBrief?: (goal: Goal, relevantFacts: readonly string[]) => Record<string, unknown>
  /** Pure formatter building Brain's fixed environment metadata JSON at reset. */
  formatBrainResetMetadata?: (environment: Record<string, unknown>) => Record<string, unknown>
  /** Pure formatter building Brain's WakeBundle text. */
  formatBrainWakeBundle?: (bundle: WakeBundle, committedGoalIds: ReadonlySet<string>) => string
  /** Pure formatter building Brain's historical causal keyframe JSON payload. */
  formatBrainKeyframe?: (frame: TelemetryFrame) => Record<string, unknown>
  /** Pure descriptor providing image label and MIME type from actual observation/snapshot metadata. */
  describeImage?: (source: { sensor?: SensorPacket; imageSize?: number }) => EmbodimentImageDescriptor
  /** Optional custom telemetry filter (used by PerceptionRouter instead of ManiSkill's mode filter). */
  filterTelemetry?: (frame: TelemetryFrame) => TelemetryFrame
  /** Optional step-based keyframe deduplication key (immune to LLM inference latency jitter). */
  keyframeStepKey?: (frame: TelemetryFrame) => number | string | undefined
  /** Extracts standardized episode termination / step progress from a TelemetryFrame. */
  extractTerminationState?: (frame: TelemetryFrame) => EmbodimentTerminationState | undefined
  /** Extracts default task instruction from ResetResponse when caller omits an explicit prompt. */
  extractDefaultTask?: (reset: ResetResponse) => string | undefined
  /** Optional hook intercepting premature TASK_DONE before the environment has terminated. */
  onPrematureTaskDone?: (context: {
    latestFrame?: TelemetryFrame
    bounceCount: number
  }) => { intercept: boolean; wakeCode?: string; detail?: string }
  /** When true, disables continuous-control LOOKAHEAD_REQUEST wakes. */
  disableLookahead?: boolean
}>
