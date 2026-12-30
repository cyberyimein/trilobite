import { getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import type { Model, Stats } from '../models/llm.ts'
import { loadSharedPrompts } from '../config/prompt-loader.ts'
import type { EmbodimentAdapter } from '../contracts/embodiment-adapter.ts'
import {
  StreamingRobotOpcodeParser,
  type OpcodeParserEvent,
  type RobotControl,
  type RobotOpcode,
} from '../contracts/robot-opcode.ts'
import type { Goal, TelemetryFrame } from '../contracts/robot-types.ts'
import {
  CerebellumContext,
  getCerebellumConfig,
  getCerebellumPrompts,
  loadCerebellumPrompts,
  type CerebellumConfig,
  type CerebellumPrompts,
} from './context.ts'

export type CerebellumTurn = {
  rawText: string
  observation?: string
  observationMissing: boolean
  actions: RobotOpcode[]
  computedEvents?: Array<{ destination: string; result: unknown; lineNumber: number; rawLine: string }>
  control?: RobotControl
  alertReason?: string
  doneRequested: boolean
  waitRequested: boolean
  noAction: boolean
  errors: string[]
  ambiguityError?: string
  usage?: Stats['usage']
  cacheHitRatio: number | 'unknown'
  provider?: string
  ttftMs?: number
  totalMs?: number
}

export type CerebellumOptions = {
  opcodeOnly?: boolean
  compactAfterFrames?: number
  config?: CerebellumConfig
  prompts?: CerebellumPrompts
  bodyConfig?: BodyConfig
  embodiment?: EmbodimentAdapter
}

export class Cerebellum {
  private readonly context: CerebellumContext
  private readonly embodiment?: EmbodimentAdapter

  constructor(private model: Pick<Model, 'chatStream'>, options: CerebellumOptions = {}) {
    this.embodiment = options.embodiment
    const config = options.config ?? getCerebellumConfig()
    const bodyConfig = options.bodyConfig ?? getBodyConfig()
    const customPromptVisibility =
      options.bodyConfig !== undefined ||
      !config.memory.includeBodyMemory ||
      !config.memory.includeSpatialMemory
    const prompts =
      options.prompts ??
      (customPromptVisibility
        ? loadCerebellumPrompts(undefined, loadSharedPrompts(undefined, bodyConfig, config.memory))
        : getCerebellumPrompts())
    this.context = new CerebellumContext(
      config,
      prompts,
      {
        opcodeOnly: options.opcodeOnly,
        compactAfterFrames: options.compactAfterFrames,
        bodyConfig,
        embodiment: this.embodiment,
      },
    )
  }

  get conversation() {
    return this.context.conversation
  }

  get currentGoalKey() {
    return this.context.currentGoalKey
  }

  reset() {
    this.context.reset()
  }

  async run(
    goal: Goal,
    frame: TelemetryFrame,
    signal = AbortSignal.timeout(30_000),
    hooks?: {
      onAction?: (action: RobotOpcode, index: number, meta?: { lineNumber: number; rawLine: string }) => void
      onEvent?: (event: OpcodeParserEvent) => void
    },
  ): Promise<CerebellumTurn> {
    this.context.ensureGoal(goal)
    const parseActionLine = this.embodiment?.createTurnOpcodeParser?.(frame) ?? this.embodiment?.parseOpcodeLine
    const parser = new StreamingRobotOpcodeParser({
      ...(parseActionLine && { parseActionLine }),
      ...(this.embodiment?.isAmbiguousObservation && { isAmbiguousLine: this.embodiment.isAmbiguousObservation }),
      onEvent: (event) => {
        hooks?.onEvent?.(event)
        if (event.kind === 'action') {
          hooks?.onAction?.(event.action, event.index, { lineNumber: event.lineNumber, rawLine: event.rawLine })
        }
      },
    })
    const output: string[] = []
    const messages = this.context.pushFrame(frame)
    let stats: Stats
    try {
      stats = await this.model.chatStream(messages, {
        signal,
        onDelta: (delta) => {
          output.push(delta)
          parser.feed(delta)
        },
      })
      parser.flush()
    } catch (error) {
      parser.abort()
      this.context.rollbackLastUserMessage()
      throw error
    }
    const rawText = output.join('')
    this.context.commitAssistantAndCompact(rawText)
    const promptTokens = stats.usage?.prompt_tokens
    const cachedTokens = stats.usage?.prompt_tokens_details?.cached_tokens
    const cacheHitRatio =
      typeof promptTokens === 'number' && promptTokens > 0 && typeof cachedTokens === 'number'
        ? cachedTokens / promptTokens
        : 'unknown'
    return {
      rawText,
      observation: parser.observation,
      observationMissing: parser.observationMissing,
      actions: [...parser.actions],
      ...(parser.computedEvents.length > 0 && { computedEvents: [...parser.computedEvents] }),
      control: parser.control,
      alertReason: parser.alertReason,
      doneRequested: parser.doneRequested,
      waitRequested: parser.waitRequested,
      noAction: parser.noAction,
      errors: [...parser.errors],
      ambiguityError: parser.ambiguityError,
      usage: stats.usage,
      cacheHitRatio,
      provider: stats.provider,
      ttftMs: stats.ttftMs,
      totalMs: stats.totalMs,
    }
  }
}
