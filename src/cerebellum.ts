import {
  CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT,
  CEREBELLUM_SYSTEM_PROMPT,
} from './prompts.ts'
import { formatSensorPacket } from './perception.ts'
import { StreamingRobotOpcodeParser, type RobotControl, type RobotOpcode } from './robot-opcode.ts'
import type { Goal, TelemetryFrame } from './robot-types.ts'
import { pruneOldImages, type Message, type Model, type Stats } from './llm.ts'

export type CerebellumTurn = {
  rawText: string
  observation?: string
  observationMissing: boolean
  actions: RobotOpcode[]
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

type CerebellumOptions = { opcodeOnly?: boolean; compactAfterFrames?: number }
type ImagePart = { type: 'image_url'; image_url: { url: string } }

export class Cerebellum {
  private messages: Message[] = []
  private goalKey = ''
  private frameCount = 0
  private readonly systemPrompt: string
  private readonly compactAfterFrames: number

  constructor(private model: Pick<Model, 'chatStream'>, options: CerebellumOptions = {}) {
    this.systemPrompt = options.opcodeOnly ? CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT : CEREBELLUM_SYSTEM_PROMPT
    this.compactAfterFrames = options.compactAfterFrames ?? 8
  }

  get conversation() {
    return this.messages
  }

  get currentGoalKey() {
    return this.goalKey
  }

  reset() {
    this.messages = []
    this.goalKey = ''
    this.frameCount = 0
  }

  private ensureGoal(goal: Goal) {
    const key = goal.epoch + ':' + goal.goalId
    if (key === this.goalKey) return
    this.goalKey = key
    this.frameCount = 0
    const facts = (goal.relevantFacts ?? []).slice(0, 2)
    const brief = {
      ActiveGoal: {
        goalId: goal.goalId,
        epoch: goal.epoch,
        kind: goal.kind,
        objective: goal.objective,
        visualAnchor: goal.visualAnchor,
        relevantFacts: facts,
        approxTargetCm: goal.approxTargetCm,
        approachHint: goal.approachHint,
        constraints: goal.constraints,
        successCriteria: goal.successCriteria,
      },
    }
    this.messages = [
      { role: 'system', content: this.systemPrompt },
      { role: 'user', content: 'Active Goal:\n' + JSON.stringify(brief) },
    ]
  }

  private frameContent(frame: TelemetryFrame): Array<{ type: 'text'; text: string } | ImagePart> {
    const parts: Array<{ type: 'text'; text: string } | ImagePart> = [
      { type: 'text', text: formatSensorPacket(frame) },
    ]
    const image = frame.mosaicJpegB64 ?? (frame.mosaicJpeg ? Buffer.from(frame.mosaicJpeg).toString('base64') : undefined)
    if (image) {
      parts.push({ type: 'image_url', image_url: { url: 'data:image/jpeg;base64,' + image } })
    }
    return parts
  }

  async run(
    goal: Goal,
    frame: TelemetryFrame,
    signal = AbortSignal.timeout(30_000),
    hooks?: { onAction?: (action: RobotOpcode, index: number) => void },
  ): Promise<CerebellumTurn> {
    this.ensureGoal(goal)
    const parser = new StreamingRobotOpcodeParser()
    const output: string[] = []
    let emittedActions = 0
    const flushActions = () => {
      if (!hooks?.onAction || parser.ambiguityError || parser.errors.length) return
      while (emittedActions < parser.actions.length) {
        const index = emittedActions++
        hooks.onAction(parser.actions[index], index)
      }
    }
    this.messages.push({ role: 'user', content: this.frameContent(frame) })
    let stats: Stats
    try {
      stats = await this.model.chatStream(this.messages, {
        signal,
        onDelta: (delta) => {
          output.push(delta)
          parser.feed(delta)
          flushActions()
        },
      })
      parser.flush()
      flushActions()
    } catch (error) {
      parser.abort()
      this.messages.pop()
      throw error
    }
    const rawText = output.join('')
    this.messages.push({ role: 'assistant', content: rawText })
    this.frameCount++
    if (this.frameCount > this.compactAfterFrames) this.compact()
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

  private compact() {
    const prefix = this.messages.slice(0, 2)
    const recent = this.messages.slice(2).slice(-8)
    this.messages = [...prefix, ...recent]
    pruneOldImages(this.messages, 2)
  }
}
