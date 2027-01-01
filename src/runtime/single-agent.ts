import { config } from '../config/config.ts'
import type {
  ActionReceipt,
  EvaluateResult,
  ResetResponse,
  RobotAction,
  TelemetryFrame,
} from '../contracts/robot-types.ts'
import type { Call, ChatOptions, Message, Model } from '../models/llm.ts'
import type { Trace } from '../observability/trace.ts'
import type { RobotEnv } from '../transport/robot-env.ts'

export type SingleAgentObservationState = Readonly<{
  terminated: boolean
  truncated: boolean
  step: number
  maxSteps: number
  remainingSteps: number
}>

export type SingleAgentToolParseResult =
  | { ok: true; action: Pick<RobotAction, 'op' | 'args'> }
  | { ok: false; code: string; message: string }

export interface SingleAgentAdapter {
  readonly id: string
  readonly tools: readonly object[]
  readonly chatOptions?: ChatOptions
  buildSystemPrompt(): string
  buildInitialUserMessage(reset: ResetResponse, frame: TelemetryFrame): Message
  buildObservationUserMessage(frame: TelemetryFrame): Message
  buildToolResultContent(receipt: ActionReceipt, frame: TelemetryFrame): string
  parseToolCall(call: Call): SingleAgentToolParseResult
  extractState(frame: TelemetryFrame, reset: ResetResponse): SingleAgentObservationState
  describeFrame(frame: TelemetryFrame): string
}

export type SingleAgentOptions = {
  env: RobotEnv
  model: Pick<Model, 'chat'>
  adapter: SingleAgentAdapter
  trace?: Trace
  timeoutMs?: number
  keepRecentImageTurns?: number
  maxConsecutiveInvalidRetries?: number
  evaluationTimeoutMs?: number
}

export type SingleAgentResult = {
  status: 'done' | 'failed'
  reason: string
  episodeId?: string
  steps: number
  maxSteps: number
  toolCalls: number
  localRejects: number
  envValidActions: number
  envInvalidActions: number
  actualModel?: string
  provider?: string
  evaluation?: EvaluateResult
}

/**
 * Keep all text messages intact while pruning image_url parts from user turns older than
 * the most recent `keepUserTurns` image-bearing user messages.
 */
export function pruneImagesByRecentUserTurns(messages: Message[], keepUserTurns = 2): number {
  const imageTurnIndices: number[] = []
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]
    if (m.role === 'user' && Array.isArray(m.content) && m.content.some((p) => p.type === 'image_url')) {
      imageTurnIndices.push(i)
    }
  }
  const keepSet = new Set(imageTurnIndices.slice(-Math.max(0, keepUserTurns)))
  let activeImages = 0
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]
    if (m.role !== 'user' || !Array.isArray(m.content)) continue
    if (keepSet.has(i)) {
      activeImages += m.content.filter((p) => p.type === 'image_url').length
    } else {
      m.content = m.content.map((p) => (p.type === 'image_url' ? { type: 'text', text: '[image omitted]' } : p))
    }
  }
  return activeImages
}

function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false
  const name = (err as { name?: unknown }).name
  return name === 'AbortError' || name === 'TimeoutError'
}

function isUncertainOutcomeError(err: unknown): boolean {
  return Boolean(err && typeof err === 'object' && (err as { code?: unknown }).code === 'STEP_OUTCOME_UNKNOWN')
}

export class SingleAgent {
  private readonly env: RobotEnv
  private readonly model: Pick<Model, 'chat'>
  private readonly adapter: SingleAgentAdapter
  private readonly trace?: Trace
  private readonly timeoutMs: number
  private readonly keepRecentImageTurns: number
  private readonly maxConsecutiveInvalidRetries: number
  private readonly evaluationTimeoutMs: number

  constructor(options: SingleAgentOptions) {
    this.env = options.env
    this.model = options.model
    this.adapter = options.adapter
    this.trace = options.trace
    this.timeoutMs = options.timeoutMs ?? config.timeout
    this.keepRecentImageTurns = options.keepRecentImageTurns ?? 2
    this.maxConsecutiveInvalidRetries = options.maxConsecutiveInvalidRetries ?? 2
    this.evaluationTimeoutMs = options.evaluationTimeoutMs ?? 30_000
  }

  private recordFrame(frame: TelemetryFrame): void {
    if (!this.trace || !frame.mosaicJpegB64) return
    const jpeg = Buffer.from(frame.mosaicJpegB64, 'base64')
    this.trace.frame({ jpeg }, this.adapter.describeFrame(frame))
  }

  async run(_taskPrompt = '', environmentTask?: string, seed?: number): Promise<SingleAgentResult> {
    const controller = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      controller.abort(new Error('run_timeout'))
    }, this.timeoutMs)

    let episodeId: string | undefined
    let toolCalls = 0
    let localRejects = 0
    let envValidActions = 0
    let envInvalidActions = 0
    let actualModel: string | undefined
    let provider: string | undefined
    let actionSeq = 0
    let consecutiveInvalidTurns = 0
    let status: 'done' | 'failed' = 'done'
    let reason = 'completed'
    let skipEvaluate = false
    let latestState: SingleAgentObservationState = {
      terminated: false,
      truncated: false,
      step: 0,
      maxSteps: 15,
      remainingSteps: 15,
    }

    try {
      const reset = await this.env.reset(environmentTask, controller.signal, seed)
      episodeId = reset.episodeId
      const initialFrame = this.env.latestTelemetry
      if (!initialFrame) {
        throw new Error('Environment did not emit an initial telemetry frame after reset.')
      }
      let latestFrame: TelemetryFrame = initialFrame
      latestState = this.adapter.extractState(initialFrame, reset)
      this.recordFrame(initialFrame)
      this.trace?.event('single_agent_start', {
        adapter: this.adapter.id,
        episodeId,
        maxSteps: latestState.maxSteps,
      })

      const messages: Message[] = [
        { role: 'system', content: this.adapter.buildSystemPrompt() },
        this.adapter.buildInitialUserMessage(reset, initialFrame),
      ]

      while (!latestState.terminated && !latestState.truncated && latestState.remainingSteps > 0) {
        if (timedOut || controller.signal.aborted) {
          status = 'failed'
          reason = 'run_timeout'
          break
        }

        const activeImages = pruneImagesByRecentUserTurns(messages, this.keepRecentImageTurns)

        let reply: Awaited<ReturnType<Model['chat']>>
        try {
          if (this.trace) {
            reply = await this.trace.inferLayer(
              'brain',
              () =>
                this.model.chat(
                  messages,
                  [...this.adapter.tools],
                  controller.signal,
                  this.adapter.chatOptions,
                ),
              { images: activeImages },
            )
          } else {
            reply = await this.model.chat(
              messages,
              [...this.adapter.tools],
              controller.signal,
              this.adapter.chatOptions,
            )
          }
        } catch (err) {
          if (timedOut || controller.signal.aborted || isAbortError(err)) {
            status = 'failed'
            reason = 'run_timeout'
            break
          }
          throw err
        }

        if (reply.model) actualModel = reply.model
        if (reply.provider) provider = reply.provider

        const calls = Array.isArray(reply.tool_calls) ? reply.tool_calls : []

        // 1. Missing native tool_calls (NEVER parse JSON from assistant text content)
        if (calls.length === 0) {
          localRejects++
          consecutiveInvalidTurns++
          this.trace?.event('single_agent_local_reject', {
            code: 'MISSING_TOOL_CALL',
            consecutiveInvalidTurns,
            step: latestState.step,
          })
          messages.push({ role: 'assistant', content: reply.content ?? '' })
          if (consecutiveInvalidTurns > this.maxConsecutiveInvalidRetries) {
            status = 'failed'
            reason = 'tool_error'
            break
          }
          messages.push({
            role: 'user',
            content:
              'Invalid response: you MUST call the native function tool `eb_act` once per turn (do not output JSON in plain text). ' +
              `Retry with exactly one valid tool call. Remaining steps: ${latestState.remainingSteps}.`,
          })
          continue
        }

        // 2. Multiple tool calls in a single turn -> reject entire turn and respond to every tool_call_id
        if (calls.length > 1) {
          localRejects++
          consecutiveInvalidTurns++
          this.trace?.event('single_agent_local_reject', {
            code: 'MULTIPLE_TOOL_CALLS',
            count: calls.length,
            consecutiveInvalidTurns,
            step: latestState.step,
          })
          messages.push({
            role: 'assistant',
            content: reply.content ?? null,
            tool_calls: calls,
          })
          for (const call of calls) {
            messages.push({
              role: 'tool',
              tool_call_id: call.id,
              content: JSON.stringify({
                ok: false,
                rejectedLocally: true,
                code: 'MULTIPLE_TOOL_CALLS',
                message: `Expected exactly 1 tool call per turn, received ${calls.length}. Entire turn rejected; no environment step consumed. Call eb_act once.`,
                remainingSteps: latestState.remainingSteps,
              }),
            })
          }
          if (consecutiveInvalidTurns > this.maxConsecutiveInvalidRetries) {
            status = 'failed'
            reason = 'tool_error'
            break
          }
          continue
        }

        // 3. Single tool call -> strict validation via adapter (no auto-fix, no defaults)
        const call = calls[0]
        const parsed = this.adapter.parseToolCall(call)
        if (!parsed.ok) {
          localRejects++
          consecutiveInvalidTurns++
          this.trace?.event('single_agent_local_reject', {
            code: parsed.code,
            message: parsed.message,
            toolName: call.function?.name,
            consecutiveInvalidTurns,
            step: latestState.step,
          })
          messages.push({
            role: 'assistant',
            content: reply.content ?? null,
            tool_calls: [call],
          })
          messages.push({
            role: 'tool',
            tool_call_id: call.id,
            content: JSON.stringify({
              ok: false,
              rejectedLocally: true,
              code: parsed.code,
              message: `${parsed.message} No environment step was consumed. Fix the arguments and call eb_act once.`,
              remainingSteps: latestState.remainingSteps,
            }),
          })
          if (consecutiveInvalidTurns > this.maxConsecutiveInvalidRetries) {
            status = 'failed'
            reason = 'tool_error'
            break
          }
          continue
        }

        // 4. Valid tool call -> submit single action to environment
        consecutiveInvalidTurns = 0
        toolCalls++
        actionSeq++
        const robotAction: RobotAction = {
          type: 'opcode',
          episodeId: episodeId!,
          epoch: 0,
          goalId: 'single',
          batchId: `single-${actionSeq}`,
          id: actionSeq,
          observationId: latestFrame.observationId,
          validForMs: this.timeoutMs,
          op: parsed.action.op,
          args: parsed.action.args,
          dependsOn: [],
        }

        let submitRes: Awaited<ReturnType<RobotEnv['submitOpcode']>>
        try {
          submitRes = await this.env.submitOpcode(robotAction)
        } catch (err) {
          if (isUncertainOutcomeError(err)) {
            status = 'failed'
            reason = 'step_outcome_unknown'
            skipEvaluate = true
            this.trace?.event('single_agent_uncertain_outcome', {
              actionId: actionSeq,
              error: err instanceof Error ? err.message : String(err),
            })
            break
          }
          throw err
        }

        const { receipt, telemetry } = submitRes
        latestFrame = telemetry
        const actionAccepted = receipt.status === 'COMPLETED'
        if (actionAccepted) envValidActions++
        else envInvalidActions++

        latestState = this.adapter.extractState(telemetry, reset)
        this.recordFrame(telemetry)
        this.trace?.event('single_agent_action', {
          actionId: actionSeq,
          step: latestState.step,
          accepted: actionAccepted,
          status: receipt.status,
          note: receipt.note,
          terminated: latestState.terminated,
          truncated: latestState.truncated,
        })

        messages.push({
          role: 'assistant',
          content: reply.content ?? null,
          tool_calls: [call],
        })
        messages.push({
          role: 'tool',
          tool_call_id: call.id,
          content: this.adapter.buildToolResultContent(receipt, telemetry),
        })

        if (latestState.terminated || latestState.truncated || latestState.remainingSteps <= 0) {
          reason = latestState.terminated
            ? 'env_terminated'
            : latestState.truncated || latestState.remainingSteps <= 0
              ? 'budget_exhausted'
              : 'completed'
          break
        }

        messages.push(this.adapter.buildObservationUserMessage(telemetry))
      }
    } catch (err) {
      if (timedOut || controller.signal.aborted || isAbortError(err)) {
        status = 'failed'
        reason = 'run_timeout'
      } else {
        clearTimeout(timer)
        throw err
      }
    } finally {
      clearTimeout(timer)
    }

    let evaluation: EvaluateResult | undefined
    if (episodeId && !skipEvaluate) {
      const evalController = new AbortController()
      const evalTimer = setTimeout(() => evalController.abort(new Error('evaluation_timeout')), this.evaluationTimeoutMs)
      try {
        evaluation = await this.env.evaluate(evalController.signal)
      } catch (err) {
        this.trace?.event('single_agent_evaluate_error', {
          error: err instanceof Error ? err.message : String(err),
        })
      } finally {
        clearTimeout(evalTimer)
      }
    }

    if (evaluation) {
      if (evaluation.success) {
        status = 'done'
        reason = evaluation.terminationReason || 'task_success'
      } else if (status === 'done') {
        status = 'failed'
        reason = evaluation.terminationReason || reason || 'task_failed'
      }
    }

    this.trace?.event('robot_outcome', {
      success: evaluation?.success === true,
      terminationReason: reason,
    })

    return {
      status,
      reason,
      ...(episodeId && { episodeId }),
      steps: latestState.step,
      maxSteps: latestState.maxSteps,
      toolCalls,
      localRejects,
      envValidActions,
      envInvalidActions,
      ...(actualModel && { actualModel }),
      ...(provider && { provider }),
      ...(evaluation && { evaluation }),
    }
  }
}
