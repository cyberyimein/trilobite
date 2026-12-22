import { appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import type { Stats } from './llm.ts'
import type { Action } from './opcode.ts'
import type { DesktopEnv, Frame } from './env.ts'

export class Trace {
  private start = performance.now()
  private firstFrame?: number
  private firstAction?: number
  private inference: number[][] = []
  private execution: number[][] = []
  private valid = 0
  private invalid = 0
  private promptTokens = 0
  private completionTokens = 0
  private reasoningTokens = 0
  private cachedTokens = 0
  private usd = 0
  private frames = 0
  private zooms = 0
  private inspects = 0
  private verifyIntercepts = 0
  private stuckWarnings = 0
  private loopDetections = 0
  private duplicateTurnAborts = 0
  private batchesMerged = 0
  readonly id?: string
  readonly dir?: string
  constructor(
    mode?: string,
    task = '',
    private onEvent?: (record: Record<string, unknown>) => void,
  ) {
    if (mode) {
      this.id =
        new Date().toISOString().replaceAll(':', '-') +
        '_' +
        mode +
        '_' +
        task.replace(/[^\p{L}\p{N}_-]/gu, '_').slice(0, 50)
      this.dir = 'runs/' + this.id
      mkdirSync(this.dir + '/frames', { recursive: true })
      this.event('start', { task, mode })
    }
  }
  elapsed() {
    return performance.now() - this.start
  }
  event(event: string, data: object = {}) {
    const t = this.elapsed()
    if (this.dir)
      appendFileSync(this.dir + '/trace.jsonl', JSON.stringify({ t, event, ...data }) + '\n')
    this.onEvent?.({ runId: this.id, t, event, ...data })
  }
  frame(frame: Frame, text: string) {
    this.frames++
    if (this.dir) writeFileSync(this.dir + '/frames/' + this.frames + '.jpg', frame.jpeg)
    this.firstFrame ??= this.elapsed()
    this.event('frame', { id: this.frames, text })
  }
  validation(ok: boolean, detail: unknown) {
    if (ok) this.valid++
    else this.invalid++
    this.event('validation', { ok, detail })
  }
  memory(recap: string[], plan: string[], facts: string[] = []) {
    if (!recap.length && !plan.length && !facts.length) return
    this.event('memory', { recap, plan, ...(facts.length && { facts }) })
  }
  guard(
    kind: 'verify_done' | 'stuck' | 'loop' | 'duplicate_turn' | 'policy_retry' | 'zoom' | 'inspect' | 'poll_retry',
    detail: string,
  ) {
    if (kind === 'zoom') this.zooms++
    else if (kind === 'inspect') this.inspects++
    else if (kind === 'verify_done') this.verifyIntercepts++
    else if (kind === 'stuck') this.stuckWarnings++
    else if (kind === 'loop') this.loopDetections++
    else if (kind === 'duplicate_turn') this.duplicateTurnAborts++
    this.event('guard', { kind, detail })
  }
  async infer<T extends Stats>(request: () => Promise<T>) {
    const start = this.elapsed()
    this.event('inference_start')
    try {
      const result = await request()
      const { usage, provider, ttftMs, totalMs } = result
      this.promptTokens += usage?.prompt_tokens ?? 0
      this.completionTokens += usage?.completion_tokens ?? 0
      this.reasoningTokens +=
        usage?.completion_tokens_details?.reasoning_tokens ?? usage?.reasoning_tokens ?? 0
      this.cachedTokens += usage?.prompt_tokens_details?.cached_tokens ?? 0
      this.usd += usage?.cost ?? 0
      this.event('usage', { usage, ...(provider && { provider }), ttftMs, totalMs })
      return result
    } finally {
      this.inference.push([start, this.elapsed()])
      this.event('inference_end')
    }
  }
  async execute(env: DesktopEnv, action: Action, signal: AbortSignal) {
    signal.throwIfAborted()
    const start = this.elapsed()
    this.firstAction ??= start
    this.event('action_start', { action })
    try {
      await env.executeAction(action, signal)
    } catch (error) {
      this.event('action_error', { error: String(error) })
      throw error
    } finally {
      this.execution.push([start, this.elapsed()])
      this.event('action_end', { action })
    }
  }
  async executeBatch(env: DesktopEnv, actions: Action[], signal: AbortSignal) {
    if (actions.length <= 1 || !env.executeBatch) {
      for (const a of actions) await this.execute(env, a, signal)
      return
    }
    signal.throwIfAborted()
    const start = this.elapsed()
    this.firstAction ??= start
    this.batchesMerged++
    this.event('action_start', { action: { op: 'batch', actions } })
    try {
      await env.executeBatch(actions, signal)
    } catch (error) {
      this.event('action_error', { error: String(error) })
      throw error
    } finally {
      this.execution.push([start, this.elapsed()])
      this.event('action_end', { action: { op: 'batch', count: actions.length } })
    }
  }
  summary() {
    let overlap = 0,
      total = 0
    for (const [a, b] of this.execution) {
      total += b - a
      for (const [x, y] of this.inference) overlap += Math.max(0, Math.min(b, y) - Math.max(a, x))
    }
    return {
      wallMs: this.elapsed(),
      ttfaMs: this.firstAction === undefined ? null : this.firstAction - (this.firstFrame ?? 0),
      overlapRatio: total ? overlap / total : 0,
      validActionRate: this.valid / (this.valid + this.invalid || 1),
      frames: this.frames,
      promptTokens: this.promptTokens,
      completionTokens: this.completionTokens,
      reasoningTokens: this.reasoningTokens,
      cachedTokens: this.cachedTokens,
      usd: this.usd,
      zooms: this.zooms,
      inspects: this.inspects,
      verifyIntercepts: this.verifyIntercepts,
      stuckWarnings: this.stuckWarnings,
      loopDetections: this.loopDetections,
      duplicateTurnAborts: this.duplicateTurnAborts,
      batchesMerged: this.batchesMerged,
    }
  }
}
