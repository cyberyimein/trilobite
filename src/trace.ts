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
  private usd = 0
  private frames = 0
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
  async infer<T extends Stats>(request: () => Promise<T>) {
    const start = this.elapsed()
    this.event('inference_start')
    try {
      const result = await request()
      const { usage, ttftMs, totalMs } = result
      this.promptTokens += usage?.prompt_tokens ?? 0
      this.completionTokens += usage?.completion_tokens ?? 0
      this.usd += usage?.cost ?? 0
      this.event('usage', { usage, ttftMs, totalMs })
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
      usd: this.usd,
    }
  }
}
