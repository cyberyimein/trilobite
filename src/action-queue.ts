import { actionPoint, format, type Action } from './opcode.ts'
type Entry = {
  action: Action
  id: number
  state: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED'
  detail?: string
}
function isBatchable(a: Action) {
  return a.op !== 'wait' && a.op !== 'zoom' && a.op !== 'inspect'
}
export class ActionQueue {
  private entries: Entry[] = []
  private rejected: string[] = []
  private next = 1
  private running?: Promise<void>
  private _lastActiveAt = 0
  private _runningPassive = false
  private _lastPoint?: { x: number; y: number }
  constructor(
    private execute: (a: Action) => Promise<void>,
    private settled = () => {},
    private executeBatch?: (actions: Action[]) => Promise<void>,
    private onActionStart?: (action: Action) => void,
  ) {}
  enqueue(action: Action) {
    this.entries.push({ action, id: this.next++, state: 'QUEUED' })
    this.running ??= this.consume()
  }
  reject(reason: string) {
    this.rejected.push(reason)
  }
  get lastActiveAt() {
    return this._lastActiveAt
  }
  get runningPassive() {
    return this._runningPassive
  }
  get lastPoint() {
    return this._lastPoint
  }
  private cancelAfterFailure(failedId: number) {
    for (const e of this.entries) {
      if (e.state === 'QUEUED') {
        e.state = 'CANCELLED'
        e.detail = 'CANCELLED after #' + failedId + ' failed'
      }
    }
  }
  private async consume() {
    for (;;) {
      const idx = this.entries.findIndex((e) => e.state === 'QUEUED')
      if (idx < 0) break
      const first = this.entries[idx]
      const batch: Entry[] = [first]
      if (this.executeBatch && isBatchable(first.action)) {
        for (let i = idx + 1; i < this.entries.length; i++) {
          const e = this.entries[i]
          if (e.state !== 'QUEUED' || !isBatchable(e.action)) break
          batch.push(e)
        }
      }
      for (const e of batch) {
        e.state = 'RUNNING'
        const pt = actionPoint(e.action)
        if (pt) this._lastPoint = pt
        this.onActionStart?.(e.action)
      }
      this._runningPassive = batch.length === 1 && batch[0].action.op === 'wait'
      if (!this._runningPassive) this._lastActiveAt = performance.now()
      const start = performance.now()
      try {
        if (batch.length > 1 && this.executeBatch) {
          await this.executeBatch(batch.map((e) => e.action))
        } else {
          await this.execute(first.action)
        }
        const ms = Math.round(performance.now() - start)
        for (const e of batch) {
          e.state = 'COMPLETED'
          e.detail = (batch.length > 1 ? 'ok, batched ' : 'ok, ') + ms + 'ms'
        }
        if (!this._runningPassive) this._lastActiveAt = performance.now()
      } catch (error) {
        for (const e of batch) {
          e.state = 'FAILED'
          e.detail = 'FAILED ' + String(error)
        }
        this.cancelAfterFailure(batch[batch.length - 1].id)
      }
      this._runningPassive = false
    }
    this.running = undefined
    this.settled()
  }
  get busy() {
    return !!this.running
  }
  async idle() {
    await this.running
  }
  cancelQueued() {
    for (const e of this.entries) if (e.state === 'QUEUED') e.state = 'CANCELLED'
  }
  drainReport() {
    const completed: string[] = [],
      pending: string[] = [],
      failed = this.rejected.splice(0)
    this.entries = this.entries.filter((e) => {
      const line = '#' + e.id + ' ' + format(e.action) + ' (' + (e.detail ?? e.state) + ')'
      const active = e.state === 'RUNNING' || e.state === 'QUEUED'
      if (active) pending.push(line)
      else if (e.state === 'COMPLETED') completed.push(line)
      else failed.push(line)
      return active
    })
    const section = (name: string, items: string[]) =>
      '[' + name + ']\n- ' + (items.join('\n- ') || 'none')
    return [
      section('COMPLETED_ACTIONS', completed),
      section('PENDING_ACTIONS', pending),
      section('REJECTED_OR_FAILED', failed),
    ].join('\n')
  }
}
