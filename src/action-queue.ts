import { format, type Action } from './opcode.ts'
type Entry = {
  action: Action
  id: number
  state: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED' | 'CANCELLED'
  detail?: string
}
export class ActionQueue {
  private entries: Entry[] = []
  private rejected: string[] = []
  private next = 1
  private running?: Promise<void>
  constructor(
    private execute: (a: Action) => Promise<void>,
    private settled = () => {},
  ) {}
  enqueue(action: Action) {
    this.entries.push({ action, id: this.next++, state: 'QUEUED' })
    this.running ??= this.consume()
  }
  reject(reason: string) {
    this.rejected.push(reason)
  }
  private async run(action: Action) {
    await this.execute(action)
  }
  private async consume() {
    for (;;) {
      const entry = this.entries.find((e) => e.state === 'QUEUED')
      if (!entry) break
      entry.state = 'RUNNING'
      const start = performance.now()
      try {
        await this.run(entry.action)
        entry.state = 'COMPLETED'
        entry.detail = 'ok, ' + Math.round(performance.now() - start) + 'ms'
      } catch (error) {
        entry.state = 'FAILED'
        entry.detail = 'FAILED ' + String(error)
      }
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
