import sharp from 'sharp'
import { setTimeout as sleep } from 'node:timers/promises'
import type { DesktopEnv, Frame } from './env.ts'

export function grayscale(jpeg: Buffer) {
  return sharp(jpeg).resize(160, 90, { fit: 'fill' }).greyscale().raw().toBuffer()
}
export function diff(a: Buffer, b: Buffer) {
  const tiles = new Set<number>()
  let count = 0
  for (let i = 0; i < 14400; i++) {
    const x = i % 160,
      y = Math.floor(i / 160)
    if (x >= 140 && (y < 4 || y >= 86)) continue
    if (Math.abs(a[i] - b[i]) < 24) continue
    count++
    tiles.add(Math.floor(y / 10) * 16 + Math.floor(x / 10))
  }
  const ratio = count / 14400
  return { ratio, changed: ratio >= 0.003 || tiles.size >= 2 }
}
export class ScreenWatcher {
  private baseline?: Buffer
  private previous?: Buffer
  private last = 0
  private since?: number
  private stable = 0
  private empty?: number
  sent(gray: Buffer, time: number) {
    this.baseline = this.previous = gray
    this.last = time
    this.since = this.empty = undefined
  }
  settle(time: number) {
    this.empty = time
  }
  busy() {
    this.empty = undefined
  }
  observe(gray: Buffer, time: number) {
    if (!this.baseline) return { reason: 'initial', ratio: 0 }
    const { ratio, changed } = diff(this.baseline, gray)
    if (!changed) this.since = undefined
    else {
      if (this.since === undefined || diff(this.previous!, gray).changed) this.stable = time
      this.since ??= time
    }
    this.previous = gray
    let reason: string | undefined
    if (this.empty !== undefined && time - this.empty >= 300) reason = 'settled'
    else if (time - this.last >= 5000) reason = 'heartbeat'
    else if (
      this.since !== undefined &&
      time - this.last >= 600 &&
      (time - this.stable >= 200 || time - this.since >= 800)
    )
      reason = 'stable'
    return { ratio, reason }
  }
  async poll(
    env: DesktopEnv,
    signal: AbortSignal,
    visit: (frame: Frame, gray: Buffer, state: ReturnType<ScreenWatcher['observe']>) => void,
  ) {
    while (!signal.aborted) {
      const start = performance.now()
      const frame = await env.captureScreenshot(signal)
      const gray = await grayscale(frame.jpeg)
      if (signal.aborted) return
      visit(frame, gray, this.observe(gray, performance.now()))
      await sleep(Math.max(0, 250 - performance.now() + start), undefined, { signal })
    }
  }
}
