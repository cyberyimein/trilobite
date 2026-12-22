import sharp from 'sharp'
import { setTimeout as sleep } from 'node:timers/promises'
import type { DesktopEnv, Frame } from './env.ts'

export function grayscale(image: Buffer) {
  return sharp(image).resize(160, 90, { fit: 'fill' }).greyscale().raw().toBuffer()
}
export function diff(
  a: Buffer,
  b: Buffer,
  roi?: { x: number; y: number; width?: number; height?: number },
) {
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
  let roiRatio = 0
  if (roi) {
    const rw = roi.width ?? 1280
    const rh = roi.height ?? 720
    const cx = Math.round((roi.x * 160) / rw)
    const cy = Math.round((roi.y * 90) / rh)
    const x0 = Math.max(0, cx - 12)
    const x1 = Math.min(159, cx + 12)
    const y0 = Math.max(0, cy - 10)
    const y1 = Math.min(89, cy + 10)
    let roiCount = 0,
      roiTotal = 0
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        roiTotal++
        if (Math.abs(a[y * 160 + x] - b[y * 160 + x]) >= 20) roiCount++
      }
    }
    roiRatio = roiTotal ? roiCount / roiTotal : 0
  }
  return { ratio, roiRatio, changed: ratio >= 0.003 || tiles.size >= 2 || roiRatio >= 0.015 }
}
export class ScreenWatcher {
  private baseline?: Buffer
  private previous?: Buffer
  private last = 0
  private since?: number
  private stable = 0
  private empty?: number
  private focus?: { x: number; y: number; width?: number; height?: number }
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
  setFocus(point?: { x: number; y: number; width?: number; height?: number }) {
    this.focus = point
  }
  observe(gray: Buffer, time: number) {
    if (!this.baseline) return { reason: 'initial', ratio: 0, roiRatio: 0 }
    const { ratio, roiRatio, changed } = diff(this.baseline, gray, this.focus)
    if (!changed) this.since = undefined
    else {
      if (this.since === undefined || diff(this.previous!, gray, this.focus).changed) this.stable = time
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
    return { ratio, roiRatio, reason }
  }
  async poll(
    env: DesktopEnv,
    signal: AbortSignal,
    visit: (frame: Frame, gray: Buffer, state: ReturnType<ScreenWatcher['observe']>) => void,
    onPollError?: (error: unknown, consecutive: number) => void,
  ) {
    let failures = 0
    while (!signal.aborted) {
      const start = performance.now()
      try {
        const frame = await env.captureScreenshot(signal)
        const gray = await grayscale(frame.raw ?? frame.jpeg)
        failures = 0
        if (signal.aborted) return
        visit(frame, gray, this.observe(gray, performance.now()))
      } catch (err) {
        if (signal.aborted) return
        failures++
        onPollError?.(err, failures)
        if (failures >= 5) throw err
        await sleep(Math.min(1500, 200 * failures), undefined, { signal })
        continue
      }
      await sleep(Math.max(0, 250 - performance.now() + start), undefined, { signal })
    }
  }
}
