import sharp from 'sharp'
import { setTimeout as sleep } from 'node:timers/promises'
import { config } from './config.ts'
import type { Action } from './opcode.ts'

export type Frame = { jpeg: Buffer; cursor: string }
export interface DesktopEnv {
  captureScreenshot(signal?: AbortSignal): Promise<Frame>
  executeAction(action: Action, signal?: AbortSignal): Promise<void>
  evaluate(signal?: AbortSignal): Promise<unknown>
}
function pixel(n: number, size: number) {
  return Math.min(size - 1, Math.round((n * size) / 1000))
}
async function frame(raw: Buffer, w: number, h: number, x: number, y: number) {
  const width = Math.min(w, config.width),
    height = Math.max(1, Math.round((h * width) / w))
  const cx = Math.round((x * width) / w),
    cy = Math.round((y * height) / h)
  const svg =
    '<svg xmlns="http://www.w3.org/2000/svg" width="' +
    width +
    '" height="' +
    height +
    '">' +
    ['white', 'red']
      .map(
        (color, i) =>
          '<path d="M ' +
          (cx - 12) +
          ' ' +
          cy +
          ' h24 M ' +
          cx +
          ' ' +
          (cy - 12) +
          ' v24" stroke="' +
          color +
          '" stroke-width="' +
          (i ? 3 : 5) +
          '"/>',
      )
      .join('') +
    '</svg>'
  const jpeg = await sharp(raw)
    .resize(width, height)
    .composite([{ input: Buffer.from(svg) }])
    .jpeg({ quality: 80 })
    .toBuffer()
  return { jpeg, cursor: Math.round((x * 1000) / w) + ',' + Math.round((y * 1000) / h) }
}
class HttpError extends Error {
  constructor(path: string, readonly status: number, body: string) {
    super(path + ' ' + status + ' ' + body)
  }
}

export class OSWorldEnv implements DesktopEnv {
  private w = 0
  private h = 0
  constructor(private url = config.url) {}
  private async request(path: string, signal?: AbortSignal, body?: object) {
    const res = await fetch(this.url + path, {
      signal,
      ...(body && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    })
    if (!res.ok) throw new HttpError(path, res.status, await res.text())
    return res
  }
  async captureScreenshot(signal?: AbortSignal) {
    const [image, pos] = await Promise.all([
      this.request('/screenshot', signal).then((r) => r.arrayBuffer()),
      this.request('/cursor_position', signal).then((r) => r.json()),
    ])
    const raw = Buffer.from(image)
    const { width, height } = await sharp(raw).metadata()
    this.w = width
    this.h = height
    const cursor = pos.position ?? pos
    const [x, y] = Array.isArray(cursor) ? cursor : [cursor.x, cursor.y]
    if (!Number.isFinite(x) || !Number.isFinite(y)) throw Error('Invalid cursor position')
    return frame(raw, width, height, x, y)
  }
  async executeAction(a: Action, signal?: AbortSignal) {
    if (a.op === 'wait') return sleep(a.ms, undefined, { signal })
    if (!this.w) await this.captureScreenshot(signal)
    const coords = (p: { x: number; y: number }) => pixel(p.x, this.w) + ',' + pixel(p.y, this.h)
    const json = JSON.stringify
    let code: string
    switch (a.op) {
      case 'move':
        code = 'p.moveTo(' + coords(a) + ')'
        break
      case 'click': {
        const args = []
        if ('x' in a) args.push(coords(a))
        if ('button' in a) args.push('button=' + json(a.button))
        code = 'p.click(' + args.join(',') + ')'
        break
      }
      case 'double_click':
      case 'right_click':
        code = 'p.' + (a.op === 'double_click' ? 'doubleClick' : 'rightClick') + '(' + coords(a) + ')'
        break
      case 'down':
      case 'up':
        code = 'p.' + (a.op === 'down' ? 'mouseDown' : 'mouseUp') + '(button=' + json(a.button) + ')'
        break
      case 'drag':
        code = 'p.moveTo(' + coords(a) + ');p.dragTo(' + coords(a.to) + ',duration=0.4)'
        break
      case 'type':
        code = 'p.write(' + json(a.text) + ')'
        break
      case 'key':
        code = 'p.press(' + json(a.keys[0]) + ')'
        break
      case 'hotkey':
        code = 'p.hotkey(*' + json(a.keys) + ')'
        break
      case 'scroll':
        code = 'p.hscroll(' + a.dx + ');p.scroll(' + a.dy + ')'
        break
    }
    const result = await (
      await this.request('/execute', signal, {
        command: ['python3', '-c', 'import pyautogui as p;p.FAILSAFE=False;' + code],
        shell: false,
      })
    ).json()
    if (result.returncode || result.status === 'error' || result.error)
      throw Error(result.error || result.message || 'execution failed')
  }
  async evaluate(signal?: AbortSignal) {
    try {
      return (await this.request('/evaluate', signal, {})).json()
    } catch (error) {
      if (error instanceof HttpError && (error.status === 404 || error.status === 405))
        return { score: null, note: 'external evaluator required' }
      throw error
    }
  }
}
export class MockDesktopEnv implements DesktopEnv {
  actions: Action[] = []
  private cursor = { x: 500, y: 500 }
  async captureScreenshot() {
    const raw = await sharp({ create: { width: 800, height: 450, channels: 3, background: '#eef' } })
      .png()
      .toBuffer()
    return frame(raw, 800, 450, pixel(this.cursor.x, 800), pixel(this.cursor.y, 450))
  }
  async executeAction(a: Action, signal?: AbortSignal) {
    this.actions.push(a)
    await sleep(a.op === 'wait' ? a.ms : 15, undefined, { signal })
    if ('x' in a) this.cursor = a.op === 'drag' ? a.to : a
  }
  async evaluate() {
    return { score: Number(this.actions.length > 0) }
  }
}
