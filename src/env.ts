import sharp from 'sharp'
import { setTimeout as sleep } from 'node:timers/promises'
import { config } from './config.ts'
import { actionPoint, isClickAction, type Action } from './opcode.ts'

export type Frame = {
  jpeg: Buffer
  cursor: string
  width: number
  height: number
  raw?: Buffer
}
export interface DesktopEnv {
  captureScreenshot(signal?: AbortSignal): Promise<Frame>
  executeAction(action: Action, signal?: AbortSignal): Promise<void>
  executeBatch?(actions: Action[], signal?: AbortSignal): Promise<void>
  inspect?(command: string, signal?: AbortSignal): Promise<string>
  evaluate(signal?: AbortSignal): Promise<unknown>
}
function pixel(n: number, targetSize: number, sourceSize: number) {
  return Math.min(targetSize - 1, Math.max(0, Math.round((n * targetSize) / sourceSize)))
}
function pyKey(k: string) {
  return k === 'win' ? 'winleft' : k
}
function isDirectAscii(text: string) {
  return /^[\x20-\x7e]*$/.test(text)
}
function rulerSvg(width: number, height: number) {
  const parts: string[] = [
    `<rect x="0" y="0" width="${width}" height="15" fill="rgba(0,0,0,0.42)"/>`,
    `<rect x="0" y="15" width="24" height="${Math.max(0, height - 15)}" fill="rgba(0,0,0,0.42)"/>`,
  ]
  for (let x = 0; x <= width; x += 50) {
    const major = x % 100 === 0
    parts.push(`<line x1="${x}" y1="0" x2="${x}" y2="${major ? 8 : 4}" stroke="#facc15" stroke-width="1"/>`)
    if (major && x > 0 && x < width - 20) {
      parts.push(
        `<text x="${x}" y="13" fill="#fef08a" font-size="9" font-family="monospace" text-anchor="middle">${x}</text>`,
      )
    }
  }
  for (let y = 0; y <= height; y += 50) {
    const major = y % 100 === 0
    parts.push(`<line x1="0" y1="${y}" x2="${major ? 8 : 4}" y2="${y}" stroke="#facc15" stroke-width="1"/>`)
    if (major && y > 0 && y < height - 10) {
      parts.push(`<text x="2" y="${y + 3}" fill="#fef08a" font-size="9" font-family="monospace">${y}</text>`)
    }
  }
  return parts.join('')
}
function crosshairSvg(cx: number, cy: number) {
  return ['white', 'red']
    .map(
      (color, i) =>
        `<path d="M ${cx - 12} ${cy} h24 M ${cx} ${cy - 12} v24" stroke="${color}" stroke-width="${i ? 3 : 5}"/>`,
    )
    .join('')
}
async function buildFrame(
  raw: Buffer,
  w: number,
  h: number,
  x: number,
  y: number,
  lastClick?: { x: number; y: number },
  includeRaw = false,
): Promise<Frame> {
  const width = Math.min(w, config.width),
    height = Math.max(1, Math.round((h * width) / w))
  const cx = pixel(x, width, w),
    cy = pixel(y, height, h)
  const layers: string[] = []
  if (config.rulerOverlay) layers.push(rulerSvg(width, height))
  if (lastClick) {
    const lx = Math.min(width - 1, Math.max(0, Math.round(lastClick.x))),
      ly = Math.min(height - 1, Math.max(0, Math.round(lastClick.y)))
    layers.push(
      `<circle cx="${lx}" cy="${ly}" r="14" fill="none" stroke="black" stroke-width="4" opacity="0.6"/>`,
      `<circle cx="${lx}" cy="${ly}" r="14" fill="none" stroke="#22d3ee" stroke-width="2"/>`,
    )
  }
  layers.push(crosshairSvg(cx, cy))
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">${layers.join('')}</svg>`
  const jpeg = await sharp(raw)
    .resize(width, height)
    .composite([{ input: Buffer.from(svg) }])
    .jpeg({ quality: 80 })
    .toBuffer()
  return {
    jpeg,
    cursor: cx + ',' + cy,
    width,
    height,
    ...(includeRaw && { raw }),
  }
}

export async function renderZoomCrop(
  frame: Frame,
  x: number,
  y: number,
  radius = 150,
): Promise<{
  frame: Frame
  box: { x0: number; y0: number; x1: number; y1: number }
}> {
  const src = frame.raw ?? frame.jpeg
  const meta = await sharp(src).metadata()
  const rawW = meta.width ?? frame.width
  const rawH = meta.height ?? frame.height
  const fw = frame.width
  const fh = frame.height
  const x0 = Math.max(0, x - radius)
  const y0 = Math.max(0, y - radius)
  const x1 = Math.min(fw, x + radius)
  const y1 = Math.min(fh, y + radius)
  const left = Math.min(rawW - 2, pixel(x0, rawW, fw))
  const top = Math.min(rawH - 2, pixel(y0, rawH, fh))
  const right = Math.max(left + 2, pixel(x1, rawW, fw) + 1)
  const bottom = Math.max(top + 2, pixel(y1, rawH, fh) + 1)
  const cropW = Math.min(rawW - left, right - left)
  const cropH = Math.min(rawH - top, bottom - top)
  const outW = 640
  const outH = Math.max(120, Math.round((cropH * outW) / cropW))
  const spanX = Math.max(1, x1 - x0)
  const spanY = Math.max(1, y1 - y0)
  const step = Math.max(spanX, spanY) <= 320 ? 25 : 50
  const parts: string[] = []
  for (let gx = Math.ceil(x0 / step) * step; gx <= x1; gx += step) {
    const px = Math.round(((gx - x0) / spanX) * outW)
    parts.push(`<line x1="${px}" y1="0" x2="${px}" y2="${outH}" stroke="rgba(250,204,21,0.45)" stroke-width="1"/>`)
    parts.push(
      `<rect x="${Math.max(0, px - 16)}" y="0" width="32" height="13" fill="rgba(0,0,0,0.65)"/>`,
      `<text x="${px}" y="10" fill="#fef08a" font-size="9" font-family="monospace" text-anchor="middle">${gx}</text>`,
    )
  }
  for (let gy = Math.ceil(y0 / step) * step; gy <= y1; gy += step) {
    const py = Math.round(((gy - y0) / spanY) * outH)
    parts.push(`<line x1="0" y1="${py}" x2="${outW}" y2="${py}" stroke="rgba(250,204,21,0.45)" stroke-width="1"/>`)
    parts.push(
      `<rect x="0" y="${Math.max(0, py - 6)}" width="28" height="12" fill="rgba(0,0,0,0.65)"/>`,
      `<text x="2" y="${py + 3}" fill="#fef08a" font-size="9" font-family="monospace">${gy}</text>`,
    )
  }
  const [curX, curY] = frame.cursor.split(',').map(Number)
  if (Number.isFinite(curX) && Number.isFinite(curY) && curX >= x0 && curX <= x1 && curY >= y0 && curY <= y1) {
    const cx = Math.round(((curX - x0) / spanX) * outW)
    const cy = Math.round(((curY - y0) / spanY) * outH)
    parts.push(crosshairSvg(cx, cy))
  }
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${outW}" height="${outH}">${parts.join('')}</svg>`
  const jpeg = await sharp(src)
    .extract({ left, top, width: cropW, height: cropH })
    .resize(outW, outH)
    .composite([{ input: Buffer.from(svg) }])
    .jpeg({ quality: 88 })
    .toBuffer()
  return { frame: { jpeg, cursor: frame.cursor, width: fw, height: fh }, box: { x0, y0, x1, y1 } }
}

class HttpError extends Error {
  constructor(
    path: string,
    readonly status: number,
    body: string,
  ) {
    super(path + ' ' + status + ' ' + body)
  }
}

function clipboardSnippet(text: string, keys: string[]) {
  const json = JSON.stringify
  return [
    'import subprocess,time',
    `_t=${json(text)}`,
    'def _clip(s):',
    ' for cmd in (["xclip","-selection","clipboard"],["xsel","-b","-i"]):',
    '  try:',
    '   subprocess.run(cmd,input=s.encode("utf-8"),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=3,check=True)',
    '   return',
    '  except Exception:',
    '   pass',
    ' import tkinter as tk',
    ' r=tk.Tk();r.withdraw();r.clipboard_clear();r.clipboard_append(s);r.update();r.destroy()',
    '_clip(_t)',
    'time.sleep(0.05)',
    `p.hotkey(*${json(keys)},interval=0.05)`,
  ].join('\n')
}

export class OSWorldEnv implements DesktopEnv {
  private w = 0
  private h = 0
  private sw = 0
  private sh = 0
  private lastClick?: { x: number; y: number }
  constructor(private url = config.url) {}
  private async request(path: string, signal?: AbortSignal, body?: object) {
    const reqSignal = signal
      ? AbortSignal.any([signal, AbortSignal.timeout(15000)])
      : AbortSignal.timeout(15000)
    const res = await fetch(this.url + path, {
      signal: reqSignal,
      ...(body && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    })
    if (!res.ok) throw new HttpError(path, res.status, await res.text())
    return res
  }
  private actionCode(a: Action): string {
    const coords = (p: { x: number; y: number }) =>
      pixel(p.x, this.w, this.sw) + ',' + pixel(p.y, this.h, this.sh)
    const json = JSON.stringify
    switch (a.op) {
      case 'move':
        return 'p.moveTo(' + coords(a) + ')'
      case 'click': {
        const args = []
        if ('x' in a) args.push(coords(a))
        if ('button' in a) args.push('button=' + json(a.button))
        return 'p.click(' + args.join(',') + ')'
      }
      case 'double_click':
        return 'p.doubleClick(' + coords(a) + ')'
      case 'triple_click':
        return 'p.tripleClick(' + coords(a) + ')'
      case 'right_click':
        return 'p.rightClick(' + coords(a) + ')'
      case 'down':
      case 'up':
        return 'p.' + (a.op === 'down' ? 'mouseDown' : 'mouseUp') + '(button=' + json(a.button) + ')'
      case 'drag':
        return 'p.moveTo(' + coords(a) + ');p.dragTo(' + coords(a.to) + ',duration=0.4)'
      case 'type':
        return isDirectAscii(a.text)
          ? 'p.write(' + json(a.text) + ',interval=0.01)'
          : clipboardSnippet(a.text, ['ctrl', 'v'])
      case 'paste':
        return clipboardSnippet(a.text, ['ctrl', 'v'])
      case 'paste_terminal':
        return clipboardSnippet(a.text, ['ctrl', 'shift', 'v'])
      case 'key':
        return 'p.press(' + json(pyKey(a.keys[0])) + ')'
      case 'hotkey':
        return 'p.hotkey(*' + json(a.keys.map(pyKey)) + ',interval=0.05)'
      case 'key_down':
        return 'p.keyDown(' + json(pyKey(a.key)) + ')'
      case 'key_up':
        return 'p.keyUp(' + json(pyKey(a.key)) + ')'
      case 'scroll': {
        const move = a.x !== undefined && a.y !== undefined ? `p.moveTo(${coords({ x: a.x, y: a.y })});` : ''
        const parts: string[] = []
        if (a.dx !== 0) parts.push('p.hscroll(' + a.dx + ')')
        if (a.dy !== 0 || parts.length === 0) parts.push('p.scroll(' + a.dy + ')')
        return move + parts.join(';')
      }
      case 'wait':
        return 'import time;time.sleep(' + a.ms / 1000 + ')'
      case 'zoom':
      case 'inspect':
        return 'pass'
    }
  }
  private trackLastClick(a: Action) {
    if (isClickAction(a)) {
      const pt = actionPoint(a)
      if (pt) this.lastClick = pt
    }
  }
  async captureScreenshot(signal?: AbortSignal) {
    let lastError: unknown
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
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
        const out = await buildFrame(raw, width, height, x, y, this.lastClick, true)
        this.sw = out.width
        this.sh = out.height
        return out
      } catch (err) {
        signal?.throwIfAborted()
        lastError = err
        if (err instanceof HttpError && err.status >= 400 && err.status < 500) throw err
        if (attempt < 2) await sleep(150 * (attempt + 1), undefined, { signal })
      }
    }
    throw lastError
  }
  private async runPython(script: string, signal?: AbortSignal) {
    const result = await (
      await this.request('/execute', signal, {
        command: ['python3', '-c', script],
        shell: false,
      })
    ).json()
    if (result.returncode || result.status === 'error' || result.error)
      throw Error(result.error || result.message || 'execution failed')
  }
  async executeAction(a: Action, signal?: AbortSignal) {
    if (a.op === 'wait') return sleep(a.ms, undefined, { signal })
    if (a.op === 'zoom' || a.op === 'inspect') return
    if (!this.w) await this.captureScreenshot(signal)
    const code = this.actionCode(a)
    const sep = code.includes('\n') ? '\n' : ''
    await this.runPython('import pyautogui as p;p.FAILSAFE=False;' + sep + code, signal)
    this.trackLastClick(a)
  }
  async executeBatch(actions: Action[], signal?: AbortSignal) {
    if (!actions.length) return
    if (actions.length === 1) return this.executeAction(actions[0], signal)
    if (!this.w) await this.captureScreenshot(signal)
    const lines = ['import pyautogui as p,time', 'p.FAILSAFE=False']
    for (let i = 0; i < actions.length; i++) {
      lines.push(this.actionCode(actions[i]))
      if (i + 1 < actions.length) lines.push('time.sleep(0.05)')
    }
    await this.runPython(lines.join('\n'), signal)
    for (const a of actions) this.trackLastClick(a)
  }
  async inspect(command: string, signal?: AbortSignal) {
    const result = await (
      await this.request('/execute', signal, {
        command: ['bash', '-lc', command],
        shell: false,
      })
    ).json()
    const stdout = typeof result.output === 'string' ? result.output : typeof result.stdout === 'string' ? result.stdout : ''
    const stderr = typeof result.error === 'string' ? result.error : typeof result.stderr === 'string' ? result.stderr : ''
    const rc = typeof result.returncode === 'number' ? result.returncode : 0
    const parts: string[] = []
    if (stdout.trim()) parts.push(stdout.trimEnd())
    if (stderr.trim()) parts.push('[stderr] ' + stderr.trimEnd())
    if (rc !== 0) parts.push('[exit=' + rc + ']')
    const text = parts.join('\n') || '(no output)'
    const maxChars = 12000
    return text.length > maxChars
      ? text.slice(0, maxChars) +
          `\n...(truncated: showing ${maxChars} of ${text.length} chars; inspect ONE file/page at a time or slice with head/tail/sed/grep instead of dumping multiple files at once)`
      : text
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
  private cursor = { x: 640, y: 360 }
  private lastClick?: { x: number; y: number }
  async captureScreenshot() {
    const raw = await sharp({ create: { width: 1280, height: 720, channels: 3, background: '#eef' } })
      .png()
      .toBuffer()
    return buildFrame(raw, 1280, 720, this.cursor.x, this.cursor.y, this.lastClick, false)
  }
  async executeAction(a: Action, signal?: AbortSignal) {
    if (a.op === 'zoom' || a.op === 'inspect') return
    this.actions.push(a)
    await sleep(a.op === 'wait' ? a.ms : 15, undefined, { signal })
    const pt = actionPoint(a)
    if (pt) this.cursor = pt
    if (isClickAction(a) && pt) this.lastClick = pt
  }
  async inspect(command: string) {
    this.actions.push({ op: 'inspect', command })
    return 'mock_inspect: ' + command
  }
  async evaluate() {
    return { score: Number(this.actions.length > 0) }
  }
}
