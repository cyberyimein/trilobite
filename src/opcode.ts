type Point = { x: number; y: number }
export type Bounds = { width: number; height: number }
export const defaultBounds: Bounds = { width: 1280, height: 720 }
type Button = 'left' | 'right' | 'middle'
export type Action =
  | ({ op: 'move' | 'click' | 'right_click' | 'double_click' | 'triple_click' } & Point)
  | { op: 'click' | 'down' | 'up'; button: Button }
  | ({ op: 'click'; button: Button } & Point)
  | ({ op: 'drag'; to: Point } & Point)
  | { op: 'type' | 'paste' | 'paste_terminal'; text: string }
  | { op: 'key' | 'hotkey'; keys: string[] }
  | { op: 'key_down' | 'key_up'; key: string }
  | { op: 'scroll'; dx: number; dy: number; x?: number; y?: number }
  | { op: 'wait'; ms: number }
  | ({ op: 'zoom'; radius: number } & Point)
  | { op: 'inspect'; command: string }
export type Parsed =
  | Action
  | { op: 'sync' }
  | { op: 'done' }
  | { op: 'fail'; text: string }
  | { error: string }

const aliases = new Map(
  Object.entries({
    return: 'enter',
    esc: 'escape',
    control: 'ctrl',
    cmd: 'win',
    super: 'win',
    meta: 'win',
    del: 'delete',
    option: 'alt',
    pgup: 'pageup',
    pgdn: 'pagedown',
    plus: '=',
    minus: '-',
    slash: '/',
    comma: ',',
    period: '.',
    semicolon: ';',
  }),
)
const allowed = new Set(
  'enter escape ctrl alt shift win space tab backspace delete insert home end up down left right pageup pagedown capslock printscreen menu numlock scrolllock pause'.split(
    ' ',
  ),
)
function isAllowedKey(k: string) {
  return allowed.has(k) || /^(?:[a-z0-9]|f(?:[1-9]|1[0-2])|[.,/;='\-\[\]\\`])$/.test(k)
}
function normalizeKey(raw: string) {
  const k = raw.toLowerCase()
  return aliases.get(k) ?? k
}
function point(s: string, bounds: Bounds): Point | undefined {
  if (!/^\d+,\d+$/.test(s)) return
  const [x, y] = s.split(',').map(Number)
  if (x <= bounds.width && y <= bounds.height) return { x, y }
}
export function stripTrailingComment(line: string): { code: string; comment?: string } {
  let inQuotes = false
  let escaped = false
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]
    if (inQuotes) {
      if (escaped) escaped = false
      else if (ch === '\\') escaped = true
      else if (ch === '"') inQuotes = false
      continue
    }
    if (ch === '"') {
      inQuotes = true
      continue
    }
    if (ch === '#' && (i === 0 || /\s/.test(line[i - 1]))) {
      return { code: line.slice(0, i).trim(), comment: line.slice(i + 1).trim() }
    }
    if (ch === '/' && line[i + 1] === '/' && (i === 0 || /\s/.test(line[i - 1]))) {
      return { code: line.slice(0, i).trim(), comment: line.slice(i + 2).trim() }
    }
  }
  return { code: line.trim() }
}
export function parse(line: string, bounds: Bounds = defaultBounds): Parsed {
  const { code } = stripTrailingComment(line.trim())
  const [op, a = '', b, ...extra] = code.split(/\s+/)
  if (op === 'type' || op === 'paste' || op === 'paste_terminal' || op === 'fail' || op === 'inspect') {
    try {
      const value = JSON.parse(code.slice(op.length))
      if (typeof value === 'string') {
        return op === 'inspect' ? { op, command: value } : { op, text: value }
      }
    } catch {}
    return { error: 'expected JSON string: ' + line }
  }
  const isButton = a === 'left' || a === 'right' || a === 'middle'
  if (!extra.length && op === 'click' && isButton && b) {
    const target = point(b, bounds)
    if (!target) return { error: 'invalid click coordinates: ' + line }
    return { op, button: a, ...target }
  }
  if (op === 'zoom' && !extra.length) {
    const target = point(a, bounds)
    if (!target) return { error: 'invalid zoom coordinates: ' + line }
    const radius = b === undefined ? 150 : Number(b)
    if (
      (b !== undefined && !/^\d+$/.test(b)) ||
      !Number.isSafeInteger(radius) ||
      radius < 20 ||
      radius > 600
    )
      return { error: 'invalid zoom radius: ' + line }
    return { op, ...target, radius }
  }
  if (op === 'scroll' && !extra.length) {
    if (b === undefined && /^-?\d+,-?\d+$/.test(a)) {
      const [dx, dy] = a.split(',').map(Number)
      if ([dx, dy].every(Number.isSafeInteger)) return { op, dx, dy }
    }
    const target = point(a, bounds)
    if (target && b && /^-?\d+,-?\d+$/.test(b)) {
      const [dx, dy] = b.split(',').map(Number)
      if ([dx, dy].every(Number.isSafeInteger)) return { op, ...target, dx, dy }
    }
    return { error: 'invalid scroll arguments: ' + line }
  }
  if (extra.length || (b !== undefined && op !== 'drag')) return { error: 'extra arguments: ' + line }
  const p = point(a, bounds)
  if (op === 'drag' && p && b) {
    const to = point(b, bounds)
    if (to) return { op, ...p, to }
  }
  if (
    p &&
    (op === 'move' ||
      op === 'click' ||
      op === 'double_click' ||
      op === 'triple_click' ||
      op === 'right_click')
  )
    return { op, ...p }
  if ((op === 'click' || op === 'up' || op === 'down') && isButton) return { op, button: a }
  if (op === 'wait' && /^\d+$/.test(a) && Number(a) <= 5000) return { op, ms: Number(a) }
  if ((op === 'key_down' || op === 'key_up') && a && !a.includes('+')) {
    const key = normalizeKey(a)
    if (isAllowedKey(key)) return { op, key }
  }
  if (op === 'key' || op === 'hotkey') {
    const keys = a.split('+').map(normalizeKey)
    if (
      (op === 'key' ? keys.length === 1 : keys.length >= 1) &&
      keys.every(isAllowedKey)
    )
      return { op: keys.length === 1 ? 'key' : 'hotkey', keys }
  }
  if (!a && op.includes('+')) {
    const keys = op.split('+').map(normalizeKey)
    if (keys.length >= 2 && keys.every(isAllowedKey)) return { op: 'hotkey', keys }
  }
  if (!a && (op === 'sync' || op === 'done')) return { op }
  return { error: 'invalid opcode or arguments: ' + line }
}
export function format(a: Action) {
  const p = (v: Point) => v.x + ',' + v.y
  if (a.op === 'zoom') return 'zoom ' + p(a) + ' ' + a.radius
  if (a.op === 'scroll')
    return 'scroll ' + (a.x !== undefined && a.y !== undefined ? a.x + ',' + a.y + ' ' : '') + a.dx + ',' + a.dy
  if ('button' in a) return a.op + ' ' + a.button + ('x' in a ? ' ' + p(a) : '')
  if ('keys' in a) return a.op + ' ' + a.keys.join('+')
  if ('key' in a) return a.op + ' ' + a.key
  if ('x' in a) return a.op + ' ' + p(a) + (a.op === 'drag' ? ' ' + p(a.to) : '')
  if ('text' in a) return a.op + ' ' + JSON.stringify(a.text)
  if (a.op === 'inspect') return 'inspect ' + JSON.stringify(a.command)
  return 'wait ' + a.ms
}
export function actionPoint(a: Action): Point | undefined {
  if (a.op === 'drag') return a.to
  if ('x' in a && a.x !== undefined && a.y !== undefined) return { x: a.x, y: a.y }
  return undefined
}
export function isClickAction(a: Action): boolean {
  return (
    a.op === 'click' ||
    a.op === 'double_click' ||
    a.op === 'triple_click' ||
    a.op === 'right_click' ||
    a.op === 'drag'
  )
}
type Section = 'act' | 'facts' | 'recap' | 'plan'
function isControlLine(line: string) {
  const { code } = stripTrailingComment(line)
  return code === 'sync' || code === 'done' || code.startsWith('fail ')
}
function isProseLine(line: string) {
  return /^[A-Z][A-Za-z0-9+'’\-]*\s+/.test(line)
}
export class StreamingOpcodeParser {
  private buffer = ''
  private thinking = false
  private actionsStopped = false
  private seenRecap = false
  private seenFacts = false
  private seenPlan = false
  private _duplicateTurn = false
  private section: Section = 'act'
  readonly facts: string[] = []
  readonly recap: string[] = []
  readonly plan: string[] = []
  constructor(private bounds: Bounds = defaultBounds) {}
  setBounds(bounds: Bounds) {
    this.bounds = bounds
  }
  get duplicateTurn() {
    return this._duplicateTurn
  }
  feed(chunk: string) {
    const results: Parsed[] = []
    if (this._duplicateTurn) return results
    const lines = (this.buffer + chunk).split('\n')
    this.buffer = lines.pop()!
    for (let line of lines) {
      line = line.trim()
      while (this.thinking || line.startsWith('<think>')) {
        const end = line.indexOf('</think>')
        this.thinking = end < 0
        if (this.thinking) {
          line = ''
          break
        }
        line = line.slice(end + 8).trim()
      }
      if (!line || line.startsWith('\x60\x60\x60')) continue
      if (/^@facts:?$/i.test(line)) {
        if (this.seenFacts && this.actionsStopped) {
          this._duplicateTurn = true
          break
        }
        this.seenFacts = true
        this.section = 'facts'
        continue
      }
      if (/^@recap:?$/i.test(line)) {
        if (this.seenRecap && this.actionsStopped) {
          this._duplicateTurn = true
          break
        }
        this.seenRecap = true
        this.section = 'recap'
        continue
      }
      if (/^@act:?$/i.test(line)) {
        if (this.actionsStopped) {
          this._duplicateTurn = true
          break
        }
        this.section = 'act'
        continue
      }
      if (/^@plan:?$/i.test(line)) {
        if (this.seenPlan && this.actionsStopped) {
          this._duplicateTurn = true
          break
        }
        this.seenPlan = true
        this.section = 'plan'
        continue
      }
      if (this.section === 'facts' || this.section === 'recap' || this.section === 'plan') {
        if (isControlLine(line)) {
          if (!this.actionsStopped) {
            const item = parse(line, this.bounds)
            results.push(item)
            if ('op' in item && ['sync', 'done', 'fail'].includes(item.op)) {
              this.actionsStopped = true
              this.section = 'act'
            }
          }
          continue
        }
        if (this.section === 'facts') this.facts.push(line)
        else if (this.section === 'recap') this.recap.push(line)
        else this.plan.push(line)
        continue
      }
      if (this.actionsStopped) continue
      if (line.startsWith('#') || line.startsWith('//') || isProseLine(line)) continue
      const item = parse(line, this.bounds)
      results.push(item)
      if ('op' in item && ['sync', 'done', 'fail'].includes(item.op)) {
        this.actionsStopped = true
      }
    }
    return results
  }
}
