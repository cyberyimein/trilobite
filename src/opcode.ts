type Point = { x: number; y: number }
type Button = 'left' | 'right' | 'middle'
export type Action =
  | ({ op: 'move' | 'click' | 'right_click' | 'double_click' } & Point)
  | { op: 'click' | 'down' | 'up'; button: Button }
  | ({ op: 'click'; button: Button } & Point)
  | ({ op: 'drag'; to: Point } & Point)
  | { op: 'type'; text: string }
  | { op: 'key' | 'hotkey'; keys: string[] }
  | { op: 'scroll'; dx: number; dy: number }
  | { op: 'wait'; ms: number }
export type Parsed =
  Action | { op: 'sync' } | { op: 'done' } | { op: 'fail'; text: string } | { error: string }

const aliases = new Map(
  Object.entries({
    return: 'enter',
    esc: 'escape',
    control: 'ctrl',
    cmd: 'win',
    super: 'win',
    del: 'delete',
    option: 'alt',
    pgup: 'pageup',
    pgdn: 'pagedown',
  }),
)
const allowed = new Set(
  'enter escape ctrl alt shift win space tab backspace delete insert home end up down left right pageup pagedown capslock printscreen'.split(
    ' ',
  ),
)
function point(s: string) {
  if (!/^\d+,\d+$/.test(s)) return
  const [x, y] = s.split(',').map(Number)
  if (x <= 1000 && y <= 1000) return { x, y }
}
export function parse(line: string): Parsed {
  const [op, a = '', b, ...extra] = line.trim().split(/\s+/)
  if (op === 'type' || op === 'fail') {
    try {
      const text = JSON.parse(line.trim().slice(op.length))
      if (typeof text === 'string') return { op, text }
    } catch {}
    return { error: 'expected JSON string: ' + line }
  }
  const isButton = a === 'left' || a === 'right' || a === 'middle'
  if (!extra.length && op === 'click' && isButton && b) {
    const target = point(b)
    if (!target) return { error: 'invalid click coordinates: ' + line }
    return { op, button: a, ...target }
  }
  if (extra.length || (b !== undefined && op !== 'drag')) return { error: 'extra arguments: ' + line }
  const p = point(a)
  if (op === 'drag' && p && b) {
    const to = point(b)
    if (to) return { op, ...p, to }
  }
  if (p && (op === 'move' || op === 'click' || op === 'double_click' || op === 'right_click'))
    return { op, ...p }
  if ((op === 'click' || op === 'up' || op === 'down') && isButton) return { op, button: a }
  if (op === 'wait' && /^\d+$/.test(a) && Number(a) <= 5000) return { op, ms: Number(a) }
  if (op === 'scroll' && /^-?\d+,-?\d+$/.test(a)) {
    const [dx, dy] = a.split(',').map(Number)
    if ([dx, dy].every(Number.isSafeInteger)) return { op, dx, dy }
  }
  if (op === 'key' || op === 'hotkey') {
    const keys = a
      .toLowerCase()
      .split('+')
      .map((k) => aliases.get(k) ?? k)
    if (
      (op === 'key' ? keys.length === 1 : keys.length >= 2) &&
      keys.every((k) => allowed.has(k) || /^(?:[a-z0-9]|f(?:[1-9]|1[0-2])|[.,/;='\-\[\]\\])$/.test(k))
    )
      return { op, keys }
  }
  if (!a && (op === 'sync' || op === 'done')) return { op }
  return { error: 'invalid opcode or arguments: ' + line }
}
export function format(a: Action) {
  const p = (v: Point) => v.x + ',' + v.y
  if ('button' in a) return a.op + ' ' + a.button + ('x' in a ? ' ' + p(a) : '')
  if ('keys' in a) return a.op + ' ' + a.keys.join('+')
  if ('x' in a) return a.op + ' ' + p(a) + (a.op === 'drag' ? ' ' + p(a.to) : '')
  if (a.op === 'type') return 'type ' + JSON.stringify(a.text)
  if (a.op === 'wait') return 'wait ' + a.ms
  return 'scroll ' + a.dx + ',' + a.dy
}
export class StreamingOpcodeParser {
  private buffer = ''
  private thinking = false
  private stopped = false
  feed(chunk: string) {
    const results: Parsed[] = []
    if (this.stopped) return results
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
      if (!line || line.startsWith('#') || line.startsWith('//') || line.startsWith('\x60\x60\x60')) continue
      const item = parse(line)
      results.push(item)
      if ('op' in item && ['sync', 'done', 'fail'].includes(item.op)) {
        this.stopped = true
        break
      }
    }
    return results
  }
}
