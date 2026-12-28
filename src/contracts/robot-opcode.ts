const REGION_MIN_PIXELS = 4 // Wire contract shared with pc_server/config/perception.py
export const REGION_MIN_SIDE_PX = Math.ceil(Math.sqrt(REGION_MIN_PIXELS))
export const REGION_MAX_SIDE_PX = 128
export const NORMAL_TILE_SIZE_PX = 256
export const EXPLORE_TILE_SIZE_PX = 512
export function pixelMaxCoord(sizePx: number): number {
  return sizePx - 1
}
const NORMAL_PIXEL_MAX = pixelMaxCoord(NORMAL_TILE_SIZE_PX)
export type RobotOpcode = { op: string; args: (number | string)[] }
export type RobotControl = 'wait' | 'alert' | 'done'

const opcodeNames = new Set([
  'align_pixel',
  'measure_pixel',
  'move_delta',
  'move_ee',
  'move_to',
  'rotate',
  'orient',
  'descend',
  'insert',
  'grip',
  'home',
])
const numericToken = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i
function numberArg(token: string): number | undefined {
  if (!numericToken.test(token)) return
  const value = Number(token)
  return Number.isFinite(value) ? value : undefined
}
function bounded(value: number | undefined, min: number, max: number) {
  return value !== undefined && value >= min && value <= max
}
function commandIn(text: string) {
  return /\b(?:align_pixel|measure_pixel|move_delta|move_ee|move_to|rotate|orient|descend|insert|home|wait|done|alert|grip\s+(?:hold|release|set))\b/i.test(
    text,
  )
}
function isAmbiguousObservation(text: string) {
  return (
    /\b(?:do\s+not|don['’]t|never)\s+(?:(?:execute|run|call|issue|send|use)\s+)?(?:the\s+)?(?:opcode\s+)?(?:align_pixel|measure_pixel|move_delta|move_ee|move_to|rotate|orient|descend|insert|home|wait|done|alert|grip\s+(?:hold|release|set))\b/i.test(
      text,
    ) ||
    /\b(?:example|for example|e\.g\.)\s*[:\-]?\s*(?:the\s+)?(?:opcode\s+)?(?:align_pixel|measure_pixel|move_delta|move_ee|move_to|rotate|orient|descend|insert|home|wait|done|alert|grip\s+(?:hold|release|set))\b/i.test(
      text,
    ) ||
    /["'`][^\n]*\b(?:align_pixel|measure_pixel|move_delta|move_ee|move_to|rotate|orient|descend|insert|home|wait|done|alert|grip\s+(?:hold|release|set))\b[^\n]*["'`]/i.test(
      text,
    )
  )
}

function parseAction(line: string): RobotOpcode | undefined {
  const parts = line.split(/\s+/)
  const name = parts[0]
  const a = parts.slice(1)
  const nums = () => a.map(numberArg)
  if (name === 'align_pixel' || name === 'measure_pixel') {
    if (name === 'measure_pixel' && a.length === 4 && (a[0] === 'wrist' || a[0] === 'base')) {
      const [u, v, side] = a.slice(1).map(numberArg)
      if ([u, v, side].every(Number.isInteger) && bounded(u, 0, NORMAL_PIXEL_MAX) && bounded(v, 0, NORMAL_PIXEL_MAX) && bounded(side, REGION_MIN_SIDE_PX, REGION_MAX_SIDE_PX)) {
        return { op: name, args: [a[0], u!, v!, side!] }
      }
    }
    if (a.length === 2) {
      const values = nums()
      if (bounded(values[0], 0, NORMAL_PIXEL_MAX) && bounded(values[1], 0, NORMAL_PIXEL_MAX)) {
        return { op: name, args: values as number[] }
      }
    } else if (a.length === 3 && (a[0] === 'wrist' || a[0] === 'base')) {
      const u = numberArg(a[1])
      const v = numberArg(a[2])
      if (bounded(u, 0, NORMAL_PIXEL_MAX) && bounded(v, 0, NORMAL_PIXEL_MAX)) {
        return { op: name, args: [a[0], u!, v!] }
      }
    }
  }
  if ((name === 'move_delta' || name === 'move_ee') && (a.length === 3 || a.length === 4)) {
    const values = nums()
    if (
      values.slice(0, 3).every((v) => bounded(v, -10, 10)) &&
      (values.length === 3 || bounded(values[3], 0.05, 1))
    )
      return { op: name, args: values as number[] }
  }
  if (name === 'move_to' && (a.length === 3 || a.length === 4)) {
    const values = nums()
    if (values.every((v) => v !== undefined) && (values.length === 3 || bounded(values[3], 0.05, 1))) {
      return { op: name, args: values as number[] }
    }
  }
  if (name === 'rotate' && a.length === 1) {
    const value = numberArg(a[0])
    if (bounded(value, -180, 180)) return { op: name, args: [value!] }
  }
  if (name === 'orient' && a.length === 3) {
    const values = nums()
    if (values.every((v) => bounded(v, -360, 360))) return { op: name, args: values as number[] }
  }
  if (name === 'descend' && (a.length === 1 || a.length === 2)) {
    const dz = numberArg(a[0])
    const touch = a.length === 2 ? numberArg(a[1]) : undefined
    if (
      dz !== undefined && dz >= -10 && dz < 0 &&
      (a.length === 1 || (touch !== undefined && touch > 0 && touch <= 20))
    )
      return { op: name, args: a.length === 1 ? [dz] : [dz, touch!] }
  }
  if (name === 'insert' && (a.length === 3 || a.length === 4)) {
    const values = nums()
    if (values.slice(0, 3).every((v) => bounded(v, -12, 12))) {
      const dist = Math.hypot(values[0]!, values[1]!, values[2]!)
      if (dist >= 0.5 && dist <= 12 && (values.length === 3 || bounded(values[3], 0.2, 2.0))) {
        return { op: name, args: values as number[] }
      }
    }
  }
  if (name === 'grip' && a[0] === 'hold' && (a.length === 1 || a.length === 2)) {
    if (a.length === 1 || ['fragile', 'normal', 'firm'].includes(a[1])) return { op: name, args: a }
  }
  if (name === 'grip' && a.length === 1 && a[0] === 'release') return { op: name, args: a }
  if (name === 'grip' && a.length === 2 && a[0] === 'set') {
    const value = numberArg(a[1])
    if (bounded(value, 0, 1)) return { op: name, args: ['set', value!] }
  }
  if (name === 'home' && a.length === 0) return { op: name, args: [] }
  return undefined
}

export class StreamingRobotOpcodeParser {
  private buffer = ''
  private inFence = false
  private stopped = false
  private actionSeen = false
  private observationLines: string[] = []
  observation?: string
  observationMissing = true
  ambiguityError?: string
  noAction = true
  readonly actions: RobotOpcode[] = []
  readonly errors: string[] = []
  doneRequested = false
  waitRequested = false
  alertReason?: string
  control?: RobotControl

  constructor(_options?: { requireObservation?: boolean }) {}

  feed(chunk: string) {
    if (this.stopped) return
    const lines = (this.buffer + chunk).split('\n')
    this.buffer = lines.pop() ?? ''
    for (const line of lines) this.processLine(line)
  }

  flush() {
    if (this.stopped) return
    if (this.buffer.length) this.processLine(this.buffer)
    this.buffer = ''
    this.finishObservation()
  }

  abort() {
    this.buffer = ''
    this.finishObservation()
    this.stopped = true
  }

  private finishObservation() {
    const value = this.observationLines.join('\n').trim()
    if (value) {
      this.observation = value
      this.observationMissing = false
      if (isAmbiguousObservation(value)) {
        this.ambiguityError = 'Ambiguous command directive in the visual observation.'
        this.actions.length = 0
        this.stopped = true
      }
    }
    this.noAction = this.actions.length === 0 && !this.control
  }

  private processLine(raw: string) {
    if (this.stopped) return
    const line = raw.trim()
    if (!line) return
    if (line.startsWith('```')) {
      if (this.actionSeen) {
        this.errors.push('Unexpected markdown fence after a robot opcode.')
        this.stopped = true
        return
      }
      this.inFence = !this.inFence
      return
    }
    if (this.inFence || line.startsWith('>') || /^['"].*['"]$/.test(line)) {
      if (this.actionSeen) {
        this.errors.push('Unexpected quoted or fenced text between robot opcodes: ' + line)
        this.stopped = true
        return
      }
      if (!this.actionSeen) this.observationLines.push(line)
      return
    }

    const observationPrefix = line.match(/^@obs(?::|\s+)?(.*)$/i)
    if (observationPrefix) {
      if (this.actionSeen) {
        this.errors.push('Observation text appeared after an opcode.')
        this.stopped = true
        return
      }
      if (observationPrefix[1].trim()) this.observationLines.push(observationPrefix[1].trim())
      return
    }

    const lower = line.toLowerCase()
    const alertMatch = line.match(/^alert\s+(\S+)$/i)
    if (lower === 'wait' || lower === 'done' || alertMatch) {
      this.control = lower === 'wait' || lower === 'done' ? lower : 'alert'
      this.waitRequested = this.control === 'wait'
      this.doneRequested = this.control === 'done'
      if (this.control === 'alert') this.alertReason = alertMatch?.[1]
      this.stopped = true
      this.finishObservation()
      return
    }

    const opcodeName = lower.split(/\s+/, 1)[0]
    const action = parseAction(line)
    if (action) {
      if (!this.actionSeen && this.observationLines.length) {
        const prefix = this.observationLines.join('\n').trim()
        if (prefix && isAmbiguousObservation(prefix)) {
          this.finishObservation()
          return
        }
      }
      this.actionSeen = true
      this.actions.push(action)
      return
    }
    if (opcodeNames.has(opcodeName) || /^(?:wait|done|alert)\b/.test(lower)) {
      this.errors.push('Invalid robot opcode: ' + line)
      this.stopped = true
      this.finishObservation()
      return
    }
    if (this.actionSeen) {
      this.errors.push('Unexpected text between robot opcodes: ' + line)
      this.stopped = true
      this.finishObservation()
      return
    }
    this.observationLines.push(line)
    const observation = this.observationLines.join('\n')
    if (isAmbiguousObservation(observation)) {
      this.observation = observation.trim()
      this.observationMissing = false
      this.ambiguityError = 'Ambiguous command directive in the visual observation.'
      this.actions.length = 0
      this.stopped = true
    }
  }
}
