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

export type CustomOpcodeLineParser = (
  line: string,
) =>
  | { kind: 'action'; action: RobotOpcode }
  | { kind: 'computed'; destination: string; result: unknown }
  | { kind: 'invalid'; message?: string }
  | { kind: 'not_opcode' }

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

export type OpcodeParserEvent =
  | { kind: 'action'; action: RobotOpcode; index: number; lineNumber: number; rawLine: string }
  | { kind: 'computed'; destination: string; result: unknown; lineNumber: number; rawLine: string }
  | { kind: 'control'; control: RobotControl; alertReason?: string; lineNumber: number; rawLine: string }
  | { kind: 'error'; message: string; lineNumber: number; rawLine: string }

export class StreamingRobotOpcodeParser {
  private readonly parseActionLine?: CustomOpcodeLineParser
  private readonly isAmbiguousLine?: (text: string) => boolean
  private readonly onEvent?: (event: OpcodeParserEvent) => void
  private buffer = ''
  private lineNumber = 0
  private inFence = false
  private stopped = false
  private actionSeen = false
  private observationLines: string[] = []
  observation?: string
  observationMissing = true
  ambiguityError?: string
  noAction = true
  readonly actions: RobotOpcode[] = []
  readonly computedEvents: Array<{ destination: string; result: unknown; lineNumber: number; rawLine: string }> = []
  readonly errors: string[] = []
  readonly events: OpcodeParserEvent[] = []
  doneRequested = false
  waitRequested = false
  alertReason?: string
  control?: RobotControl

  constructor(options?: {
    requireObservation?: boolean
    parseActionLine?: CustomOpcodeLineParser
    isAmbiguousLine?: (text: string) => boolean
    onEvent?: (event: OpcodeParserEvent) => void
  }) {
    this.parseActionLine = options?.parseActionLine
    this.isAmbiguousLine = options?.isAmbiguousLine
    this.onEvent = options?.onEvent
  }

  private emit(event: OpcodeParserEvent) {
    this.events.push(event)
    this.onEvent?.(event)
  }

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

  private isAmbiguous(text: string) {
    return this.isAmbiguousLine ? this.isAmbiguousLine(text) : isAmbiguousObservation(text)
  }

  private finishObservation() {
    const value = this.observationLines.join('\n').trim()
    if (value) {
      this.observation = value
      this.observationMissing = false
      if (this.isAmbiguous(value)) {
        this.ambiguityError = 'Ambiguous command directive in the visual observation.'
        this.actions.length = 0
        this.stopped = true
      }
    }
    this.noAction = this.actions.length === 0 && !this.control
  }

  private processLine(raw: string) {
    if (this.stopped) return
    this.lineNumber++
    const line = raw.trim()
    if (!line) return
    if (line.startsWith('```')) {
      if (this.actionSeen) {
        const msg = 'Unexpected markdown fence after a robot opcode.'
        this.errors.push(msg)
        this.emit({ kind: 'error', message: msg, lineNumber: this.lineNumber, rawLine: line })
        this.stopped = true
        return
      }
      this.inFence = !this.inFence
      return
    }
    if (this.inFence || line.startsWith('>') || /^['"].*['"]$/.test(line)) {
      if (this.actionSeen) {
        const msg = 'Unexpected quoted or fenced text between robot opcodes: ' + line
        this.errors.push(msg)
        this.emit({ kind: 'error', message: msg, lineNumber: this.lineNumber, rawLine: line })
        this.stopped = true
        return
      }
      if (!this.actionSeen) this.observationLines.push(line)
      return
    }

    const observationPrefix = line.match(/^@obs(?::|\s+)?(.*)$/i)
    if (observationPrefix) {
      if (this.actionSeen) {
        const msg = 'Observation text appeared after an opcode.'
        this.errors.push(msg)
        this.emit({ kind: 'error', message: msg, lineNumber: this.lineNumber, rawLine: line })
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
      if (!this.ambiguityError) {
        this.emit({
          kind: 'control',
          control: this.control,
          ...(this.alertReason && { alertReason: this.alertReason }),
          lineNumber: this.lineNumber,
          rawLine: line,
        })
      }
      return
    }

    const opcodeName = lower.split(/\s+/, 1)[0]
    let action: RobotOpcode | undefined
    let computed: { destination: string; result: unknown } | undefined
    let customInvalidMsg: string | undefined
    if (this.parseActionLine) {
      const parsed = this.parseActionLine(line)
      if (parsed.kind === 'action') {
        action = parsed.action
      } else if (parsed.kind === 'computed') {
        computed = { destination: parsed.destination, result: parsed.result }
      } else if (parsed.kind === 'invalid') {
        customInvalidMsg = parsed.message ?? 'Invalid robot opcode: ' + line
      }
    } else {
      action = parseAction(line)
    }

    if (computed) {
      if (!this.actionSeen && this.observationLines.length) {
        const prefix = this.observationLines.join('\n').trim()
        if (prefix && this.isAmbiguous(prefix)) {
          this.finishObservation()
          return
        }
      }
      this.actionSeen = true
      const entry = {
        destination: computed.destination,
        result: computed.result,
        lineNumber: this.lineNumber,
        rawLine: line,
      }
      this.computedEvents.push(entry)
      this.emit({ kind: 'computed', ...entry })
      return
    }

    if (action) {
      if (!this.actionSeen && this.observationLines.length) {
        const prefix = this.observationLines.join('\n').trim()
        if (prefix && this.isAmbiguous(prefix)) {
          this.finishObservation()
          return
        }
      }
      this.actionSeen = true
      const index = this.actions.length
      this.actions.push(action)
      this.emit({ kind: 'action', action, index, lineNumber: this.lineNumber, rawLine: line })
      return
    }
    const isInvalidOpcode =
      customInvalidMsg !== undefined ||
      (!this.parseActionLine && opcodeNames.has(opcodeName)) ||
      /^(?:wait|done|alert)\b/.test(lower)
    if (isInvalidOpcode) {
      const msg = customInvalidMsg ?? 'Invalid robot opcode: ' + line
      this.errors.push(msg)
      this.emit({ kind: 'error', message: msg, lineNumber: this.lineNumber, rawLine: line })
      this.stopped = true
      this.finishObservation()
      return
    }
    if (this.actionSeen) {
      const msg = 'Unexpected text between robot opcodes: ' + line
      this.errors.push(msg)
      this.emit({ kind: 'error', message: msg, lineNumber: this.lineNumber, rawLine: line })
      this.stopped = true
      this.finishObservation()
      return
    }
    this.observationLines.push(line)
    const observation = this.observationLines.join('\n')
    if (this.isAmbiguous(observation)) {
      this.observation = observation.trim()
      this.observationMissing = false
      this.ambiguityError = 'Ambiguous command directive in the visual observation.'
      this.actions.length = 0
      this.stopped = true
    }
  }
}
