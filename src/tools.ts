import { defaultBounds, parse, type Action, type Bounds } from './opcode.ts'
import type { Call } from './llm.ts'

type PropSpec = { type: 'integer' | 'string'; minimum?: number; maximum?: number; description?: string }
type ToolSpec = { properties: Record<string, PropSpec>; required: string[] }

const xCoord: PropSpec = { type: 'integer', minimum: 0, description: 'X pixel coordinate in screenshot' }
const yCoord: PropSpec = { type: 'integer', minimum: 0, description: 'Y pixel coordinate in screenshot' }
const integer: PropSpec = { type: 'integer' }
const string: PropSpec = { type: 'string' }
const point = { x: xCoord, y: yCoord }

const specs = new Map<string, ToolSpec>(
  Object.entries<ToolSpec>({
    move: { properties: point, required: ['x', 'y'] },
    click: { properties: point, required: ['x', 'y'] },
    double_click: { properties: point, required: ['x', 'y'] },
    triple_click: { properties: point, required: ['x', 'y'] },
    right_click: { properties: point, required: ['x', 'y'] },
    drag: { properties: { ...point, toX: xCoord, toY: yCoord }, required: ['x', 'y', 'toX', 'toY'] },
    type: { properties: { text: string }, required: ['text'] },
    paste: { properties: { text: string }, required: ['text'] },
    paste_terminal: { properties: { text: string }, required: ['text'] },
    key: { properties: { key: string }, required: ['key'] },
    hotkey: { properties: { keys: { type: 'string', description: 'Example ctrl+c' } }, required: ['keys'] },
    key_down: { properties: { key: string }, required: ['key'] },
    key_up: { properties: { key: string }, required: ['key'] },
    scroll: {
      properties: {
        dx: integer,
        dy: { type: 'integer', description: 'Scroll notches (negative scrolls down)' },
        x: xCoord,
        y: yCoord,
      },
      required: ['dx', 'dy'],
    },
    wait: { properties: { ms: { ...integer, minimum: 0, maximum: 5000 } }, required: ['ms'] },
    zoom: {
      properties: {
        x: xCoord,
        y: yCoord,
        radius: { type: 'integer', minimum: 20, maximum: 600, description: 'Half-width in image pixels (default 150)' },
      },
      required: ['x', 'y'],
    },
    inspect: {
      properties: {
        command: {
          type: 'string',
          description: 'Read-only bash/python3 command to inspect files, spreadsheets, PDFs, or verify saved outputs',
        },
      },
      required: ['command'],
    },
    finish: { properties: {}, required: [] },
  }),
)

export class ToolRegistry {
  finished = false
  pendingZoom?: { x: number; y: number; radius: number }
  lastActions: Action[] = []
  private bounds: Bounds = defaultBounds
  constructor(
    private execute: (action: Action) => Promise<void>,
    private validate = (ok: boolean, detail: unknown) => {},
    private inspectFn?: (command: string) => Promise<string>,
  ) {}
  setBounds(bounds: Bounds) {
    this.bounds = bounds
  }
  resetTurn() {
    this.pendingZoom = undefined
    this.lastActions = []
  }
  openaiSpecs() {
    return [...specs].map(([name, spec]) => ({
      type: 'function',
      function: {
        name,
        parameters: {
          type: 'object',
          properties: spec.properties,
          required: spec.required,
          additionalProperties: false,
        },
      },
    }))
  }
  async run(call: Call, options?: { interceptFinish?: boolean }) {
    let valid = false
    try {
      const { name, arguments: raw } = call.function
      const schema = specs.get(name)
      if (!schema) throw Error('unknown tool ' + name)
      const args = JSON.parse(raw)
      if (!args || typeof args !== 'object' || Array.isArray(args)) throw Error('wrong arguments')
      const argKeys = Object.keys(args)
      for (const req of schema.required) {
        if (!(req in args)) throw Error('wrong arguments')
      }
      for (const key of argKeys) {
        const spec = schema.properties[key]
        if (!spec) throw Error('wrong arguments')
        const value = args[key]
        if (spec.type === 'integer' ? !Number.isSafeInteger(value) : typeof value !== 'string')
          throw Error('invalid ' + key)
      }
      if (name === 'finish') {
        this.validate(true, call)
        if (options?.interceptFinish) {
          return 'verify_required: actions were executed in this turn; inspect the next screenshot before calling finish again'
        }
        this.finished = true
        return 'ok'
      }
      const { x, y, toX, toY, text, key, keys, dx, dy, ms, radius, command } = args
      let line: string
      if (name === 'drag') line = `drag ${x},${y} ${toX},${toY}`
      else if (name === 'type' || name === 'paste' || name === 'paste_terminal')
        line = `${name} ${JSON.stringify(text)}`
      else if (name === 'inspect') line = `inspect ${JSON.stringify(command)}`
      else if (name === 'key' || name === 'key_down' || name === 'key_up') line = `${name} ${key}`
      else if (name === 'hotkey') line = `hotkey ${keys}`
      else if (name === 'scroll')
        line = x !== undefined && y !== undefined ? `scroll ${x},${y} ${dx},${dy}` : `scroll ${dx},${dy}`
      else if (name === 'wait') line = `wait ${ms}`
      else if (name === 'zoom') line = `zoom ${x},${y}${radius !== undefined ? ' ' + radius : ''}`
      else line = `${name} ${x},${y}`
      const action = parse(line, this.bounds)
      if ('error' in action) throw Error(action.error)
      if (action.op === 'sync' || action.op === 'done' || action.op === 'fail')
        throw Error('invalid tool')
      valid = true
      this.validate(true, call)
      if (action.op === 'zoom') {
        this.pendingZoom = { x: action.x, y: action.y, radius: action.radius }
        return 'ok: zoomed crop will be provided in the next frame'
      }
      if (action.op === 'inspect') {
        return this.inspectFn ? await this.inspectFn(action.command) : '(inspect unavailable)'
      }
      this.lastActions.push(action)
      await this.execute(action)
      return 'ok'
    } catch (e) {
      if (!valid) this.validate(false, call)
      return 'error: ' + String(e)
    }
  }
}
