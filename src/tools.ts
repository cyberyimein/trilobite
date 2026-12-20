import { parse, type Action } from './opcode.ts'
import type { Call } from './llm.ts'
const coord = { type: 'integer', minimum: 0, maximum: 1000 }
const integer = { type: 'integer' },
  string = { type: 'string' }
const point = { x: coord, y: coord }
const specs = new Map<string, Record<string, object>>(
  Object.entries<Record<string, object>>({
    move: point,
    click: point,
    double_click: point,
    right_click: point,
    drag: { ...point, toX: coord, toY: coord },
    type: { text: string },
    key: { key: string },
    hotkey: { keys: { type: 'string', description: 'Example ctrl+c' } },
    scroll: { dx: integer, dy: integer },
    wait: { ms: { ...integer, minimum: 0, maximum: 5000 } },
    finish: {},
  }),
)
export class ToolRegistry {
  finished = false
  constructor(
    private execute: (action: Action) => Promise<void>,
    private validate = (ok: boolean, detail: unknown) => {},
  ) {}
  openaiSpecs() {
    return [...specs].map(([name, properties]) => ({
      type: 'function',
      function: {
        name,
        parameters: {
          type: 'object',
          properties,
          required: Object.keys(properties),
          additionalProperties: false,
        },
      },
    }))
  }
  async run(call: Call) {
    let valid = false
    try {
      const { name, arguments: raw } = call.function
      const schema = specs.get(name)
      if (!schema) throw Error('unknown tool ' + name)
      const args = JSON.parse(raw)
      if (
        !args ||
        typeof args !== 'object' ||
        Array.isArray(args) ||
        Object.keys(args).length !== Object.keys(schema).length
      )
        throw Error('wrong arguments')
      for (const [key, spec] of Object.entries(schema)) {
        const value = args[key]
        if (
          'type' in spec && spec.type === 'integer'
            ? !Number.isSafeInteger(value)
            : typeof value !== 'string'
        )
          throw Error('invalid ' + key)
      }
      if (name === 'finish') {
        this.finished = true
        this.validate(true, call)
        return 'ok'
      }
      const { x, y, toX, toY, text, key, keys, dx, dy, ms } = args
      const params: Record<string, string> = {
        drag: x + ',' + y + ' ' + toX + ',' + toY,
        type: JSON.stringify(text),
        key,
        hotkey: keys,
        scroll: dx + ',' + dy,
        wait: String(ms),
      }
      const action = parse(name + ' ' + (params[name] ?? x + ',' + y))
      if ('error' in action) throw Error(action.error)
      if (action.op === 'sync' || action.op === 'done' || action.op === 'fail')
        throw Error('invalid tool')
      valid = true
      this.validate(true, call)
      await this.execute(action)
      return 'ok'
    } catch (e) {
      if (!valid) this.validate(false, call)
      return 'error: ' + String(e)
    }
  }
}
