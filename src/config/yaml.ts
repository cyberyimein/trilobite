import { parseDocument } from 'yaml'

export class YamlParseError extends Error {
  constructor(
    message: string,
    readonly line?: number,
    readonly filename?: string,
  ) {
    const loc = [filename, line !== undefined ? `line ${line}` : undefined].filter(Boolean).join(':')
    super(loc ? `${loc}: ${message}` : message)
    this.name = 'YamlParseError'
  }
}

export function deepFreeze<T>(value: T): Readonly<T> {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value)
    for (const key of Object.keys(value as Record<string, unknown>)) {
      deepFreeze((value as Record<string, unknown>)[key])
    }
  }
  return value
}

/**
 * Strict YAML 1.2 parser backed by the `yaml` package.
 * Rejects duplicate keys, tabs for indentation, and malformed syntax.
 */
export function parseYaml(source: string, filename?: string): unknown {
  const doc = parseDocument(source, {
    strict: true,
    uniqueKeys: true,
    prettyErrors: false,
  })
  if (doc.errors.length > 0) {
    const err = doc.errors[0]
    const line = err.linePos?.[0]?.line
    throw new YamlParseError(err.message, line, filename)
  }
  if (doc.warnings.length > 0) {
    const warn = doc.warnings[0]
    const line = warn.linePos?.[0]?.line
    throw new YamlParseError(warn.message, line, filename)
  }
  const value = doc.toJS()
  return value === null || value === undefined ? {} : value
}
