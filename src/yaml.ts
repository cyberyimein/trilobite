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

type LineInfo = {
  raw: string
  lineNo: number
  indent: number
  trimmed: string
}

function countIndent(line: string, lineNo: number, filename?: string): number {
  let i = 0
  while (i < line.length) {
    const ch = line[i]
    if (ch === ' ') {
      i++
    } else if (ch === '\t') {
      throw new YamlParseError('Tabs are not allowed for indentation in YAML.', lineNo, filename)
    } else {
      break
    }
  }
  return i
}

function stripInlineComment(value: string): string {
  let inSingle = false
  let inDouble = false
  for (let i = 0; i < value.length; i++) {
    const ch = value[i]
    if (ch === "'" && !inDouble) {
      if (inSingle && value[i + 1] === "'") {
        i++
        continue
      }
      inSingle = !inSingle
    } else if (ch === '"' && !inSingle) {
      if (inDouble && ch === '"' && value[i - 1] === '\\') continue
      inDouble = !inDouble
    } else if (ch === '#' && !inSingle && !inDouble) {
      if (i === 0 || value[i - 1] === ' ' || value[i - 1] === '\t') {
        return value.slice(0, i).trimEnd()
      }
    }
  }
  return value.trimEnd()
}

function parseQuotedString(raw: string, lineNo: number, filename?: string): string {
  const quote = raw[0]
  if (quote === "'") {
    if (raw.length < 2 || !raw.endsWith("'")) {
      throw new YamlParseError('Unterminated single-quoted string.', lineNo, filename)
    }
    return raw.slice(1, -1).replace(/''/g, "'")
  }
  if (raw.length < 2 || !raw.endsWith('"')) {
    throw new YamlParseError('Unterminated double-quoted string.', lineNo, filename)
  }
  let out = ''
  for (let i = 1; i < raw.length - 1; i++) {
    const ch = raw[i]
    if (ch === '\\') {
      const next = raw[++i]
      if (next === undefined) throw new YamlParseError('Invalid escape sequence.', lineNo, filename)
      if (next === 'n') out += '\n'
      else if (next === 'r') out += '\r'
      else if (next === 't') out += '\t'
      else if (next === '"') out += '"'
      else if (next === '\\') out += '\\'
      else throw new YamlParseError(`Unsupported escape sequence \\${next}.`, lineNo, filename)
    } else {
      out += ch
    }
  }
  return out
}

function parseScalar(rawInput: string, lineNo: number, filename?: string): unknown {
  const cleaned = stripInlineComment(rawInput).trim()
  if (cleaned === '') return ''
  if (cleaned.startsWith('"') || cleaned.startsWith("'")) {
    return parseQuotedString(cleaned, lineNo, filename)
  }
  if (cleaned === 'true') return true
  if (cleaned === 'false') return false
  if (cleaned === 'null' || cleaned === '~') return null
  if (cleaned === '[]') return []
  if (cleaned === '{}') return {}
  if (/^[+-]?(?:0|[1-9]\d*)(?:\.\d+)?$/.test(cleaned)) {
    const num = Number(cleaned)
    if (Number.isFinite(num)) return num
  }
  return cleaned
}

function splitKeyValue(content: string, lineNo: number, filename?: string): { key: string; rest: string } {
  let inSingle = false
  let inDouble = false
  for (let i = 0; i < content.length; i++) {
    const ch = content[i]
    if (ch === "'" && !inDouble) {
      inSingle = !inSingle
    } else if (ch === '"' && !inSingle) {
      if (!(inDouble && content[i - 1] === '\\')) inDouble = !inDouble
    } else if (ch === ':' && !inSingle && !inDouble) {
      const next = content[i + 1]
      if (next === undefined || next === ' ' || next === '\t') {
        const rawKey = content.slice(0, i).trim()
        if (!rawKey) throw new YamlParseError('Empty mapping key.', lineNo, filename)
        const key = rawKey.startsWith('"') || rawKey.startsWith("'")
          ? parseQuotedString(rawKey, lineNo, filename)
          : rawKey
        return { key, rest: content.slice(i + 1).trim() }
      }
    }
  }
  throw new YamlParseError(`Expected 'key: value' mapping entry, got: ${content}`, lineNo, filename)
}

function parseBlockScalar(
  rawLines: string[],
  startIdx: number,
  parentIndent: number,
  header: string,
  lineNo: number,
  filename?: string,
): { value: string; nextIdx: number } {
  const match = header.match(/^\|([1-9])?([-+])?(?:\s+#.*)?$/)
  if (!match) {
    throw new YamlParseError(`Unsupported block scalar header: ${header}`, lineNo, filename)
  }
  const explicitIndent = match[1] ? Number(match[1]) : undefined
  const chomp = match[2] ?? ''

  let contentIndent = explicitIndent !== undefined ? parentIndent + explicitIndent : -1
  if (contentIndent < 0) {
    for (let i = startIdx; i < rawLines.length; i++) {
      const line = rawLines[i]
      if (line.trim() === '') continue
      const ind = countIndent(line, i + 1, filename)
      if (ind > parentIndent) contentIndent = ind
      break
    }
  }

  const collected: string[] = []
  let idx = startIdx
  if (contentIndent < 0) {
    // Empty block scalar; consume any blank lines
    while (idx < rawLines.length && rawLines[idx].trim() === '') {
      collected.push('')
      idx++
    }
    return {
      value: chomp === '+' ? '\n'.repeat(collected.length) : '',
      nextIdx: idx,
    }
  }

  while (idx < rawLines.length) {
    const line = rawLines[idx]
    if (line.trim() === '') {
      collected.push(line.length > contentIndent ? line.slice(contentIndent) : '')
      idx++
      continue
    }
    const ind = countIndent(line, idx + 1, filename)
    if (ind < contentIndent) break
    collected.push(line.slice(contentIndent))
    idx++
  }

  let lastNonEmpty = collected.length - 1
  while (lastNonEmpty >= 0 && collected[lastNonEmpty] === '') lastNonEmpty--

  if (lastNonEmpty < 0) {
    return {
      value: chomp === '+' ? '\n'.repeat(collected.length) : '',
      nextIdx: idx,
    }
  }

  const trailingBlankCount = collected.length - 1 - lastNonEmpty
  const body = collected.slice(0, lastNonEmpty + 1).join('\n')
  if (chomp === '-') return { value: body, nextIdx: idx }
  if (chomp === '+') return { value: body + '\n' + '\n'.repeat(trailingBlankCount), nextIdx: idx }
  return { value: body + '\n', nextIdx: idx }
}

/**
 * Parses a strict subset of YAML 1.2 (mappings, sequences, block scalars `|`/`|-`/`|+`,
 * quoted/unquoted scalars, booleans, numbers, null, comments).
 * Rejects duplicate keys, tabs for indentation, and malformed syntax.
 */
export function parseYaml(source: string, filename?: string): unknown {
  const normalized = source.replace(/\r\n/g, '\n')
  const rawLines = normalized.split('\n')
  // Drop a single trailing empty element produced by a final newline
  if (rawLines.length > 0 && rawLines[rawLines.length - 1] === '') rawLines.pop()

  const skipBlankAndComments = (idx: number): number => {
    while (idx < rawLines.length) {
      const trimmed = rawLines[idx].trim()
      if (trimmed === '' || trimmed.startsWith('#')) {
        idx++
        continue
      }
      break
    }
    return idx
  }

  const lineInfo = (idx: number): LineInfo => {
    const raw = rawLines[idx]
    const indent = countIndent(raw, idx + 1, filename)
    return { raw, lineNo: idx + 1, indent, trimmed: raw.slice(indent) }
  }

  const parseNode = (startIdx: number, expectedIndent: number): { value: unknown; nextIdx: number } => {
    const idx = skipBlankAndComments(startIdx)
    if (idx >= rawLines.length) return { value: null, nextIdx: idx }
    const info = lineInfo(idx)
    if (info.indent !== expectedIndent) {
      throw new YamlParseError(
        `Unexpected indentation: expected ${expectedIndent} spaces, got ${info.indent}.`,
        info.lineNo,
        filename,
      )
    }
    if (info.trimmed === '-' || info.trimmed.startsWith('- ')) {
      return parseSequence(idx, expectedIndent)
    }
    return parseMapping(idx, expectedIndent)
  }

  const parseSequence = (startIdx: number, indent: number): { value: unknown[]; nextIdx: number } => {
    const result: unknown[] = []
    let idx = startIdx
    while (true) {
      idx = skipBlankAndComments(idx)
      if (idx >= rawLines.length) break
      const info = lineInfo(idx)
      if (info.indent < indent) break
      if (info.indent > indent) {
        throw new YamlParseError(
          `Unexpected indentation inside sequence: expected ${indent}, got ${info.indent}.`,
          info.lineNo,
          filename,
        )
      }
      if (!(info.trimmed === '-' || info.trimmed.startsWith('- '))) break

      const afterDash = info.trimmed.length > 1 ? info.trimmed.slice(2).trim() : ''
      if (afterDash.startsWith('|')) {
        const block = parseBlockScalar(rawLines, idx + 1, indent, afterDash, info.lineNo, filename)
        result.push(block.value)
        idx = block.nextIdx
      } else if (afterDash === '' || afterDash.startsWith('#')) {
        const nextIdx = skipBlankAndComments(idx + 1)
        if (nextIdx >= rawLines.length) {
          result.push(null)
          idx = nextIdx
        } else {
          const nextInfo = lineInfo(nextIdx)
          if (nextInfo.indent <= indent) {
            result.push(null)
            idx = nextIdx
          } else {
            const nested = parseNode(nextIdx, nextInfo.indent)
            result.push(nested.value)
            idx = nested.nextIdx
          }
        }
      } else {
        result.push(parseScalar(afterDash, info.lineNo, filename))
        idx++
      }
    }
    return { value: result, nextIdx: idx }
  }

  const parseMapping = (startIdx: number, indent: number): { value: Record<string, unknown>; nextIdx: number } => {
    const result: Record<string, unknown> = {}
    let idx = startIdx
    while (true) {
      idx = skipBlankAndComments(idx)
      if (idx >= rawLines.length) break
      const info = lineInfo(idx)
      if (info.indent < indent) break
      if (info.indent > indent) {
        throw new YamlParseError(
          `Unexpected indentation inside mapping: expected ${indent}, got ${info.indent}.`,
          info.lineNo,
          filename,
        )
      }
      if (info.trimmed === '-' || info.trimmed.startsWith('- ')) {
        throw new YamlParseError('Unexpected sequence item inside mapping.', info.lineNo, filename)
      }

      const { key, rest } = splitKeyValue(info.trimmed, info.lineNo, filename)
      if (Object.prototype.hasOwnProperty.call(result, key)) {
        throw new YamlParseError(`Duplicate YAML key '${key}'.`, info.lineNo, filename)
      }

      if (rest.startsWith('|')) {
        const block = parseBlockScalar(rawLines, idx + 1, indent, rest, info.lineNo, filename)
        result[key] = block.value
        idx = block.nextIdx
      } else if (rest === '' || rest.startsWith('#')) {
        const nextIdx = skipBlankAndComments(idx + 1)
        if (nextIdx >= rawLines.length) {
          result[key] = null
          idx = nextIdx
        } else {
          const nextInfo = lineInfo(nextIdx)
          if (nextInfo.indent <= indent) {
            result[key] = null
            idx = nextIdx
          } else {
            const nested = parseNode(nextIdx, nextInfo.indent)
            result[key] = nested.value
            idx = nested.nextIdx
          }
        }
      } else {
        result[key] = parseScalar(rest, info.lineNo, filename)
        idx++
      }
    }
    return { value: result, nextIdx: idx }
  }

  const firstIdx = skipBlankAndComments(0)
  if (firstIdx >= rawLines.length) return {}
  const firstInfo = lineInfo(firstIdx)
  const parsed = parseNode(firstIdx, firstInfo.indent)
  const trailingIdx = skipBlankAndComments(parsed.nextIdx)
  if (trailingIdx < rawLines.length) {
    const trailingInfo = lineInfo(trailingIdx)
    throw new YamlParseError('Unexpected trailing content in YAML.', trailingInfo.lineNo, filename)
  }
  return parsed.value
}
