/**
 * Pure per-turn local register & deterministic integer spatial calculator for EB compact mode
 * (docs/RUA_EB_REGISTER_PLAN.md).
 *
 * Design invariants:
 * - Instantiated fresh per Cerebellum.run() with a frozen snapshot of the turn's visible OBJECTS.
 * - Never mutates shared adapter state, never re-reads live environment frames, never crosses turns.
 * - Single-assignment typed registers: n1..n8 (scalar), p1..p8 (point), v1..v8 (vector).
 * - Strict signed safe-integer arithmetic with overflow checking; intermediate points may fall
 *   outside [0, 99] (final motion lines are validated by `parseEbCompactMotionLine`).
 * - Enforces per-turn budgets (default: max 8 compute lines, max 3 motion lines).
 */

import type { EmbodimentOpcodeParseResult } from '../contracts/embodiment-adapter.ts'
import { parseEbCompactMotionLine } from './eb-motion.ts'

export type EbRegisterValue =
  | Readonly<{ kind: 'scalar'; value: number }>
  | Readonly<{ kind: 'point'; value: readonly [number, number, number] }>
  | Readonly<{ kind: 'vector'; value: readonly [number, number, number] }>

export type EbRegisterSnapshot = Readonly<Record<string, readonly [number, number, number]>>

export type EbRegisterSessionOptions = Readonly<{
  objects: EbRegisterSnapshot
  maxComputeLines?: number
  maxMotionLines?: number
}>

export const DEFAULT_EB_MAX_COMPUTE_LINES = 8
export const DEFAULT_EB_MAX_MOTION_LINES = 3

const STRICT_INT_TOKEN = /^[+-]?\d+$/
const SCALAR_REG_RE = /^n([1-8])$/
const POINT_REG_RE = /^p([1-8])$/
const VECTOR_REG_RE = /^v([1-8])$/
const OBJ_REF_RE = /^@([1-9]\d*)$/

export const EB_REGISTER_COMPUTE_VERBS = new Set(['add', 'sub', 'mul', 'offset', 'diff', 'translate'])

function checkSafeInt(n: number, expr: string): { ok: true; value: number } | { ok: false; message: string } {
  if (!Number.isSafeInteger(n)) {
    return { ok: false, message: `Integer overflow in '${expr}'.` }
  }
  return { ok: true, value: n }
}

function safeAdd(a: number, b: number, expr: string) {
  const r = a + b
  return checkSafeInt(r, expr)
}

function safeSub(a: number, b: number, expr: string) {
  const r = a - b
  return checkSafeInt(r, expr)
}

function safeMul(a: number, b: number, expr: string) {
  if (a !== 0 && b !== 0) {
    const big = BigInt(a) * BigInt(b)
    if (big > BigInt(Number.MAX_SAFE_INTEGER) || big < BigInt(Number.MIN_SAFE_INTEGER)) {
      return { ok: false as const, message: `Integer overflow in '${expr}'.` }
    }
  }
  return checkSafeInt(a * b, expr)
}

export function freezeObjectsSnapshot(
  avgObjCoord: Record<string, readonly [number, number, number]> | undefined,
): EbRegisterSnapshot {
  const out: Record<string, readonly [number, number, number]> = {}
  if (!avgObjCoord) return Object.freeze(out)
  for (const [label, coord] of Object.entries(avgObjCoord)) {
    const m = label.match(/^object\s+(\d+)$/i)
    const key = m ? `@${m[1]}` : label
    if (Array.isArray(coord) && coord.length === 3) {
      out[key] = Object.freeze([coord[0], coord[1], coord[2]] as const)
    }
  }
  return Object.freeze(out)
}

export class EbRegisterTurnSession {
  private readonly objects: EbRegisterSnapshot
  private readonly maxComputeLines: number
  private readonly maxMotionLines: number
  private readonly registers = new Map<string, EbRegisterValue>()
  private computeCount = 0
  private motionCount = 0

  constructor(options: EbRegisterSessionOptions) {
    // Deep-copy snapshot so caller mutations can never affect this turn
    const copy: Record<string, readonly [number, number, number]> = {}
    for (const [k, v] of Object.entries(options.objects)) {
      copy[k] = Object.freeze([v[0], v[1], v[2]] as const)
    }
    this.objects = Object.freeze(copy)
    this.maxComputeLines = options.maxComputeLines ?? DEFAULT_EB_MAX_COMPUTE_LINES
    this.maxMotionLines = options.maxMotionLines ?? DEFAULT_EB_MAX_MOTION_LINES
  }

  get computeLineCount(): number {
    return this.computeCount
  }

  get motionLineCount(): number {
    return this.motionCount
  }

  getRegister(name: string): EbRegisterValue | undefined {
    return this.registers.get(name)
  }

  snapshotRegisters(): Readonly<Record<string, EbRegisterValue>> {
    const out: Record<string, EbRegisterValue> = {}
    for (const [k, v] of this.registers.entries()) out[k] = v
    return Object.freeze(out)
  }

  private resolveScalar(tok: string): { ok: true; value: number } | { ok: false; message: string } {
    if (STRICT_INT_TOKEN.test(tok)) {
      const n = Number(tok)
      if (!Number.isSafeInteger(n)) return { ok: false, message: `Integer literal '${tok}' overflows safe integer.` }
      return { ok: true, value: n }
    }
    if (SCALAR_REG_RE.test(tok)) {
      const reg = this.registers.get(tok)
      if (!reg) return { ok: false, message: `Undefined scalar register '${tok}'.` }
      if (reg.kind !== 'scalar') return { ok: false, message: `Type mismatch: '${tok}' is ${reg.kind}, expected scalar.` }
      return { ok: true, value: reg.value }
    }
    if (POINT_REG_RE.test(tok) || VECTOR_REG_RE.test(tok) || OBJ_REF_RE.test(tok)) {
      return { ok: false, message: `Type mismatch: '${tok}' cannot be used as a scalar.` }
    }
    return { ok: false, message: `Invalid scalar operand '${tok}'.` }
  }

  private resolvePoint(tok: string): { ok: true; value: readonly [number, number, number] } | { ok: false; message: string } {
    if (OBJ_REF_RE.test(tok)) {
      const obj = this.objects[tok]
      if (!obj) return { ok: false, message: `Unknown object reference '${tok}' in current observation snapshot.` }
      return { ok: true, value: obj }
    }
    if (POINT_REG_RE.test(tok)) {
      const reg = this.registers.get(tok)
      if (!reg) return { ok: false, message: `Undefined point register '${tok}'.` }
      if (reg.kind !== 'point') return { ok: false, message: `Type mismatch: '${tok}' is ${reg.kind}, expected point.` }
      return { ok: true, value: reg.value }
    }
    if (VECTOR_REG_RE.test(tok) || SCALAR_REG_RE.test(tok)) {
      return { ok: false, message: `Type mismatch: '${tok}' cannot be used as a point.` }
    }
    return { ok: false, message: `Invalid point operand '${tok}'.` }
  }

  private resolveVector(tok: string): { ok: true; value: readonly [number, number, number] } | { ok: false; message: string } {
    if (VECTOR_REG_RE.test(tok)) {
      const reg = this.registers.get(tok)
      if (!reg) return { ok: false, message: `Undefined vector register '${tok}'.` }
      if (reg.kind !== 'vector') return { ok: false, message: `Type mismatch: '${tok}' is ${reg.kind}, expected vector.` }
      return { ok: true, value: reg.value }
    }
    if (POINT_REG_RE.test(tok) || SCALAR_REG_RE.test(tok) || OBJ_REF_RE.test(tok)) {
      return { ok: false, message: `Type mismatch: '${tok}' cannot be used as a vector.` }
    }
    return { ok: false, message: `Invalid vector operand '${tok}'.` }
  }

  private assignRegister(
    dest: string,
    expectedKind: 'scalar' | 'point' | 'vector',
    value: EbRegisterValue,
    line: string,
  ): EmbodimentOpcodeParseResult {
    const pattern = expectedKind === 'scalar' ? SCALAR_REG_RE : expectedKind === 'point' ? POINT_REG_RE : VECTOR_REG_RE
    if (!pattern.test(dest)) {
      return {
        kind: 'invalid',
        message: `Invalid register destination '${dest}' in '${line}' (expected ${expectedKind} register ${expectedKind[0]}1..${expectedKind[0]}8).`,
      }
    }
    if (this.registers.has(dest)) {
      return {
        kind: 'invalid',
        message: `Duplicate assignment to register '${dest}' in '${line}' (registers are single-assignment per turn).`,
      }
    }
    this.computeCount++
    this.registers.set(dest, value)
    return { kind: 'computed', destination: dest, result: value }
  }

  /**
   * Parse and evaluate a single compute line (`add`, `sub`, `mul`, `offset`, `diff`, `translate`)
   * or expand a compact motion line (`move_to`, `move_delta`) with register references.
   * Returns `{ kind: 'not_opcode' }` for lines not belonging to register/compact syntax.
   */
  parseLine(line: string): EmbodimentOpcodeParseResult {
    const parts = line.trim().split(/\s+/)
    const verb = (parts[0] ?? '').toLowerCase()

    // 1. Compute verbs
    if (EB_REGISTER_COMPUTE_VERBS.has(verb)) {
      if (this.computeCount >= this.maxComputeLines) {
        return {
          kind: 'invalid',
          message: `Compute line budget exceeded (max ${this.maxComputeLines} compute lines per turn): ${line}`,
        }
      }

      if (verb === 'add' || verb === 'sub' || verb === 'mul') {
        if (parts.length !== 5 || parts[3] !== 'into') {
          return { kind: 'invalid', message: `Invalid compute syntax: ${line} (expected: ${verb} <a:int|n> <b:int|n> into <n1..n8>)` }
        }
        const a = this.resolveScalar(parts[1]!)
        if (!a.ok) return { kind: 'invalid', message: `${a.message} in '${line}'` }
        const b = this.resolveScalar(parts[2]!)
        if (!b.ok) return { kind: 'invalid', message: `${b.message} in '${line}'` }
        const res = verb === 'add' ? safeAdd(a.value, b.value, line) : verb === 'sub' ? safeSub(a.value, b.value, line) : safeMul(a.value, b.value, line)
        if (!res.ok) return { kind: 'invalid', message: res.message }
        return this.assignRegister(parts[4]!, 'scalar', Object.freeze({ kind: 'scalar', value: res.value }), line)
      }

      if (verb === 'offset') {
        if (parts.length !== 7 || parts[5] !== 'into') {
          return { kind: 'invalid', message: `Invalid compute syntax: ${line} (expected: offset <@k|p> <dx> <dy> <dz> into <p1..p8>)` }
        }
        const pt = this.resolvePoint(parts[1]!)
        if (!pt.ok) return { kind: 'invalid', message: `${pt.message} in '${line}'` }
        const dx = this.resolveScalar(parts[2]!)
        if (!dx.ok) return { kind: 'invalid', message: `${dx.message} in '${line}'` }
        const dy = this.resolveScalar(parts[3]!)
        if (!dy.ok) return { kind: 'invalid', message: `${dy.message} in '${line}'` }
        const dz = this.resolveScalar(parts[4]!)
        if (!dz.ok) return { kind: 'invalid', message: `${dz.message} in '${line}'` }
        const rx = safeAdd(pt.value[0], dx.value, line)
        const ry = safeAdd(pt.value[1], dy.value, line)
        const rz = safeAdd(pt.value[2], dz.value, line)
        if (!rx.ok) return { kind: 'invalid', message: rx.message }
        if (!ry.ok) return { kind: 'invalid', message: ry.message }
        if (!rz.ok) return { kind: 'invalid', message: rz.message }
        return this.assignRegister(
          parts[6]!,
          'point',
          Object.freeze({ kind: 'point', value: Object.freeze([rx.value, ry.value, rz.value] as const) }),
          line,
        )
      }

      if (verb === 'diff') {
        if (parts.length !== 5 || parts[3] !== 'into') {
          return { kind: 'invalid', message: `Invalid compute syntax: ${line} (expected: diff <@k|p> <@k|p> into <v1..v8>)` }
        }
        const a = this.resolvePoint(parts[1]!)
        if (!a.ok) return { kind: 'invalid', message: `${a.message} in '${line}'` }
        const b = this.resolvePoint(parts[2]!)
        if (!b.ok) return { kind: 'invalid', message: `${b.message} in '${line}'` }
        const rx = safeSub(a.value[0], b.value[0], line)
        const ry = safeSub(a.value[1], b.value[1], line)
        const rz = safeSub(a.value[2], b.value[2], line)
        if (!rx.ok) return { kind: 'invalid', message: rx.message }
        if (!ry.ok) return { kind: 'invalid', message: ry.message }
        if (!rz.ok) return { kind: 'invalid', message: rz.message }
        return this.assignRegister(
          parts[4]!,
          'vector',
          Object.freeze({ kind: 'vector', value: Object.freeze([rx.value, ry.value, rz.value] as const) }),
          line,
        )
      }

      if (verb === 'translate') {
        if (parts.length !== 5 || parts[3] !== 'into') {
          return { kind: 'invalid', message: `Invalid compute syntax: ${line} (expected: translate <@k|p> <v> into <p1..p8>)` }
        }
        const pt = this.resolvePoint(parts[1]!)
        if (!pt.ok) return { kind: 'invalid', message: `${pt.message} in '${line}'` }
        const vec = this.resolveVector(parts[2]!)
        if (!vec.ok) return { kind: 'invalid', message: `${vec.message} in '${line}'` }
        const rx = safeAdd(pt.value[0], vec.value[0], line)
        const ry = safeAdd(pt.value[1], vec.value[1], line)
        const rz = safeAdd(pt.value[2], vec.value[2], line)
        if (!rx.ok) return { kind: 'invalid', message: rx.message }
        if (!ry.ok) return { kind: 'invalid', message: ry.message }
        if (!rz.ok) return { kind: 'invalid', message: rz.message }
        return this.assignRegister(
          parts[4]!,
          'point',
          Object.freeze({ kind: 'point', value: Object.freeze([rx.value, ry.value, rz.value] as const) }),
          line,
        )
      }
    }

    // 2. Motion expansion (move_to / move_delta)
    if (verb === 'move_to') {
      if (this.motionCount >= this.maxMotionLines) {
        return {
          kind: 'invalid',
          message: `Motion line budget exceeded (max ${this.maxMotionLines} motion lines per turn): ${line}`,
        }
      }
      // Form A: move_to <pK|@k> <open|close> [yaw_deg|nK]
      if (parts.length === 3 || parts.length === 4) {
        const pt = this.resolvePoint(parts[1]!)
        if (!pt.ok) return { kind: 'invalid', message: `${pt.message} in '${line}'` }
        let yawPart = ''
        if (parts[3] !== undefined) {
          const yaw = this.resolveScalar(parts[3])
          if (!yaw.ok) return { kind: 'invalid', message: `${yaw.message} in '${line}'` }
          yawPart = ` ${yaw.value}`
        }
        const expanded = `move_to ${pt.value[0]} ${pt.value[1]} ${pt.value[2]} ${parts[2]}${yawPart}`
        const res = parseEbCompactMotionLine(expanded)
        if (res.kind === 'action') this.motionCount++
        return res
      }
      // Form B: move_to <X|nK> <Y|nK> <Z|nK> <open|close> [yaw_deg|nK]
      if (parts.length === 5 || parts.length === 6) {
        const x = this.resolveScalar(parts[1]!)
        if (!x.ok) return { kind: 'invalid', message: `${x.message} in '${line}'` }
        const y = this.resolveScalar(parts[2]!)
        if (!y.ok) return { kind: 'invalid', message: `${y.message} in '${line}'` }
        const z = this.resolveScalar(parts[3]!)
        if (!z.ok) return { kind: 'invalid', message: `${z.message} in '${line}'` }
        let yawPart = ''
        if (parts[5] !== undefined) {
          const yaw = this.resolveScalar(parts[5])
          if (!yaw.ok) return { kind: 'invalid', message: `${yaw.message} in '${line}'` }
          yawPart = ` ${yaw.value}`
        }
        const expanded = `move_to ${x.value} ${y.value} ${z.value} ${parts[4]}${yawPart}`
        const res = parseEbCompactMotionLine(expanded)
        if (res.kind === 'action') this.motionCount++
        return res
      }
      return parseEbCompactMotionLine(line)
    }

    if (verb === 'move_delta') {
      if (this.motionCount >= this.maxMotionLines) {
        return {
          kind: 'invalid',
          message: `Motion line budget exceeded (max ${this.maxMotionLines} motion lines per turn): ${line}`,
        }
      }
      // Form A: move_delta <vK> <open|close>
      if (parts.length === 3) {
        const vec = this.resolveVector(parts[1]!)
        if (!vec.ok) return { kind: 'invalid', message: `${vec.message} in '${line}'` }
        const expanded = `move_delta ${vec.value[0]} ${vec.value[1]} ${vec.value[2]} ${parts[2]}`
        const res = parseEbCompactMotionLine(expanded)
        if (res.kind === 'action') this.motionCount++
        return res
      }
      // Form B: move_delta <dX|nK> <dY|nK> <dZ|nK> <open|close>
      if (parts.length === 5) {
        const dx = this.resolveScalar(parts[1]!)
        if (!dx.ok) return { kind: 'invalid', message: `${dx.message} in '${line}'` }
        const dy = this.resolveScalar(parts[2]!)
        if (!dy.ok) return { kind: 'invalid', message: `${dy.message} in '${line}'` }
        const dz = this.resolveScalar(parts[3]!)
        if (!dz.ok) return { kind: 'invalid', message: `${dz.message} in '${line}'` }
        const expanded = `move_delta ${dx.value} ${dy.value} ${dz.value} ${parts[4]}`
        const res = parseEbCompactMotionLine(expanded)
        if (res.kind === 'action') this.motionCount++
        return res
      }
      return parseEbCompactMotionLine(line)
    }

    return { kind: 'not_opcode' }
  }

  /** Called when a native `eb_act` line is parsed in the same turn so motion budget counts it too. */
  consumeNativeMotionBudget(line: string): { ok: true } | { ok: false; message: string } {
    if (this.motionCount >= this.maxMotionLines) {
      return {
        ok: false,
        message: `Motion line budget exceeded (max ${this.maxMotionLines} motion lines per turn): ${line}`,
      }
    }
    this.motionCount++
    return { ok: true }
  }
}
