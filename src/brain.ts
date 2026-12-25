import { BRAIN_SYSTEM_PROMPT } from './prompts.ts'
import { mergeFacts } from './mode2-agent.ts'
import { compactEpochMessages, pruneOldImages, type Message, type Model, type Stats } from './llm.ts'
import sharp from 'sharp'
import { evaluateSuccessChecks } from './goal-queue.ts'
import type {
  ExploreSummaryPayload,
  Goal,
  GoalKind,
  HighResSnapshot,
  MotionPreviewCandidate,
  MotionPreviewOp,
  MotionPreviewStep,
  SpatialMemoryPatch,
  SpatialMemoryUpsert,
  TelemetryFrame,
} from './robot-types.ts'
import type { WakeBundle } from './wake-manager.ts'

export type QueueOperation = 'REPLACE_ALL' | 'PREEMPT_INSERT' | 'APPEND' | 'EXPLORE' | 'VIEW_BASE_DEPTH' | 'PREVIEW_MOTION' | 'TASK_DONE' | 'TASK_FAIL'

export type GoalPlan = {
  diagnosis: string
  facts_patch?: string[]
  spatial_memory_patch?: SpatialMemoryPatch
  queue_op: QueueOperation
  explore_objective?: string
  preview_candidates?: MotionPreviewCandidate[]
  preview_keep_level?: boolean
  request_recovery: boolean
  fail_reason?: string
  goals: Goal[]
}

export type ExploreStepDecision = {
  thought?: string
  end: boolean
  reason?: string
  actions: Array<{ op: string; args: unknown[] }>
  rawText: string
  usage?: Stats['usage']
}

export type ExploreReviewDecision = {
  summary: Omit<ExploreSummaryPayload, 'sessionId' | 'episodeId'>
  factsPatch: string[]
  spatialMemoryPatch?: SpatialMemoryPatch
  rawText: string
  usage?: Stats['usage']
}

export type BrainWakeContext = {
  episodeId: string
  epoch: number
  generation: number
  brainGeneration: number
}

type PendingBrainTurn = { userMessage: Message; compactedMessages?: Message[] }

export type BrainTurn = {
  plan: GoalPlan
  factsPatch: string[]
  spatialMemoryPatch?: SpatialMemoryPatch
  rawText: string
  usage?: Stats['usage']
  provider?: string
  ttftMs?: number
  totalMs?: number
  images: number
  wakeContext: BrainWakeContext
}

export type BrainEnvironment = {
  episodeId?: string
  task?: string
  clock?: Record<string, unknown>
  observationMode?: string
  workspace?: Record<string, unknown>
  calibration?: Record<string, unknown>
  physicsHz?: number
  controlHz?: number
  maxSteps?: number
  clockMode?: string
  timeScale?: number
  taskGoalCm?: number[]
}

export type BrainModel = Partial<Pick<Model, 'chat' | 'chatStream'>>
type ImagePart = { type: 'image_url'; image_url: { url: string } }
type TextPart = { type: 'text'; text: string }

const goalKinds = new Set<GoalKind>([
  'APPROACH', 'ALIGN', 'GRASP', 'TRANSPORT', 'PLACE', 'PUSH', 'INSPECT', 'RECOVER',
])
const queueOperations = new Set<QueueOperation>([
  'REPLACE_ALL', 'PREEMPT_INSERT', 'APPEND', 'EXPLORE', 'VIEW_BASE_DEPTH', 'PREVIEW_MOTION', 'TASK_DONE', 'TASK_FAIL',
])
const previewAllowedOps = new Set<MotionPreviewOp>([
  'move_delta', 'move_to', 'move_ee', 'descend', 'rotate', 'orient',
])
const holdProfiles = new Set(['off', 'fragile', 'normal', 'firm'])
const approachHints = new Set(['top_down', 'front', 'side', 'any'])

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function cloneMessage(message: Message): Message {
  if (!Array.isArray(message.content)) return { ...message }
  return {
    ...message,
    content: message.content.map((part) => part.type === 'image_url'
      ? { ...part, image_url: { ...part.image_url } }
      : { ...part }),
  }
}

function nonEmptyString(value: unknown, label: string, maxLength = 2000): string {
  if (typeof value !== 'string' || !value.trim() || value.length > maxLength) {
    throw new Error('Invalid Brain response: ' + label + ' must be a non-empty string.')
  }
  return value.trim()
}

function assertAllowedKeys(value: Record<string, unknown>, allowed: string[], label: string) {
  const known = new Set(allowed)
  for (const key of Object.keys(value)) {
    if (!known.has(key)) throw new Error('Invalid Brain response: unsupported ' + label + ' field ' + key + '.')
  }
}

function optionalString(value: unknown, label: string, maxLength = 2000) {
  if (value === undefined) return undefined
  return nonEmptyString(value, label, maxLength)
}

function stringArray(value: unknown, label: string, maxItems: number, maxLength = 1000): string[] {
  if (!Array.isArray(value) || value.length > maxItems) {
    throw new Error('Invalid Brain response: ' + label + ' must be an array with at most ' + maxItems + ' entries.')
  }
  return value.map((item, index) => nonEmptyString(item, label + '[' + index + ']', maxLength))
}

function parseJson(text: string): unknown {
  const trimmed = text.trim()
  const fenced = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i)
  try {
    return JSON.parse(fenced ? fenced[1] : trimmed)
  } catch {
    throw new Error('Invalid Brain response: output must be a JSON object.')
  }
}

function boundedNumber(value: unknown, label: string, minimum: number, maximum: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < minimum || value > maximum) {
    throw new Error(`Invalid Brain response: ${label} is outside its allowed range [${minimum}, ${maximum}].`)
  }
  return value
}

function validateConstraints(value: unknown, goalId: string): Goal['constraints'] {
  if (!isRecord(value)) throw new Error('Invalid Brain response: constraints are required for goal ' + goalId + '.')
  const allowed = new Set(['maxStepCm', 'speedScale', 'holdProfile', 'keepLevel', 'includeBaseDepth', 'forceStopN', 'touchStopN'])
  for (const key of Object.keys(value)) {
    if (!allowed.has(key)) throw new Error('Invalid Brain response: unsupported constraint ' + key + '.')
  }
  const constraints: Goal['constraints'] = {}
  if (value.maxStepCm !== undefined) constraints.maxStepCm = boundedNumber(value.maxStepCm, 'maxStepCm', 0.1, 10)
  if (value.speedScale !== undefined) constraints.speedScale = boundedNumber(value.speedScale, 'speedScale', 0.2, 1)
  if (value.holdProfile !== undefined) {
    if (typeof value.holdProfile !== 'string' || !holdProfiles.has(value.holdProfile)) {
      throw new Error('Invalid Brain response: holdProfile is unsupported.')
    }
    constraints.holdProfile = value.holdProfile as Goal['constraints']['holdProfile']
  }
  if (value.keepLevel !== undefined) {
    if (typeof value.keepLevel !== 'boolean') throw new Error('Invalid Brain response: keepLevel must be a boolean.')
    constraints.keepLevel = value.keepLevel
  }
  if (value.includeBaseDepth !== undefined) {
    if (typeof value.includeBaseDepth !== 'boolean') throw new Error('Invalid Brain response: includeBaseDepth must be a boolean.')
    constraints.includeBaseDepth = value.includeBaseDepth
  }
  if (value.forceStopN !== undefined) constraints.forceStopN = boundedNumber(value.forceStopN, 'forceStopN', 0.1, 15)
  if (value.touchStopN !== undefined) constraints.touchStopN = boundedNumber(value.touchStopN, 'touchStopN', 0.1, 2.5)
  return constraints
}

function validateSuccessChecks(value: unknown, goalId: string) {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.length > 8) {
    throw new Error('Invalid Brain response: successChecks must be an array with at most eight entries.')
  }
  for (const check of value) {
    if (!isRecord(check) || Object.keys(check).length !== 3) {
      throw new Error('Invalid Brain response: successChecks for ' + goalId + ' contain an unsupported shape.')
    }
    if (check.field === 'holdState') {
      if (check.op !== 'eq' || !['HOLDING', 'OPEN'].includes(String(check.value))) {
        throw new Error('Invalid Brain response: holdState checks must compare with HOLDING or OPEN.')
      }
    } else if (check.field === 'zCm') {
      if (check.op !== 'gte' || typeof check.value !== 'number' || !Number.isFinite(check.value) || check.value < -100 || check.value > 200) {
        throw new Error('Invalid Brain response: zCm checks must use a bounded finite gte value.')
      }
    } else {
      throw new Error('Invalid Brain response: successChecks use an unsupported field.')
    }
  }
  const schemaCheck = evaluateSuccessChecks(value, {})
  if (!schemaCheck.valid) throw new Error('Invalid Brain response: ' + schemaCheck.reason)
  return value as Goal['successChecks']
}

function validateGoal(value: unknown, epoch: number, usedIds: Set<string>): Goal {
  if (!isRecord(value)) throw new Error('Invalid Brain response: every goal must be an object.')
  assertAllowedKeys(value, [
    'goalId', 'kind', 'objective', 'visualAnchor', 'relevantFacts', 'approxTargetCm', 'approachHint',
    'constraints', 'successCriteria', 'successChecks', 'abortConditions', 'timeoutMs',
  ], 'goal')
  const goalId = nonEmptyString(value.goalId, 'goalId', 100)
  if (usedIds.has(goalId)) throw new Error('Invalid Brain response: duplicate goalId ' + goalId + '.')
  usedIds.add(goalId)
  if (typeof value.kind !== 'string' || !goalKinds.has(value.kind as GoalKind)) {
    throw new Error('Invalid Brain response: unsupported Goal kind for ' + goalId + '.')
  }
  const objective = nonEmptyString(value.objective, 'objective')
  const visualAnchor = nonEmptyString(value.visualAnchor, 'visualAnchor')
  const successCriteria = nonEmptyString(value.successCriteria, 'successCriteria')
  const timeoutMs = boundedNumber(value.timeoutMs, 'timeoutMs', 250, 120_000)
  if (!Number.isSafeInteger(timeoutMs)) throw new Error('Invalid Brain response: timeoutMs must be an integer.')
  const abortConditions = stringArray(value.abortConditions, 'abortConditions', 12, 500)
  const relevantFacts = value.relevantFacts === undefined ? undefined : stringArray(value.relevantFacts, 'relevantFacts', 2, 500)
  let approachHint: Goal['approachHint']
  if (value.approachHint !== undefined) {
    if (typeof value.approachHint !== 'string' || !approachHints.has(value.approachHint)) {
      throw new Error('Invalid Brain response: approachHint is unsupported.')
    }
    approachHint = value.approachHint as Goal['approachHint']
  }
  let approxTargetCm: Goal['approxTargetCm']
  if (value.approxTargetCm !== undefined) {
    if (!Array.isArray(value.approxTargetCm) || value.approxTargetCm.length !== 3) {
      throw new Error('Invalid Brain response: approxTargetCm must contain three coordinates.')
    }
    approxTargetCm = value.approxTargetCm.map((coordinate, index) => boundedNumber(coordinate, 'approxTargetCm[' + index + ']', -100, 100)) as Goal['approxTargetCm']
  }
  const checked = validateSuccessChecks(value.successChecks, goalId)
  if (checked?.length && value.kind === 'GRASP') {
    const checksHold = checked.some((c) => c.field === 'holdState' && c.value === 'HOLDING')
    const checksZ = checked.some((c) => c.field === 'zCm')
    const requiresLift = /\b(?:lift(?:ed|ing)?|raise(?:d|ing)?|elevat(?:e|ed|ing)|clear of the table|off the table|above the table)\b/i.test(
      objective + ' ' + successCriteria,
    )
    if (checksHold && !checksZ && requiresLift) {
      throw new Error(
        `Invalid Brain response: goal ${goalId} objective/successCriteria requires lifting/raising the object, ` +
          'so successChecks must also include {"field": "zCm", "op": "gte", "value": <number>} (or split GRASP and LIFT into separate goals).',
      )
    }
  }
  return {
    goalId,
    epoch,
    kind: value.kind as GoalKind,
    objective,
    visualAnchor,
    ...(relevantFacts && { relevantFacts }),
    ...(approxTargetCm && { approxTargetCm }),
    ...(approachHint && { approachHint }),
    constraints: validateConstraints(value.constraints, goalId),
    successCriteria,
    ...(checked && { successChecks: checked }),
    abortConditions,
    timeoutMs,
  }
}

function validateSpatialMemoryPatch(value: unknown): SpatialMemoryPatch | undefined {
  if (value === undefined) return undefined
  if (!isRecord(value)) throw new Error('Invalid Brain response: spatial_memory_patch must be an object.')
  assertAllowedKeys(value, ['upsert', 'delete'], 'spatial_memory_patch')
  const patch: SpatialMemoryPatch = {}
  if (value.delete !== undefined) {
    patch.delete = stringArray(value.delete, 'spatial_memory_patch.delete', 16, 64)
  }
  if (value.upsert !== undefined) {
    if (!Array.isArray(value.upsert) || value.upsert.length > 16) {
      throw new Error('Invalid Brain response: spatial_memory_patch.upsert must be an array with at most 16 entries.')
    }
    patch.upsert = value.upsert.map((entry, idx): SpatialMemoryUpsert => {
      if (!isRecord(entry)) throw new Error(`Invalid Brain response: spatial_memory_patch.upsert[${idx}] must be an object.`)
      assertAllowedKeys(
        entry,
        ['id', 'posCm', 'source', 'radiusCm', 'attached', 'axis3D', 'normalBase', 'endpointsCm', 'sizeCm', 'notes'],
        `spatial_memory_patch.upsert[${idx}]`,
      )
      const id = nonEmptyString(entry.id, `spatial_memory_patch.upsert[${idx}].id`, 64)
      if (!Array.isArray(entry.posCm) || entry.posCm.length !== 3) {
        throw new Error(`Invalid Brain response: spatial_memory_patch.upsert[${idx}].posCm must have 3 coordinates.`)
      }
      const posCm = entry.posCm.map((c, ci) =>
        boundedNumber(c, `spatial_memory_patch.upsert[${idx}].posCm[${ci}]`, -100, 100),
      ) as [number, number, number]
      const vec3Opt = (raw: unknown, field: string, min: number, max: number): [number, number, number] | undefined => {
        if (raw === undefined) return undefined
        if (!Array.isArray(raw) || raw.length !== 3) {
          throw new Error(`Invalid Brain response: spatial_memory_patch.upsert[${idx}].${field} must have 3 numbers.`)
        }
        return raw.map((c, ci) => boundedNumber(c, `${field}[${ci}]`, min, max)) as [number, number, number]
      }
      const axis3D = vec3Opt(entry.axis3D, 'axis3D', -1, 1)
      const normalBase = vec3Opt(entry.normalBase, 'normalBase', -1, 1)
      const sizeCm = vec3Opt(entry.sizeCm, 'sizeCm', 0.1, 100)
      let endpointsCm: [[number, number, number], [number, number, number]] | undefined
      if (entry.endpointsCm !== undefined) {
        if (!Array.isArray(entry.endpointsCm) || entry.endpointsCm.length !== 2) {
          throw new Error(`Invalid Brain response: spatial_memory_patch.upsert[${idx}].endpointsCm must have 2 3D points.`)
        }
        endpointsCm = [
          vec3Opt(entry.endpointsCm[0], 'endpointsCm[0]', -100, 100)!,
          vec3Opt(entry.endpointsCm[1], 'endpointsCm[1]', -100, 100)!,
        ]
      }
      const source = optionalString(entry.source, `spatial_memory_patch.upsert[${idx}].source`, 48)
      const notes = optionalString(entry.notes, `spatial_memory_patch.upsert[${idx}].notes`, 160)
      const radiusCm = entry.radiusCm === undefined
        ? undefined
        : boundedNumber(entry.radiusCm, `spatial_memory_patch.upsert[${idx}].radiusCm`, 0.5, 15)
      if (entry.attached !== undefined && typeof entry.attached !== 'boolean') {
        throw new Error(`Invalid Brain response: spatial_memory_patch.upsert[${idx}].attached must be a boolean.`)
      }
      return {
        id,
        posCm,
        ...(source && { source }),
        ...(radiusCm !== undefined && { radiusCm }),
        ...(entry.attached !== undefined && { attached: entry.attached }),
        ...(axis3D && { axis3D }),
        ...(normalBase && { normalBase }),
        ...(endpointsCm && { endpointsCm }),
        ...(sizeCm && { sizeCm }),
        ...(notes && { notes }),
      }
    })
  }
  return (patch.upsert?.length || patch.delete?.length) ? patch : undefined
}

function validatePreviewCandidates(value: unknown): MotionPreviewCandidate[] | undefined {
  if (value === undefined) return undefined
  if (!Array.isArray(value) || value.length < 1 || value.length > 4) {
    throw new Error('Invalid Brain response: preview_candidates must be an array with 1 to 4 entries.')
  }
  const usedIds = new Set<string>()
  return value.map((cand, idx): MotionPreviewCandidate => {
    if (!isRecord(cand)) throw new Error(`Invalid Brain response: preview_candidates[${idx}] must be an object.`)
    assertAllowedKeys(cand, ['id', 'steps'], `preview_candidates[${idx}]`)
    const id = nonEmptyString(cand.id, `preview_candidates[${idx}].id`, 64)
    if (usedIds.has(id)) throw new Error(`Invalid Brain response: duplicate preview candidate id ${id}.`)
    usedIds.add(id)
    if (!Array.isArray(cand.steps) || cand.steps.length < 1 || cand.steps.length > 8) {
      throw new Error(`Invalid Brain response: preview_candidates[${idx}].steps must have 1 to 8 entries.`)
    }
    const steps = cand.steps.map((step, sIdx): MotionPreviewStep => {
      if (!isRecord(step)) throw new Error(`Invalid Brain response: preview_candidates[${idx}].steps[${sIdx}] must be an object.`)
      assertAllowedKeys(step, ['op', 'args'], `preview_candidates[${idx}].steps[${sIdx}]`)
      if (typeof step.op !== 'string' || !previewAllowedOps.has(step.op as MotionPreviewOp)) {
        throw new Error(`Invalid Brain response: unsupported preview op ${String(step.op)}.`)
      }
      const op = step.op as MotionPreviewOp
      if (!Array.isArray(step.args)) {
        throw new Error(`Invalid Brain response: preview step ${op} args must be an array.`)
      }
      const nums = step.args.map((v, aIdx) => {
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new Error(`Invalid Brain response: preview step ${op} args[${aIdx}] must be a finite number.`)
        }
        return v
      })
      if (op === 'move_delta' || op === 'move_to' || op === 'move_ee') {
        if (nums.length !== 3 && nums.length !== 4) {
          throw new Error(`Invalid Brain response: preview ${op} requires 3 or 4 numeric args.`)
        }
        if (nums.length === 4) boundedNumber(nums[3], `${op}.speed`, 0.05, 1)
      } else if (op === 'descend') {
        if (nums.length !== 1 && nums.length !== 2) {
          throw new Error('Invalid Brain response: preview descend requires 1 or 2 numeric args.')
        }
        if (nums[0] < -30 || nums[0] >= 0) {
          throw new Error('Invalid Brain response: preview descend dz must be in [-30, 0).')
        }
        if (nums.length === 2) boundedNumber(nums[1], 'descend.touch', 0.01, 20)
      } else if (op === 'rotate') {
        if (nums.length !== 1) throw new Error('Invalid Brain response: preview rotate requires 1 numeric arg.')
        boundedNumber(nums[0], 'rotate.dyaw', -180, 180)
      } else if (op === 'orient') {
        if (nums.length !== 3) throw new Error('Invalid Brain response: preview orient requires 3 numeric args.')
        nums.forEach((v, ci) => boundedNumber(v, `orient[${ci}]`, -360, 360))
      }
      return { op, args: nums }
    })
    return { id, steps }
  })
}

function validatePlan(value: unknown, epoch: number, usedIds: Set<string>): GoalPlan {
  if (!isRecord(value)) throw new Error('Invalid Brain response: expected a JSON object.')
  assertAllowedKeys(value, ['diagnosis', 'facts_patch', 'spatial_memory_patch', 'queue_op', 'explore_objective', 'preview_candidates', 'preview_keep_level', 'request_recovery', 'fail_reason', 'goals'], 'plan')
  const diagnosis = nonEmptyString(value.diagnosis, 'diagnosis')
  if (typeof value.queue_op !== 'string' || !queueOperations.has(value.queue_op as QueueOperation)) {
    throw new Error('Invalid Brain response: queue_op is unsupported.')
  }
  if (typeof value.request_recovery !== 'boolean') {
    throw new Error('Invalid Brain response: request_recovery must be a boolean.')
  }
  const queueOp = value.queue_op as QueueOperation
  const factsPatch = value.facts_patch === undefined ? undefined : stringArray(value.facts_patch, 'facts_patch', 60, 1000)
  const spatialMemoryPatch = validateSpatialMemoryPatch(value.spatial_memory_patch)
  const exploreObjective = optionalString(value.explore_objective, 'explore_objective', 1000)
  const rawPreviewCandidates =
    queueOp !== 'PREVIEW_MOTION' && Array.isArray(value.preview_candidates) && value.preview_candidates.length === 0
      ? undefined
      : value.preview_candidates
  const previewCandidates = validatePreviewCandidates(rawPreviewCandidates)
  if (value.preview_keep_level !== undefined && typeof value.preview_keep_level !== 'boolean') {
    throw new Error('Invalid Brain response: preview_keep_level must be a boolean.')
  }
  const failReason = optionalString(value.fail_reason, 'fail_reason', 1000)
  if (queueOp === 'TASK_FAIL' && !failReason) throw new Error('Invalid Brain response: TASK_FAIL requires fail_reason.')
  if (queueOp === 'PREVIEW_MOTION' && !previewCandidates?.length) {
    throw new Error('Invalid Brain response: PREVIEW_MOTION requires 1 to 4 preview_candidates.')
  }
  if (!Array.isArray(value.goals) || value.goals.length > 40) {
    throw new Error('Invalid Brain response: goals must be an array with at most forty entries.')
  }
  const goals = value.goals.map((goal) => validateGoal(goal, epoch, usedIds))
  if (queueOp === 'TASK_DONE' || queueOp === 'TASK_FAIL' || queueOp === 'EXPLORE' || queueOp === 'VIEW_BASE_DEPTH' || queueOp === 'PREVIEW_MOTION') {
    if (goals.length) throw new Error('Invalid Brain response: terminal/explore/depth-view/preview queue operations cannot include goals.')
  } else if (!goals.length) {
    throw new Error('Invalid Brain response: queue operations require at least one goal.')
  }
  return {
    diagnosis,
    ...(factsPatch && { facts_patch: factsPatch }),
    ...(spatialMemoryPatch && { spatial_memory_patch: spatialMemoryPatch }),
    queue_op: queueOp,
    ...(exploreObjective && { explore_objective: exploreObjective }),
    ...(previewCandidates && { preview_candidates: previewCandidates }),
    ...(value.preview_keep_level !== undefined && { preview_keep_level: value.preview_keep_level }),
    request_recovery: value.request_recovery,
    ...(failReason && { fail_reason: failReason }),
    goals,
  }
}

export function formatFactsLedger(facts: string[]) {
  return facts.length ? facts.join('\n') : ''
}

async function imageUrl(value: unknown, fallbackWidth: number, fallbackHeight: number): Promise<string | undefined> {
  if (typeof value === 'string' && value) return value.startsWith('data:image/') ? value : 'data:image/jpeg;base64,' + value
  if (value instanceof Uint8Array) {
    const channels = value.byteLength === fallbackWidth * fallbackHeight * 3 ? 3 :
      value.byteLength === fallbackWidth * fallbackHeight * 4 ? 4 : undefined
    if (channels) {
      const image = await sharp(Buffer.from(value), {
        raw: { width: fallbackWidth, height: fallbackHeight, channels },
      }).jpeg({ quality: 85 }).toBuffer()
      return 'data:image/jpeg;base64,' + image.toString('base64')
    }
    return 'data:image/jpeg;base64,' + Buffer.from(value).toString('base64')
  }
  if (!Array.isArray(value) || !value.length) return undefined
  let rows: unknown = value
  while (Array.isArray(rows) && rows.length === 1 && Array.isArray(rows[0]) && Array.isArray(rows[0][0])) rows = rows[0]
  if (!Array.isArray(rows) || !rows.length || !Array.isArray(rows[0]) || !rows[0].length) return undefined
  const height = rows.length
  const width = rows[0].length
  const firstPixel = rows[0][0]
  const channels = Array.isArray(firstPixel) ? firstPixel.length : 1
  if (channels < 1 || channels > 4) return undefined
  const values: number[] = []
  for (const row of rows) {
    if (!Array.isArray(row) || row.length !== width) return undefined
    for (const pixel of row) {
      const valuesForPixel = Array.isArray(pixel) ? pixel : [pixel]
      if (valuesForPixel.length !== channels || !valuesForPixel.every((part) => typeof part === 'number' && Number.isFinite(part))) return undefined
      values.push(...valuesForPixel as number[])
    }
  }
  const image = await sharp(Buffer.from(values), {
    raw: { width: width || fallbackWidth, height: height || fallbackHeight, channels: channels as 1 | 2 | 3 | 4 },
  }).jpeg({ quality: 85 }).toBuffer()
  return 'data:image/jpeg;base64,' + image.toString('base64')
}

async function addSnapshotImages(parts: Array<TextPart | ImagePart>, snapshot: HighResSnapshot | undefined) {
  if (!snapshot) return
  const views: Array<[string, unknown, number, number]> = [
    ['base camera', snapshot.baseRgb, 640, 480],
    ['wrist camera', snapshot.wristRgb, 512, 512],
    ['side camera', snapshot.sideRgb, 640, 480],
  ]
  if (!views.some(([, image]) => image !== undefined) && snapshot.mosaicJpegB64) {
    views.push(['multi-view camera mosaic', snapshot.mosaicJpegB64, 512, 256])
  }
  if (snapshot.baseHeightRgb !== undefined) {
    views.push([
      'fixed base-camera height map Z in base frame (cm: 0=navy tabletop, 5=cyan, 10=green, 15=yellow, 20+=red, black=unknown, contour lines every 4 cm)',
      snapshot.baseHeightRgb,
      256,
      304,
    ])
  }
  for (const [name, raw, width, height] of views) {
    const url = await imageUrl(raw, width, height)
    if (!url) continue
    parts.push({ type: 'text', text: 'High-resolution view: ' + name + '.' })
    parts.push({ type: 'image_url', image_url: { url } })
  }
}

async function addFrameImage(parts: Array<TextPart | ImagePart>, frame: TelemetryFrame) {
  const url = frame.mosaicJpegB64
    ? await imageUrl(frame.mosaicJpegB64, 512, 256)
    : frame.mosaicJpeg
      ? await imageUrl(frame.mosaicJpeg, 512, 256)
      : undefined
  if (url) parts.push({ type: 'image_url', image_url: { url } })
}

function compactKeyframeSensor(sensor: TelemetryFrame['sensor'] | undefined) {
  if (!sensor || typeof sensor !== 'object') return sensor
  const {
    bodyMemory: _bm,
    spatialMemory: _sm,
    localHeightmap: _hm,
    reflexState: _rs,
    reflexMetrics: _rm,
    depthGridCm: _dg,
    lastRegion: _region,
    recentRegions: _regions,
    graspDepth: _grasp,
    lastPathCheck: _path,
    ...compact
  } = sensor
  return compact
}

export class Brain {
  private messages: Message[] = []
  private factsLedger: string[] = []
  private committedGoalIds = new Set<string>()
  private wakesSinceCompaction = 0
  private brainEpoch = 0
  private generation = 0
  private pendingTurns = new Map<string, PendingBrainTurn[]>()

  constructor(private readonly model: BrainModel) {}

  get brainMessages() {
    return this.messages.slice()
  }

  get facts() {
    return [...this.factsLedger]
  }

  get epoch() {
    return this.brainEpoch
  }

  reset(task: string, environment: BrainEnvironment = {}) {
    this.generation++
    this.brainEpoch = 0
    this.wakesSinceCompaction = 0
    this.factsLedger = []
    this.committedGoalIds.clear()
    this.pendingTurns.clear()
    this.messages = [
      { role: 'system', content: BRAIN_SYSTEM_PROMPT },
      {
        role: 'user',
        content: 'Task: ' + task + '\nFixed environment metadata: ' + JSON.stringify({
          episodeId: environment.episodeId,
          task: environment.task,
          clock: environment.clock ?? {},
          observationMode: environment.observationMode ?? 'sensors',
          physicsHz: environment.physicsHz,
          controlHz: environment.controlHz,
          maxSteps: environment.maxSteps,
          clockMode: environment.clockMode,
          timeScale: environment.timeScale,
          workspace: environment.workspace ?? {},
          calibration: environment.calibration ?? {},
          ...(environment.taskGoalCm !== undefined && { taskGoalCm: environment.taskGoalCm }),
        }),
      },
    ]
  }

  async plan(wakeBundle: WakeBundle, signal = AbortSignal.timeout(60_000)): Promise<BrainTurn> {
    if (this.messages.length < 2) throw new Error('Brain must be reset before planning.')
    signal.throwIfAborted()
    const wakeContext: BrainWakeContext = {
      episodeId: wakeBundle.episodeId ?? '',
      epoch: Number.isSafeInteger(wakeBundle.epoch) ? wakeBundle.epoch! : 0,
      generation: wakeBundle.wakeGeneration ?? 0,
      brainGeneration: this.generation,
    }
    this.wakesSinceCompaction++
    const userParts: Array<TextPart | ImagePart> = [{ type: 'text', text: this.formatWakeBundle(wakeBundle) }]
    await addSnapshotImages(userParts, wakeBundle.highResSnapshot)
    for (const frame of wakeBundle.causalKeyframes ?? []) {
      userParts.push({
        type: 'text',
        text: 'Causal keyframe #' + frame.observationId + ': ' + JSON.stringify({
          captureMonoMs: frame.captureMonoMs,
          sensor: compactKeyframeSensor(frame.sensor),
          rawSummary: frame.rawSummary,
        }),
      })
      await addFrameImage(userParts, frame)
    }
    const userMessage: Message = { role: 'user', content: userParts }
    let callMessages = [...this.messages.map(cloneMessage), userMessage]
    let compactedMessages: Message[] | undefined
    const initialImageCount = countImageParts(callMessages)
    if (this.wakesSinceCompaction > 6 || initialImageCount > 12) {
      compactEpochMessages(callMessages, formatFactsLedger(this.factsLedger), 2)
      pruneOldImages(callMessages)
      compactedMessages = callMessages
    }

    const imageCount = countImageParts(callMessages)
    let response = await this.callModel(callMessages, signal)
    signal.throwIfAborted()
    let parsed: GoalPlan | undefined
    let repairMessages: Message[] = [...callMessages]
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        parsed = validatePlan(parseJson(response.content), wakeContext.epoch, new Set(this.committedGoalIds))
        break
      } catch (validationError) {
        if (attempt >= 2) throw validationError
        repairMessages = [
          ...repairMessages,
          { role: 'assistant', content: response.content },
          {
            role: 'user',
            content:
              'Your previous JSON failed schema validation: ' +
              (validationError instanceof Error ? validationError.message : String(validationError)) +
              ' Return one valid JSON object matching the exact schema (queue_op REPLACE_ALL/APPEND/PREEMPT_INSERT requires at least one goal with a fresh goalId; speedScale must be in [0.2, 1.0]; or use TASK_DONE/TASK_FAIL with goals: []).',
          },
        ]
        response = await this.callModel(repairMessages, signal)
        signal.throwIfAborted()
      }
    }
    if (!parsed) throw new Error('Invalid Brain response: failed to produce a valid plan.')
    const factsPatch = [...(parsed.facts_patch ?? [])]
    const pending = this.pendingTurns.get(response.content) ?? []
    pending.push({ userMessage, ...(compactedMessages && { compactedMessages }) })
    this.pendingTurns.set(response.content, pending)
    return {
      plan: parsed,
      factsPatch,
      ...(parsed.spatial_memory_patch && { spatialMemoryPatch: parsed.spatial_memory_patch }),
      rawText: response.content,
      usage: response.usage,
      provider: response.provider,
      ttftMs: response.ttftMs,
      totalMs: response.totalMs,
      images: imageCount,
      wakeContext,
    }
  }

  commitTurn(rawText: string, factsPatch: string[]) {
    const pendingTurns = this.pendingTurns.get(rawText)
    const pending = pendingTurns?.shift()
    if (!pending) throw new Error('Cannot commit a Brain turn that is not pending.')
    if (!pendingTurns?.length) this.pendingTurns.delete(rawText)
    if (pending.compactedMessages) {
      this.messages = [...pending.compactedMessages]
      this.wakesSinceCompaction = 0
      this.brainEpoch++
    } else {
      this.messages.push(pending.userMessage)
    }
    this.factsLedger = mergeFacts(this.factsLedger, factsPatch)
    try {
      const parsed = parseJson(rawText)
      if (isRecord(parsed) && Array.isArray(parsed.goals)) {
        for (const goal of parsed.goals) {
          if (isRecord(goal) && typeof goal.goalId === 'string') this.committedGoalIds.add(goal.goalId)
        }
      }
    } catch {
      // A committed turn was already validated by plan(); its parsed goal IDs are only an index.
    }
    this.messages.push({ role: 'assistant', content: rawText })
  }

  discardTurn(rawText: string) {
    const pendingTurns = this.pendingTurns.get(rawText)
    if (!pendingTurns?.length) return false
    pendingTurns.shift()
    if (!pendingTurns.length) this.pendingTurns.delete(rawText)
    return true
  }

  async exploreStep(
    promptText: string,
    hdFrame: TelemetryFrame | undefined,
    signal = AbortSignal.timeout(60_000),
  ): Promise<ExploreStepDecision> {
    if (this.messages.length < 2) throw new Error('Brain must be reset before exploring.')
    signal.throwIfAborted()
    const userParts: Array<TextPart | ImagePart> = [{ type: 'text', text: promptText }]
    if (hdFrame) await addFrameImage(userParts, hdFrame)
    const userMessage: Message = { role: 'user', content: userParts }
    this.messages.push(userMessage)
    const response = await this.callModel(this.messages, signal)
    signal.throwIfAborted()
    this.messages.push({ role: 'assistant', content: response.content })
    let parsed: unknown
    try {
      parsed = parseJson(response.content)
    } catch {
      return { end: true, reason: 'explore_parse_error', actions: [], rawText: response.content, usage: response.usage }
    }
    if (!isRecord(parsed)) {
      return { end: true, reason: 'explore_invalid_object', actions: [], rawText: response.content, usage: response.usage }
    }
    const end = parsed.end === true || String(parsed.op ?? parsed.action ?? '').toUpperCase() === 'END'
    const actions: Array<{ op: string; args: unknown[] }> = []
    if (!end) {
      if (Array.isArray(parsed.actions)) {
        for (const item of parsed.actions) {
          if (isRecord(item) && typeof item.op === 'string') {
            const rawArgs = Array.isArray(item.args)
              ? item.args
              : item.op === 'preview_motion' && Array.isArray(item.candidates)
                ? item.candidates
                : undefined
            if (rawArgs) actions.push({ op: item.op, args: rawArgs })
          }
        }
      } else if (typeof (parsed.op ?? parsed.action) === 'string') {
        const op = String(parsed.op ?? parsed.action)
        const args = Array.isArray(parsed.args)
          ? parsed.args
          : op === 'preview_motion' && Array.isArray(parsed.candidates)
            ? parsed.candidates
            : []
        actions.push({ op, args })
      }
    }
    return {
      thought: typeof parsed.thought === 'string' ? parsed.thought : undefined,
      end: end || actions.length === 0,
      reason: typeof parsed.reason === 'string' ? parsed.reason : undefined,
      actions,
      rawText: response.content,
      usage: response.usage,
    }
  }

  async reviewExplore(
    promptText: string,
    resumeFrame: TelemetryFrame | undefined,
    signal = AbortSignal.timeout(60_000),
  ): Promise<ExploreReviewDecision> {
    if (this.messages.length < 2) throw new Error('Brain must be reset before reviewing explore.')
    signal.throwIfAborted()
    const userParts: Array<TextPart | ImagePart> = [{ type: 'text', text: promptText }]
    if (resumeFrame) await addFrameImage(userParts, resumeFrame)
    this.messages.push({ role: 'user', content: userParts })
    const response = await this.callModel(this.messages, signal)
    signal.throwIfAborted()
    this.messages.push({ role: 'assistant', content: response.content })
    let parsed: Record<string, unknown> = {}
    try {
      const obj = parseJson(response.content)
      if (isRecord(obj)) parsed = obj
    } catch {
      parsed = {}
    }
    const factsPatch = Array.isArray(parsed.facts_patch)
      ? parsed.facts_patch.filter((v): v is string => typeof v === 'string' && Boolean(v.trim()))
      : []
    if (factsPatch.length) this.factsLedger = mergeFacts(this.factsLedger, factsPatch)
    let spatialMemoryPatch: SpatialMemoryPatch | undefined
    try {
      spatialMemoryPatch = validateSpatialMemoryPatch(parsed.spatial_memory_patch)
    } catch {
      spatialMemoryPatch = undefined
    }
    const observations = Array.isArray(parsed.observations)
      ? parsed.observations
          .filter((o): o is Record<string, unknown> => isRecord(o) && typeof o.object === 'string' && typeof o.measurementId === 'number')
          .map((o) => ({ object: String(o.object), measurementId: Number(o.measurementId) }))
      : []
    const viewpoints = Array.isArray(parsed.viewpoints)
      ? parsed.viewpoints
          .filter((v): v is Record<string, unknown> => isRecord(v) && typeof v.observationId === 'number')
          .map((v) => ({
            observationId: Number(v.observationId),
            ...(typeof v.actionId === 'number' && { actionId: Number(v.actionId) }),
            purpose: typeof v.purpose === 'string' ? v.purpose : '',
          }))
      : []
    const strList = (val: unknown) => (Array.isArray(val) ? val.filter((x): x is string => typeof x === 'string') : [])
    const rawReadiness = typeof parsed.readiness === 'string' ? parsed.readiness.toUpperCase() : undefined
    const readiness = rawReadiness === 'COMPLETE' || rawReadiness === 'INCOMPLETE' ? rawReadiness : undefined
    return {
      summary: {
        ...(readiness && { readiness }),
        ...(strList(parsed.unresolved).length && { unresolved: strList(parsed.unresolved) }),
        observations,
        viewpoints,
        inferences: strList(parsed.inferences),
        experience: strList(parsed.experience),
        nextSteps: strList(parsed.nextSteps),
      },
      factsPatch,
      ...(spatialMemoryPatch && { spatialMemoryPatch }),
      rawText: response.content,
      usage: response.usage,
    }
  }

  private formatWakeBundle(bundle: WakeBundle) {
    const events = bundle.events.map((event) => ({ code: event.code, priority: event.priority, detail: event.detail, lockId: event.lockId }))
    return [
      'WakeBundle',
      'Episode: ' + String(bundle.episodeId ?? 'unknown'),
      'Plan epoch: ' + String(bundle.epoch ?? 0),
      ...(this.committedGoalIds.size ? ['Previously used goalIds (must use fresh unique IDs): ' + [...this.committedGoalIds].join(', ')] : []),
      'Events: ' + JSON.stringify(events),
      'Diagnosis context: ' + JSON.stringify({
        latestSensor: bundle.latestSensor,
        rawSummary: bundle.rawSummary,
        recentCerebellumObservations: bundle.recentCerebellumObservations ?? [],
        ...(bundle.recentMeasurements?.length ? { recentMeasurements: bundle.recentMeasurements } : {}),
        ...(bundle.recentRegions?.length ? { recentRegions: bundle.recentRegions } : {}),
        ...(bundle.exploreSummaries?.length ? { exploreSummaries: bundle.exploreSummaries } : {}),
        ...(bundle.motionPreview ? { motionPreview: bundle.motionPreview } : {}),
        snapshotError: bundle.snapshotError,
      }),
    ].join('\n')
  }

  private async callModel(
    messages: Message[],
    signal: AbortSignal,
  ): Promise<Pick<Stats, 'usage' | 'provider' | 'ttftMs' | 'totalMs'> & { content: string }> {
    if (this.model.chat) {
      const result = await this.model.chat(messages, [], signal)
      if (typeof result.content !== 'string' || !result.content.trim()) {
        throw new Error('Invalid Brain response: model returned no text content.')
      }
      return {
        content: result.content,
        usage: result.usage,
        provider: result.provider,
        ttftMs: result.ttftMs,
        totalMs: result.totalMs,
      }
    }
    if (!this.model.chatStream) throw new Error('Brain model must provide chat or chatStream.')
    const chunks: string[] = []
    const stats = await this.model.chatStream(messages, { signal, onDelta: (delta) => chunks.push(delta) })
    const content = chunks.join('')
    if (!content.trim()) throw new Error('Invalid Brain response: model returned no text content.')
    return {
      content,
      usage: stats.usage,
      provider: stats.provider,
      ttftMs: stats.ttftMs,
      totalMs: stats.totalMs,
    }
  }
}

function countImageParts(messages: Message[]) {
  return messages.reduce((count, message) => {
    if (!Array.isArray(message.content)) return count
    return count + message.content.filter((part) => part.type === 'image_url').length
  }, 0)
}
