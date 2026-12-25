/**
 * D2 Dual-Arm Coordinator (RUA_MANISKILL_DUAL_ARM.md §2 & §5).
 *
 * One Brain assigns arm-bound goals with predecessor dependencies to two independent
 * Cerebellum instances (left & right) that load the exact same role config/prompts
 * while keeping isolated conversation histories and reading the same WorldSnapshot.
 */

import { Cerebellum, type CerebellumTurn } from '../cerebellum/agent.ts'
import type { Model } from '../models/llm.ts'
import type { Trace } from '../observability/trace.ts'
import type {
  DualArmAction,
  DualArmGoal,
  DualArmId,
  DualArmReceipt,
  EvaluateResult,
  TelemetryFrame,
  WorldSnapshot,
} from '../contracts/robot-types.ts'

export type DualArmEnvAdapter = {
  reset?(options?: { seed?: number; episodeId?: string }): Promise<{ episodeId: string; snapshot: WorldSnapshot }>
  syncGoal(goal: DualArmGoal, goalSeq: number): Promise<{ locked: boolean; status?: string; note?: string }>
  submitOpcode(action: DualArmAction): Promise<DualArmReceipt>
  captureWorldSnapshot(): Promise<WorldSnapshot>
  evaluate?(): Promise<EvaluateResult>
}

export class HttpDualArmEnvAdapter implements DualArmEnvAdapter {
  private readonly baseUrl: string
  constructor(baseUrl = process.env.MANISKILL_URL || 'http://127.0.0.1:8000') {
    this.baseUrl = baseUrl.replace(/\/+$/, '')
  }

  private async req<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(this.baseUrl + path, {
      ...init,
      headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) },
    })
    if (!res.ok) throw new Error(`DualArm HTTP ${res.status} on ${path}: ${await res.text()}`)
    return (await res.json()) as T
  }

  async reset(options?: { seed?: number; episodeId?: string }) {
    return this.req<{ episodeId: string; snapshot: WorldSnapshot }>('/reset', {
      method: 'POST',
      body: JSON.stringify(options ?? {}),
    })
  }

  async syncGoal(goal: DualArmGoal, goalSeq: number) {
    return this.req<{ locked: boolean; status?: string; note?: string }>('/sync_goal', {
      method: 'POST',
      body: JSON.stringify({
        armId: goal.armId,
        requestId: `sync-${goal.armId}-${goal.epoch}-${goalSeq}`,
        episodeId: goal.episodeId ?? '',
        epoch: goal.epoch,
        goalSeq,
        goalId: goal.goalId,
        constraints: goal.constraints,
      }),
    })
  }

  async submitOpcode(action: DualArmAction) {
    return this.req<DualArmReceipt>('/opcode', {
      method: 'POST',
      body: JSON.stringify({ ...action, includeImages: true }),
    })
  }

  async captureWorldSnapshot() {
    return this.req<WorldSnapshot>('/snapshot?include_images=true', { method: 'GET' })
  }

  async evaluate() {
    return this.req<EvaluateResult>('/evaluate', { method: 'POST', body: '{}' })
  }
}

export type DualArmCoordinatorOptions = {
  episodeId: string
  env: DualArmEnvAdapter
  cerebellumModel: Model
  maxTurnsPerGoal?: number
  trace?: Trace
}

export function formatArmWorldView(snapshot: WorldSnapshot, selfArm: DualArmId): string {
  const peerArm: DualArmId = selfArm === 'left' ? 'right' : 'left'
  const selfState = snapshot.arms[selfArm]
  const peerState = snapshot.arms[peerArm]
  const objLines = Object.entries(snapshot.objects).map(
    ([id, obj]) =>
      `  ${id}: posWorldCm=[${obj.posWorldCm.join(', ')}] holders=[${obj.holders.join(', ')}]`,
  )
  return [
    `WORLD_SNAPSHOT episodeId=${snapshot.episodeId} worldRevision=${snapshot.worldRevision} physicsStep=${snapshot.physicsStep} frame=${snapshot.frame}`,
    `self=${selfArm} peer=${peerArm} worldLocked=${snapshot.worldLocked}`,
    `SELF(${selfArm}): tcpWorldCm=[${selfState.tcpWorldCm.join(', ')}] tcpBaseCm=[${selfState.tcpBaseCm.join(', ')}] grasped=${selfState.grasped} gripWidthCm=${selfState.gripWidthCm} intent=${selfState.intent.state}`,
    `PEER(${peerArm}): tcpWorldCm=[${peerState.tcpWorldCm.join(', ')}] grasped=${peerState.grasped} gripWidthCm=${peerState.gripWidthCm} intent=${peerState.intent.state}`,
    ...(objLines.length ? ['OBJECTS:', ...objLines] : ['OBJECTS: none']),
  ].join('\n')
}

export function validateDualArmPlan(goals: DualArmGoal[]): { ok: true } | { ok: false; reason: string } {
  const ids = new Set<string>()
  for (const goal of goals) {
    if (goal.armId !== 'left' && goal.armId !== 'right') {
      return { ok: false, reason: `invalid_arm_id:${String((goal as { armId?: unknown }).armId)}` }
    }
    if (ids.has(goal.goalId)) {
      return { ok: false, reason: `duplicate_goal_id:${goal.goalId}` }
    }
    ids.add(goal.goalId)
  }
  const byId = new Map(goals.map((g) => [g.goalId, g]))
  for (const goal of goals) {
    for (const dep of goal.dependsOnGoalIds ?? []) {
      if (!byId.has(dep)) return { ok: false, reason: `unknown_dependency:${dep}` }
    }
  }
  // Cycle detection via 3-color DFS
  const color = new Map<string, 0 | 1 | 2>()
  const dfs = (id: string): boolean => {
    color.set(id, 1)
    for (const dep of byId.get(id)?.dependsOnGoalIds ?? []) {
      const c = color.get(dep) ?? 0
      if (c === 1) return true
      if (c === 0 && dfs(dep)) return true
    }
    color.set(id, 2)
    return false
  }
  for (const goal of goals) {
    if ((color.get(goal.goalId) ?? 0) === 0 && dfs(goal.goalId)) {
      return { ok: false, reason: `circular_dependency:${goal.goalId}` }
    }
  }
  return { ok: true }
}

export class DualArmCoordinator {
  readonly episodeId: string
  private readonly env: DualArmEnvAdapter
  private readonly cerebellums: Record<DualArmId, Cerebellum>
  private readonly maxTurnsPerGoal: number
  private readonly trace?: Trace
  private nextActionId = 1
  private goalSeq = 0
  private completedGoals = new Set<string>()
  private readonly lastReceiptByArm: Partial<Record<DualArmId, DualArmReceipt>> = {}

  constructor(options: DualArmCoordinatorOptions) {
    this.episodeId = options.episodeId
    this.env = options.env
    this.trace = options.trace
    // Both Cerebellums load the exact same role config & prompts with isolated conversation state
    this.cerebellums = {
      left: new Cerebellum(options.cerebellumModel),
      right: new Cerebellum(options.cerebellumModel),
    }
    this.maxTurnsPerGoal = options.maxTurnsPerGoal ?? 12
  }

  getCerebellum(armId: DualArmId): Cerebellum {
    return this.cerebellums[armId]
  }

  getLastReceipt(armId: DualArmId): DualArmReceipt | undefined {
    return this.lastReceiptByArm[armId]
  }

  async executeTurnTakingPlan(goals: DualArmGoal[]): Promise<{
    completedGoalIds: string[]
    failedGoalId?: string
    reason?: string
    lastSnapshot?: WorldSnapshot
  }> {
    const check = validateDualArmPlan(goals)
    if (!check.ok) return { completedGoalIds: [...this.completedGoals], reason: check.reason }

    const remaining = new Map(goals.map((g) => [g.goalId, g]))
    let snapshot = await this.env.captureWorldSnapshot()

    while (remaining.size > 0) {
      const nextGoal = [...remaining.values()].find((g) =>
        (g.dependsOnGoalIds ?? []).every((dep) => this.completedGoals.has(dep)),
      )
      if (!nextGoal) {
        return { completedGoalIds: [...this.completedGoals], reason: 'deadlocked_dependencies', lastSnapshot: snapshot }
      }

      const armId = nextGoal.armId
      this.goalSeq++
      const syncAck = await this.env.syncGoal(nextGoal, this.goalSeq)
      if (syncAck.locked || syncAck.status === 'FAILED' || syncAck.status === 'STALE') {
        return {
          completedGoalIds: [...this.completedGoals],
          failedGoalId: nextGoal.goalId,
          reason: syncAck.note ?? (syncAck.locked ? 'world_locked' : 'goal_sync_rejected'),
          lastSnapshot: snapshot,
        }
      }

      const cerebellum = this.cerebellums[armId]
      let goalDone = false

      for (let turnIdx = 0; turnIdx < this.maxTurnsPerGoal; turnIdx++) {
        snapshot = await this.env.captureWorldSnapshot()
        if (snapshot.worldLocked) {
          return {
            completedGoalIds: [...this.completedGoals],
            failedGoalId: nextGoal.goalId,
            reason: snapshot.worldLockReason ?? 'world_locked',
            lastSnapshot: snapshot,
          }
        }
        const armState = snapshot.arms[armId]
        const frame: TelemetryFrame = {
          episodeId: snapshot.episodeId,
          epoch: nextGoal.epoch,
          goalId: nextGoal.goalId,
          observationId: snapshot.worldRevision + 1,
          captureMonoMs: snapshot.physicsStep * 10,
          physicsStep: snapshot.physicsStep,
          ...(armState.mosaicJpegB64 ? { mosaicJpegB64: armState.mosaicJpegB64 } : {}),
          sensor: {
            eePosCm: armState.tcpBaseCm,
            eeRpyDeg: armState.tcpRpyDeg,
            holdState: armState.grasped ? 'HOLDING' : 'OPEN',
            gripWidthCm: armState.gripWidthCm,
            contactForceN: armState.contactForceN,
            reflexLocked: armState.locked,
          },
        }
        const sharedContextText = formatArmWorldView(snapshot, armId)
        if (armState.mosaicJpegB64) {
          this.trace?.frame(
            { jpeg: Buffer.from(armState.mosaicJpegB64, 'base64') },
            `[${armId.toUpperCase()} CEREBELLUM · ${nextGoal.goalId} · rev=${snapshot.worldRevision}] ${nextGoal.objective}`,
          )
        }
        this.trace?.robotSensor({
          observationId: frame.observationId,
          captureMonoMs: frame.captureMonoMs,
          physicsStep: frame.physicsStep,
          holdState: armState.grasped ? 'HOLDING' : 'OPEN',
          contactState: armState.contactForceN > 1 ? 'TOUCH' : 'FREE',
          zCm: armState.tcpWorldCm[2],
          locked: snapshot.worldLocked || armState.locked,
        })
        const goalView: DualArmGoal = {
          ...nextGoal,
          objective: `${nextGoal.objective}\n${sharedContextText}`,
        }
        const turn: CerebellumTurn = this.trace
          ? await this.trace.inferLayer('cerebellum', () => cerebellum.run(goalView, frame), {
              images: armState.mosaicJpegB64 ? 1 : 0,
              armId,
            })
          : await cerebellum.run(goalView, frame)
        if (turn.observation) {
          this.trace?.event('cerebellum_observation', { armId, goalId: nextGoal.goalId, observation: turn.observation })
        }

        for (const act of turn.actions) {
          const action: DualArmAction = {
            type: 'opcode',
            episodeId: this.episodeId,
            armId,
            epoch: nextGoal.epoch,
            goalId: nextGoal.goalId,
            batchId: `${armId}-${nextGoal.epoch}-${this.goalSeq}-${turnIdx}`,
            id: this.nextActionId++,
            observationId: frame.observationId,
            validForMs: 5000,
            dependsOn: [],
            op: act.op,
            args: act.args,
          }
          const receipt = await this.env.submitOpcode(action)
          this.trace?.robotAction({
            id: action.id,
            op: `[${armId}] ${action.op} ${action.args.join(' ')}`.trim(),
            status: receipt.status,
            staleRejected: receipt.status === 'STALE',
          })
          this.trace?.event('dual_arm_action', {
            armId,
            goalId: nextGoal.goalId,
            op: action.op,
            args: action.args,
            status: receipt.status,
            note: receipt.note,
            worldRevision: receipt.worldRevision,
            physicsStep: receipt.physicsStep,
          })
          // Strict correlation: reject cross-arm or stale receipt before updating arm state
          if (
            receipt.episodeId !== this.episodeId ||
            receipt.armId !== armId ||
            receipt.epoch !== nextGoal.epoch ||
            receipt.goalId !== nextGoal.goalId ||
            receipt.id !== action.id
          ) {
            return {
              completedGoalIds: [...this.completedGoals],
              failedGoalId: nextGoal.goalId,
              reason: 'receipt_correlation_mismatch',
              lastSnapshot: snapshot,
            }
          }
          this.lastReceiptByArm[armId] = receipt
          if (receipt.snapshot) snapshot = receipt.snapshot
          if (receipt.status !== 'COMPLETED') {
            return {
              completedGoalIds: [...this.completedGoals],
              failedGoalId: nextGoal.goalId,
              reason: receipt.note ?? receipt.status,
              lastSnapshot: snapshot,
            }
          }
        }

        if (turn.doneRequested) {
          goalDone = true
          break
        }
      }

      if (!goalDone) {
        return {
          completedGoalIds: [...this.completedGoals],
          failedGoalId: nextGoal.goalId,
          reason: 'goal_turn_budget_exhausted',
          lastSnapshot: snapshot,
        }
      }
      this.completedGoals.add(nextGoal.goalId)
      remaining.delete(nextGoal.goalId)
    }

    return { completedGoalIds: [...this.completedGoals], lastSnapshot: snapshot }
  }
}

export type DualArmAgentResult = {
  status: 'done' | 'failed'
  episodeId: string
  wakes: number
  completedGoalIds: string[]
  reason?: string
  evaluation?: EvaluateResult
}

const DUAL_ARM_BRAIN_SYSTEM = [
  'You are the high-level Brain for a dual-arm tabletop robot (left arm and right arm) sharing one physical world.',
  'Each arm has its own Cerebellum controller: left Cerebellum sees [BASE | LEFT WRIST] (and optional 3rd tile BASE DEPTH Z if you set constraints.includeBaseDepth=true); right Cerebellum sees [BASE | RIGHT WRIST] (and optional 3rd tile BASE DEPTH Z).',
  'Assign turn-taking subgoals with explicit armId ("left" or "right") and optional dependsOnGoalIds.',
  'Return STRICT JSON ONLY: {"diagnosis": string, "queue_op": "REPLACE_ALL"|"TASK_DONE"|"TASK_FAIL", "goals": [{"goalId": string, "armId": "left"|"right", "dependsOnGoalIds": string[], "kind": "ALIGN"|"GRASP"|"TRANSPORT"|"PLACE"|"INSPECT", "objective": string, "visualAnchor": string, "constraints": {"maxStepCm": number, "speedScale": number, "includeBaseDepth": boolean}, "successCriteria": string}]}',
].join('\n')

function extractJsonObject(raw: string): Record<string, unknown> | null {
  const start = raw.indexOf('{')
  const end = raw.lastIndexOf('}')
  if (start < 0 || end <= start) return null
  try {
    return JSON.parse(raw.slice(start, end + 1)) as Record<string, unknown>
  } catch {
    return null
  }
}

export class DualArmAgent {
  private readonly env: DualArmEnvAdapter
  private readonly brainModel: Pick<Model, 'chat'>
  private readonly cerebellumModel: Model
  private readonly maxWakes: number
  private readonly maxTurnsPerGoal: number
  private readonly trace?: Trace

  constructor(options: {
    env: DualArmEnvAdapter
    brainModel: Pick<Model, 'chat'>
    cerebellumModel: Model
    maxWakes?: number
    maxTurnsPerGoal?: number
    trace?: Trace
  }) {
    this.env = options.env
    this.brainModel = options.brainModel
    this.cerebellumModel = options.cerebellumModel
    this.maxWakes = options.maxWakes ?? 6
    this.maxTurnsPerGoal = options.maxTurnsPerGoal ?? 12
    this.trace = options.trace
  }

  async run(taskPrompt: string, seed = 0): Promise<DualArmAgentResult> {
    if (!this.env.reset) throw new Error('DualArmAgent requires env.reset()')
    const resetRes = await this.env.reset({ seed })
    const episodeId = resetRes.episodeId
    let snapshot = resetRes.snapshot
    const coordinator = new DualArmCoordinator({
      episodeId,
      env: this.env,
      cerebellumModel: this.cerebellumModel,
      maxTurnsPerGoal: this.maxTurnsPerGoal,
      trace: this.trace,
    })

    const completedAll: string[] = []
    let epoch = 0
    let lastReason: string | undefined

    for (let wake = 1; wake <= this.maxWakes; wake++) {
      snapshot = await this.env.captureWorldSnapshot()
      if (snapshot.brainTriViewJpegB64) {
        this.trace?.frame(
          { jpeg: Buffer.from(snapshot.brainTriViewJpegB64, 'base64') },
          `[BRAIN WAKE #${wake} · rev=${snapshot.worldRevision}] left=${JSON.stringify(snapshot.arms.left.tcpWorldCm)} right=${JSON.stringify(snapshot.arms.right.tcpWorldCm)}`,
        )
      }
      const userParts: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = [
        {
          type: 'text',
          text: [
            `TASK: ${taskPrompt}`,
            `WAKE #${wake}/${this.maxWakes} | completedGoals=${JSON.stringify(completedAll)} | lastNote=${lastReason ?? 'none'}`,
            formatArmWorldView(snapshot, 'left'),
            'Plan the next dual-arm subgoals (or TASK_DONE if the task is finished).',
          ].join('\n'),
        },
      ]
      if (snapshot.brainTriViewJpegB64) {
        userParts.push({
          type: 'image_url',
          image_url: { url: `data:image/jpeg;base64,${snapshot.brainTriViewJpegB64}` },
        })
      }
      const reply = this.trace
        ? await this.trace.inferLayer(
            'brain',
            () =>
              this.brainModel.chat(
                [
                  { role: 'system', content: DUAL_ARM_BRAIN_SYSTEM },
                  { role: 'user', content: userParts },
                ],
                [],
                AbortSignal.timeout(60_000),
              ),
            { images: snapshot.brainTriViewJpegB64 ? 1 : 0 },
          )
        : await this.brainModel.chat(
            [
              { role: 'system', content: DUAL_ARM_BRAIN_SYSTEM },
              { role: 'user', content: userParts },
            ],
            [],
            AbortSignal.timeout(60_000),
          )
      const parsed = extractJsonObject(reply.content ?? '')
      this.trace?.event('brain_plan', { wake, diagnosis: parsed?.diagnosis, queueOp: parsed?.queue_op, goalsCount: Array.isArray(parsed?.goals) ? parsed.goals.length : 0 })
      if (!parsed) {
        lastReason = 'invalid_brain_json'
        continue
      }
      const op = String(parsed.queue_op ?? '')
      if (op === 'TASK_DONE' || op === 'TASK_FAIL') {
        const evaluation = await this.env.evaluate?.()
        return {
          status: op === 'TASK_DONE' ? 'done' : 'failed',
          episodeId,
          wakes: wake,
          completedGoalIds: completedAll,
          reason: String(parsed.diagnosis ?? op),
          evaluation,
        }
      }
      epoch++
      const rawGoals = Array.isArray(parsed.goals) ? parsed.goals : []
      const goals: DualArmGoal[] = rawGoals
        .filter((g): g is Record<string, unknown> => !!g && typeof g === 'object')
        .map((g, idx) => ({
          episodeId,
          goalId: String(g.goalId || `G${epoch}_${idx + 1}`),
          armId: g.armId === 'right' ? 'right' : 'left',
          dependsOnGoalIds: Array.isArray(g.dependsOnGoalIds) ? g.dependsOnGoalIds.map(String) : [],
          epoch,
          kind: (['ALIGN', 'GRASP', 'TRANSPORT', 'PLACE', 'INSPECT'].includes(String(g.kind)) ? String(g.kind) : 'TRANSPORT') as DualArmGoal['kind'],
          objective: String(g.objective || 'Execute step'),
          visualAnchor: String(g.visualAnchor || 'target'),
          constraints: {
            maxStepCm: Number((g.constraints as Record<string, unknown> | undefined)?.maxStepCm ?? 8),
            speedScale: Number((g.constraints as Record<string, unknown> | undefined)?.speedScale ?? 0.6),
            includeBaseDepth: Boolean((g.constraints as Record<string, unknown> | undefined)?.includeBaseDepth ?? false),
          },
          successCriteria: String(g.successCriteria || 'Step complete.'),
          abortConditions: [],
          timeoutMs: 15_000,
        }))
      if (!goals.length) {
        lastReason = 'empty_goals'
        continue
      }
      const execRes = await coordinator.executeTurnTakingPlan(goals)
      for (const gid of execRes.completedGoalIds) {
        if (!completedAll.includes(gid)) completedAll.push(gid)
      }
      lastReason = execRes.reason ?? 'plan_completed'
    }

    const evaluation = await this.env.evaluate?.()
    return {
      status: evaluation?.success ? 'done' : 'failed',
      episodeId,
      wakes: this.maxWakes,
      completedGoalIds: completedAll,
      reason: lastReason ?? 'max_wakes_reached',
      evaluation,
    }
  }
}
