/**
 * D2 Dual-Arm Coordinator (RUA_MANISKILL_DUAL_ARM.md §2 & §5).
 *
 * One Brain assigns arm-bound goals with predecessor dependencies to two independent
 * Cerebellum instances (left & right) that load the exact same role config/prompts
 * while keeping isolated conversation histories and reading the same WorldSnapshot.
 */

import { Cerebellum, type CerebellumTurn } from '../cerebellum/agent.ts'
import type { Model } from '../models/llm.ts'
import type {
  DualArmAction,
  DualArmGoal,
  DualArmId,
  DualArmReceipt,
  TelemetryFrame,
  WorldSnapshot,
} from '../contracts/robot-types.ts'

export type DualArmEnvAdapter = {
  syncGoal(goal: DualArmGoal, goalSeq: number): Promise<{ locked: boolean; status?: string; note?: string }>
  submitOpcode(action: DualArmAction): Promise<DualArmReceipt>
  captureWorldSnapshot(): Promise<WorldSnapshot>
}

export type DualArmCoordinatorOptions = {
  episodeId: string
  env: DualArmEnvAdapter
  cerebellumModel: Model
  maxTurnsPerGoal?: number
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
  private nextActionId = 1
  private goalSeq = 0
  private completedGoals = new Set<string>()
  private readonly lastReceiptByArm: Partial<Record<DualArmId, DualArmReceipt>> = {}

  constructor(options: DualArmCoordinatorOptions) {
    this.episodeId = options.episodeId
    this.env = options.env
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
        const goalView: DualArmGoal = {
          ...nextGoal,
          objective: `${nextGoal.objective}\n${sharedContextText}`,
        }
        const turn: CerebellumTurn = await cerebellum.run(goalView, frame)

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
