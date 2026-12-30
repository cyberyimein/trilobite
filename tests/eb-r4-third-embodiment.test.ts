import test from 'node:test'
import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { BrainModel } from '../src/brain/agent.ts'
import type { EmbodimentAdapter } from '../src/contracts/embodiment-adapter.ts'
import type {
  ActionReceipt,
  EvaluateResult,
  Goal,
  GoalAck,
  HighResSnapshot,
  PreemptAck,
  PreemptRequest,
  RecoveryAck,
  ResetResponse,
  RobotAction,
  TelemetryFrame,
} from '../src/contracts/robot-types.ts'
import { createEbEmbodimentAdapter } from '../src/embodiment/eb-adapter.ts'
import type { Model } from '../src/models/llm.ts'
import { PerceptionRouter } from '../src/perception/router.ts'
import { RuaAgent } from '../src/runtime/rua-agent.ts'
import type { RobotEnv, SubmitResult } from '../src/transport/robot-env.ts'
import { EmbodiedBenchRobotEnv } from '../src/transport/embodiedbench/index.ts'

// ---------------------------------------------------------------------------
// 1. Static architectural boundary audit (R4)
// ---------------------------------------------------------------------------

test('R4 static audit: shared core directories contain zero src/embodiment imports and zero eb-manipulation / sensor.eb branches', () => {
  const coreDirs = [
    'src/brain',
    'src/cerebellum',
    'src/perception',
    'src/runtime',
    'src/contracts',
  ]
  const violations: string[] = []

  for (const dir of coreDirs) {
    const absDir = join(process.cwd(), dir)
    for (const entry of readdirSync(absDir)) {
      if (!entry.endsWith('.ts')) continue
      const fullPath = join(absDir, entry)
      const content = readFileSync(fullPath, 'utf8')
      if (/from\s+['"][^'"]*embodiment\//.test(content)) {
        violations.push(`${dir}/${entry}: reverse import of src/embodiment/`)
      }
      if (content.includes('eb-manipulation')) {
        violations.push(`${dir}/${entry}: hardcoded 'eb-manipulation' reference`)
      }
      if (/\bsensor\??\.eb\b/.test(content)) {
        violations.push(`${dir}/${entry}: direct sensor.eb field access`)
      }
    }
  }

  assert.deepEqual(violations, [])
})

// ---------------------------------------------------------------------------
// 2. R4 Supplement: Same-clock-domain obsAgeMs & syncGoal timestamp stability
// ---------------------------------------------------------------------------

test('R4 supplement: obsAgeMs uses local client monotonic clock (immune to server clock skew) and syncGoal never refreshes receipt age', async () => {
  let stepCount = 0
  const fakeFetch = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
    if (url.endsWith('/reset')) {
      stepCount = 0
      return new Response(
        JSON.stringify({
          episodeId: 'ep-clock-1',
          evalSet: 'base',
          episodeIndex: 0,
          taskVariation: 'pick_cube_shape',
          instruction: 'pick cube',
          maxSteps: 15,
          observation: {
            episodeId: 'ep-clock-1',
            evalSet: 'base',
            episodeIndex: 0,
            taskVariation: 'pick_cube_shape',
            instruction: 'pick cube',
            step: 0,
            maxSteps: 15,
            observationId: 0,
            // Huge alien server clock value (different machine / different origin!)
            captureMonoMs: 999_999_999,
            terminated: false,
            truncated: false,
            frontRgbB64: '',
            imageFormat: 'jpeg',
            resolution: 500,
            annotations: { xyzAxes: true, detectionBoxes: true },
            avgObjCoord: { 'object 1': [40, 30, 12] },
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }
    if (url.endsWith('/step')) {
      stepCount++
      return new Response(
        JSON.stringify({
          actionSuccess: true,
          envFeedback: 'Last action is valid.',
          observation: {
            episodeId: 'ep-clock-1',
            evalSet: 'base',
            episodeIndex: 0,
            taskVariation: 'pick_cube_shape',
            instruction: 'pick cube',
            step: stepCount,
            maxSteps: 15,
            observationId: stepCount,
            captureMonoMs: 999_999_999 + stepCount * 1000,
            terminated: false,
            truncated: false,
            frontRgbB64: '',
            imageFormat: 'jpeg',
            resolution: 500,
            annotations: { xyzAxes: true, detectionBoxes: true },
            avgObjCoord: { 'object 1': [40, 30, 12] },
          },
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      )
    }
    throw new Error(`Unexpected fetch ${url} ${init?.method}`)
  }

  const env = new EmbodiedBenchRobotEnv({ baseUrl: 'http://fake-eb:8100', fetchImpl: fakeFetch })
  const reset = await env.reset('base:0')
  const resetCaptureMs = reset.observation!.captureMonoMs
  // Client local monotonic clock, NOT alien server 999_999_999!
  assert.ok(resetCaptureMs < 900_000_000, `Expected local monotonic clock, got ${resetCaptureMs}`)
  assert.equal((reset.observation!.sensor.eb as Record<string, unknown>).serverCaptureMonoMs, 999_999_999)

  // Wait ~35ms, then call syncGoal -> MUST NOT refresh captureMonoMs!
  await new Promise((r) => setTimeout(r, 35))
  const goal: Goal = {
    goalId: 'G-clock',
    epoch: 1,
    kind: 'GRASP',
    objective: 'Grasp cube',
    visualAnchor: 'cube',
    constraints: {},
    successCriteria: 'Done',
    abortConditions: [],
    timeoutMs: 15_000,
  }
  await env.syncGoal(goal, 1)
  assert.equal(env.latestTelemetry!.captureMonoMs, resetCaptureMs, 'syncGoal must NOT refresh observation receivedMonoMs')

  // Wait another ~25ms, then submit action -> obsAgeMs MUST be >= 50ms (never 0!)
  await new Promise((r) => setTimeout(r, 25))
  const sub = await env.submitOpcode({
    type: 'opcode',
    episodeId: reset.episodeId,
    epoch: 1,
    goalId: 'G-clock',
    batchId: 'b1',
    id: 1,
    observationId: env.latestTelemetry!.observationId,
    validForMs: 5000,
    dependsOn: [],
    op: 'eb_act',
    args: [40, 30, 12, 0, 60, 60, 1],
  })

  const obsAgeMs = sub.receipt.startedMonoMs! - sub.receipt.actionCaptureMonoMs!
  assert.ok(obsAgeMs >= 50, `Expected real obsAgeMs >= 50ms across reset+syncGoal+think, got ${obsAgeMs}ms`)
  assert.ok(obsAgeMs < 5000, `Expected local clock delta < 5000ms, got ${obsAgeMs}ms`)
  await env.close()
})

// ---------------------------------------------------------------------------
// 3. R4 Supplement: Step-based keyframe retention immune to LLM latency jitter
// ---------------------------------------------------------------------------

test('R4 supplement: EB step-based keyframe retention is identical under 10ms vs 15s inference delays, while ManiSkill stays time-based', () => {
  const ebAdapter = createEbEmbodimentAdapter()
  const makeEbFrame = (step: number, captureMonoMs: number): TelemetryFrame => ({
    episodeId: 'ep-kf',
    epoch: 1,
    goalId: 'G1',
    observationId: step + 1,
    captureMonoMs,
    mosaicJpegB64: `img-step-${step}`,
    sensor: {
      eb: {
        body: 'eb-manipulation',
        evalSet: 'base',
        episodeIndex: 0,
        taskVariation: 'pick',
        instruction: 'pick',
        step,
        maxSteps: 15,
        terminated: false,
        truncated: false,
        avgObjCoord: {},
      },
    },
  })

  const fastRouter = new PerceptionRouter('sensors', 10, 10_000, 500, {
    keyframeStepKey: ebAdapter.keyframeStepKey,
  })
  const slowRouter = new PerceptionRouter('sensors', 10, 10_000, 500, {
    keyframeStepKey: ebAdapter.keyframeStepKey,
  })

  for (let step = 0; step < 4; step++) {
    // Duplicate syncGoal frame on same step should deduplicate cleanly
    fastRouter.route(makeEbFrame(step, 1000 + step * 10))
    fastRouter.route(makeEbFrame(step, 1000 + step * 10 + 2))
    // 15,000ms between steps (> 10,000ms time retention window!)
    slowRouter.route(makeEbFrame(step, 1000 + step * 15_000))
    slowRouter.route(makeEbFrame(step, 1000 + step * 15_000 + 200))
  }

  const fastSteps = fastRouter.keyframes.map((f) => (f.sensor.eb as { step: number }).step)
  const slowSteps = slowRouter.keyframes.map((f) => (f.sensor.eb as { step: number }).step)
  assert.deepEqual(fastSteps, [0, 1, 2, 3])
  assert.deepEqual(slowSteps, [0, 1, 2, 3])

  // ManiSkill (no keyframeStepKey) preserves time-based pruning (> 10_000ms old frames pruned)
  const msRouter = new PerceptionRouter('sensors', 10, 10_000, 500)
  for (let i = 0; i < 4; i++) {
    msRouter.route({
      episodeId: 'ms-1',
      epoch: 1,
      goalId: 'G1',
      observationId: i + 1,
      captureMonoMs: 1000 + i * 15_000,
      mosaicJpegB64: `ms-${i}`,
      sensor: {},
    })
  }
  assert.equal(msRouter.keyframes.length, 1)
})

// ---------------------------------------------------------------------------
// 4. R4 Core Acceptance: 3rd Dummy Turn-Based Embodiment (GridWorld) with ZERO core edits
// ---------------------------------------------------------------------------

/**
 * Minimal 3rd embodiment ("GridWorld") defined 100% inside this test file:
 * - Custom opcode: `grid_move <dx> <dy>` where dx, dy in {-1, 0, 1}
 * - Custom observation payload: `sensor.grid` (NO `sensor.eb`, NO ManiSkill pose)
 * - Custom Goal contract: forbids `kind === 'PUSH'`
 * - Custom termination state: `sensor.grid.goalReached`
 *
 * Runs through unmodified Brain -> GoalQueue -> Cerebellum -> DecisionScheduler -> PerceptionRouter -> RuaAgent.
 */
class GridWorldRobotEnv implements RobotEnv {
  latestTelemetry?: TelemetryFrame
  readonly executedMoves: Array<[number, number]> = []
  private episodeId = ''
  private epoch = 0
  private goalId = ''
  private x = 0
  private y = 0
  private readonly targetX = 2
  private readonly targetY = 1
  private stepCount = 0
  private readonly maxSteps = 10
  private obsSeq = 0
  private listeners = new Set<(frame: TelemetryFrame) => void>()

  private buildFrame(): TelemetryFrame {
    this.obsSeq++
    const goalReached = this.x === this.targetX && this.y === this.targetY
    const budgetExhausted = this.stepCount >= this.maxSteps
    const frame: TelemetryFrame = {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalId: this.goalId,
      observationId: this.obsSeq,
      captureMonoMs: performance.now(),
      sensor: {
        grid: {
          pos: [this.x, this.y],
          target: [this.targetX, this.targetY],
          step: this.stepCount,
          maxSteps: this.maxSteps,
          goalReached,
          budgetExhausted,
        },
      },
    }
    this.latestTelemetry = frame
    return frame
  }

  private emitFrame(): TelemetryFrame {
    const frame = this.buildFrame()
    for (const l of this.listeners) l(frame)
    return frame
  }

  async reset(task: string): Promise<ResetResponse> {
    this.episodeId = 'grid-ep-1'
    this.epoch = 0
    this.goalId = ''
    this.x = 0
    this.y = 0
    this.stepCount = 0
    this.obsSeq = 0
    const obs = this.buildFrame()
    return {
      episodeId: this.episodeId,
      task: task || 'reach (2, 1)',
      maxSteps: this.maxSteps,
      clock: { mode: 'turn_based' },
      observation: obs,
    }
  }

  async health(): Promise<Record<string, unknown>> {
    return { ok: true, body: 'grid-world-dummy' }
  }

  async syncGoal(goal: Goal, goalSeq: number): Promise<GoalAck> {
    this.epoch = goal.epoch
    this.goalId = goal.goalId
    this.buildFrame()
    return {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalSeq,
      goalId: this.goalId,
      locked: false,
    }
  }

  async preempt(request: PreemptRequest): Promise<PreemptAck> {
    this.epoch = request.epoch
    return { ...request, cancelled: true }
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    const startedMonoMs = performance.now()
    const prevCapture = this.latestTelemetry?.captureMonoMs ?? startedMonoMs
    const dx = Number(action.args[0])
    const dy = Number(action.args[1])
    this.x += dx
    this.y += dy
    this.stepCount++
    this.executedMoves.push([dx, dy])
    const after = this.emitFrame()
    const receipt: ActionReceipt = {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalId: this.goalId,
      id: action.id,
      status: 'COMPLETED',
      actionObservationId: action.observationId,
      actionCaptureMonoMs: prevCapture,
      startedMonoMs,
      completedMonoMs: performance.now(),
      observationId: after.observationId,
    }
    return { receipt, telemetry: after }
  }

  async highResSnapshot(): Promise<HighResSnapshot> {
    return {
      episodeId: this.episodeId,
      sensor: this.latestTelemetry?.sensor ?? {},
    }
  }

  async requestRecovery(lockId: string): Promise<RecoveryAck> {
    return {
      episodeId: this.episodeId,
      requestId: 'req-1',
      lockId,
      approved: false,
      locked: false,
    }
  }

  async evaluate(): Promise<EvaluateResult> {
    const reached = this.x === this.targetX && this.y === this.targetY
    return {
      success: reached,
      score: reached ? 1 : 0,
      terminated: reached,
      truncated: !reached && this.stepCount >= this.maxSteps,
    }
  }

  subscribeTelemetry(listener: (frame: TelemetryFrame) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  async close(): Promise<void> {}
}

function createGridWorldAdapter(): EmbodimentAdapter {
  type GridSensor = {
    pos: [number, number]
    target: [number, number]
    step: number
    maxSteps: number
    goalReached: boolean
    budgetExhausted: boolean
  }
  const getGrid = (frame: TelemetryFrame | undefined) => frame?.sensor?.grid as GridSensor | undefined

  const adapter: EmbodimentAdapter = {
    parseOpcodeLine: (line: string) => {
      const parts = line.trim().split(/\s+/)
      if (parts[0]?.toLowerCase() !== 'grid_move') return { kind: 'not_opcode' }
      const dx = Number(parts[1])
      const dy = Number(parts[2])
      if (
        parts.length !== 3 ||
        !Number.isInteger(dx) ||
        !Number.isInteger(dy) ||
        Math.abs(dx) > 1 ||
        Math.abs(dy) > 1
      ) {
        return { kind: 'invalid', message: `Invalid grid_move: ${line} (dx, dy must be integers in [-1, 1])` }
      }
      return { kind: 'action', action: { op: 'grid_move', args: [dx, dy] } }
    },
    isAmbiguousObservation: (text: string) => /\bdo not\s+grid_move\b/i.test(text),
    validateBrainPlan: (plan) => {
      for (const g of plan.goals) {
        if (g.kind === 'PUSH') {
          throw new Error('Invalid Brain response: GridWorld does not support PUSH goals.')
        }
      }
    },
    formatCerebellumObservation: (frame) => {
      const g = getGrid(frame)
      if (!g) return '[GRID unavailable]'
      const last = frame.sensor.lastAction
      const lastLine = last
        ? `\nLAST_ACTION: ${last.op} -> ${last.status}${last.note ? ` (${last.note})` : ''}`
        : ''
      return `[GRID step=${g.step}/${g.maxSteps} pos=(${g.pos[0]},${g.pos[1]}) target=(${g.target[0]},${g.target[1]}) reached=${g.goalReached}]${lastLine}`
    },
    formatCerebellumGoalBrief: (goal) => ({
      GridGoal: { goalId: goal.goalId, objective: goal.objective },
    }),
    formatBrainResetMetadata: (envMeta) => ({
      body: 'grid-world-dummy',
      episodeId: envMeta.episodeId,
      task: envMeta.task,
      maxSteps: envMeta.maxSteps,
    }),
    formatBrainWakeBundle: (bundle) =>
      `GridWake ep=${bundle.episodeId} events=${JSON.stringify(bundle.events)} grid=${JSON.stringify(bundle.latestSensor?.grid)}`,
    formatBrainKeyframe: (frame) => ({
      captureMonoMs: frame.captureMonoMs,
      grid: getGrid(frame),
    }),
    keyframeStepKey: (frame) => getGrid(frame)?.step,
    extractTerminationState: (frame) => {
      const g = getGrid(frame)
      if (!g) return undefined
      return {
        terminated: g.goalReached,
        truncated: g.budgetExhausted,
        step: g.step,
        maxSteps: g.maxSteps,
      }
    },
    disableLookahead: true,
  }
  return Object.freeze(adapter)
}

test('R4 third embodiment: custom GridWorld body runs full RuaAgent (repair, active recovery, multi-step streaming, termination truncation) with zero core edits', async () => {
  const env = new GridWorldRobotEnv()
  const adapter = createGridWorldAdapter()

  let brainAttempts = 0
  const brainModel: BrainModel = {
    async chat() {
      brainAttempts++
      if (brainAttempts === 1) {
        // Disallowed PUSH goal -> adapter rejects, Brain JSON repair fixes it!
        return {
          content: JSON.stringify({
            diagnosis: 'Try pushing.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'GW-bad',
                kind: 'PUSH',
                objective: 'Push to target.',
                visualAnchor: 'target',
                constraints: {},
                successCriteria: 'Reached (2,1).',
                abortConditions: [],
                timeoutMs: 30_000,
              },
            ],
          }),
        }
      }
      return {
        content: JSON.stringify({
          diagnosis: 'Navigate from (0,0) to (2,1) via grid_move.',
          queue_op: 'REPLACE_ALL',
          request_recovery: false,
          goals: [
            {
              goalId: 'GW-1',
              kind: 'APPROACH',
              objective: 'Move to (2,1).',
              visualAnchor: 'target cell',
              constraints: {},
              successCriteria: 'pos == (2,1).',
              abortConditions: [],
              timeoutMs: 30_000,
            },
          ],
        }),
      }
    },
  }

  let cTurn = 0
  const cerebellumModel: Pick<Model, 'chatStream'> = {
    async chatStream(messages, { onDelta }) {
      cTurn++
      const promptText = JSON.stringify(messages)
      if (cTurn === 1) {
        // Invalid first line -> active turn-based recovery on SAME observation (no 30s wait!)
        onDelta('Out of bounds step.\ngrid_move 9 9\n')
      } else if (cTurn === 2) {
        assert.match(promptText, /same observation retry 1\/2/)
        assert.match(promptText, /pos=\(0,0\)/)
        // Multi-step streaming: (0,0) -> (1,0) -> (1,1)
        onDelta('Moving right then up.\ngrid_move 1 0\ngrid_move 0 1\n')
      } else {
        assert.match(promptText, /pos=\(1,1\)/)
        // Two steps streamed, step 1 hits (2,1) and terminates -> step 2 MUST be cancelled!
        onDelta('Stepping into target with trailing extra move.\ngrid_move 1 0\ngrid_move 1 0\n')
      }
      return {}
    },
  }

  const startMs = performance.now()
  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel,
    embodiment: adapter,
    brainPrompts: {
      systemPrompt: 'GridWorld Brain',
      jsonRepairTemplate: 'Fix invalid JSON: {{error}}',
      exploreStepInstructions: '',
      exploreReviewInstruction: '',
      dualArmSystemExtension: '',
      dualArmTaskBanner: '',
    },
    cerebellumPrompts: {
      systemPrompt: 'GridWorld Cerebellum: output grid_move dx dy',
      opcodeOnlySystemPrompt: 'GridWorld Cerebellum',
    },
    timeoutMs: 10_000,
  })

  const result = await agent.run('reach (2,1)', 'grid:2,1')
  const elapsedMs = performance.now() - startMs

  assert.equal(brainAttempts, 2) // 1 rejected PUSH + 1 repaired APPROACH
  assert.equal(cTurn, 3) // 1 invalid + 1 active retry (2 steps) + 1 terminating turn (1 step + 1 cancelled)
  assert.equal(result.status, 'done')
  assert.equal(result.evaluation?.success, true)
  assert.deepEqual(env.executedMoves, [
    [1, 0],
    [0, 1],
    [1, 0],
  ])
  const audit = agent.lastActionAuditSummary!
  assert.equal(audit.parseRejected, 1)
  assert.equal(audit.executedOk, 3)
  assert.equal(audit.cancelledUnsent, 1)
  assert.ok(elapsedMs < 2000, `Expected rapid turn-based execution without timeout wait, took ${elapsedMs}ms`)
})
