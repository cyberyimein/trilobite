import test from 'node:test'
import assert from 'node:assert/strict'
import { EXPLORE_MAX_MODEL_TURNS, formatExploreStepPrompt } from '../src/brain/context.ts'
import { PerceptionRouter } from '../src/perception/index.ts'
import {
  MockRobotEnv,
  matchesPreemptAck,
  matchesRecoveryAck,
  matchesTerminalReceipt,
  normalizeEvaluateResult,
  normalizeHighResSnapshot,
  normalizeResetResponse,
} from '../src/transport/robot-env.ts'
import {
  EXPLORE_TILE_SIZE_PX,
  NORMAL_TILE_SIZE_PX,
  StreamingRobotOpcodeParser,
  pixelMaxCoord,
} from '../src/contracts/robot-opcode.ts'
import { RuaAgent } from '../src/runtime/rua-agent.ts'
import type { BrainModel } from '../src/brain/agent.ts'
import type { Model } from '../src/models/llm.ts'
import type { RobotAction } from '../src/contracts/robot-types.ts'

test('P2: EXPLORE_MAX_MODEL_TURNS is decoupled from PC action count when batching read-only queries', async () => {
  assert.equal(EXPLORE_MAX_MODEL_TURNS, 12)
  const samplePrompt = formatExploreStepPrompt({
    sessionId: 'exp-1',
    step: 1,
    maxSteps: EXPLORE_MAX_MODEL_TURNS,
    objective: 'Measure corners',
    observationId: 1,
    collectedMeasurements: [],
    collectedActions: [],
  })
  assert.match(samplePrompt, /step 1\/12, native 512x512 HD, pixels u,v in 0\.\.511 per tile/)

  // 2 model turns x 4 batched measure_pixel = 8 PC actions, then 3rd model turn ends cleanly.
  let modelTurns = 0
  let pcActionCount = 0
  let endReasonSeen = ''
  const env = new MockRobotEnv()
  const baseReset = env.reset.bind(env)
  env.reset = async (...args) => baseReset(...args)
  env.evaluate = async () => ({ success: true, score: 1, terminated: true, truncated: false })
  env.exploreStart = async (req) => ({
    ok: true,
    sessionId: 'sess-batch',
    episodeId: req.episodeId,
    state: 'EXPLORING',
    startObservationId: 1,
    observation: env.latestTelemetry,
  })
  env.exploreAction = async (req) => {
    pcActionCount++
    return {
      sessionId: req.sessionId,
      actionId: req.actionId,
      op: req.op,
      status: 'COMPLETED',
      observationId: req.observationId,
      measurement: { camera: 'base', u: 100, v: 100, xCm: 10, yCm: 2, surfaceZCm: 5, tcpZCm: 15, verticalGapCm: 10, confidence: 'high' },
    }
  }
  env.exploreEnd = async (req) => {
    endReasonSeen = req.reason
    return {
      ok: true,
      sessionId: req.sessionId,
      state: 'REVIEWING',
      returnResult: 'VERIFIED',
      sceneCheck: 'UNCHANGED',
      observation: env.latestTelemetry,
    }
  }
  env.exploreSummary = async (payload) => ({
    ok: true,
    sessionId: payload.sessionId,
    state: 'NORMAL',
    summary: { readiness: 'COMPLETE' },
  })

  let brainCall = 0
  const brainModel: BrainModel = {
    async chat() {
      brainCall++
      if (brainCall === 1) {
        return {
          content: JSON.stringify({
            diagnosis: 'Need HD measurements.',
            queue_op: 'EXPLORE',
            explore_objective: 'Batch measure 8 pixels.',
            request_recovery: false,
            goals: [],
          }),
        }
      }
      if (brainCall === 2 || brainCall === 3) {
        modelTurns++
        return {
          content: JSON.stringify({
            thought: `Batch ${modelTurns}`,
            actions: [
              { op: 'measure_pixel', args: ['base', 100, 100] },
              { op: 'measure_pixel', args: ['base', 120, 100] },
              { op: 'measure_pixel', args: ['base', 140, 100] },
              { op: 'measure_pixel', args: ['base', 160, 100] },
            ],
          }),
        }
      }
      if (brainCall === 4) {
        modelTurns++
        return { content: JSON.stringify({ thought: 'Done measuring.', end: true, reason: 'batch_complete' }) }
      }
      if (brainCall === 5) {
        return { content: JSON.stringify({ readiness: 'COMPLETE', observations: [], inferences: ['ok'] }) }
      }
      return {
        content: JSON.stringify({
          diagnosis: 'Complete.',
          queue_op: 'TASK_DONE',
          request_recovery: false,
          goals: [],
        }),
      }
    },
  }
  const cerebellumModel: Pick<Model, 'chatStream'> = {
    async chatStream(_m, { onDelta }) {
      onDelta('wait\n')
      return {}
    },
  }

  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel,
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const res = await agent.run('Batch explore test', 'PickCube-v1')
  assert.equal(res.status, 'done')
  assert.equal(modelTurns, 3, 'Model took 3 turns (2 batched turns + 1 end turn)')
  assert.equal(pcActionCount, 8, 'PC executed 8 total read-only actions across 2 batched turns')
  assert.equal(endReasonSeen, 'batch_complete')
})

test('P2: image dimensions and derived pixel bounds (256x256 and 512x512)', () => {
  assert.equal(NORMAL_TILE_SIZE_PX, 256)
  assert.equal(EXPLORE_TILE_SIZE_PX, 512)
  assert.equal(pixelMaxCoord(NORMAL_TILE_SIZE_PX), 255)
  assert.equal(pixelMaxCoord(EXPLORE_TILE_SIZE_PX), 511)

  const parse = (line: string) => {
    const p = new StreamingRobotOpcodeParser()
    p.feed(line + '\n')
    p.flush()
    return p
  }

  // Valid edge pixels on 256x256 tile: 0 and 255
  for (const cmd of [
    'measure_pixel 0 0',
    'measure_pixel 255 255',
    'measure_pixel base 0 255',
    'measure_pixel wrist 255 0 8',
    'align_pixel base 0 255',
  ]) {
    const parsed = parse(cmd)
    assert.equal(parsed.errors.length, 0, `Expected valid command: ${cmd}`)
    assert.equal(parsed.actions.length, 1)
  }

  // Out-of-bounds pixels on 256x256 tile: -1 and 256
  for (const cmd of [
    'measure_pixel -1 0',
    'measure_pixel 256 0',
    'measure_pixel base 0 -1',
    'measure_pixel wrist 0 256',
    'measure_pixel wrist 256 128 8',
    'align_pixel base 256 0',
  ]) {
    const parsed = parse(cmd)
    assert.equal(parsed.actions.length, 0, `Expected out-of-bounds rejection: ${cmd}`)
    assert.ok(parsed.errors.length > 0)
  }
})

test('P2: valid and invalid cross-end wire payloads', () => {
  // Valid reset response
  const reset = normalizeResetResponse({ episodeId: 'ep-wire-1', task: 'PickCube-v1', clock: { mode: 'paused' } })
  assert.equal(reset.episodeId, 'ep-wire-1')
  // Invalid reset response (missing episodeId)
  assert.throws(() => normalizeResetResponse({ task: 'PickCube-v1' }), /missing episodeId/)
  assert.throws(() => normalizeResetResponse(null), /missing episodeId/)

  // Valid & invalid HighResSnapshot
  const snap = normalizeHighResSnapshot({ episodeId: 'ep-1', baseRgb: 'ZmFrZQ==' })
  assert.equal(snap.type, 'snapshot')
  assert.deepEqual(normalizeHighResSnapshot('not-an-object'), { type: 'snapshot' })

  // EvaluateResult normalization (valid bool, score fallback, invalid object)
  assert.equal(normalizeEvaluateResult({ success: true, score: 1 }).success, true)
  assert.equal(normalizeEvaluateResult({ score: 0.5 }).success, false)
  assert.equal(normalizeEvaluateResult(null).success, undefined)

  // Terminal receipt correlation: valid vs mismatched epoch/goalId/id/non-terminal status
  const action: RobotAction = {
    type: 'opcode',
    episodeId: 'ep-1',
    epoch: 2,
    goalId: 'G2',
    batchId: 'b1',
    id: 5,
    observationId: 10,
    validForMs: 900,
    dependsOn: [],
    op: 'move_delta',
    args: [1, 0, 0],
  }
  assert.equal(
    matchesTerminalReceipt(action, { type: 'receipt', episodeId: 'ep-1', epoch: 2, goalId: 'G2', id: 5, status: 'COMPLETED' }),
    true,
  )
  assert.equal(
    matchesTerminalReceipt(action, { type: 'receipt', episodeId: 'ep-1', epoch: 2, goalId: 'G2', id: 5, status: 'QUEUED' }),
    false,
  )
  assert.equal(
    matchesTerminalReceipt(action, { type: 'receipt', episodeId: 'ep-1', epoch: 1, goalId: 'G2', id: 5, status: 'COMPLETED' }),
    false,
  )

  // Recovery & preempt ack correlation
  assert.equal(
    matchesRecoveryAck('ep-1', 'req-1', 'lock-1', { type: 'recovery_ack', episodeId: 'ep-1', requestId: 'req-1', lockId: 'lock-1' }),
    true,
  )
  assert.equal(
    matchesRecoveryAck('ep-1', 'req-1', 'lock-1', { type: 'recovery_ack', episodeId: 'ep-1', requestId: 'req-1', lockId: 'lock-2' }),
    false,
  )
  assert.equal(
    matchesPreemptAck(
      { episodeId: 'ep-1', epoch: 2, goalId: 'G2' },
      'preempt-1',
      { type: 'preempt_ack', requestId: 'preempt-1', episodeId: 'ep-1', epoch: 2, goalId: 'G2' },
    ),
    true,
  )
  assert.equal(
    matchesPreemptAck(
      { episodeId: 'ep-1', epoch: 2, goalId: 'G2' },
      'preempt-1',
      { type: 'preempt_ack', requestId: 'preempt-1', episodeId: 'ep-1', epoch: 3, goalId: 'G2' },
    ),
    false,
  )

  // Stale/duplicate telemetry frame rejection in PerceptionRouter
  const router = new PerceptionRouter('sensors')
  const f10 = { episodeId: 'ep-1', epoch: 1, goalId: 'G1', observationId: 10, captureMonoMs: 5000, sensor: {} }
  const f9 = { episodeId: 'ep-1', epoch: 1, goalId: 'G1', observationId: 9, captureMonoMs: 4500, sensor: {} }
  assert.ok(router.route(f10))
  assert.equal(router.route(f10), undefined, 'Duplicate observationId must be rejected')
  assert.equal(router.route(f9), undefined, 'Out-of-order older observationId must be rejected')
})
