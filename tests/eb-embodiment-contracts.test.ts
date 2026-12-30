import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import net from 'node:net'
import type { Goal, RobotAction } from '../src/contracts/robot-types.ts'
import {
  createEbCapabilities,
  decodeRobotActionForEb,
  discreteActionToContinuousPose,
  EB_DEFAULT_CAPABILITIES,
  EB_FORBIDDEN_DECISION_KEYS,
  ebObservationToTelemetryFrame,
  EmbodiedBenchRobotEnv,
  isCapabilityUsable,
  isDiscreteActionIndistinguishable,
  normalizeAngleDeg,
  parseEbTaskSpec,
  quantizeAngleDegToIndex,
  quantizeWorldPoseToDiscrete7D,
  requireCapability,
  sanitizeEbObservation,
  UnsupportedCapabilityError,
  validateDiscreteAction7D,
} from '../src/transport/embodiedbench/index.ts'

function makeAction(overrides: Partial<RobotAction> = {}): RobotAction {
  return {
    type: 'opcode',
    episodeId: 'eb-base-0-1',
    epoch: 1,
    goalId: 'g-1',
    batchId: '1-1-1',
    id: 1,
    observationId: 0,
    validForMs: 5000,
    dependsOn: [],
    op: 'eb_act',
    args: [50, 50, 15, 60, 60, 60, 1],
    ...overrides,
  }
}

function makeGoal(overrides: Partial<Goal> = {}): Goal {
  return {
    goalId: 'g-1',
    epoch: 1,
    kind: 'GRASP',
    objective: 'Pick up the target cube.',
    visualAnchor: 'object 1',
    constraints: {},
    successCriteria: 'Cube is lifted.',
    abortConditions: [],
    timeoutMs: 10_000,
    ...overrides,
  }
}

function collectKeysRecursive(value: unknown, out = new Set<string>()): Set<string> {
  if (Array.isArray(value)) {
    for (const item of value) collectKeysRecursive(item, out)
  } else if (value && typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) {
      out.add(k)
      collectKeysRecursive(v, out)
    }
  }
  return out
}

function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer()
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      server.close(() => resolve(port))
    })
  })
}

async function waitForServerReady(url: string, token: string, timeoutMs = 5000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${url}/health`, {
        headers: { Authorization: `Bearer ${token}` },
      })
      if (res.ok) return
    } catch {
      // Server still booting
    }
    await new Promise((r) => setTimeout(r, 50))
  }
  throw new Error(`Timed out waiting for eb_server at ${url}`)
}

test('capabilities manifest strictly classifies native, derived, estimated, and unavailable signals', () => {
  assert.equal(EB_DEFAULT_CAPABILITIES.body, 'eb-manipulation')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.frontImage, 'native')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.indexedObjectPositions, 'native')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.discrete7DofAction, 'native')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.stepActionFeedback, 'native')

  // E4 enhancements default to unavailable in baseline profile
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.relativeVector, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.trackedObjectPose, 'unavailable')

  // Absent hardware/simulator signals are ALWAYS unavailable
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.measuredTcpPose, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.contactForce, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.compliantTouchStop, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.jointPreview, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.pixelDepthMeasurement, 'unavailable')
  assert.equal(EB_DEFAULT_CAPABILITIES.capabilities.reflexRecoveryLock, 'unavailable')
  assert.equal(isCapabilityUsable(EB_DEFAULT_CAPABILITIES, 'contactForce'), false)
  assert.throws(
    () => requireCapability(EB_DEFAULT_CAPABILITIES, 'contactForce'),
    (err: unknown) => err instanceof UnsupportedCapabilityError && err.capability === 'contactForce',
  )

  // Opt-in derived & estimated never fabricate unavailable hardware capabilities
  const enhanced = createEbCapabilities({ allowDerived: true, allowEstimated: true })
  assert.equal(enhanced.capabilities.relativeVector, 'derived')
  assert.equal(enhanced.capabilities.quantizationResidual, 'derived')
  assert.equal(enhanced.capabilities.trackedObjectPose, 'estimated')
  assert.equal(enhanced.capabilities.estimatedHoldState, 'estimated')
  assert.equal(enhanced.capabilities.measuredTcpPose, 'unavailable')
  assert.equal(enhanced.capabilities.contactForce, 'unavailable')
})

test('7-DoF discrete action validation enforces exact boundary indices, integer types, and gripper polarity', () => {
  const low = validateDiscreteAction7D([0, 0, 0, 0, 0, 0, 0])
  assert.equal(low.ok, true)
  if (low.ok) {
    const pose = discreteActionToContinuousPose(low.action)
    assert.deepEqual(pose.worldPosM, [-0.295, -0.495, 0.605])
    assert.deepEqual(pose.eulerXyzDeg, [-180, -180, -180])
    assert.equal(pose.gripperState, 'CLOSED')
  }

  const high = validateDiscreteAction7D([99, 99, 99, 120, 120, 120, 1])
  assert.equal(high.ok, true)
  if (high.ok) {
    const pose = discreteActionToContinuousPose(high.action)
    assert.deepEqual(pose.worldPosM, [0.695, 0.495, 1.595])
    assert.deepEqual(pose.eulerXyzDeg, [180, 180, 180])
    assert.equal(pose.gripperState, 'OPEN')
  }

  const invalidCases: Array<[unknown, string]> = [
    [[-1, 0, 0, 60, 60, 60, 1], 'POSITION_INDEX_OUT_OF_RANGE'],
    [[100, 0, 0, 60, 60, 60, 1], 'POSITION_INDEX_OUT_OF_RANGE'],
    [[0, 0, 100, 60, 60, 60, 1], 'POSITION_INDEX_OUT_OF_RANGE'],
    [[0, 0, 0, -1, 60, 60, 1], 'ROTATION_INDEX_OUT_OF_RANGE'],
    [[0, 0, 0, 121, 60, 60, 1], 'ROTATION_INDEX_OUT_OF_RANGE'],
    [[0, 0, 0, 60, 60, 121, 1], 'ROTATION_INDEX_OUT_OF_RANGE'],
    [[0, 0, 0, 60, 60, 60, 2], 'INVALID_GRIPPER_VALUE'],
    [[0, 0, 0, 60, 60, 60, -1], 'INVALID_GRIPPER_VALUE'],
    [[0.5, 0, 0, 60, 60, 60, 1], 'INVALID_ACTION_TYPE'],
    [[0, 0, 0, 60, 60, 60, Number.NaN], 'INVALID_ACTION_TYPE'],
    [[0, 0, 0, 60, 60, 60, Number.POSITIVE_INFINITY], 'INVALID_ACTION_TYPE'],
    [[0, 0, 0, 60, 60, 60, '1'], 'INVALID_ACTION_TYPE'],
    [[0, 0, 0, 60, 60, 60], 'INVALID_ACTION_LENGTH'],
    [[0, 0, 0, 60, 60, 60, 1, 0], 'INVALID_ACTION_LENGTH'],
  ]
  for (const [input, expectedCode] of invalidCases) {
    const res = validateDiscreteAction7D(input)
    assert.equal(res.ok, false, `Expected ${JSON.stringify(input)} to fail`)
    if (!res.ok) assert.equal(res.code, expectedCode)
  }
})

test('rotation wrap-around quantization and indistinguishability handle +/-180 deg boundary cleanly', () => {
  assert.equal(normalizeAngleDeg(180), 180)
  assert.equal(normalizeAngleDeg(-180), -180)
  assert.equal(normalizeAngleDeg(181), -179)
  assert.equal(normalizeAngleDeg(-181), 179)
  assert.equal(normalizeAngleDeg(360), 0)
  assert.equal(normalizeAngleDeg(-540), -180)

  assert.equal(quantizeAngleDegToIndex(-180).index, 0)
  assert.equal(quantizeAngleDegToIndex(0).index, 60)
  assert.equal(quantizeAngleDegToIndex(180).index, 120)

  // +181 deg wraps to -179 deg -> snaps to index 0 (-180 deg) with residual -1 deg
  const overPos = quantizeAngleDegToIndex(181)
  assert.equal(overPos.index, 0)
  assert.equal(overPos.quantizedDeg, -180)
  assert.equal(overPos.residualDeg, -1)

  // -181 deg wraps to +179 deg -> snaps to index 120 (+180 deg) with residual +1 deg
  const overNeg = quantizeAngleDegToIndex(-181)
  assert.equal(overNeg.index, 120)
  assert.equal(overNeg.quantizedDeg, 180)
  assert.equal(overNeg.residualDeg, 1)

  // Index 0 (-180 deg) and index 120 (+180 deg) are indistinguishable orientations
  assert.equal(
    isDiscreteActionIndistinguishable([50, 50, 15, 0, 60, 120, 1], [50, 50, 15, 120, 60, 0, 1]),
    true,
  )
  // Different gripper polarity is strictly distinguishable
  assert.equal(
    isDiscreteActionIndistinguishable([50, 50, 15, 60, 60, 60, 0], [50, 50, 15, 60, 60, 60, 1]),
    false,
  )

  // World pose quantization reports exact residuals and rejects out-of-bounds
  const q = quantizeWorldPoseToDiscrete7D([0.203, 0.002, 0.754], [0, 1.0, -179], 0)
  assert.equal(q.ok, true)
  if (q.ok) {
    assert.deepEqual(q.action, [50, 50, 15, 60, 60, 0, 0])
    assert.ok(Math.abs(q.posResidualM[0]) <= 0.005)
    assert.ok(Math.abs(q.posResidualM[1]) <= 0.005)
    assert.ok(Math.abs(q.posResidualM[2]) <= 0.005)
    assert.deepEqual(q.rotResidualDeg, [0, -1, -1])
  }

  const oob = quantizeWorldPoseToDiscrete7D([0.75, 0.0, 0.8], [0, 0, 0], 1)
  assert.equal(oob.ok, false)
  if (!oob.ok) assert.equal(oob.code, 'POSITION_INDEX_OUT_OF_RANGE')
})

test('decodeRobotActionForEb refuses ManiSkill opcodes and speed parameters instead of silently dropping them', () => {
  // Explicit example from docs/RUA_EMBODIMENT_ADAPTATION.md §4: `move_delta 0 3 -2 0.3`
  const speedMove = decodeRobotActionForEb(makeAction({ op: 'move_delta', args: [0, 3, -2, 0.3] }))
  assert.equal(speedMove.ok, false)
  if (!speedMove.ok) assert.equal(speedMove.code, 'UNSUPPORTED_SPEED_PARAM')

  const incMove = decodeRobotActionForEb(makeAction({ op: 'move_delta', args: [0, 3, -2] }))
  assert.equal(incMove.ok, false)
  if (!incMove.ok) assert.equal(incMove.code, 'MISSING_EVIDENCE_TCP_POSE')

  for (const op of ['move_to', 'grip', 'orient', 'align_pixel', 'measure_pixel', 'home']) {
    const res = decodeRobotActionForEb(makeAction({ op, args: [] }))
    assert.equal(res.ok, false)
    if (!res.ok) assert.equal(res.code, 'UNSUPPORTED_OPCODE')
  }

  const native = decodeRobotActionForEb(makeAction({ op: 'eb_act', args: [40, 30, 12, 60, 60, 60, 0] }))
  assert.equal(native.ok, true)
})

test('privacy sanitizer guarantees hidden-field mutation invariance and handles missing objects cleanly', () => {
  const basePublic = {
    protocolVersion: 'eb-man-v1',
    upstreamCommit: '9be4e980',
    episodeId: 'eb-base-0-1',
    observationId: 1,
    step: 1,
    maxSteps: 15,
    evalSet: 'base',
    episodeIndex: 0,
    taskVariation: 'pick_cube_shape',
    instruction: 'pick up the cube',
    resolution: 500,
    frontRgbB64: 'AAAA',
    imageFormat: 'jpeg',
    annotations: { xyzAxes: true, detectionBoxes: true },
    avgObjCoord: { 'object 1': [40, 30, 12], 'object 2': [50, 60, 12] },
    captureMonoMs: 1234.5,
    terminated: false,
    truncated: false,
    actionSuccess: true,
    envFeedback: 'Last action is valid.',
  }

  const rawA = {
    ...basePublic,
    front_depth: [[0.1, 0.2]],
    wrist_depth: [[0.3]],
    front_mask: [[1, 2]],
    misc: { near: 0.01 },
    object_informations: { cube_basic0: { id: 1 } },
    gripper_pose: [0.1, 0.2, 0.8],
    joint_positions: [0, 0, 0, 0, 0, 0, 0],
    task_success: 0.0,
    taskSuccess: false,
    reward: 0.0,
    oracle: { answer: 'left' },
  }
  const rawB = {
    ...basePublic,
    front_depth: [[9.9, 8.8]],
    wrist_depth: [[7.7]],
    front_mask: [[99, 88]],
    misc: { near: 99.0, secret: 'x' },
    object_informations: { cube_basic0: { id: 999, cheated: true } },
    gripper_pose: [0.9, 0.9, 1.5],
    joint_positions: [3, 3, 3, 3, 3, 3, 3],
    task_success: 1.0,
    taskSuccess: true,
    reward: 1.0,
    oracle: { answer: 'right' },
  }

  const cleanA = sanitizeEbObservation(rawA)
  const cleanB = sanitizeEbObservation(rawB)
  assert.deepEqual(cleanA, cleanB)

  const frameA = ebObservationToTelemetryFrame(cleanA, { epoch: 1, goalId: 'g-1' })
  const frameB = ebObservationToTelemetryFrame(cleanB, { epoch: 1, goalId: 'g-1' })
  assert.deepEqual(frameA, frameB)

  // Zero forbidden keys exist anywhere in sanitized observation or TelemetryFrame
  const leaked = [...collectKeysRecursive(frameA)].filter((k) =>
    (EB_FORBIDDEN_DECISION_KEYS as readonly string[]).includes(k),
  )
  assert.deepEqual(leaked, [])

  // Absent ManiSkill telemetry stays explicitly 'unknown' (never fabricated)
  assert.equal(frameA.sensor.eePosCm, 'unknown')
  assert.equal(frameA.sensor.holdState, 'unknown')
  assert.equal(frameA.sensor.contactState, 'unknown')
  assert.equal(frameA.sensor.contactForceN, 'unknown')

  // Missing / empty avgObjCoord is tolerated cleanly
  const missingObjects = sanitizeEbObservation({ ...basePublic, avgObjCoord: undefined })
  assert.deepEqual(missingObjects.avgObjCoord, {})

  // Displaced objects outside [0, 99] (e.g. knocked off table edge to -5) are preserved cleanly
  const displaced = sanitizeEbObservation({ ...basePublic, avgObjCoord: { 'object 1': [-5, 102, 17] } })
  assert.deepEqual(displaced.avgObjCoord, { 'object 1': [-5, 102, 17] })

  // P2-1: reward score text in envFeedback is stripped while keeping action validity text
  const rewardFeedback = sanitizeEbObservation({
    ...basePublic,
    envFeedback: 'Last action is valid. The current reward obtained is 1.0.',
  })
  assert.equal(rewardFeedback.envFeedback, 'Last action is valid.')
  assert.doesNotMatch(rewardFeedback.envFeedback ?? '', /reward/i)
})

test('parseEbTaskSpec validates eval sets and episode indices', () => {
  assert.deepEqual(parseEbTaskSpec(undefined), { evalSet: 'base', episodeIndex: 0 })
  assert.deepEqual(parseEbTaskSpec('spatial:12'), { evalSet: 'spatial', episodeIndex: 12 })
  assert.deepEqual(parseEbTaskSpec('visual'), { evalSet: 'visual', episodeIndex: 0 })
  assert.throws(() => parseEbTaskSpec('unknown_set:0'))
  assert.throws(() => parseEbTaskSpec('base:-1'))
  assert.throws(() => parseEbTaskSpec('base:1.5'))
})

test('EmbodiedBenchRobotEnv integrates end-to-end with live Python eb_server over HTTP', async () => {
  const port = await getFreePort()
  const token = 'ts-py-wire-secret'
  const baseUrl = `http://127.0.0.1:${port}`

  const proc: ChildProcess = spawn(
    'python3',
    ['-m', 'eb_server.server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'mock', '--token', token],
    {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  )

  try {
    await waitForServerReady(baseUrl, token)

    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })

    // Unavailable optional RobotEnv methods are intentionally absent
    assert.equal('previewMotion' in env, false)
    assert.equal('exploreStart' in env, false)
    assert.equal('syncSpatialMemory' in env, false)
    assert.equal('onReflexEvent' in env, false)

    // Health
    const health = await env.health()
    assert.equal(health.ok, true)
    assert.equal(health.backend, 'mock')

    // Telemetry subscription receives turn-based frames
    const frames: number[] = []
    env.subscribeTelemetry((f) => frames.push(f.observationId))

    // Reset
    const reset = await env.reset('base:0')
    assert.equal(reset.maxSteps, 15)
    assert.equal(reset.observation?.observationId, 0)
    assert.equal(reset.observation?.sensor.eePosCm, 'unknown')
    assert.deepEqual(frames, [0])

    // Snapshot without depth exposes ONLY native front_rgb as baseRgb; depth request throws
    const snap = await env.highResSnapshot()
    assert.equal(typeof snap.baseRgb, 'string')
    assert.equal(snap.wristRgb, undefined)
    assert.equal(snap.sideRgb, undefined)
    assert.equal(snap.baseHeightRgb, undefined)
    await assert.rejects(
      () => env.highResSnapshot(undefined, { includeBaseDepth: true }),
      (err: unknown) => err instanceof UnsupportedCapabilityError && err.capability === 'pixelDepthMeasurement',
    )

    // Recovery throws instead of faking approval; preempt honestly returns cancelled: false
    await assert.rejects(
      () => env.requestRecovery(reset.episodeId, 'rec-1', 'lock-1'),
      (err: unknown) => err instanceof UnsupportedCapabilityError && err.capability === 'reflexRecoveryLock',
    )
    const preemptAck = await env.preempt({ episodeId: reset.episodeId, epoch: 1, goalId: 'g-1' })
    assert.equal(preemptAck.cancelled, false)

    // Sync goal advances transport observationId (so scheduler routes the new goal) while simulator step stays 0
    const goalAck = await env.syncGoal(makeGoal(), 1)
    assert.equal(goalAck.episodeId, reset.episodeId)
    assert.equal(goalAck.locked, false)
    assert.equal(env.latestTelemetry?.observationId, 1)
    assert.equal((env.latestTelemetry?.sensor.eb as { step: number; ebObservationId: number }).step, 0)
    assert.equal((env.latestTelemetry?.sensor.eb as { step: number; ebObservationId: number }).ebObservationId, 0)

    // Local rejection of ManiSkill opcode with speed NEVER sends a step to eb_server
    const rejected = await env.submitOpcode(
      makeAction({ episodeId: reset.episodeId, id: 1, observationId: 1, op: 'move_delta', args: [0, 3, -2, 0.3] }),
    )
    assert.equal(rejected.receipt.status, 'FAILED')
    assert.equal(rejected.receipt.note, 'UNSUPPORTED_SPEED_PARAM')
    assert.equal(env.rejectedActionCount, 1)
    assert.deepEqual(frames, [0])

    // Step 1: planning failure at (99,99,99) still advances step & observationId
    const s1 = await env.submitOpcode(
      makeAction({ episodeId: reset.episodeId, id: 2, observationId: 1, op: 'eb_act', args: [99, 99, 99, 60, 60, 60, 1] }),
    )
    assert.equal(s1.receipt.status, 'FAILED')
    assert.equal(s1.receipt.note, 'EB_PLANNING_FAILED')
    assert.equal(s1.telemetry.observationId, 2)
    assert.equal((s1.telemetry.sensor.eb as { ebObservationId: number; step: number }).ebObservationId, 1)
    assert.equal((s1.telemetry.sensor.eb as { ebObservationId: number; step: number }).step, 1)
    assert.equal(s1.telemetry.sensor.eePosCm, 'unknown')

    // Step 2: move object past second object on Y -> cross-frame ID drift reflected cleanly
    const s2 = await env.submitOpcode(
      makeAction({ episodeId: reset.episodeId, id: 3, observationId: 2, op: 'eb_act', args: [40, 80, 12, 60, 60, 60, 0] }),
    )
    assert.equal(s2.receipt.status, 'COMPLETED')
    assert.equal(s2.telemetry.observationId, 3)
    const ebData2 = s2.telemetry.sensor.eb as { avgObjCoord: Record<string, number[]>; ebObservationId: number }
    assert.equal(ebData2.ebObservationId, 2)
    assert.deepEqual(ebData2.avgObjCoord['object 1'], [50, 60, 12])
    assert.deepEqual(ebData2.avgObjCoord['object 2'], [40, 80, 12])
    // Target pose MUST NOT be written into measured eePosCm
    assert.equal(s2.telemetry.sensor.eePosCm, 'unknown')

    // Step 3: reach target voxel with gripper open -> terminates
    const s3 = await env.submitOpcode(
      makeAction({ episodeId: reset.episodeId, id: 4, observationId: 3, op: 'eb_act', args: [50, 50, 15, 60, 60, 60, 1] }),
    )
    assert.equal(s3.receipt.status, 'COMPLETED')
    assert.equal(s3.telemetry.observationId, 4)
    assert.equal((s3.telemetry.sensor.eb as { terminated: boolean; ebObservationId: number }).terminated, true)
    assert.equal((s3.telemetry.sensor.eb as { terminated: boolean; ebObservationId: number }).ebObservationId, 3)

    // Step after termination is refused locally (no extra server step)
    const afterTerm = await env.submitOpcode(
      makeAction({ episodeId: reset.episodeId, id: 5, observationId: 4, op: 'eb_act', args: [50, 50, 15, 60, 60, 60, 1] }),
    )
    assert.equal(afterTerm.receipt.status, 'FAILED')
    assert.equal(afterTerm.receipt.note, 'EPISODE_TERMINATED')
    assert.equal(env.rejectedActionCount, 2)

    // Audit log preserves requested vs sent vs observed cleanly
    assert.equal(env.auditLog.length, 5)
    assert.equal(env.auditLog[0]?.decision, 'REJECTED_LOCAL')
    assert.equal(env.auditLog[1]?.decision, 'SENT')
    assert.equal(env.auditLog[1]?.actionSuccess, false)
    assert.equal(env.auditLog[3]?.decision, 'SENT')
    assert.equal(env.auditLog[3]?.actionSuccess, true)
    assert.equal(env.auditLog[4]?.decision, 'REJECTED_LOCAL')

    // Evaluate returns official score only via /evaluate
    const evaluation = await env.evaluate()
    assert.equal(evaluation.success, true)
    assert.equal(evaluation.score, 1)
    assert.equal(evaluation.terminated, true)
    assert.equal(evaluation.truncated, false)
    assert.equal(evaluation.terminationReason, 'task_success')

    // P1-1: failed reset clears local & server episode state so evaluate() cannot inherit prior score
    await assert.rejects(() => env.reset('base:4'), /EPISODE_INDEX_OUT_OF_RANGE/)
    await assert.rejects(() => env.evaluate(), /without an active episode/)

    await env.close()
  } finally {
    proc.kill('SIGTERM')
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        proc.kill('SIGKILL')
        resolve()
      }, 2000)
      proc.once('exit', () => {
        clearTimeout(timer)
        resolve()
      })
    })
  }
})
