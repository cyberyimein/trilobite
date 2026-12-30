import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import net from 'node:net'
import type { BrainModel } from '../src/brain/agent.ts'
import type { Message, Model } from '../src/models/llm.ts'
import {
  buildEbBrainPromptsForCapabilities,
  buildEbCerebellumPromptsForCapabilities,
  compactEbForBrain,
  createEbRuaAgent,
  formatEbSensorPacket,
  getEbBrainPrompts,
  getEbCerebellumPrompts,
} from '../src/embodiment/eb-harness.ts'
import {
  computeDerivedLastActionAnalysis,
  computeDerivedRelativeVectors,
  createEbCapabilities,
  EB_DEFAULT_CAPABILITIES,
  EbCrossFrameEstimator,
  EbEnhancementPipeline,
  ebObservationToTelemetryFrame,
  EmbodiedBenchRobotEnv,
  sanitizeEbObservation,
} from '../src/transport/embodiedbench/index.ts'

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
      const res = await fetch(`${url}/health`, { headers: { Authorization: `Bearer ${token}` } })
      if (res.ok) return
    } catch {
      // booting
    }
    await new Promise((r) => setTimeout(r, 50))
  }
  throw new Error(`Timed out waiting for eb_server at ${url}`)
}

async function withMockEbServer(run: (baseUrl: string, token: string) => Promise<void>): Promise<void> {
  const port = await getFreePort()
  const token = 'e4-test-secret'
  const baseUrl = `http://127.0.0.1:${port}`
  const proc: ChildProcess = spawn(
    'python3',
    ['-m', 'eb_server.server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'mock', '--token', token],
    { cwd: process.cwd(), stdio: ['ignore', 'pipe', 'pipe'] },
  )
  try {
    await waitForServerReady(baseUrl, token)
    await run(baseUrl, token)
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
}

function flattenText(messages: Message[]): string {
  return messages
    .map((m) =>
      typeof m.content === 'string'
        ? m.content
        : Array.isArray(m.content)
          ? m.content
              .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
              .map((p) => p.text)
              .join('\n')
          : '',
    )
    .join('\n')
}

function makeSampleObs(overrides: Record<string, unknown> = {}) {
  return sanitizeEbObservation({
    protocolVersion: 'eb-man-v1',
    upstreamCommit: '9be4e980',
    episodeId: 'eb-base-0-1',
    observationId: 0,
    step: 0,
    maxSteps: 15,
    evalSet: 'base',
    episodeIndex: 0,
    taskVariation: 'pick_cube_shape',
    instruction: 'Pick up the star and place it into the silver container.',
    resolution: 500,
    frontRgbB64: 'AAAA',
    imageFormat: 'jpeg',
    annotations: { xyzAxes: true, detectionBoxes: true },
    avgObjCoord: { 'object 1': [40, 30, 12], 'object 2': [50, 60, 12] },
    captureMonoMs: 1000,
    terminated: false,
    truncated: false,
    ...overrides,
  })
}

test('E4 switch-off restores byte-identical Group C inputs and base prompts', () => {
  const obs = makeSampleObs()
  const groupC = createEbCapabilities({ allowDerived: false, allowEstimated: false })
  const pipeline = new EbEnhancementPipeline(groupC)
  assert.equal(pipeline.enabled, false)
  assert.equal(pipeline.onReset(obs), undefined)
  assert.equal(pipeline.onStep(obs, [40, 30, 12, 0, 60, 60, 0]), undefined)

  const frameBaseline = ebObservationToTelemetryFrame(obs, { epoch: 1, goalId: 'G1', capabilities: EB_DEFAULT_CAPABILITIES })
  const frameGroupC = ebObservationToTelemetryFrame(obs, {
    epoch: 1,
    goalId: 'G1',
    capabilities: groupC,
    enhancements: pipeline.onReset(obs),
  })
  assert.deepEqual(frameGroupC, frameBaseline)
  assert.equal((frameGroupC.sensor.eb as Record<string, unknown>).derived, undefined)
  assert.equal((frameGroupC.sensor.eb as Record<string, unknown>).estimated, undefined)

  const packet = formatEbSensorPacket(frameGroupC)
  assert.doesNotMatch(packet, /DERIVED|ESTIMATED|HOLD_HYPOTHESIS|TRACKED_OBJECTS/)

  // Prompts stay exact base Group C when both switches are off
  assert.equal(buildEbBrainPromptsForCapabilities(groupC), getEbBrainPrompts())
  assert.equal(buildEbCerebellumPromptsForCapabilities(groupC), getEbCerebellumPrompts())
})

test('E4 Group D computes deterministic derived relative vectors with quantization uncertainty and repeat detection', () => {
  const vecs = computeDerivedRelativeVectors(3, {
    'object 1': [40, 30, 12],
    'object 2': [48, 27, 12],
  })
  assert.equal(vecs.length, 1)
  assert.deepEqual(vecs[0]?.deltaCells, [8, -3, 0])
  assert.equal(vecs[0]?.uncertaintyMeters, 0.01)
  assert.equal(vecs[0]?.evidence.source, 'derived')
  assert.equal(vecs[0]?.evidence.frame, 'eb_voxel')
  assert.equal(vecs[0]?.evidence.unit, 'cell')
  assert.equal(vecs[0]?.evidence.validity, 'current')
  assert.deepEqual(vecs[0]?.evidence.inputs, ['obs3.object 1', 'obs3.object 2'])

  // Wrap-around repeat detection: Roll=0 (-180 deg) == Roll=120 (+180 deg)
  const repeat = computeDerivedLastActionAnalysis({
    observationId: 2,
    sentAction: [40, 30, 12, 120, 60, 60, 0],
    previousSentAction: [40, 30, 12, 0, 60, 60, 0],
    actionSuccess: true,
    avgObjCoord: { 'object 1': [40, 30, 12] },
  })
  assert.equal(repeat.indistinguishableFromPrevious, true)
  assert.equal(repeat.source, 'derived')
  assert.equal(repeat.validity, 'current')
  assert.deepEqual(repeat.actionToVisibleObjects['object 1'], [0, 0, 0])

  // Planning failure marks derived lastActionAnalysis validity as stale
  const failed = computeDerivedLastActionAnalysis({
    observationId: 3,
    sentAction: [99, 99, 99, 60, 60, 60, 1],
    previousSentAction: [40, 30, 12, 0, 60, 60, 0],
    actionSuccess: false,
    avgObjCoord: { 'object 1': [40, 30, 12] },
  })
  assert.equal(failed.validity, 'stale')
  assert.equal(failed.indistinguishableFromPrevious, false)

  // Group D manifest enables ONLY derived, never estimated
  const groupD = createEbCapabilities({ allowDerived: true, allowEstimated: false })
  const pipeline = new EbEnhancementPipeline(groupD)
  const enh = pipeline.onReset(makeSampleObs())
  assert.ok(enh?.derived)
  assert.equal(enh?.estimated, undefined)
  assert.match(buildEbBrainPromptsForCapabilities(groupD).systemPrompt, /Optional Derived Evidence Enabled/)
  assert.doesNotMatch(buildEbBrainPromptsForCapabilities(groupD).systemPrompt, /Optional State Estimation Enabled/)
})

test('E4 Group E resolves Y-axis object ID drift, preserves occluded tracks, and detects grasp/lift conflicts', () => {
  const est = new EbCrossFrameEstimator()

  // Reset: track_1 = object 1 [40, 30, 12], track_2 = object 2 [50, 60, 12]
  const s0 = est.reset(0, 0, {
    'object 1': [40, 30, 12],
    'object 2': [50, 60, 12],
  })
  assert.equal(s0.holdHypothesis.state, 'LIKELY_OPEN')
  assert.equal(s0.commandedPoseHypothesis.validity, 'missing')
  assert.equal(s0.commandedPoseHypothesis.neverMeasured, true)
  assert.equal(s0.trackedObjects.length, 2)

  // Step 1: Close gripper right on track_1 ([40, 30, 12]) -> CANDIDATE_GRASP
  const s1 = est.update({
    observationId: 1,
    step: 1,
    avgObjCoord: { 'object 1': [40, 30, 12], 'object 2': [50, 60, 12] },
    sentAction: [40, 30, 12, 0, 60, 60, 0],
    actionSuccess: true,
  })
  assert.equal(s1.holdHypothesis.state, 'CANDIDATE_GRASP')
  assert.equal(s1.holdHypothesis.candidateTrackId, 'track_1')
  assert.equal(s1.holdHypothesis.source, 'estimated')

  // Step 2: Lift gripper to Z=25 with gripper CLOSED, but track_1 stayed at Z=12 -> CONFLICTING!
  const s2 = est.update({
    observationId: 2,
    step: 2,
    avgObjCoord: { 'object 1': [40, 30, 12], 'object 2': [50, 60, 12] },
    sentAction: [40, 30, 25, 0, 60, 60, 0],
    actionSuccess: true,
  })
  assert.equal(s2.holdHypothesis.state, 'CONFLICTING')
  assert.equal(s2.holdHypothesis.validity, 'conflicting')
  assert.equal(s2.holdHypothesis.candidateTrackId, 'track_1')

  // Step 3: Re-grasp track_1 slightly lower at Z=11
  const s3 = est.update({
    observationId: 3,
    step: 3,
    avgObjCoord: { 'object 1': [40, 30, 12], 'object 2': [50, 60, 12] },
    sentAction: [40, 30, 11, 0, 60, 60, 0],
    actionSuccess: true,
  })
  assert.equal(s3.holdHypothesis.state, 'CANDIDATE_GRASP')

  // Step 4: Lift & move track_1 past track_2 along Y ([40, 80, 24]) ->
  // Official EB swaps object labels: container becomes object 1, star becomes object 2!
  // Estimator MUST keep track_1 on the star, flag ID drift, AND upgrade holdHypothesis to LIKELY_HOLDING!
  const s4 = est.update({
    observationId: 4,
    step: 4,
    avgObjCoord: { 'object 1': [50, 60, 12], 'object 2': [40, 80, 24] },
    sentAction: [40, 80, 25, 0, 60, 60, 0],
    actionSuccess: true,
  })
  const t1 = s4.trackedObjects.find((t) => t.trackId === 'track_1')!
  const t2 = s4.trackedObjects.find((t) => t.trackId === 'track_2')!
  assert.equal(t1.currentLabel, 'object 2')
  assert.equal(t1.previousLabel, 'object 1')
  assert.equal(t1.labelChanged, true)
  assert.deepEqual(t1.coord, [40, 80, 24])
  assert.deepEqual(t1.displacementFromResetCells, [0, 50, 12])
  assert.equal(t2.currentLabel, 'object 1')
  assert.equal(t2.labelChanged, true)
  assert.equal(s4.labelSwapsThisStep.length, 2)
  assert.equal(s4.holdHypothesis.state, 'LIKELY_HOLDING')
  assert.equal(s4.holdHypothesis.confidence, 'high')
  assert.equal(s4.holdHypothesis.validity, 'current')

  // Step 5: Occlusion — track_1 temporarily disappears from avgObjCoord while track_2 stays visible
  const s5 = est.update({
    observationId: 5,
    step: 5,
    avgObjCoord: { 'object 1': [50, 60, 12] },
    sentAction: [45, 70, 25, 0, 60, 60, 0],
    actionSuccess: true,
  })
  const t1Occ = s5.trackedObjects.find((t) => t.trackId === 'track_1')!
  assert.equal(t1Occ.currentLabel, null)
  assert.equal(t1Occ.missingFrames, 1)
  assert.equal(t1Occ.validity, 'missing')
  assert.equal(s5.holdHypothesis.validity, 'stale')

  // Step 6: Planning failure leaves commandedPoseHypothesis and holdHypothesis stale
  const s6 = est.update({
    observationId: 6,
    step: 6,
    avgObjCoord: { 'object 1': [50, 60, 12] },
    sentAction: [99, 99, 99, 60, 60, 60, 0],
    actionSuccess: false,
  })
  assert.equal(s6.commandedPoseHypothesis.validity, 'stale')
  assert.equal(s6.holdHypothesis.validity, 'stale')

  // Step 7: Open gripper releases -> LIKELY_OPEN
  const s7 = est.update({
    observationId: 7,
    step: 7,
    avgObjCoord: { 'object 1': [50, 60, 12] },
    sentAction: [50, 60, 20, 0, 60, 60, 1],
    actionSuccess: true,
  })
  assert.equal(s7.holdHypothesis.state, 'LIKELY_OPEN')
  assert.equal(s7.holdHypothesis.candidateTrackId, null)
})

test('E4 Group E never overwrites native measured fields and surfaces provenance end-to-end through RuaAgent', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({
      baseUrl,
      token,
      capabilityOptions: { allowDerived: true, allowEstimated: true },
    })
    const brainPayloads: string[] = []
    const cerebellumPayloads: string[] = []

    const brainModel: BrainModel = {
      async chat(messages) {
        brainPayloads.push(flattenText(messages))
        return {
          content: JSON.stringify({
            diagnosis: 'Use E4 tracked IDs and derived vectors to move and place.',
            facts_patch: ['tracked: track_1'],
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'E4-G1',
                kind: 'GRASP',
                objective: 'Move track_1 to [40, 80, 12] closed, then place at [50, 50, 15] open.',
                visualAnchor: 'track_1 cube',
                constraints: {},
                successCriteria: 'Cube released at [50, 50, 15].',
                abortConditions: ['Planning fails'],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    }

    let turn = 0
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(messages, { onDelta }) {
        cerebellumPayloads.push(flattenText(messages))
        turn++
        if (turn === 1) {
          onDelta('Closing on cube and shifting along Y.\neb_act 40 80 12 0 60 60 0\n')
        } else {
          onDelta('Releasing at goal location.\neb_act 50 50 15 0 60 60 1\n')
        }
        return {}
      },
    }

    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 15_000 })
    const result = await agent.run('', 'base:0')
    assert.equal(result.status, 'done')
    assert.equal(result.evaluation?.success, true)

    // Native absent telemetry is NEVER overwritten by estimated state!
    assert.equal(env.latestTelemetry?.sensor.eePosCm, 'unknown')
    assert.equal(env.latestTelemetry?.sensor.holdState, 'unknown')
    assert.equal(env.latestTelemetry?.sensor.contactForceN, 'unknown')

    // Brain and Cerebellum received properly tagged DERIVED & ESTIMATED blocks + ID drift notice
    const allBrain = brainPayloads.join('\n')
    const allCerebellum = cerebellumPayloads.join('\n')
    assert.match(allBrain, /Optional Derived Evidence Enabled/)
    assert.match(allBrain, /Optional State Estimation Enabled/)
    assert.match(allCerebellum, /DERIVED \(source=derived/)
    assert.match(allCerebellum, /ESTIMATED \(source=estimated/)
    assert.match(allCerebellum, /ID_DRIFT from object 1/)
    assert.match(allCerebellum, /HOLD_HYPOTHESIS \(source=estimated/)
    assert.match(allCerebellum, /NOT measured TCP/)

    // Verify compactEbForBrain strips verbose historical/static fields while keeping actionable Group E signal
    const rawEb = env.latestTelemetry?.sensor.eb
    const latestCompact = compactEbForBrain(rawEb)
    const histCompact = compactEbForBrain(rawEb, { historical: true })
    assert.ok(latestCompact && latestCompact.derived && latestCompact.estimated)
    assert.equal(latestCompact.capabilities, undefined)
    assert.ok(histCompact && histCompact.derived === undefined && histCompact.estimated === undefined)
    assert.ok(JSON.stringify(latestCompact).length < JSON.stringify(rawEb).length)

    await env.close()
  })
})
