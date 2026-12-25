import test from 'node:test'
import assert from 'node:assert/strict'
import { Brain, type BrainModel } from '../src/brain/agent.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import { getCerebellumPrompts } from '../src/cerebellum/context.ts'
import { config } from '../src/config/config.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
import { PerceptionRouter, formatSensorPacket } from '../src/perception/index.ts'
import { MockRobotEnv } from '../src/transport/robot-env.ts'
import type { Message, Model } from '../src/models/llm.ts'
import type { Goal, TelemetryFrame } from '../src/contracts/robot-types.ts'
import type { WakeBundle } from '../src/runtime/wake-manager.ts'

const CEREBELLUM_SYSTEM_PROMPT = getCerebellumPrompts().systemPrompt
const CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT = getCerebellumPrompts().opcodeOnlySystemPrompt

const IMG_A = Buffer.from('fixture-img-a').toString('base64')
const IMG_B = Buffer.from('fixture-img-b').toString('base64')
const IMG_C = Buffer.from('fixture-img-c').toString('base64')

function makeGoal(goalId: string, epoch = 1, relevantFacts: string[] = []): Goal {
  return {
    goalId,
    epoch,
    kind: 'TRANSPORT',
    objective: `Execute ${goalId}.`,
    visualAnchor: 'Target object in base view.',
    relevantFacts,
    constraints: { maxStepCm: 4, speedScale: 0.5, holdProfile: 'normal', keepLevel: true },
    successCriteria: 'Target reached.',
    abortConditions: ['Blocked.'],
    timeoutMs: 10_000,
  }
}

function makePlanJson(goalId: string, factsPatch: string[] = []): string {
  return JSON.stringify({
    diagnosis: `Plan for ${goalId}.`,
    ...(factsPatch.length ? { facts_patch: factsPatch } : {}),
    queue_op: 'REPLACE_ALL',
    request_recovery: false,
    goals: [
      {
        goalId,
        kind: 'APPROACH',
        objective: `Reach ${goalId}.`,
        visualAnchor: 'Target in view.',
        constraints: { maxStepCm: 4, speedScale: 0.5, holdProfile: 'off' },
        successCriteria: 'Reached.',
        abortConditions: ['Blocked.'],
        timeoutMs: 10_000,
      },
    ],
  })
}

function makeFrame(
  observationId: number,
  overrides: Partial<TelemetryFrame> & { sensorOverrides?: Partial<TelemetryFrame['sensor']> } = {},
): TelemetryFrame {
  const { sensorOverrides, ...frameRest } = overrides
  return {
    episodeId: 'ep-branch-001',
    epoch: 1,
    goalId: 'G1',
    observationId,
    captureMonoMs: observationId * 500,
    mosaicJpegB64: IMG_A,
    sensor: {
      eePosCm: [10, 2, 8],
      eeRpyDeg: [0, 0, 0],
      eeVelCmS: [0, 0, 0],
      depthGridCm: [8, 8, 8, 8, 8, 8, 8, 8, 8],
      centerDepthCm: 8,
      objReliefCm: 0.2,
      tcpSurfaceZCm: 0,
      tcpClearanceCm: 8,
      holdState: 'HOLDING',
      holdProfile: 'normal',
      gripWidthCm: 2.0,
      contactState: 'FREE',
      contactForceN: 0.1,
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      minJointMargin: 25,
      wsWarn: 'none',
      motionState: 'IDLE',
      signals: ['stationary'],
      ...sensorOverrides,
    },
    ...frameRest,
  }
}

function makeWake(epoch: number, code: string, extra: Partial<WakeBundle> = {}): WakeBundle {
  return {
    episodeId: 'ep-branch-001',
    epoch,
    events: [{ code, priority: 'P2', detail: `detail-${code}` }],
    latestSensor: makeFrame(epoch + 1).sensor,
    ...extra,
  }
}

function countImages(messages: Message[]): number {
  let count = 0
  for (const m of messages) {
    if (Array.isArray(m.content)) {
      for (const p of m.content) if (p.type === 'image_url') count++
    }
  }
  return count
}

test('Section 2.2: first call, same-goal continuation, goal switch, reset, and stale feedback clearing', async () => {
  const sentToCerebellum: Message[][] = []
  const cerebModel: Pick<Model, 'chatStream'> = {
    async chatStream(messages, { onDelta }) {
      sentToCerebellum.push(structuredClone(messages))
      onDelta('The target appears centered.\nwait\n')
      return {}
    },
  }
  const cerebellum = new Cerebellum(cerebModel)

  // First call on G1 (epoch 1) with 3 relevantFacts -> only first 2 kept in ActiveGoal.
  const g1 = makeGoal('G1', 1, ['fact-1', 'fact-2', 'fact-3-dropped'])
  await cerebellum.run(g1, makeFrame(1, { goalId: 'G1', epoch: 1 }))
  assert.equal(sentToCerebellum[0].length, 3)
  assert.deepEqual(sentToCerebellum[0].map((m) => m.role), ['system', 'user', 'user'])
  assert.match(String(sentToCerebellum[0][1].content), /"relevantFacts":\["fact-1","fact-2"\]/)
  assert.doesNotMatch(String(sentToCerebellum[0][1].content), /fact-3-dropped/)

  // Same-goal continuation appends onto history (3 -> 4 after assistant -> 5 on next call).
  await cerebellum.run(g1, makeFrame(2, { goalId: 'G1', epoch: 1 }))
  assert.equal(sentToCerebellum[1].length, 5)
  assert.deepEqual(sentToCerebellum[1].map((m) => m.role), ['system', 'user', 'user', 'assistant', 'user'])

  // Goal switch (new goalId) rebuilds micro-epoch cleanly.
  const g2 = makeGoal('G2', 2, ['fact-g2'])
  await cerebellum.run(g2, makeFrame(3, { goalId: 'G2', epoch: 2 }))
  assert.equal(sentToCerebellum[2].length, 3)
  assert.match(String(sentToCerebellum[2][1].content), /"goalId":"G2"/)
  assert.match(String(sentToCerebellum[2][1].content), /"relevantFacts":\["fact-g2"\]/)

  // Explicit reset clears state so even reusing the same goalKey rebuilds fresh.
  cerebellum.reset()
  assert.equal(cerebellum.conversation.length, 0)
  assert.equal(cerebellum.currentGoalKey, '')
  await cerebellum.run(g2, makeFrame(4, { goalId: 'G2', epoch: 2 }))
  assert.equal(sentToCerebellum[3].length, 3)

  // DecisionScheduler clears stale action feedback when switching goals.
  const env = new MockRobotEnv()
  const reset = await env.reset()
  const goals = new GoalQueue(reset.episodeId)
  const perception = new PerceptionRouter('sensors')
  const capturedPackets: string[] = []
  let callIdx = 0
  const schedCereb = new Cerebellum({
    async chatStream(messages, { onDelta }) {
      const last = messages.at(-1)
      const txt = Array.isArray(last?.content) && last.content[0]?.type === 'text' ? last.content[0].text : ''
      capturedPackets.push(txt)
      callIdx++
      if (callIdx === 1) onDelta('Moving slightly.\nmove_delta 1 0 0\n')
      else onDelta('Holding steady.\nwait\n')
      return {}
    },
  })
  const scheduler = new DecisionScheduler({ goals, perception, cerebellum: schedCereb, env })
  const schedG1: Goal = { ...makeGoal('SG1', 1), kind: 'APPROACH' }
  await scheduler.replaceGoals([schedG1], 1)
  await scheduler.idle()
  assert.equal(capturedPackets.length, 2)
  assert.doesNotMatch(capturedPackets[0], /LAST_ACTION:/)
  assert.match(capturedPackets[1], /LAST_ACTION: move_delta 1 0 0 -> COMPLETED/)

  // Switch to SG2 -> stale LAST_ACTION from SG1 must NOT appear.
  const schedG2: Goal = { ...makeGoal('SG2', 2), kind: 'APPROACH' }
  await scheduler.replaceGoals([schedG2], 2)
  await scheduler.idle()
  assert.equal(capturedPackets.length, 3)
  assert.doesNotMatch(capturedPackets[2], /LAST_ACTION:/)
  scheduler.stop()

  // Brain reset clears facts and message history.
  const brain = new Brain({
    async chat() {
      return { content: makePlanJson('B1', ['k1: v1']) }
    },
  })
  brain.reset('Task A', { episodeId: 'ep-1' })
  const t1 = await brain.plan(makeWake(0, 'TASK_START'))
  brain.commitTurn(t1.rawText, t1.factsPatch)
  assert.deepEqual(brain.facts, ['k1: v1'])
  assert.equal(brain.brainMessages.length, 4)

  brain.reset('Task B', { episodeId: 'ep-2' })
  assert.deepEqual(brain.facts, [])
  assert.equal(brain.brainMessages.length, 2)
  assert.equal(brain.epoch, 0)
})

test('Section 2.2: Brain wake #6 vs #7 compaction trigger, commit vs discard, and empty factsLedger', async () => {
  const sentCalls: Message[][] = []
  let idx = 0
  const brain = new Brain({
    async chat(messages) {
      sentCalls.push(structuredClone(messages))
      idx++
      return { content: makePlanJson(`GW${idx}`, idx === 1 ? ['peg: horizontal'] : []) }
    },
  })
  brain.reset('Insert peg', { episodeId: 'ep-branch-001' })

  // Wakes #1..#6: no compaction (wakesSinceCompaction <= 6, images = 0 <= 12).
  for (let w = 1; w <= 6; w++) {
    const turn = await brain.plan(makeWake(w - 1, `WAKE_${w}`))
    assert.equal(sentCalls[w - 1].length, 2 + (w - 1) * 2 + 1, `Wake #${w} should not compact`)
    assert.equal(
      sentCalls[w - 1].some((m) => typeof m.content === 'string' && m.content.startsWith('[EPISODE_MEMORY]')),
      false,
    )
    brain.commitTurn(turn.rawText, turn.factsPatch)
  }
  assert.equal(brain.epoch, 0)
  assert.equal(brain.brainMessages.length, 14)

  // Wake #7 (wakesSinceCompaction === 7 > 6): triggers compaction BEFORE chat()!
  // First test DISCARD: pre-call messages are compacted, but discarding leaves committed history uncompacted.
  const turn7Discard = await brain.plan(makeWake(6, 'WAKE_7_DISCARD'))
  const call7 = sentCalls[6]
  assert.equal(call7[2].role, 'user')
  assert.equal(call7[2].content, '[EPISODE_MEMORY]\npeg: horizontal')
  // 2 prefix + 1 EPISODE_MEMORY + (wake#6 user + wake#6 assistant) + wake#7 user = 6 messages.
  assert.equal(call7.length, 6)

  const preDiscardLen = brain.brainMessages.length
  assert.equal(brain.discardTurn(turn7Discard.rawText), true)
  assert.equal(brain.brainMessages.length, preDiscardLen, 'Discarding compacted turn must not mutate committed history')
  assert.equal(brain.epoch, 0)

  // Next wake (#8 since compaction counter was not reset on discard) also compacts, and COMMIT applies it.
  const turn7Commit = await brain.plan(makeWake(6, 'WAKE_7_COMMIT'))
  brain.commitTurn(turn7Commit.rawText, ['slot: measured'])
  assert.equal(brain.epoch, 1)
  // 6 pre-call compacted messages + 1 assistant reply = 7 messages.
  assert.equal(brain.brainMessages.length, 7)
  assert.equal(brain.brainMessages[2].content, '[EPISODE_MEMORY]\npeg: horizontal')
  assert.deepEqual(brain.facts, ['peg: horizontal', 'slot: measured'])

  // Verify empty factsLedger does NOT insert [EPISODE_MEMORY] on wake #7 compaction.
  const emptyFactsCalls: Message[][] = []
  let eIdx = 0
  const brainNoFacts = new Brain({
    async chat(messages) {
      emptyFactsCalls.push(structuredClone(messages))
      eIdx++
      return { content: makePlanJson(`NF${eIdx}`) }
    },
  })
  brainNoFacts.reset('No facts task', { episodeId: 'ep-nf' })
  for (let w = 1; w <= 7; w++) {
    const t = await brainNoFacts.plan(makeWake(w - 1, `NF_${w}`))
    brainNoFacts.commitTurn(t.rawText, t.factsPatch)
  }
  const nfCall7 = emptyFactsCalls[6]
  assert.equal(
    nfCall7.some((m) => typeof m.content === 'string' && m.content.startsWith('[EPISODE_MEMORY]')),
    false,
    'Empty factsLedger must not emit [EPISODE_MEMORY]',
  )
  // 2 prefix + (wake#6 user + wake#6 assistant) + wake#7 user = 5 messages.
  assert.equal(nfCall7.length, 5)
})

test('Section 2.2: Brain candidate images 12 vs 13 compaction threshold', async () => {
  const sentCalls: Message[][] = []
  let idx = 0
  const brain = new Brain({
    async chat(messages) {
      sentCalls.push(structuredClone(messages))
      idx++
      return { content: makePlanJson(`GI${idx}`, idx === 1 ? ['img_fact: kept'] : []) }
    },
  })
  brain.reset('Image threshold test', { episodeId: 'ep-img' })

  const threeImgSnapshot = { baseRgb: IMG_A, wristRgb: IMG_B, sideRgb: IMG_C }

  // 4 wakes x 3 images = 12 candidate images on wake #4 -> MUST NOT compact (12 <= 12).
  for (let w = 1; w <= 4; w++) {
    const turn = await brain.plan(makeWake(w - 1, `IMG_WAKE_${w}`, { highResSnapshot: threeImgSnapshot }))
    assert.equal(countImages(sentCalls[w - 1]), w * 3)
    assert.equal(
      sentCalls[w - 1].some((m) => typeof m.content === 'string' && m.content.startsWith('[EPISODE_MEMORY]')),
      false,
      `Wake #${w} with ${w * 3} images must not compact`,
    )
    brain.commitTurn(turn.rawText, turn.factsPatch)
  }
  assert.equal(brain.epoch, 0)

  // Wake #5 with 1 image -> 12 + 1 = 13 > 12 candidate images -> MUST compact BEFORE chat()!
  const turn5 = await brain.plan(makeWake(4, 'IMG_WAKE_5', { highResSnapshot: { baseRgb: IMG_A } }))
  const call5 = sentCalls[4]
  assert.equal(call5[2].content, '[EPISODE_MEMORY]\nimg_fact: kept')
  assert.equal(countImages(call5), Math.min(4, config.history))
  assert.equal(turn5.images, countImages(call5))

  // Discard does not commit compaction.
  assert.equal(brain.discardTurn(turn5.rawText), true)
  assert.equal(brain.epoch, 0)

  // Re-run and commit applies compaction.
  const turn5b = await brain.plan(makeWake(4, 'IMG_WAKE_5B', { highResSnapshot: { baseRgb: IMG_A } }))
  brain.commitTurn(turn5b.rawText, turn5b.factsPatch)
  assert.equal(brain.epoch, 1)
})

test('Section 2.2: Cerebellum frame #8, #9, #10 compaction timing and stream abort rollback', async () => {
  const sentCalls: Message[][] = []
  const cerebModel: Pick<Model, 'chatStream'> = {
    async chatStream(messages, { onDelta }) {
      sentCalls.push(structuredClone(messages))
      onDelta('Target is visible.\nwait\n')
      return {}
    },
  }
  const cerebellum = new Cerebellum(cerebModel)
  const goal = makeGoal('GC1', 1)

  // Frames #1..#8: no compaction.
  for (let f = 1; f <= 8; f++) {
    await cerebellum.run(goal, makeFrame(f, { goalId: 'GC1' }))
  }
  // Frame #8 call saw 2 prefix + 7*2 prior + 1 current = 17 messages; post-frame-8 has 18 messages.
  assert.equal(sentCalls[7].length, 17)
  assert.equal(cerebellum.conversation.length, 18)

  // Frame #9: SENT history is STILL pre-compaction (19 messages), then post-return compacts to 10 messages & 2 images!
  await cerebellum.run(goal, makeFrame(9, { goalId: 'GC1' }))
  assert.equal(sentCalls[8].length, 19, 'Frame #9 must still send pre-compaction history')
  assert.equal(countImages(sentCalls[8]), 9)
  assert.equal(cerebellum.conversation.length, 10, 'After frame #9, history compacts to 2 prefix + 8 recent messages')
  assert.equal(countImages(cerebellum.conversation), 2, 'After frame #9 compaction, at most 2 images remain')

  // Frame #10 (same goal): SENT history uses post-frame-9 compacted history (10 + 1 = 11 messages, 3 images),
  // then compacts again after return (frameCount is NOT reset by compaction).
  await cerebellum.run(goal, makeFrame(10, { goalId: 'GC1' }))
  assert.equal(sentCalls[9].length, 11, 'Frame #10 must be the first call to use post-frame-9 compacted history')
  assert.equal(countImages(sentCalls[9]), 3)
  assert.equal(cerebellum.conversation.length, 10)
  assert.equal(countImages(cerebellum.conversation), 2)

  // Stream abort: emits already-parsed action via onAction, then rolls back user message on stream failure.
  const preAbortLen = cerebellum.conversation.length
  const emittedOps: string[] = []
  const abortingCereb = new Cerebellum({
    async chatStream(_messages, { onDelta }) {
      onDelta('Moving right.\nmove_delta 1 0 0\n')
      throw new Error('stream_interrupted')
    },
  })
  // Seed 1 normal frame first? No, test directly on abortingCereb after ensureGoal creates prefix (2 messages).
  await assert.rejects(
    abortingCereb.run(goal, makeFrame(11, { goalId: 'GC1' }), AbortSignal.timeout(5000), {
      onAction: (action) => emittedOps.push(action.op),
    }),
    /stream_interrupted/,
  )
  assert.deepEqual(emittedOps, ['move_delta'], 'Already-dispatched action before abort must still be emitted')
  assert.equal(
    abortingCereb.conversation.length,
    2,
    'Aborted stream must pop the pending user frame message while keeping goal prefix',
  )
  assert.equal(preAbortLen, 10)
})

test('Section 2.2: Brain JSON repair (up to 3 attempts, no history leak), EXPLORE, and REVIEW', async () => {
  const repairCalls: Message[][] = []
  const replies = [
    'not valid json at all',
    JSON.stringify({ diagnosis: 'empty goals', queue_op: 'REPLACE_ALL', request_recovery: false, goals: [] }),
    makePlanJson('GREP1', ['repaired: true']),
  ]
  let rIdx = 0
  const brain = new Brain({
    async chat(messages) {
      repairCalls.push(structuredClone(messages))
      return { content: replies[rIdx++] }
    },
  })
  brain.reset('Repair test', { episodeId: 'ep-rep' })

  const turn = await brain.plan(makeWake(0, 'TASK_START'))
  assert.equal(repairCalls.length, 3, 'Should perform initial call + 2 repair attempts')
  assert.equal(repairCalls[0].length, 3)
  assert.equal(repairCalls[1].length, 5)
  assert.match(String(repairCalls[1][4].content), /failed schema validation/)
  assert.equal(repairCalls[2].length, 7)
  assert.match(String(repairCalls[2][6].content), /queue operations require at least one goal/)

  brain.commitTurn(turn.rawText, turn.factsPatch)
  assert.equal(brain.brainMessages.length, 4, 'Temporary repair messages must NOT leak into committed history')
  assert.equal(
    brain.brainMessages.some((m) => typeof m.content === 'string' && m.content.includes('failed schema validation')),
    false,
  )
  assert.deepEqual(brain.facts, ['repaired: true'])

  // 3 consecutive invalid responses must reject without mutating history.
  const alwaysBadBrain = new Brain({
    async chat() {
      return { content: 'still not json' }
    },
  })
  alwaysBadBrain.reset('Always bad', { episodeId: 'ep-bad' })
  await assert.rejects(alwaysBadBrain.plan(makeWake(0, 'TASK_START')), /Invalid Brain response/)
  assert.equal(alwaysBadBrain.brainMessages.length, 2)

  // EXPLORE and REVIEW share Brain history directly and update factsLedger on review.
  const exploreCalls: Message[][] = []
  let eStep = 0
  const exploreReplies = [
    JSON.stringify({ thought: 'Measure slot rim', actions: [{ op: 'measure_pixel', args: ['base', 200, 180] }] }),
    JSON.stringify({
      readiness: 'COMPLETE',
      observations: [{ object: 'slot', measurementId: 1 }],
      viewpoints: [{ observationId: 20, actionId: 1, purpose: 'slot height' }],
      inferences: ['slot Z is 7.45cm'],
      experience: ['base view is clear'],
      nextSteps: ['lower 0.4cm and insert'],
      facts_patch: ['explore_slot_z: 7.45cm'],
      spatial_memory_patch: {
        upsert: [{ id: 'slot_center', posCm: [18.4, 2.1, 7.45], source: 'base_rgbd' }],
      },
    }),
  ]
  const exploreBrain = new Brain({
    async chat(messages) {
      exploreCalls.push(structuredClone(messages))
      return { content: exploreReplies[eStep++] }
    },
  })
  exploreBrain.reset('Explore test', { episodeId: 'ep-exp' })
  const stepDecision = await exploreBrain.exploreStep('HD explore step 1', makeFrame(20, { mosaicJpegB64: IMG_B }))
  assert.equal(stepDecision.end, false)
  assert.deepEqual(stepDecision.actions, [{ op: 'measure_pixel', args: ['base', 200, 180] }])
  assert.equal(exploreCalls[0].length, 3)
  assert.equal(countImages(exploreCalls[0]), 1)
  assert.equal(exploreBrain.brainMessages.length, 4)

  const reviewDecision = await exploreBrain.reviewExplore('Review explore session', makeFrame(21, { mosaicJpegB64: IMG_C }))
  assert.equal(reviewDecision.summary.readiness, 'COMPLETE')
  assert.deepEqual(reviewDecision.factsPatch, ['explore_slot_z: 7.45cm'])
  assert.equal(reviewDecision.spatialMemoryPatch?.upsert?.[0].id, 'slot_center')
  assert.deepEqual(exploreBrain.facts, ['explore_slot_z: 7.45cm'])
  assert.equal(exploreCalls[1].length, 5)
  assert.equal(exploreBrain.brainMessages.length, 6)
})

test('Section 2.2: visibility modes (vision, sensors, opcode-only, optional heightmap)', async () => {
  const rawFrame = makeFrame(30, {
    oracle: { secretTargetCm: [1, 2, 3] },
    rawSummary: { fingerForceN: [2, 2], slipRate: 0.99, targetTruth: [9, 9, 9] } as TelemetryFrame['rawSummary'],
    sensorOverrides: {
      objectPoseCm: [10, 10, 10],
      bodyMemory: {
        tcpPosCm: [10, 2, 8],
        tcpRpyDeg: [0, 0, 0],
        jawAxisBase: [0, 1, 0],
        approachAxisBase: [0, 0, -1],
        holding: true,
        gripWidthCm: 2.0,
        minJointMarginDeg: 25,
        tightestJoint: { joint: 4, side: 'lower', marginDeg: 25 },
        heldObject: null,
      },
      spatialMemory: [
        { id: 'hole', posCm: [18, 2, 7.5], state: 'VISIBLE', source: 'base_rgbd', lastSeenObsId: 30, uncertaintyCm: 0.3 },
      ],
      localHeightmap: {
        size: 2,
        cellCm: 1.5,
        originBaseCm: [10, 2],
        gridCm: [
          [0, 7.5],
          [null, 0],
        ],
      },
    },
  })

  // 1. vision mode: strips sensors, memory, heightmap, rawSummary, and oracle; keeps mosaic image.
  const visionRouter = new PerceptionRouter('vision')
  const visionFrame = visionRouter.route(rawFrame)!
  assert.equal(visionFrame.oracle, undefined)
  assert.equal(visionFrame.rawSummary, undefined)
  assert.equal(visionFrame.mosaicJpegB64, IMG_A)
  const visionPacket = formatSensorPacket(visionFrame)
  assert.match(visionPacket, /POSE: pos=\(unknown\)cm/)
  assert.doesNotMatch(visionPacket, /BODY_MEMORY:/)
  assert.doesNotMatch(visionPacket, /SPATIAL_MEMORY:/)
  assert.doesNotMatch(visionPacket, /HEIGHTMAP_/)

  // 2. sensors mode: strips privileged oracle/targetTruth/slipRate/objectPoseCm; preserves sensors, memory, heightmap, safe rawSummary.
  const sensorRouter = new PerceptionRouter('sensors')
  const sensorFrame = sensorRouter.route(rawFrame)!
  assert.equal(sensorFrame.oracle, undefined)
  assert.equal(sensorFrame.sensor.objectPoseCm, undefined)
  assert.deepEqual(sensorFrame.rawSummary, { fingerForceN: [2, 2] })
  const sensorPacket = formatSensorPacket(sensorFrame)
  assert.match(sensorPacket, /POSE: pos=\(10, 2, 8\)cm/)
  assert.match(sensorPacket, /BODY_MEMORY:/)
  assert.match(sensorPacket, /SPATIAL_MEMORY: hole:/)
  assert.match(sensorPacket, /HEIGHTMAP_2x2\(1\.5cm\/cell, \+Y up, \+X right, cm, \.=unknown\): 0 8 \| \. 0/)

  // Optional heightmap absent -> omitted cleanly.
  const noHmFrame = makeFrame(31, { sensorOverrides: { localHeightmap: null } })
  assert.doesNotMatch(formatSensorPacket(noHmFrame), /HEIGHTMAP_/)

  // 3. opcode-only mode uses CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT.
  const opcodeSent: Message[][] = []
  const opcodeCereb = new Cerebellum(
    {
      async chatStream(messages, { onDelta }) {
        opcodeSent.push(structuredClone(messages))
        onDelta('wait\n')
        return {}
      },
    },
    { opcodeOnly: true },
  )
  await opcodeCereb.run(makeGoal('GO1', 1), sensorFrame)
  assert.equal(opcodeSent[0][0].content, CEREBELLUM_OPCODE_ONLY_SYSTEM_PROMPT)
  assert.notEqual(opcodeSent[0][0].content, CEREBELLUM_SYSTEM_PROMPT)

  // 4. Optional baseHeightRgb in Brain snapshot attaches heightmap label + image; absent omits it.
  const brainSent: Message[][] = []
  const brain = new Brain({
    async chat(messages) {
      brainSent.push(structuredClone(messages))
      return { content: makePlanJson(`GH${brainSent.length}`) }
    },
  })
  brain.reset('Heightmap test', { episodeId: 'ep-hm' })
  await brain.plan(makeWake(0, 'NO_HM', { highResSnapshot: { baseRgb: IMG_A } }))
  await brain.plan(makeWake(1, 'WITH_HM', { highResSnapshot: { baseRgb: IMG_A, baseHeightRgb: IMG_B } }))

  const noHmParts = brainSent[0][2].content
  const withHmParts = brainSent[1][2].content
  assert.ok(Array.isArray(noHmParts) && Array.isArray(withHmParts))
  assert.equal(countImages([brainSent[0][2]]), 1)
  assert.equal(countImages([brainSent[1][2]]), 2)
  assert.equal(
    noHmParts.some((p) => p.type === 'text' && p.text.includes('fixed base-camera height map Z')),
    false,
  )
  assert.equal(
    withHmParts.some((p) => p.type === 'text' && p.text.includes('fixed base-camera height map Z')),
    true,
  )
})
