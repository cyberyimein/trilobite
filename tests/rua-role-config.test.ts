import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { Brain } from '../src/brain/agent.ts'
import {
  getBrainConfig,
  getBrainPrompts,
  loadBrainConfig,
  loadBrainPrompts,
  parseBrainConfig,
  parseBrainPrompts,
} from '../src/brain/context.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import {
  getCerebellumConfig,
  getCerebellumPrompts,
  loadCerebellumConfig,
  loadCerebellumPrompts,
  parseCerebellumConfig,
  parseCerebellumPrompts,
} from '../src/cerebellum/context.ts'
import { PerceptionRouter } from '../src/perception/index.ts'
import { getSharedPrompts, loadSharedPrompts, parseSharedPrompts } from '../src/config/prompt-loader.ts'
import { YamlParseError, parseYaml } from '../src/config/yaml.ts'
import type { Message } from '../src/models/llm.ts'
import type { Goal, TelemetryFrame } from '../src/contracts/robot-types.ts'

test('YAML configs and prompts load cleanly from a different working directory and are deeply frozen', () => {
  const prevCwd = process.cwd()
  try {
    process.chdir(tmpdir())
    const shared = loadSharedPrompts()
    const brainCfg = loadBrainConfig()
    const cerebCfg = loadCerebellumConfig()
    const brainPrompts = loadBrainPrompts(undefined, shared)
    const cerebPrompts = loadCerebellumPrompts(undefined, shared)

    assert.equal(brainCfg.model.reasoningEffort, 'xhigh')
    assert.equal(brainCfg.model.maxTokens, 4096)
    assert.equal(brainCfg.context.compactAfterWakes, 6)
    assert.equal(brainCfg.context.compactAboveImages, 12)
    assert.equal(brainCfg.context.keepRecentUserTurns, 2)

    assert.equal(cerebCfg.model.reasoningEffort, 'low')
    assert.equal(cerebCfg.model.maxTokens, 256)
    assert.equal(cerebCfg.memory.relevantFactsLimit, 2)
    assert.equal(cerebCfg.context.compactAfterFrames, 8)
    assert.equal(cerebCfg.context.keepRecentTurns, 4)
    assert.equal(cerebCfg.context.imageLimit, 2)

    assert.ok(Object.isFrozen(brainCfg))
    assert.ok(Object.isFrozen(brainCfg.model))
    assert.ok(Object.isFrozen(brainCfg.memory))
    assert.ok(Object.isFrozen(brainCfg.context))
    assert.ok(Object.isFrozen(cerebCfg))
    assert.ok(Object.isFrozen(cerebCfg.memory))
    assert.ok(Object.isFrozen(brainPrompts))
    assert.ok(Object.isFrozen(cerebPrompts))
    assert.ok(Object.isFrozen(shared))
    assert.ok(brainPrompts.dualArmSystemExtension.includes('"armId"'))
    assert.ok(brainPrompts.dualArmTaskBanner.includes('DUAL-ARM MODE'))

    // Cached getters return identical frozen instances
    assert.equal(getBrainConfig(), getBrainConfig())
    assert.equal(getCerebellumConfig(), getCerebellumConfig())
    assert.equal(getBrainPrompts(), getBrainPrompts())
    assert.equal(getCerebellumPrompts(), getCerebellumPrompts())
    assert.equal(getSharedPrompts(), getSharedPrompts())
  } finally {
    process.chdir(prevCwd)
  }
})

test('strict YAML parser rejects duplicate keys, tabs, and malformed syntax', () => {
  assert.throws(
    () => parseYaml('a: 1\na: 2\n', 'dup.yaml'),
    (err: unknown) => err instanceof YamlParseError && /unique|duplicate/i.test(err.message),
  )
  assert.throws(
    () => parseYaml('model:\n  maxTokens: 100\n  maxTokens: 200\n', 'nested-dup.yaml'),
    (err: unknown) => err instanceof YamlParseError && /unique|duplicate/i.test(err.message),
  )
  assert.throws(
    () => parseYaml('model:\n\tmaxTokens: 100\n', 'tabs.yaml'),
    (err: unknown) => err instanceof YamlParseError && /tab/i.test(err.message),
  )
  assert.throws(
    () => parseYaml('key: "unterminated\n', 'quote.yaml'),
    (err: unknown) => err instanceof YamlParseError && /quote|end/i.test(err.message),
  )
})

test('strict schema validation rejects unknown fields, invalid types, missing fragments, and bad placeholders', () => {
  const validBrainCfg = [
    'model:',
    '  reasoningEffort: xhigh',
    '  maxTokens: 4096',
    'memory:',
    '  includeBodyMemory: true',
    '  includeSpatialMemory: true',
    'context:',
    '  compactAfterWakes: 6',
    '  compactAboveImages: 12',
    '  keepRecentUserTurns: 2',
  ].join('\n')

  // Unknown field
  assert.throws(() => parseBrainConfig(validBrainCfg + '\nextra: true\n'), /unknown field 'extra'/)
  // Invalid type (string where boolean required)
  assert.throws(
    () => parseBrainConfig(validBrainCfg.replace('includeBodyMemory: true', 'includeBodyMemory: "yes"')),
    /must be a boolean/,
  )
  // Invalid type (0 where positive integer required)
  assert.throws(
    () => parseBrainConfig(validBrainCfg.replace('compactAfterWakes: 6', 'compactAfterWakes: 0')),
    /must be an integer >= 1/,
  )

  // Cerebellum unknown field & invalid type
  const validCerebCfg = [
    'model:',
    '  reasoningEffort: low',
    '  maxTokens: 256',
    'memory:',
    '  includeBodyMemory: true',
    '  includeSpatialMemory: true',
    '  relevantFactsLimit: 2',
    'context:',
    '  compactAfterFrames: 8',
    '  keepRecentTurns: 4',
    '  imageLimit: 2',
  ].join('\n')
  assert.throws(() => parseCerebellumConfig(validCerebCfg.replace('imageLimit: 2', 'imageLimit: -1')), /non-negative integer/)
  assert.throws(() => parseCerebellumConfig(validCerebCfg + '\nunknownKey: 1\n'), /unknown field 'unknownKey'/)

  // Missing fragment reference in prompts
  const shared = getSharedPrompts()
  assert.throws(
    () =>
      parseCerebellumPrompts(
        [
          'systemOrder:',
          '  - shared.robotCapabilities',
          '  - role.nonexistent',
          'opcodeOnlySystemOrder:',
          '  - role.opcodeOnlyBody',
          'fragments:',
          '  defaultBody: a',
          '  opcodeOnlyBody: b',
          '  controlRules: c',
        ].join('\n'),
        shared,
      ),
    /missing role fragment 'role\.nonexistent'/,
  )

  // Missing required placeholder in shared prompts
  assert.throws(
    () =>
      parseSharedPrompts(
        [
          'fragments:',
          '  robotCapabilities: "caps {{graspDepthCapability}}{{bodyMemoryCapability}}{{spatialMemoryCapability}}"',
          '  graspDepthCapabilityEnabled: enabled',
          '  graspDepthCapabilityDisabled: disabled',
          '  bodyMemoryCapability: body',
          '  spatialMemoryCapability: spatial',
          '  opcodeReference: no placeholders here',
        ].join('\n'),
      ),
    /missing required placeholder \{\{regionMinSidePx\}\}/,
  )

  // Unknown placeholder in Brain jsonRepair template
  assert.throws(
    () =>
      parseBrainPrompts(
        [
          'systemOrder:',
          '  - role.planner',
          'fragments:',
          '  planner: planner text',
          'templates:',
          '  jsonRepair: "Error: {{errorMessage}} {{unknownToken}}"',
          '  exploreStepInstructions: "side {{regionMinSidePx}}..{{regionMaxSidePx}}"',
          '  exploreReviewInstruction: "review"',
          '  dualArmSystemExtension: "dual arm ext"',
          '  dualArmTaskBanner: "dual arm banner"',
        ].join('\n'),
        shared,
      ),
    /unknown placeholder \{\{unknownToken\}\}/,
  )

  // Missing required placeholder in Brain jsonRepair template
  assert.throws(
    () =>
      parseBrainPrompts(
        [
          'systemOrder:',
          '  - role.planner',
          'fragments:',
          '  planner: planner text',
          'templates:',
          '  jsonRepair: "No error placeholder here"',
          '  exploreStepInstructions: "side {{regionMinSidePx}}..{{regionMaxSidePx}}"',
          '  exploreReviewInstruction: "review"',
          '  dualArmSystemExtension: "dual arm ext"',
          '  dualArmTaskBanner: "dual arm banner"',
        ].join('\n'),
        shared,
      ),
    /missing required placeholder \{\{errorMessage\}\}/,
  )
})

test('role memory narrowing hides configured sections per role without mutating input or bypassing vision mode', async () => {
  const fullFrame: TelemetryFrame = {
    episodeId: 'ep-mem-1',
    epoch: 1,
    goalId: 'G1',
    observationId: 5,
    captureMonoMs: 2500,
    sensor: {
      eePosCm: [10, 2, 8],
      eeRpyDeg: [0, 0, 0],
      eeVelCmS: [0, 0, 0],
      holdState: 'HOLDING',
      holdProfile: 'firm',
      gripWidthCm: 2.1,
      contactState: 'FREE',
      contactForceN: 0.1,
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      minJointMargin: 24,
      wsWarn: 'none',
      motionState: 'IDLE',
      signals: ['holding_stable'],
      bodyMemory: {
        tcpPosCm: [10, 2, 8],
        tcpRpyDeg: [0, 0, 0],
        jawAxisBase: [0, 1, 0],
        approachAxisBase: [0, 0, -1],
        holding: true,
        gripWidthCm: 2.1,
        minJointMarginDeg: 24,
        tightestJoint: { joint: 4, side: 'lower', marginDeg: 24 },
        heldObject: {
          id: 'peg',
          source: 'tracked_from_grasp',
          shape: 'elongated',
          confidence: 'HIGH',
          disturbed: false,
          clipped: false,
          graspObsId: 1,
          rotSinceGraspDeg: 0,
          tcpDeltaSinceGraspCm: [0, 0, 0],
        },
      },
      spatialMemory: [
        { id: 'slot', posCm: [18, 2, 7.5], state: 'VISIBLE', source: 'base_rgbd', lastSeenObsId: 5, uncertaintyCm: 0.3 },
      ],
    },
  }

  const goal: Goal = {
    goalId: 'G1',
    epoch: 1,
    kind: 'TRANSPORT',
    objective: 'Advance peg.',
    visualAnchor: 'Slot in base view.',
    relevantFacts: ['fact-A', 'fact-B'],
    constraints: { maxStepCm: 2, speedScale: 0.3, holdProfile: 'firm' },
    successCriteria: 'Inserted.',
    abortConditions: ['Blocked.'],
    timeoutMs: 10_000,
  }

  // Narrow Brain: hide bodyMemory, keep spatialMemory.
  const brainSent: Message[][] = []
  const narrowedBrainCfg = {
    ...getBrainConfig(),
    memory: { includeBodyMemory: false, includeSpatialMemory: true },
  }
  const brain = new Brain(
    {
      async chat(messages) {
        brainSent.push(structuredClone(messages))
        return {
          content: JSON.stringify({
            diagnosis: 'ok',
            queue_op: 'TASK_DONE',
            request_recovery: false,
            goals: [],
          }),
        }
      },
    },
    { config: narrowedBrainCfg },
  )
  brain.reset('Insert peg', { episodeId: 'ep-mem-1' })
  await brain.plan({
    episodeId: 'ep-mem-1',
    epoch: 1,
    events: [{ code: 'TASK_START', priority: 'P2' }],
    latestSensor: fullFrame.sensor,
  })
  const brainSysPrompt = String(brainSent[0][0].content)
  assert.doesNotMatch(brainSysPrompt, /`BODY_MEMORY` & `HELD_OBJECT`/, 'Brain system prompt must omit BODY_MEMORY when disabled')
  assert.match(brainSysPrompt, /`SPATIAL_MEMORY` \(World Memory\)/, 'Brain system prompt must keep SPATIAL_MEMORY when enabled')
  const brainWakeText = Array.isArray(brainSent[0][2].content) && brainSent[0][2].content[0]?.type === 'text'
    ? brainSent[0][2].content[0].text
    : ''
  assert.doesNotMatch(brainWakeText, /"bodyMemory"/)
  assert.match(brainWakeText, /"spatialMemory"/)
  // Original frame sensor must NOT be mutated
  assert.ok(fullFrame.sensor.bodyMemory)

  // Default Cerebellum still sees BOTH bodyMemory and spatialMemory in prompt & packet (unaffected by Brain's narrowing)
  const defaultCerebSent: Message[][] = []
  const defaultCereb = new Cerebellum({
    async chatStream(messages, { onDelta }) {
      defaultCerebSent.push(structuredClone(messages))
      onDelta('Holding peg.\nwait\n')
      return {}
    },
  })
  await defaultCereb.run(goal, fullFrame)
  const defaultCerebSys = String(defaultCerebSent[0][0].content)
  assert.match(defaultCerebSys, /`BODY_MEMORY` & `HELD_OBJECT`/)
  assert.match(defaultCerebSys, /`SPATIAL_MEMORY` \(World Memory\)/)
  const defaultPacket = Array.isArray(defaultCerebSent[0][2].content) && defaultCerebSent[0][2].content[0]?.type === 'text'
    ? defaultCerebSent[0][2].content[0].text
    : ''
  assert.match(defaultPacket, /BODY_MEMORY:/)
  assert.match(defaultPacket, /HELD_OBJECT:/)
  assert.match(defaultPacket, /SPATIAL_MEMORY:/)

  // Narrow Cerebellum: hide spatialMemory & limit relevantFactsLimit to 1.
  const narrowedCerebSent: Message[][] = []
  const narrowedCereb = new Cerebellum(
    {
      async chatStream(messages, { onDelta }) {
        narrowedCerebSent.push(structuredClone(messages))
        onDelta('Holding peg.\nwait\n')
        return {}
      },
    },
    {
      config: {
        ...getCerebellumConfig(),
        memory: { includeBodyMemory: true, includeSpatialMemory: false, relevantFactsLimit: 1 },
      },
    },
  )
  await narrowedCereb.run(goal, fullFrame)
  const narrowedCerebSys = String(narrowedCerebSent[0][0].content)
  assert.match(narrowedCerebSys, /`BODY_MEMORY` & `HELD_OBJECT`/)
  assert.doesNotMatch(narrowedCerebSys, /`SPATIAL_MEMORY` \(World Memory\)/, 'Cerebellum system prompt must omit SPATIAL_MEMORY when disabled')
  assert.match(String(narrowedCerebSent[0][1].content), /"relevantFacts":\["fact-A"\]/)
  const narrowedPacket = Array.isArray(narrowedCerebSent[0][2].content) && narrowedCerebSent[0][2].content[0]?.type === 'text'
    ? narrowedCerebSent[0][2].content[0].text
    : ''
  assert.match(narrowedPacket, /BODY_MEMORY:/)
  assert.doesNotMatch(narrowedPacket, /SPATIAL_MEMORY:/)
  assert.ok(fullFrame.sensor.spatialMemory)

  // Vision mode: even with includeBodyMemory/includeSpatialMemory = true, unauthorized fields are NOT exposed.
  const visionFrame = new PerceptionRouter('vision').route(fullFrame)!
  const visionCerebSent: Message[][] = []
  const visionCereb = new Cerebellum({
    async chatStream(messages, { onDelta }) {
      visionCerebSent.push(structuredClone(messages))
      onDelta('Peg visible.\nwait\n')
      return {}
    },
  })
  await visionCereb.run(goal, visionFrame)
  const visionPacket = Array.isArray(visionCerebSent[0][2].content) && visionCerebSent[0][2].content[0]?.type === 'text'
    ? visionCerebSent[0][2].content[0].text
    : ''
  assert.doesNotMatch(visionPacket, /BODY_MEMORY:/)
  assert.doesNotMatch(visionPacket, /SPATIAL_MEMORY:/)
})

test('config.ts preserves env override precedence and loads YAML defaults from a different cwd', () => {
  const configUrl = pathToFileURL(resolve(process.cwd(), 'src/config/config.ts')).href
  const out = execFileSync(
    process.execPath,
    [
      '--experimental-transform-types',
      '-e',
      `
      import { config } from ${JSON.stringify(configUrl)}
      console.log(JSON.stringify({
        brain: { model: config.brain.model, reasoningEffort: config.brain.reasoningEffort, maxTokens: config.brain.maxTokens },
        cerebellum: { model: config.cerebellum.model, reasoningEffort: config.cerebellum.reasoningEffort, maxTokens: config.cerebellum.maxTokens },
      }))
      `,
    ],
    {
      cwd: tmpdir(),
      env: {
        PATH: process.env.PATH,
        LLM_MODEL: 'test/fallback-model',
        BRAIN_MODEL: 'test/brain-override',
        BRAIN_REASONING_EFFORT: 'high',
        BRAIN_MAX_TOKENS: '2048',
        CEREBELLUM_MAX_TOKENS: '128',
      },
      encoding: 'utf8',
    },
  )
  const parsed = JSON.parse(out.trim())
  assert.deepEqual(parsed, {
    brain: { model: 'test/brain-override', reasoningEffort: 'high', maxTokens: 2048 },
    cerebellum: { model: 'test/fallback-model', reasoningEffort: 'low', maxTokens: 128 },
  })
})

test('Cerebellum keepRecentTurns (1..4) always compacts on whole (user, assistant) turn boundaries', async () => {
  const goal: Goal = {
    goalId: 'GT1',
    epoch: 1,
    kind: 'APPROACH',
    objective: 'Track target.',
    visualAnchor: 'Target in view.',
    constraints: { maxStepCm: 4, holdProfile: 'off' },
    successCriteria: 'Aligned.',
    abortConditions: [],
    timeoutMs: 5000,
  }
  const makeFrame = (obsId: number): TelemetryFrame => ({
    episodeId: 'ep-turns',
    epoch: 1,
    goalId: 'GT1',
    observationId: obsId,
    captureMonoMs: obsId * 500,
    sensor: { holdState: 'OPEN' },
  })

  for (const keepRecentTurns of [1, 2, 3, 4]) {
    const cereb = new Cerebellum(
      {
        async chatStream(_messages, { onDelta }) {
          onDelta('Holding steady.\nwait\n')
          return {}
        },
      },
      {
        config: {
          ...getCerebellumConfig(),
          context: { compactAfterFrames: 4, keepRecentTurns, imageLimit: 2 },
        },
      },
    )
    for (let f = 1; f <= 6; f++) {
      await cereb.run(goal, makeFrame(f))
    }
    const conv = cereb.conversation
    assert.equal(conv.length, 2 + keepRecentTurns * 2)
    assert.equal(conv[0].role, 'system')
    assert.equal(conv[1].role, 'user')
    for (let i = 2; i < conv.length; i += 2) {
      assert.equal(conv[i].role, 'user', `keepRecentTurns=${keepRecentTurns}: message ${i} must be user (never orphan assistant)`)
      assert.equal(conv[i + 1].role, 'assistant', `keepRecentTurns=${keepRecentTurns}: message ${i + 1} must be assistant`)
    }
  }
})
