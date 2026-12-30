import test from 'node:test'
import assert from 'node:assert/strict'
import { Brain, type BrainModel } from '../src/brain/agent.ts'
import type { Message, Model } from '../src/models/llm.ts'
import type { TelemetryFrame } from '../src/contracts/robot-types.ts'
import {
  createEbEmbodimentAdapter,
  createEbRuaAgent,
  EbCapabilityConflictError,
  formatEbSensorPacket,
  compactEbForBrain,
  getEbBrainPrompts,
} from '../src/embodiment/eb-harness.ts'
import {
  createEbCapabilities,
  EmbodiedBenchRobotEnv,
} from '../src/transport/embodiedbench/index.ts'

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

function makeRichEbFrame(): TelemetryFrame {
  return {
    episodeId: 'ep-r3',
    epoch: 1,
    goalId: 'G1',
    observationId: 2,
    captureMonoMs: 1234,
    sensor: {
      eb: {
        body: 'eb-manipulation',
        evalSet: 'base',
        episodeIndex: 0,
        taskVariation: 'pick_cube_shape',
        instruction: 'pick up the cube',
        step: 2,
        maxSteps: 15,
        ebObservationId: 2,
        resolution: 300,
        terminated: false,
        truncated: false,
        imageFormat: 'png',
        annotations: { xyzAxes: true, detectionBoxes: false },
        avgObjCoord: {
          'object 1': [40, 30, 12],
          'object 2': [50, 50, 15],
        },
        actionSuccess: true,
        envFeedback: 'Last action is valid.',
        derived: {
          relativeVectors: [
            { from: 'object 1', to: 'object 2', deltaCells: [10, 20, 3], distCells: 22.6 },
          ],
          lastActionAnalysis: {
            sentAction: [40, 30, 12, 0, 60, 60, 0],
            continuousPose: {
              positionMeters: [0.1, 0.2, 0.3],
              eulerDegrees: [0, 0, 0],
              gripperOpen: false,
              gripperState: 'closed',
            },
            validity: 'valid',
            indistinguishableFromPrevious: false,
            deltaFromPreviousCells: [0, 0, -7],
          },
        },
        estimated: {
          trackedObjects: [
            {
              trackId: 'T1',
              currentLabel: 'object 1',
              previousLabel: 'object 2',
              labelChanged: true,
              coord: [40, 30, 12],
              displacementFromPrevStepCells: [1, 2, 0],
              displacementFromResetCells: [1, 2, 0],
              missingFrames: 0,
              validity: 'valid',
            },
          ],
          holdHypothesis: {
            state: 'likely_holding',
            confidence: 'medium',
            candidateTrackId: 'T1',
            validity: 'valid',
            evidence: ['gripper closed near T1'],
          },
          commandedPoseHypothesis: {
            lastValidAction: [40, 30, 12, 0, 60, 60, 0],
            lastValidStep: 2,
            validity: 'valid',
          },
        },
      },
    },
  }
}

test('R3: conflicting E-env and C-role capabilities throw EbCapabilityConflictError before any model call', () => {
  let modelCalled = false
  const brainModel: BrainModel = {
    async chat() {
      modelCalled = true
      return { content: '{}' }
    },
  }
  const cerebellumModel: Pick<Model, 'chatStream'> = {
    async chatStream() {
      modelCalled = true
      return {}
    },
  }

  const envE = new EmbodiedBenchRobotEnv({
    baseUrl: 'http://127.0.0.1:1',
    capabilityOptions: { allowDerived: true, allowEstimated: true },
  })
  const capsC = createEbCapabilities({ allowDerived: false, allowEstimated: false })

  assert.throws(
    () =>
      createEbRuaAgent({
        env: envE,
        brainModel,
        cerebellumModel,
        capabilities: capsC,
      }),
    (err: unknown) => {
      assert.ok(err instanceof EbCapabilityConflictError)
      assert.ok(err.conflicts.length >= 2)
      assert.match(err.message, /relativeVector|trackedObjectPose/)
      return true
    },
  )
  assert.equal(modelCalled, false)
})

test('R3: unsupported OBSERVATION_MODE (explicit or process.env) is rejected before any model call', () => {
  const brainModel: BrainModel = {
    async chat() {
      throw new Error('should not be called')
    },
  }
  const cerebellumModel: Pick<Model, 'chatStream'> = {
    async chatStream() {
      throw new Error('should not be called')
    },
  }
  const envC = new EmbodiedBenchRobotEnv({
    baseUrl: 'http://127.0.0.1:1',
    capabilityOptions: { allowDerived: false, allowEstimated: false },
  })

  // Explicit observationMode='vision' or 'oracle'
  for (const mode of ['vision', 'oracle'] as const) {
    assert.throws(
      () =>
        createEbRuaAgent({
          env: envC,
          brainModel,
          cerebellumModel,
          observationMode: mode,
        }),
      (err: unknown) => err instanceof EbCapabilityConflictError && err.message.includes(`OBSERVATION_MODE='${mode}'`),
    )
  }

  // Global process.env.OBSERVATION_MODE='vision'
  const prev = process.env.OBSERVATION_MODE
  try {
    process.env.OBSERVATION_MODE = 'vision'
    assert.throws(
      () =>
        createEbRuaAgent({
          env: envC,
          brainModel,
          cerebellumModel,
        }),
      (err: unknown) => err instanceof EbCapabilityConflictError && err.message.includes("OBSERVATION_MODE='vision'"),
    )
  } finally {
    if (prev === undefined) delete process.env.OBSERVATION_MODE
    else process.env.OBSERVATION_MODE = prev
  }
})

test('R3: capability-gated projection strictly matches C (native), D (derived), E (both), and E_est_only', () => {
  const frame = makeRichEbFrame()
  const capsC = createEbCapabilities({ allowDerived: false, allowEstimated: false })
  const capsD = createEbCapabilities({ allowDerived: true, allowEstimated: false })
  const capsE = createEbCapabilities({ allowDerived: true, allowEstimated: true })
  const capsEstOnly = createEbCapabilities({ allowDerived: false, allowEstimated: true })

  // Group C: strips BOTH derived and estimated everywhere
  const adapterC = createEbEmbodimentAdapter(capsC)
  const packetC = formatEbSensorPacket(frame, capsC)
  assert.doesNotMatch(packetC, /DERIVED|ESTIMATED|HOLD_HYPOTHESIS|LAST_VALID_COMMANDED/)
  const brainC = compactEbForBrain(frame.sensor.eb, { capabilities: capsC })!
  assert.equal('derived' in brainC, false)
  assert.equal('estimated' in brainC, false)
  const filteredC = adapterC.filterTelemetry!(frame).sensor.eb as Record<string, unknown>
  assert.equal('derived' in filteredC, false)
  assert.equal('estimated' in filteredC, false)

  // Group D: includes derived, strips estimated
  const packetD = formatEbSensorPacket(frame, capsD)
  assert.match(packetD, /DERIVED \(source=derived/)
  assert.doesNotMatch(packetD, /ESTIMATED|HOLD_HYPOTHESIS/)
  const brainD = compactEbForBrain(frame.sensor.eb, { capabilities: capsD })!
  assert.equal('derived' in brainD, true)
  assert.equal('estimated' in brainD, false)

  // Group E: includes both
  const packetE = formatEbSensorPacket(frame, capsE)
  assert.match(packetE, /DERIVED \(source=derived/)
  assert.match(packetE, /ESTIMATED \(source=estimated/)
  const brainE = compactEbForBrain(frame.sensor.eb, { capabilities: capsE })!
  assert.equal('derived' in brainE, true)
  assert.equal('estimated' in brainE, true)

  // E_est_only: strips derived, includes estimated
  const packetEstOnly = formatEbSensorPacket(frame, capsEstOnly)
  assert.doesNotMatch(packetEstOnly, /DERIVED \(source=derived/)
  assert.match(packetEstOnly, /ESTIMATED \(source=estimated/)
  const brainEstOnly = compactEbForBrain(frame.sensor.eb, { capabilities: capsEstOnly })!
  assert.equal('derived' in brainEstOnly, false)
  assert.equal('estimated' in brainEstOnly, true)

  // Dynamic image description uses actual resolution, annotations, and mime (never hardcoded 500x500 or wrist cam)
  const imgDesc = adapterC.describeImage!({ sensor: frame.sensor })
  assert.equal(imgDesc.mime, 'image/png')
  assert.match(imgDesc.label!, /300x300/)
  assert.match(imgDesc.label!, /world XYZ axes/)
  assert.doesNotMatch(imgDesc.label!, /numbered object boxes|500x500|wrist/i)
})

test('R3: Brain rejects armId, approachHint, approxTargetCm, and successChecks on EB Goals and repairs before syncGoal', async () => {
  const invalidGoalVariants: Array<[string, Record<string, unknown>, RegExp]> = [
    ['armId', { armId: 'left' }, /armId/],
    ['approachHint', { approachHint: 'top_down' }, /approachHint/],
    ['approxTargetCm', { approxTargetCm: [10, 20, 30] }, /approxTargetCm/],
    ['successChecks', { successChecks: [{ metric: 'dist_cm', op: '<', value: 2 }] }, /successChecks/],
  ]

  for (const [label, badPatch, expectedErr] of invalidGoalVariants) {
    let callIdx = 0
    const calls: Message[][] = []
    const model: BrainModel = {
      async chat(messages) {
        calls.push(messages)
        callIdx++
        if (callIdx === 1) {
          return {
            content: JSON.stringify({
              diagnosis: `Attempt with invalid ${label}`,
              queue_op: 'REPLACE_ALL',
              request_recovery: false,
              goals: [
                {
                  goalId: `G-bad-${label}`,
                  kind: 'GRASP',
                  objective: 'Grasp cube at [40, 30, 12]',
                  visualAnchor: 'red cube',
                  constraints: {},
                  successCriteria: 'Cube grasped',
                  abortConditions: [],
                  timeoutMs: 15000,
                  ...badPatch,
                },
              ],
            }),
          }
        }
        return {
          content: JSON.stringify({
            diagnosis: 'Clean valid EB goal after repair.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: `G-clean-${label}`,
                kind: 'GRASP',
                objective: 'Move to [40, 30, 12] with Roll=0 Pitch=60 Yaw=60 Gripper=0.',
                visualAnchor: 'red cube',
                constraints: {},
                successCriteria: 'Cube grasped.',
                abortConditions: [],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    }

    const brain = new Brain(model, {
      embodiment: createEbEmbodimentAdapter(),
      prompts: getEbBrainPrompts(),
    })
    brain.reset('Pick up the red cube.', {
      episodeId: `eb-r3-goal-${label}`,
      task: 'base:0',
      maxSteps: 15,
      eb: { evalSet: 'base', episodeIndex: 0 },
    })
    const turn = await brain.plan({
      episodeId: `eb-r3-goal-${label}`,
      epoch: 1,
      events: [{ code: 'TASK_START', priority: 'P2' }],
    })

    assert.equal(callIdx, 2, `Expected 1 repair call for ${label}`)
    assert.equal(turn.plan.goals[0]?.goalId, `G-clean-${label}`)
    assert.equal(turn.plan.goals[0]?.armId, undefined)
    assert.equal(turn.plan.goals[0]?.approachHint, undefined)
    assert.equal(turn.plan.goals[0]?.approxTargetCm, undefined)
    assert.match(flattenText(calls[1]!), expectedErr)
  }
})
