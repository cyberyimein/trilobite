import assert from 'node:assert/strict'
import test from 'node:test'
import { Brain, type BrainModel } from '../src/brain/agent.ts'
import { RuaAgent } from '../src/runtime/rua-agent.ts'
import { MockRobotEnv } from '../src/transport/robot-env.ts'
import type { MotionPreviewCandidate, MotionPreviewResult } from '../src/contracts/robot-types.ts'
import type { Model } from '../src/models/llm.ts'

function scriptedBrain(outputs: string[]): BrainModel {
  let index = 0
  return {
    async chat() {
      const content = outputs[Math.min(index++, outputs.length - 1)]
      return { content }
    },
  }
}

function makeGoal(goalId: string, kind = 'APPROACH') {
  return {
    goalId,
    kind,
    objective: 'Execute chosen motion path.',
    visualAnchor: 'target object',
    constraints: { maxStepCm: 8, speedScale: 0.6, holdProfile: 'off', keepLevel: false },
    successCriteria: 'Reached pose.',
    abortConditions: ['collision'],
    timeoutMs: 10000,
  }
}

function deterministicCerebellum(): Pick<Model, 'chatStream'> {
  return {
    async chatStream(_messages, { onDelta }) {
      onDelta('In the wrist view, the target appears aligned.\ndone\n')
      return {}
    },
  }
}

test('Brain schema validates PREVIEW_MOTION and rejects invalid preview payloads', async () => {
  const validPreview = JSON.stringify({
    diagnosis: 'Compare +pitch vs -pitch reachability before flipping.',
    queue_op: 'PREVIEW_MOTION',
    preview_candidates: [
      { id: 'pitch_pos', steps: [{ op: 'orient', args: [180, 85, 90] }] },
      { id: 'pitch_neg', steps: [{ op: 'move_delta', args: [0, 0, 5] }, { op: 'orient', args: [180, -85, 90] }] },
    ],
    request_recovery: false,
    goals: [],
  })
  const brain = new Brain(scriptedBrain([validPreview]))
  brain.reset('Stand up the peg', { episodeId: 'ep-1', task: 'LiftPegUpright-v1' })
  const turn = await brain.plan({ episodeId: 'ep-1', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] })
  assert.equal(turn.plan.queue_op, 'PREVIEW_MOTION')
  assert.equal(turn.plan.preview_candidates?.length, 2)
  assert.equal(turn.plan.goals.length, 0)

  // Disallowed op (grip) inside preview_candidates must fail validation
  const badGrip = JSON.stringify({
    diagnosis: 'Invalid preview with grip.',
    queue_op: 'PREVIEW_MOTION',
    preview_candidates: [{ id: 'bad', steps: [{ op: 'grip', args: ['hold'] }] }],
    request_recovery: false,
    goals: [],
  })
  const badBrain = new Brain(scriptedBrain([badGrip, badGrip, badGrip]))
  badBrain.reset('Test', { episodeId: 'ep-2' })
  await assert.rejects(
    () => badBrain.plan({ episodeId: 'ep-2', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] }),
    /unsupported preview op/i,
  )

  // Missing preview_candidates must fail validation
  const missingCands = JSON.stringify({
    diagnosis: 'Missing candidates.',
    queue_op: 'PREVIEW_MOTION',
    request_recovery: false,
    goals: [],
  })
  const badBrain2 = new Brain(scriptedBrain([missingCands, missingCands, missingCands]))
  badBrain2.reset('Test', { episodeId: 'ep-3' })
  await assert.rejects(
    () => badBrain2.plan({ episodeId: 'ep-3', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] }),
    /PREVIEW_MOTION requires/i,
  )

  // Empty preview_candidates on non-PREVIEW_MOTION plan should be ignored gracefully
  const emptyOnReplace = JSON.stringify({
    diagnosis: 'Normal plan with empty preview_candidates array.',
    queue_op: 'REPLACE_ALL',
    preview_candidates: [],
    request_recovery: false,
    goals: [makeGoal('G1', 'APPROACH')],
  })
  const okBrain = new Brain(scriptedBrain([emptyOnReplace]))
  okBrain.reset('Test', { episodeId: 'ep-4' })
  const okTurn = await okBrain.plan({ episodeId: 'ep-4', epoch: 0, events: [{ code: 'TASK_START', priority: 'P2' }] })
  assert.equal(okTurn.plan.queue_op, 'REPLACE_ALL')
  assert.equal(okTurn.plan.preview_candidates, undefined)
})

test('RuaAgent runs PREVIEW_MOTION, feeds results back to Brain, and completes chosen plan', async () => {
  const seenCandidates: MotionPreviewCandidate[][] = []
  class PreviewMockEnv extends MockRobotEnv {
    async previewMotion(req: { episodeId: string; candidates: MotionPreviewCandidate[]; keepLevel?: boolean }): Promise<MotionPreviewResult> {
      seenCandidates.push(req.candidates)
      return {
        type: 'preview_motion_result',
        ok: true,
        episodeId: req.episodeId,
        observationId: 1,
        physicsStep: 0,
        startPosCm: [0, 0, 15],
        startRpyDeg: [180, 0, 90],
        startMinJointMarginDeg: 25,
        collisionChecked: false,
        results: req.candidates.map((c) => ({
          id: c.id,
          reachable: c.id === 'pitch_neg',
          completedSteps: c.id === 'pitch_neg' ? c.steps.length : 0,
          totalSteps: c.steps.length,
          failedStepIndex: c.id === 'pitch_neg' ? null : 0,
          blockedReason: c.id === 'pitch_neg' ? null : 'JOINT_LIMIT',
          reachedPosCm: [0, 0, 15],
          reachedRpyDeg: c.id === 'pitch_neg' ? [180, -85, 90] : [180, 40, 90],
          reachedFraction: c.id === 'pitch_neg' ? 1 : 0.47,
          minJointMarginDeg: c.id === 'pitch_neg' ? 12.6 : 3.1,
          limitingJoint: c.id === 'pitch_neg'
            ? { joint: 4, side: 'lower', marginDeg: 12.6 }
            : { joint: 6, side: 'upper', marginDeg: 3.1, predictedMarginDeg: -0.4 },
          workspaceClamped: false,
        })),
      }
    }
    async evaluate() {
      return { success: true, score: 1, terminated: true, truncated: false, raw: {} }
    }
  }

  const env = new PreviewMockEnv()
  const brainPrompts: string[] = []
  const outputs = [
    JSON.stringify({
      diagnosis: 'Check +85 vs -85 pitch reachability.',
      queue_op: 'PREVIEW_MOTION',
      preview_candidates: [
        { id: 'pitch_pos', steps: [{ op: 'orient', args: [180, 85, 90] }] },
        { id: 'pitch_neg', steps: [{ op: 'orient', args: [180, -85, 90] }] },
      ],
      request_recovery: false,
      goals: [],
    }),
    JSON.stringify({
      diagnosis: 'pitch_neg is reachable with 12.6 deg margin; execute G1.',
      queue_op: 'REPLACE_ALL',
      request_recovery: false,
      goals: [makeGoal('G1', 'APPROACH')],
    }),
    JSON.stringify({
      diagnosis: 'Goal done.',
      queue_op: 'TASK_DONE',
      request_recovery: false,
      goals: [],
    }),
  ]
  let idx = 0
  const brainModel: BrainModel = {
    async chat(messages) {
      const last = messages.at(-1)
      const text = typeof last?.content === 'string'
        ? last.content
        : Array.isArray(last?.content)
          ? last.content.map((p) => (p.type === 'text' ? p.text : '')).join('\n')
          : ''
      brainPrompts.push(text)
      return { content: outputs[Math.min(idx++, outputs.length - 1)] }
    },
  }

  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  const res = await agent.run('Stand up the peg', 'LiftPegUpright-v1')
  assert.equal(res.status, 'done')
  assert.equal(seenCandidates.length, 1)
  assert.equal(seenCandidates[0].length, 2)
  assert.ok(brainPrompts[1].includes('PREVIEW_MOTION_READY'))
  assert.ok(brainPrompts[1].includes('"collisionChecked":false'))
  assert.ok(brainPrompts[1].includes('JOINT_LIMIT'))
  assert.ok(brainPrompts[1].includes('pitch_neg'))
})

test('RuaAgent blocks PREVIEW_MOTION in vision mode and caps consecutive previews at 2', async () => {
  const env = new MockRobotEnv()
  const prompts: string[] = []
  const previewJson = JSON.stringify({
    diagnosis: 'Try preview.',
    queue_op: 'PREVIEW_MOTION',
    preview_candidates: [{ id: 'p1', steps: [{ op: 'rotate', args: [45] }] }],
    request_recovery: false,
    goals: [],
  })
  const doneJson = JSON.stringify({
    diagnosis: 'Done.',
    queue_op: 'TASK_DONE',
    request_recovery: false,
    goals: [],
  })

  // Vision mode test
  let i1 = 0
  const agentVision = new RuaAgent({
    env,
    observationMode: 'vision',
    brainModel: {
      async chat(messages) {
        prompts.push(JSON.stringify(messages.at(-1)?.content))
        return { content: i1++ === 0 ? previewJson : doneJson }
      },
    },
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  await agentVision.run('Test vision', 'PickCube-v1')
  assert.ok(prompts[1].includes('PREVIEW_MOTION_UNAVAILABLE'))
  assert.ok(prompts[1].includes('vision mode'))

  // Consecutive cap test (3rd consecutive preview is rejected)
  const capPrompts: string[] = []
  let i2 = 0
  const agentCap = new RuaAgent({
    env,
    observationMode: 'sensors',
    brainModel: {
      async chat(messages) {
        capPrompts.push(JSON.stringify(messages.at(-1)?.content))
        return { content: i2++ < 3 ? previewJson : doneJson }
      },
    },
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 3000,
  })
  await agentCap.run('Test cap', 'PickCube-v1')
  assert.ok(capPrompts[1].includes('PREVIEW_MOTION_READY'))
  assert.ok(capPrompts[2].includes('PREVIEW_MOTION_READY'))
  assert.ok(capPrompts[3].includes('PREVIEW_MOTION_UNAVAILABLE'))
  assert.ok(capPrompts[3].includes('twice consecutively'))
})

test('EXPLORE step parses preview_motion with candidates or args and dispatches as read-only', async () => {
  const brain = new Brain(
    scriptedBrain([
      JSON.stringify({
        thought: 'Rehearse pre-grasp + flip inside EXPLORE',
        op: 'preview_motion',
        candidates: [
          {
            id: 'c1',
            steps: [
              { op: 'rotate', args: [90] },
              { op: 'descend', args: [-8] },
            ],
          },
        ],
      }),
    ]),
  )
  brain.reset('Test explore preview', { episodeId: 'ep-exp' })
  const step = await brain.exploreStep('EXPLORE step 1', undefined)
  assert.equal(step.end, false)
  assert.equal(step.actions.length, 1)
  assert.equal(step.actions[0].op, 'preview_motion')
  assert.equal(step.actions[0].args.length, 1)
})

test('RuaAgent soft-warns on 3rd consecutive EXPLORE and allows it if Brain confirms', async () => {
  const env = new MockRobotEnv()
  let exploreStarts = 0
  const origStart = env.exploreStart.bind(env)
  env.exploreStart = async (req) => {
    exploreStarts++
    return origStart(req)
  }
  const explorePlan = JSON.stringify({
    diagnosis: 'Need HD inspect.',
    queue_op: 'EXPLORE',
    explore_objective: 'Check target',
    request_recovery: false,
    goals: [],
  })
  const endExplore = JSON.stringify({ thought: 'Done.', end: true, reason: 'done' })
  const reviewExplore = JSON.stringify({ readiness: 'INCOMPLETE', inferences: ['partial'] })
  const donePlan = JSON.stringify({
    diagnosis: 'Finish.',
    queue_op: 'TASK_DONE',
    request_recovery: false,
    goals: [],
  })

  // Sequence:
  // 1) EXPLORE #1 (plan + step + review)
  // 2) EXPLORE #2 (plan + step + review)
  // 3) EXPLORE #3 -> triggers EXPLORE_CONFIRM_NEEDED soft warning
  // 4) Brain confirms EXPLORE #3 (plan + step + review) -> allowed!
  // 5) TASK_DONE
  const scripted = [
    explorePlan, endExplore, reviewExplore,
    explorePlan, endExplore, reviewExplore,
    explorePlan, // triggers soft warning
    explorePlan, endExplore, reviewExplore, // confirmed 3rd EXPLORE
    donePlan,
  ]
  const seenPrompts: string[] = []
  let idx = 0
  const agent = new RuaAgent({
    env,
    brainModel: {
      async chat(messages) {
        seenPrompts.push(JSON.stringify(messages.at(-1)?.content))
        return { content: scripted[Math.min(idx++, scripted.length - 1)] }
      },
    },
    cerebellumModel: deterministicCerebellum(),
    coalesceMs: { P0: 1, P1: 1, P2: 1 },
    timeoutMs: 5000,
  })
  await agent.run('Test explore soft confirm', 'PegInsertionSide-v1')
  assert.equal(exploreStarts, 3)
  assert.ok(seenPrompts.some((p) => p.includes('EXPLORE_CONFIRM_NEEDED')))
})

test('Perception formats BODY_MEMORY and HELD_OBJECT and hides both in vision mode', async () => {
  const { PerceptionRouter } = await import('../src/perception/index.ts')
  const sensors = new PerceptionRouter('sensors')
  const vision = new PerceptionRouter('vision')
  const frame = {
    episodeId: 'ep-bm',
    epoch: 1,
    goalId: 'G1',
    observationId: 10,
    captureMonoMs: 2000,
    sensor: {
      eePosCm: [-5.2, 3.1, 10.8] as [number, number, number],
      eeRpyDeg: [180, 0, 90] as [number, number, number],
      holdState: 'HOLDING' as const,
      bodyMemory: {
        tcpPosCm: [-5.2, 3.1, 10.8] as [number, number, number],
        tcpRpyDeg: [180, 0, 90] as [number, number, number],
        jawAxisBase: [1, 0, 0] as [number, number, number],
        approachAxisBase: [0, 0, -1] as [number, number, number],
        holding: true,
        gripWidthCm: 3.8,
        minJointMarginDeg: 24.5,
        tightestJoint: { joint: 4, side: 'lower' as const, marginDeg: 24.5 },
        heldObject: {
          id: 'peg',
          source: 'auto_wrist_rgbd',
          shape: 'elongated',
          confidence: 'HIGH' as const,
          disturbed: false,
          clipped: false,
          graspObsId: 9,
          rotSinceGraspDeg: 90,
          tcpDeltaSinceGraspCm: [0, 0, 8] as [number, number, number],
          longAxisBase: [0, 1, 0] as [number, number, number],
          axisYawDeg: 90,
          inclinationDeg: 0,
          endpointACm: [-5.2, 11.1, 10.8] as [number, number, number],
          endpointBCm: [-5.2, -4.9, 10.8] as [number, number, number],
          lengthCm: 16,
        },
      },
      spatialMemory: [
        {
          id: 'box_hole',
          posCm: [-5.2, 20, 8] as [number, number, number],
          state: 'VISIBLE' as const,
          source: 'base_rgbd',
          lastSeenObsId: 8,
          uncertaintyCm: 0.4,
          normalBase: [0, -1, 0] as [number, number, number],
          axis3D: [0, 1, 0] as [number, number, number],
        },
      ],
    },
  }
  const sensorText = sensors.format(frame)
  assert.match(sensorText, /BODY_MEMORY: jaw_axis=\(1, 0, 0\) approach=\(0, 0, -1\) holding=true tightest_joint=J4_lower\(24\.5deg\)/)
  assert.match(sensorText, /HELD_OBJECT: id=peg src=auto_wrist_rgbd shape=elongated conf=HIGH rot_since_grasp=90deg axis=\(0, 1, 0\) yaw=90deg incl=0deg endA=\(-5\.2, 11\.1, 10\.8\)cm endB=\(-5\.2, -4\.9, 10\.8\)cm len=16cm/)
  assert.match(sensorText, /SPATIAL_MEMORY: box_hole:.*axis=\(0, 1, 0\) normal=\(0, -1, 0\)/)

  const visionText = vision.format(frame)
  assert.ok(!visionText.includes('BODY_MEMORY:'))
  assert.ok(!visionText.includes('HELD_OBJECT:'))
  assert.ok(!visionText.includes('box_hole'))
})

test('RuaAgent releases exploreFrozen and resumes normal execution after EXPLORE return BLOCKED', async () => {
  const env = new MockRobotEnv()
  const origEnd = env.exploreEnd.bind(env)
  env.exploreEnd = async (req) => {
    const res = await origEnd(req)
    return {
      ...res,
      ok: false,
      returnResult: 'BLOCKED',
      state: 'RECOVERY_REQUIRED',
      sceneCheck: 'UNVERIFIED',
    }
  }
  let cerebellumCalls = 0
  const cerebellumModel: Model = {
    async chat() {
      return { content: 'done\n' }
    },
    async chatStream(_messages, { onDelta }) {
      cerebellumCalls++
      onDelta('Looking at target.\ndone\n')
      return {}
    },
  }
  const brainModel = scriptedBrain([
    JSON.stringify({
      diagnosis: 'Start explore.',
      queue_op: 'EXPLORE',
      explore_objective: 'Check scene',
      request_recovery: false,
      goals: [],
    }),
    JSON.stringify({ thought: 'End explore.', end: true, reason: 'done' }),
    JSON.stringify({
      diagnosis: 'Explore return blocked; resume with normal approach goal.',
      queue_op: 'REPLACE_ALL',
      request_recovery: false,
      goals: [makeGoal('G_AFTER_BLOCKED_EXPLORE', 'APPROACH')],
    }),
    JSON.stringify({
      diagnosis: 'Goal completed cleanly after recovery.',
      queue_op: 'TASK_DONE',
      request_recovery: false,
      goals: [],
    }),
  ])

  const agent = new RuaAgent({
    env,
    brainModel,
    cerebellumModel,
    timeoutMs: 5000,
    coalesceMs: { P0: 0, P1: 10, P2: 10 },
  })
  const result = await agent.run('Test blocked explore recovery', 'PickCube-v1')
  assert.equal(result.status, 'done')
  assert.ok(cerebellumCalls >= 1, 'Cerebellum must NOT remain stuck in exploreFrozen after EXPLORE return BLOCKED')
  await env.close()
})
