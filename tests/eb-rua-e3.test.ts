import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import net from 'node:net'
import { Brain, type BrainModel } from '../src/brain/agent.ts'
import { StreamingRobotOpcodeParser } from '../src/contracts/robot-opcode.ts'
import {
  createEbEmbodimentAdapter,
  createEbRuaAgent,
  formatEbSensorPacket,
  getEbBrainPrompts,
  getEbCerebellumPrompts,
  isAmbiguousEbObservation,
  parseEbOpcodeLine,
} from '../src/embodiment/eb-harness.ts'
import type { Message, Model } from '../src/models/llm.ts'
import { EmbodiedBenchRobotEnv } from '../src/transport/embodiedbench/index.ts'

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
  const token = 'e3-test-secret'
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

test('StreamingRobotOpcodeParser in eb-manipulation mode accepts only bounded eb_act and rejects ManiSkill opcodes', () => {
  const ebParserOpts = { parseActionLine: parseEbOpcodeLine, isAmbiguousLine: isAmbiguousEbObservation }
  const okParser = new StreamingRobotOpcodeParser(ebParserOpts)
  okParser.feed('The red cube is near [40, 30, 12] in the front view.\neb_act 40 30 12 0 60 60 0\n')
  okParser.flush()
  assert.deepEqual(okParser.errors, [])
  assert.equal(okParser.ambiguityError, undefined)
  assert.equal(okParser.observation, 'The red cube is near [40, 30, 12] in the front view.')
  assert.deepEqual(okParser.actions, [{ op: 'eb_act', args: [40, 30, 12, 0, 60, 60, 0] }])

  // Rejects ManiSkill opcodes in EB mode
  for (const line of ['move_delta 0 3 -2 0.3', 'move_to 10 20 30', 'grip hold', 'align_pixel 120 120', 'home']) {
    const p = new StreamingRobotOpcodeParser(ebParserOpts)
    p.feed(line + '\n')
    p.flush()
    assert.equal(p.actions.length, 0)
    assert.ok(p.errors.length > 0, `Expected ManiSkill opcode '${line}' to error in eb-manipulation mode`)
  }

  // Rejects out-of-bounds eb_act
  for (const line of ['eb_act 100 0 0 60 60 60 1', 'eb_act 0 0 0 121 60 60 1', 'eb_act 0 0 0 60 60 60 2', 'eb_act 0.5 0 0 60 60 60 1']) {
    const p = new StreamingRobotOpcodeParser(ebParserOpts)
    p.feed(line + '\n')
    p.flush()
    assert.equal(p.actions.length, 0)
    assert.ok(p.errors.length > 0, `Expected invalid '${line}' to fail`)
  }

  // Detects ambiguous negated eb_act in observation
  const amb = new StreamingRobotOpcodeParser(ebParserOpts)
  amb.feed('Do not execute eb_act yet.\neb_act 50 50 15 0 60 60 1\n')
  amb.flush()
  assert.ok(amb.ambiguityError)
  assert.equal(amb.actions.length, 0)
})

test('EB Brain validator rejects ManiSkill queue_ops/constraints and repairs cleanly', async () => {
  const calls: Message[][] = []
  let attempt = 0
  const model: BrainModel = {
    async chat(messages) {
      calls.push(messages)
      attempt++
      if (attempt === 1) {
        // Hallucinated ManiSkill VIEW_BASE_DEPTH -> must be rejected and repaired
        return {
          content: JSON.stringify({
            diagnosis: 'Try depth view',
            queue_op: 'VIEW_BASE_DEPTH',
            request_recovery: false,
            goals: [],
          }),
        }
      }
      if (attempt === 2) {
        // Hallucinated ManiSkill speedScale constraint -> must be rejected and repaired
        return {
          content: JSON.stringify({
            diagnosis: 'Move slowly',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G1',
                kind: 'GRASP',
                objective: 'Grasp cube at [40, 30, 12]',
                visualAnchor: 'red cube',
                constraints: { speedScale: 0.3 },
                successCriteria: 'Cube is grasped.',
                abortConditions: ['Planning fails'],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      }
      // Valid EB plan
      return {
        content: JSON.stringify({
          diagnosis: 'Grasp red cube at [40, 30, 12] using top-down orientation.',
          facts_patch: ['target_cube: [40, 30, 12]'],
          queue_op: 'REPLACE_ALL',
          request_recovery: false,
          goals: [
            {
              goalId: 'G1',
              kind: 'GRASP',
              objective: 'Move to [40, 30, 12] with gripper closed.',
              visualAnchor: 'red cube',
              constraints: {},
              successCriteria: 'Gripper closed on red cube.',
              abortConditions: ['Planning fails'],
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
  brain.reset('Pick up the cube.', {
    episodeId: 'eb-base-0-1',
    task: 'base:0',
    maxSteps: 15,
    eb: { evalSet: 'base', episodeIndex: 0 },
  })
  const turn = await brain.plan({
    episodeId: 'eb-base-0-1',
    epoch: 1,
    events: [{ code: 'TASK_START', priority: 'P2' }],
  })
  assert.equal(attempt, 3)
  assert.equal(turn.plan.queue_op, 'REPLACE_ALL')
  assert.equal(turn.plan.goals[0]?.goalId, 'G1')
  assert.match(flattenText(calls[1]!), /VIEW_BASE_DEPTH.*unavailable in eb-manipulation/)
  assert.match(flattenText(calls[2]!), /constraints must be \{\}/)
})

test('E3 dual-layer Brain + Cerebellum runs EB-Manipulation end-to-end with zero ManiSkill capability leaks', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const brainPayloads: string[] = []
    const cerebellumPayloads: string[] = []

    const brainModel: BrainModel = {
      async chat(messages) {
        brainPayloads.push(flattenText(messages))
        return {
          content: JSON.stringify({
            diagnosis: 'Two-stage pick and place using native EB voxel coordinates.',
            facts_patch: ['target: object 1 at [40, 30, 12]', 'goal: [50, 50, 15]'],
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'eb-G1',
                kind: 'GRASP',
                objective: 'Close gripper on target at [40, 80, 12] to move it.',
                visualAnchor: 'object 1 cube',
                constraints: {},
                successCriteria: 'Target moved to y=80.',
                abortConditions: ['Planning failed'],
                timeoutMs: 15000,
              },
              {
                goalId: 'eb-G2',
                kind: 'PLACE',
                objective: 'Move to [50, 50, 15] and open gripper (1) to release.',
                visualAnchor: 'goal container',
                constraints: {},
                successCriteria: 'Cube released at goal.',
                abortConditions: ['Planning failed'],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    }

    let cTurn = 0
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(messages, { onDelta }) {
        cerebellumPayloads.push(flattenText(messages))
        cTurn++
        if (cTurn === 1) {
          onDelta('The cube is at [40, 30, 12] in the front view.\neb_act 40 80 12 0 60 60 0\n')
        } else if (cTurn === 2) {
          onDelta('The cube has shifted past the container and Goal 1 is satisfied.\ndone\n')
        } else {
          onDelta('Releasing at the target location [50, 50, 15].\neb_act 50 50 15 0 60 60 1\n')
        }
        return { usage: { prompt_tokens: 100, completion_tokens: 20 } }
      },
    }

    const agent = createEbRuaAgent({
      env,
      brainModel,
      cerebellumModel,
      timeoutMs: 15_000,
    })

    // Passing empty task string automatically adopts official EB instruction from reset()
    const result = await agent.run('', 'base:0')
    assert.equal(result.status, 'done')
    assert.equal(result.evaluation?.success, true)
    assert.equal(result.evaluation?.score, 1)
    assert.equal(env.auditLog.length, 2)
    assert.deepEqual(env.auditLog[0]?.sentDiscreteAction, [40, 80, 12, 0, 60, 60, 0])
    assert.deepEqual(env.auditLog[1]?.sentDiscreteAction, [50, 50, 15, 0, 60, 60, 1])

    // Verify zero ManiSkill telemetry or nonexistent capability claims in Brain & Cerebellum prompts
    const allBrainText = brainPayloads.join('\n')
    const allCerebellumText = cerebellumPayloads.join('\n')
    assert.doesNotMatch(allBrainText, /physicsHz|controlHz|clockMode|contactForceN|minJointMargin|DEPTH_3x3|measure_pixel|align_pixel/)
    assert.doesNotMatch(allCerebellumText, /POSE: pos=|DEPTH_3x3|GRIP: state=|CONTACT: state=|REFLEX: active=|LIMITS: min_joint_margin/)
    assert.match(allCerebellumText, /\[EB_OBSERVATION #0 step=0\/15/)
    assert.match(allCerebellumText, /\[EB_OBSERVATION #1 step=1\/15/)
    assert.match(allCerebellumText, /object 1: \[50, 60, 12\]/) // Cross-frame ID drift surfaced cleanly!
    assert.match(allBrainText, /pick up the target cube/) // Official instruction loaded from reset

    // Ensure formatEbSensorPacket works cleanly on latest frame
    const formatted = formatEbSensorPacket(env.latestTelemetry!)
    assert.match(formatted, /status=terminated/)
    assert.ok(getEbCerebellumPrompts().systemPrompt.includes('eb_act'))

    await env.close()
  })
})

test('E3 traces planning failure back to Brain and recovers on replan', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    let brainWakes = 0
    let secondWakeText = ''

    const brainModel: BrainModel = {
      async chat(messages) {
        brainWakes++
        const text = flattenText(messages)
        if (brainWakes === 1) {
          return {
            content: JSON.stringify({
              diagnosis: 'Initial attempt.',
              queue_op: 'REPLACE_ALL',
              request_recovery: false,
              goals: [
                {
                  goalId: 'G-fail',
                  kind: 'APPROACH',
                  objective: 'Try unreachable corner.',
                  visualAnchor: 'corner',
                  constraints: {},
                  successCriteria: 'Reached corner.',
                  abortConditions: ['Planning failed'],
                  timeoutMs: 15000,
                },
              ],
            }),
          }
        }
        secondWakeText = text
        return {
          content: JSON.stringify({
            diagnosis: 'Previous step failed planning; redirecting to reachable target [50, 50, 15].',
            facts_patch: ['avoid: [99, 99, 99] unreachable'],
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G-recover',
                kind: 'PLACE',
                objective: 'Move to [50, 50, 15] and open gripper (1).',
                visualAnchor: 'target',
                constraints: {},
                successCriteria: 'Released at target.',
                abortConditions: ['Planning failed'],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    }

    let cTurn = 0
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_messages, { onDelta }) {
        cTurn++
        if (cTurn === 1) {
          onDelta('Attempting corner move.\neb_act 99 99 99 0 60 60 1\n')
        } else if (cTurn === 2) {
          onDelta('Previous action failed planning; escalating to Brain.\nalert planning_failed\n')
        } else {
          onDelta('Executing recovered target move.\neb_act 50 50 15 0 60 60 1\n')
        }
        return {}
      },
    }

    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 15_000 })
    const result = await agent.run('', 'base:0')
    assert.equal(result.status, 'done')
    assert.equal(result.evaluation?.success, true)
    assert.equal(brainWakes, 2)
    // Verify Brain received traceable failure history on wake #2
    assert.match(secondWakeText, /EB_PLANNING_FAILED/)
    assert.match(secondWakeText, /Could not find a path/)
    assert.equal(result.facts.includes('avoid: [99, 99, 99] unreachable'), true)
    await env.close()
  })
})

test('E3 terminates cleanly on 15-step budget exhaustion without extra steps', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const brainModel: BrainModel = {
      async chat() {
        return {
          content: JSON.stringify({
            diagnosis: 'Keep probing.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G-loop',
                kind: 'APPROACH',
                objective: 'Keep moving to [10, 10, 10].',
                visualAnchor: 'table',
                constraints: {},
                successCriteria: 'Never satisfied.',
                abortConditions: [],
                timeoutMs: 30000,
              },
            ],
          }),
        }
      },
    }
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_messages, { onDelta }) {
        onDelta('Probing [10, 10, 10].\neb_act 10 10 10 0 60 60 1\n')
        return {}
      },
    }

    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 20_000 })
    const result = await agent.run('', 'base:0')
    assert.equal(result.status, 'failed')
    assert.equal(result.reason, 'budget_exhausted')
    assert.equal(result.evaluation?.success, false)
    assert.equal(result.evaluation?.truncated, true)
    assert.equal(env.auditLog.length, 15)
    await env.close()
  })
})

test('E3 intercepts premature TASK_DONE when EB simulator has not terminated and lets Brain recover', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    let brainCalls = 0
    let sawNotTerminatedWake = false

    const brainModel: BrainModel = {
      async chat(messages) {
        brainCalls++
        const text = flattenText(messages)
        if (brainCalls === 1) {
          // Premature TASK_DONE at step 0 with terminated=false -> MUST be intercepted!
          return {
            content: JSON.stringify({
              diagnosis: 'Prematurely assuming done.',
              queue_op: 'TASK_DONE',
              request_recovery: false,
              goals: [],
            }),
          }
        }
        sawNotTerminatedWake = text.includes('EB_NOT_TERMINATED')
        return {
          content: JSON.stringify({
            diagnosis: 'Simulator not terminated yet; moving to true target [50, 50, 15].',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G-fix',
                kind: 'PLACE',
                objective: 'Release at [50, 50, 15].',
                visualAnchor: 'target container',
                constraints: {},
                successCriteria: 'Terminated.',
                abortConditions: [],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    }

    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_messages, { onDelta }) {
        onDelta('Moving to target [50, 50, 15] and releasing.\neb_act 50 50 15 0 60 60 1\n')
        return {}
      },
    }

    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 15_000 })
    const result = await agent.run('', 'base:0')
    assert.equal(brainCalls, 2)
    assert.equal(sawNotTerminatedWake, true)
    assert.equal(result.status, 'done')
    assert.equal(result.evaluation?.success, true)
    await env.close()
  })
})
