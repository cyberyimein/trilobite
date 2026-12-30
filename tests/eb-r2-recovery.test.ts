import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import net from 'node:net'
import type { BrainModel } from '../src/brain/agent.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import type { Goal } from '../src/contracts/robot-types.ts'
import { createEbEmbodimentAdapter, createEbRuaAgent, getEbCerebellumPrompts } from '../src/embodiment/eb-harness.ts'
import type { Model } from '../src/models/llm.ts'
import { PerceptionRouter } from '../src/perception/router.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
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
  const token = 'r2-recovery-secret'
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
      const t = setTimeout(() => {
        proc.kill('SIGKILL')
        resolve()
      }, 2000)
      proc.once('exit', () => {
        clearTimeout(t)
        resolve()
      })
    })
  }
}

function makeGoal(goalId = 'G1', epoch = 1): Goal {
  return {
    goalId,
    epoch,
    kind: 'GRASP',
    objective: 'Move cube to target.',
    visualAnchor: 'cube',
    constraints: {},
    successCriteria: 'Done.',
    abortConditions: [],
    timeoutMs: 30_000,
  }
}

test('R2: out-of-bounds first line recovers actively on same observation well before 30s Goal timeout without faking observationId', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const reset = await env.reset('base:0')
    const goals = new GoalQueue(reset.episodeId)
    const perception = new PerceptionRouter('sensors')
    perception.route(reset.observation!)

    const observedHeaders: string[] = []
    let turn = 0
    const model: Pick<Model, 'chatStream'> = {
      async chatStream(messages, { onDelta }) {
        turn++
        const text = JSON.stringify(messages)
        observedHeaders.push(text)
        if (turn === 1) {
          // Invalid out-of-bounds first line -> 0 steps sent!
          onDelta('Trying invalid coordinate.\neb_act 100 0 0 60 60 60 1\n')
        } else if (turn === 2) {
          // Must see retry feedback on SAME observation #0 (step=0/15), then recover cleanly!
          assert.match(text, /same observation retry 1\/2/)
          assert.match(text, /step=0\/15/)
          onDelta('Recovering with valid action.\neb_act 50 50 15 0 60 60 1\n')
        }
        return {}
      },
    }

    const startMs = performance.now()
    const ebAdapter = createEbEmbodimentAdapter()
    const scheduler = new DecisionScheduler({
      goals,
      perception,
      cerebellum: new Cerebellum(model, { embodiment: ebAdapter, prompts: getEbCerebellumPrompts() }),
      env,
      turnBased: true,
      turnBasedMaxRetries: 2,
      extractTerminationState: ebAdapter.extractTerminationState,
    })

    await scheduler.replaceGoals([makeGoal('G1', 1)], 1)
    await scheduler.idle()
    const elapsedMs = performance.now() - startMs
    scheduler.stop()

    // Recovered actively well under 500ms (nowhere near 30s Goal timeout!)
    assert.ok(elapsedMs < 1500, `Expected rapid active recovery, took ${elapsedMs}ms`)
    assert.equal(turn, 2)
    assert.equal(env.auditLog.length, 1)
    assert.equal(env.latestObservation?.terminated, true)

    // Granular 5-way audit records BOTH parse_rejected AND executed_ok cleanly (each counted once)
    const summary = scheduler.auditSummary()
    assert.equal(summary.parseRejected, 1)
    assert.equal(summary.executedOk, 1)
    assert.equal(summary.preTransportRejected, 0)
    assert.equal(summary.cancelledUnsent, 0)
    await env.close()
  })
})

test('R2: empty output, pure wait, and repeated parse errors exhaust 2 retries and escalate ONCE to Brain', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    let brainWakes = 0
    let cTurns = 0

    const brainModel: BrainModel = {
      async chat() {
        brainWakes++
        if (brainWakes === 1) {
          return {
            content: JSON.stringify({
              diagnosis: 'Initial goal.',
              queue_op: 'REPLACE_ALL',
              request_recovery: false,
              goals: [
                {
                  goalId: 'G-stuck',
                  kind: 'GRASP',
                  objective: 'Grasp cube.',
                  visualAnchor: 'cube',
                  constraints: {},
                  successCriteria: 'Grasped.',
                  abortConditions: [],
                  timeoutMs: 30_000,
                },
              ],
            }),
          }
        }
        // Wake #2 triggered by 3rd consecutive failure on step 0 -> replan!
        return {
          content: JSON.stringify({
            diagnosis: 'Cerebellum got stuck with syntax/wait; replanning direct release.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G-recover',
                kind: 'PLACE',
                objective: 'Release at [50, 50, 15].',
                visualAnchor: 'target',
                constraints: {},
                successCriteria: 'Released.',
                abortConditions: [],
                timeoutMs: 30_000,
              },
            ],
          }),
        }
      },
    }

    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_messages, { onDelta }) {
        cTurns++
        if (cTurns === 1) {
          // Turn 1: pure wait -> active retry 1/2
          onDelta('Just waiting.\nwait\n')
        } else if (cTurns === 2) {
          // Turn 2: empty / prose-only noAction -> active retry 2/2
          onDelta('I am thinking about the cube.\n')
        } else if (cTurns === 3) {
          // Turn 3: invalid opcode -> retry budget exhausted -> escalate ONCE to Brain!
          onDelta('Bad syntax.\neb_act 999 0 0 0 0 0 1\n')
        } else {
          // Turn 4 (under G-recover): valid winning action!
          onDelta('Executing recovered release.\neb_act 50 50 15 0 60 60 1\n')
        }
        return {}
      },
    }

    const startMs = performance.now()
    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 10_000 })
    const result = await agent.run('', 'base:0')
    const elapsedMs = performance.now() - startMs

    assert.equal(result.status, 'done')
    assert.equal(result.evaluation?.success, true)
    assert.equal(brainWakes, 2)
    assert.equal(cTurns, 4)
    assert.equal(env.auditLog.length, 1) // 0 wasted sim steps during all 3 retries!
    assert.ok(elapsedMs < 3000, `Expected quick recovery + replan, took ${elapsedMs}ms`)
    await env.close()
  })
})

test('R2: 5-way audit cleanly separates parse_rejected, pre_transport_rejected, planning_failed, cancelled_unsent, and executed_ok', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const reset = await env.reset('base:0')
    const goals = new GoalQueue(reset.episodeId)
    const perception = new PerceptionRouter('sensors')
    perception.route(reset.observation!)

    let turn = 0
    const model: Pick<Model, 'chatStream'> = {
      async chatStream(_m, { onDelta }) {
        turn++
        if (turn === 1) {
          // Valid A -> Planning-Fail B -> Cancelled C (never sent) + trailing parse error? No, B fails planning so C is cancelled_unsent!
          onDelta(
            'Testing A ok, B planning fail, C cancelled.\neb_act 40 30 19 0 60 60 1\neb_act 99 99 99 60 60 60 1\neb_act 20 20 20 0 60 60 1\n',
          )
        } else if (turn === 2) {
          // Valid D + trailing invalid syntax E -> parse_rejected on E, D executes & terminates!
          onDelta('Finishing with trailing error.\neb_act 50 50 15 0 60 60 1\neb_act 100 0 0 0 0 0 1\n')
        }
        return {}
      },
    }

    const ebAdapter = createEbEmbodimentAdapter()
    const scheduler = new DecisionScheduler({
      goals,
      perception,
      cerebellum: new Cerebellum(model, { embodiment: ebAdapter, prompts: getEbCerebellumPrompts() }),
      env,
      turnBased: true,
      extractTerminationState: ebAdapter.extractTerminationState,
    })
    await scheduler.replaceGoals([makeGoal('G-audit', 1)], 1)
    await scheduler.idle()
    scheduler.stop()

    const summary = scheduler.auditSummary()
    assert.equal(summary.executedOk, 2) // A and D
    assert.equal(summary.planningFailed, 1) // B
    assert.equal(summary.cancelledUnsent, 1) // C
    assert.equal(summary.parseRejected, 1) // E
    assert.equal(summary.preTransportRejected, 0)
    assert.equal(summary.outcomeUnknown, 0)
    await env.close()
  })
})
