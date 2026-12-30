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
import { EbUncertainOutcomeError, EmbodiedBenchRobotEnv } from '../src/transport/embodiedbench/index.ts'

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
  const token = 'r1-stream-secret'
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

function makeGoalJson(goalId = 'G1') {
  return {
    goalId,
    kind: 'GRASP',
    objective: 'Execute discrete steps.',
    visualAnchor: 'cube',
    constraints: {},
    successCriteria: 'Done.',
    abortConditions: [],
    timeoutMs: 30_000,
  }
}

function makeGoal(goalId = 'G1', epoch = 1): Goal {
  return {
    ...makeGoalJson(goalId),
    kind: 'GRASP',
    epoch,
  }
}

function makeDeferred<T = void>() {
  let resolve!: (val: T) => void
  let reject!: (err: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

test('R1: chunk-invariance — merged, line-by-line, char-by-char, and random splits execute identical valid prefix [A, B] and reject C/D', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const fullText = [
      'Moving gripper cleanly in two valid steps before an out-of-range line.',
      'eb_act 40 30 19 0 60 60 1',
      'eb_act 40 30 12 0 60 60 0',
      'eb_act 100 30 12 0 60 60 0',
      'eb_act 50 50 15 0 60 60 1',
    ].join('\n') + '\n'

    const chunkers: Array<[string, (text: string) => string[]]> = [
      ['single_blob', (t) => [t]],
      ['line_by_line', (t) => t.split(/(?<=\n)/)],
      ['char_by_char', (t) => [...t]],
      [
        'cross_line_irregular',
        (t) => {
          const out: string[] = []
          const sizes = [7, 13, 3, 29, 11, 5, 19, 2, 17]
          let pos = 0
          let si = 0
          while (pos < t.length) {
            const len = sizes[si++ % sizes.length]!
            out.push(t.slice(pos, pos + len))
            pos += len
          }
          return out
        },
      ],
    ]

    const results: Array<{ name: string; actions: unknown[]; parseErrors: number }> = []
    for (const [name, chunker] of chunkers) {
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
      const reset = await env.reset('base:0')
      const goals = new GoalQueue(reset.episodeId)
      const perception = new PerceptionRouter('sensors')
      perception.route(reset.observation!)

      let turnCount = 0
      const model: Pick<Model, 'chatStream'> = {
        async chatStream(_messages, { onDelta }) {
          turnCount++
          if (turnCount === 1) {
            for (const chunk of chunker(fullText)) {
              onDelta(chunk)
              await Promise.resolve()
            }
          } else {
            onDelta('Stopping after observing prefix.\nwait\n')
          }
          return {}
        },
      }
      const ebAdapter = createEbEmbodimentAdapter()
      const cerebellum = new Cerebellum(model, {
        embodiment: ebAdapter,
        prompts: getEbCerebellumPrompts(),
      })
      let parseFailures = 0
      const scheduler = new DecisionScheduler({
        goals,
        perception,
        cerebellum,
        env,
        turnBased: true,
        extractTerminationState: ebAdapter.extractTerminationState,
        onCerebellumResult: (r) => {
          if (r.parseFailure) parseFailures++
        },
      })
      await scheduler.replaceGoals([makeGoal('G1', 1)], 1)
      await scheduler.idle()
      scheduler.stop()

      results.push({
        name,
        actions: env.auditLog.map((e) => e.sentDiscreteAction),
        parseErrors: parseFailures,
      })
      await env.close()
    }

    const expected = [
      [40, 30, 19, 0, 60, 60, 1],
      [40, 30, 12, 0, 60, 60, 0],
    ]
    for (const r of results) {
      assert.deepEqual(r.actions, expected, `Chunking mode '${r.name}' diverged!`)
      assert.equal(r.parseErrors, 1, `Chunking mode '${r.name}' should record parse error on invalid line C`)
    }
  })
})

test('R1: streaming overlap submits step 1 before LLM finishes step 2, while enforcing at most 1 step in-flight', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const step1Started = makeDeferred()
    const releaseStep1 = makeDeferred()
    const allowLine2 = makeDeferred()
    let inFlight = 0
    let maxInFlight = 0
    let stepCalls = 0
    let step1StartedBeforeLine2 = false

    const realFetch = globalThis.fetch.bind(globalThis)
    const wrappedFetch = async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/step')) {
        stepCalls++
        inFlight++
        maxInFlight = Math.max(maxInFlight, inFlight)
        if (stepCalls === 1) {
          step1Started.resolve()
          await releaseStep1.promise
        }
        try {
          return await realFetch(input, init)
        } finally {
          inFlight--
        }
      }
      return realFetch(input, init)
    }

    const env = new EmbodiedBenchRobotEnv({ baseUrl, token, fetchImpl: wrappedFetch })
    const reset = await env.reset('base:0')
    const goals = new GoalQueue(reset.episodeId)
    const perception = new PerceptionRouter('sensors')
    perception.route(reset.observation!)

    let turnCount = 0
    const model: Pick<Model, 'chatStream'> = {
      async chatStream(_messages, { onDelta }) {
        turnCount++
        if (turnCount === 1) {
          onDelta('Chaining two valid moves.\neb_act 40 30 19 0 60 60 1\n')
          // Wait for step 1 to actually start BEFORE we even stream line 2!
          await step1Started.promise
          step1StartedBeforeLine2 = true
          // Stream line 2 while step 1 is STILL blocked in-flight
          onDelta('eb_act 40 30 12 0 60 60 0\n')
          await allowLine2.promise
        } else {
          onDelta('Waiting.\nwait\n')
        }
        return {}
      },
    }

    const ebAdapter = createEbEmbodimentAdapter()
    const cerebellum = new Cerebellum(model, {
      embodiment: ebAdapter,
      prompts: getEbCerebellumPrompts(),
    })
    const scheduler = new DecisionScheduler({
      goals,
      perception,
      cerebellum,
      env,
      turnBased: true,
      extractTerminationState: ebAdapter.extractTerminationState,
    })
    const goalPromise = scheduler.replaceGoals([makeGoal('G1', 1)], 1)

    await step1Started.promise
    // Allow LLM to emit line 2 while step 1 is STILL blocked
    allowLine2.resolve()
    await new Promise((r) => setTimeout(r, 40))
    // Step 2 MUST NOT have started yet because step 1 is still in-flight!
    assert.equal(stepCalls, 1)
    assert.equal(maxInFlight, 1)

    // Now release step 1 -> step 2 executes cleanly
    releaseStep1.resolve()
    await goalPromise
    await scheduler.idle()
    scheduler.stop()

    assert.equal(step1StartedBeforeLine2, true)
    assert.equal(stepCalls, 2)
    assert.equal(maxInFlight, 1)
    await env.close()
  })
})

test('R1: planning failure on B cancels C, terminal A cancels B, and 1-step remaining truncates B', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    // Case 1: A (valid), B (planning fail at 99,99,99), C (valid) -> 2 official steps, C never sent
    {
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
      const reset = await env.reset('base:0')
      const goals = new GoalQueue(reset.episodeId)
      const perception = new PerceptionRouter('sensors')
      perception.route(reset.observation!)
      let calls = 0
      const model: Pick<Model, 'chatStream'> = {
        async chatStream(_m, { onDelta }) {
          calls++
          if (calls === 1) {
            onDelta(
              'Running A, B, C.\neb_act 40 30 19 0 60 60 1\neb_act 99 99 99 60 60 60 1\neb_act 50 50 15 0 60 60 1\n',
            )
          } else {
            onDelta('Stopping.\nwait\n')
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
      await scheduler.replaceGoals([makeGoal('G-fail-mid', 1)], 1)
      await scheduler.idle()
      scheduler.stop()
      assert.equal(env.auditLog.length, 2)
      assert.equal(env.auditLog[0]?.actionSuccess, true)
      assert.equal(env.auditLog[1]?.actionSuccess, false)
      assert.equal(env.latestObservation?.step, 2)
      await env.close()
    }

    // Case 2: A terminates episode, followed by B -> ONLY A executed, B cancelled, evaluated once
    {
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
      const brainModel: BrainModel = {
        async chat() {
          return {
            content: JSON.stringify({
              diagnosis: 'Place at target.',
              queue_op: 'REPLACE_ALL',
              request_recovery: false,
              goals: [makeGoalJson('G-term')],
            }),
          }
        },
      }
      const cerebellumModel: Pick<Model, 'chatStream'> = {
        async chatStream(_m, { onDelta }) {
          onDelta('Finishing on step 1.\neb_act 50 50 15 0 60 60 1\neb_act 10 10 10 0 60 60 1\n')
          return {}
        },
      }
      const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 15_000 })
      const res = await agent.run('', 'base:0')
      assert.equal(res.status, 'done')
      assert.equal(res.evaluation?.success, true)
      assert.equal(env.auditLog.length, 1)
      await env.close()
    }

    // Case 3: Only 1 step remaining (14/15), model outputs A & B -> only A submitted, truncated at 15
    {
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
      const reset = await env.reset('base:0')
      for (let s = 0; s < 14; s++) {
        await env.submitOpcode({
          type: 'opcode',
          episodeId: reset.episodeId,
          epoch: 0,
          goalId: '',
          batchId: 'pre',
          id: s + 1,
          observationId: env.latestTelemetry!.observationId,
          validForMs: 5000,
          dependsOn: [],
          op: 'eb_act',
          args: [10, 10, 10, 0, 60, 60, 1],
        })
      }
      assert.equal(env.latestObservation?.step, 14)

      const goals = new GoalQueue(reset.episodeId)
      const perception = new PerceptionRouter('sensors')
      perception.route(env.latestTelemetry!)
      const model: Pick<Model, 'chatStream'> = {
        async chatStream(_m, { onDelta }) {
          onDelta('Trying two steps with 1 left.\neb_act 10 10 10 0 60 60 1\neb_act 20 20 20 0 60 60 1\n')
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
      await scheduler.replaceGoals([makeGoal('G-last', 1)], 1)
      await scheduler.idle()
      scheduler.stop()
      assert.equal(env.auditLog.length, 15)
      assert.equal(env.latestObservation?.step, 15)
      assert.equal(env.latestObservation?.truncated, true)
      await env.close()
    }
  })
})

test('R1: goal replacement during in-flight A keeps A receipt, cancels old B, and runs new goal on post-A scene', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const step1Started = makeDeferred()
    const releaseStep1 = makeDeferred()
    let stepCalls = 0
    const realFetch = globalThis.fetch.bind(globalThis)
    const wrappedFetch = async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/step')) {
        stepCalls++
        if (stepCalls === 1) {
          step1Started.resolve()
          await releaseStep1.promise
        }
      }
      return realFetch(input, init)
    }

    const env = new EmbodiedBenchRobotEnv({ baseUrl, token, fetchImpl: wrappedFetch })
    const reset = await env.reset('base:0')
    const goals = new GoalQueue(reset.episodeId)
    const perception = new PerceptionRouter('sensors')
    perception.route(reset.observation!)

    const model: Pick<Model, 'chatStream'> = {
      async chatStream(messages, { onDelta }) {
        const text = JSON.stringify(messages)
        if (text.includes('G-old')) {
          onDelta('Old goal A then B.\neb_act 40 30 19 0 60 60 1\neb_act 11 11 11 0 60 60 1\n')
        } else if (text.includes('step=1/15')) {
          onDelta('New goal sees post-A step 1 and finishes.\neb_act 50 50 15 0 60 60 1\n')
        } else {
          onDelta('Waiting.\nwait\n')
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

    const oldPromise = scheduler.replaceGoals([makeGoal('G-old', 1)], 1)
    await step1Started.promise
    // Replace goal while A is in-flight!
    const replacePromise = scheduler.replaceGoals([makeGoal('G-new', 2)], 2)
    releaseStep1.resolve()
    await Promise.all([oldPromise, replacePromise])
    await scheduler.idle()
    scheduler.stop()

    // Old A ran, old B ([11,11,11]) was NEVER sent, new goal ran [50,50,15] on post-A observation!
    const sent = env.auditLog.map((e) => e.sentDiscreteAction)
    assert.deepEqual(sent, [
      [40, 30, 19, 0, 60, 60, 1],
      [50, 50, 15, 0, 60, 60, 1],
    ])
    await env.close()
  })
})

test('R1: action followed by done in the same turn requires post-action observation verification before advancing goal', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
    const reset = await env.reset('base:0')
    const goals = new GoalQueue(reset.episodeId)
    const perception = new PerceptionRouter('sensors')
    perception.route(reset.observation!)

    const seenStepsOnGoal1: number[] = []
    let turn = 0
    const model: Pick<Model, 'chatStream'> = {
      async chatStream(messages, { onDelta }) {
        turn++
        const text = JSON.stringify(messages)
        if (turn === 1) {
          seenStepsOnGoal1.push(0)
          // Emit action AND done in the same turn (before seeing action result!)
          onDelta('Moving cube and prematurely saying done.\neb_act 40 30 19 0 60 60 1\ndone\n')
        } else if (turn === 2) {
          assert.match(text, /step=1\/15/)
          seenStepsOnGoal1.push(1)
          // Now confirm done AFTER inspecting post-action frame!
          onDelta('Confirmed on post-action observation.\ndone\n')
        } else {
          onDelta('Goal 2 finishing.\neb_act 50 50 15 0 60 60 1\n')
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
      onPlanCompleted: () => {},
    })

    await scheduler.replaceGoals([makeGoal('G1', 1), makeGoal('G2', 1)], 1)
    await scheduler.idle()
    scheduler.stop()

    assert.deepEqual(seenStepsOnGoal1, [0, 1])
    assert.equal(env.auditLog.length, 2)
    await env.close()
  })
})

test('R1: transport drop after step dispatch marks OUTCOME_UNKNOWN, halts episode, and forbids blind resend', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const realFetch = globalThis.fetch.bind(globalThis)
    let dropNextStep = true
    const wrappedFetch = async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/step') && dropNextStep) {
        dropNextStep = false
        throw new Error('ECONNRESET after write')
      }
      return realFetch(input, init)
    }

    const env = new EmbodiedBenchRobotEnv({ baseUrl, token, fetchImpl: wrappedFetch })
    const brainModel: BrainModel = {
      async chat() {
        return {
          content: JSON.stringify({
            diagnosis: 'Try moving.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [makeGoalJson('G1')],
          }),
        }
      },
    }
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_m, { onDelta }) {
        onDelta('Sending two steps.\neb_act 40 30 19 0 60 60 1\neb_act 50 50 15 0 60 60 1\n')
        return {}
      },
    }

    const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 10_000 })
    const result = await agent.run('', 'base:0')
    assert.equal(result.status, 'failed')
    assert.equal(result.reason, 'step_outcome_unknown')
    assert.equal(env.auditLog.length, 1)
    assert.equal(env.auditLog[0]?.decision, 'OUTCOME_UNKNOWN')
    assert.equal(env.auditLog[0]?.rejectionCode, 'STEP_OUTCOME_UNKNOWN')

    // Subsequent submitOpcode MUST be locally rejected (never blindly resent!)
    const retry = await env.submitOpcode({
      type: 'opcode',
      episodeId: result.episodeId,
      epoch: 1,
      goalId: 'G1',
      batchId: 'b2',
      id: 99,
      observationId: 1,
      validForMs: 5000,
      dependsOn: [],
      op: 'eb_act',
      args: [40, 30, 19, 0, 60, 60, 1],
    })
    assert.equal(retry.receipt.status, 'FAILED')
    assert.equal(EbUncertainOutcomeError.name, 'EbUncertainOutcomeError')
    await env.close()
  })
})
