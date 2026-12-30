import test from 'node:test'
import assert from 'node:assert/strict'
import {
  EbRegisterTurnSession,
  freezeObjectsSnapshot,
} from '../src/embodiment/eb-registers.ts'

test('Step 1: doc example — chained offset + move_to + move_delta expands accurately', () => {
  const session = new EbRegisterTurnSession({
    objects: freezeObjectsSnapshot({ 'object 1': [38, 59, 17] }),
  })

  const r1 = session.parseLine('offset @1 0 0 -2 into p1')
  assert.equal(r1.kind, 'computed')
  if (r1.kind === 'computed') {
    assert.equal(r1.destination, 'p1')
    assert.deepEqual(r1.result, { kind: 'point', value: [38, 59, 15] })
  }

  const r2 = session.parseLine('offset p1 0 0 6 into p2')
  assert.equal(r2.kind, 'computed')
  if (r2.kind === 'computed') {
    assert.equal(r2.destination, 'p2')
    assert.deepEqual(r2.result, { kind: 'point', value: [38, 59, 21] })
  }

  const m1 = session.parseLine('move_to p2 open')
  assert.deepEqual(m1, { kind: 'action', action: { op: 'move_to', args: [38, 59, 21, 'open'] } })

  const m2 = session.parseLine('move_to p1 close')
  assert.deepEqual(m2, { kind: 'action', action: { op: 'move_to', args: [38, 59, 15, 'close'] } })

  const m3 = session.parseLine('move_delta 0 0 10 close')
  assert.deepEqual(m3, { kind: 'action', action: { op: 'move_delta', args: [0, 0, 10, 'close'] } })

  assert.equal(session.computeLineCount, 2)
  assert.equal(session.motionLineCount, 3)
})

test('Step 1: scalar arithmetic (add/sub/mul), diff direction (@2 - @1), translate, and yaw register', () => {
  const session = new EbRegisterTurnSession({
    objects: freezeObjectsSnapshot({
      'object 1': [10, 20, 15],
      'object 2': [40, 15, 25],
    }),
  })

  // add / sub / mul
  assert.deepEqual(session.parseLine('add 4 2 into n1'), {
    kind: 'computed',
    destination: 'n1',
    result: { kind: 'scalar', value: 6 },
  })
  assert.deepEqual(session.parseLine('mul n1 5 into n2'), {
    kind: 'computed',
    destination: 'n2',
    result: { kind: 'scalar', value: 30 },
  })
  assert.deepEqual(session.parseLine('sub n1 10 into n3'), {
    kind: 'computed',
    destination: 'n3',
    result: { kind: 'scalar', value: -4 },
  })

  // diff @2 @1 => @2 - @1 = [30, -5, 10]
  assert.deepEqual(session.parseLine('diff @2 @1 into v1'), {
    kind: 'computed',
    destination: 'v1',
    result: { kind: 'vector', value: [30, -5, 10] },
  })

  // translate @1 v1 => [40, 15, 25]
  assert.deepEqual(session.parseLine('translate @1 v1 into p1'), {
    kind: 'computed',
    destination: 'p1',
    result: { kind: 'point', value: [40, 15, 25] },
  })

  // move_to with point + scalar yaw register n2 (=30)
  assert.deepEqual(session.parseLine('move_to p1 close n2'), {
    kind: 'action',
    action: { op: 'move_to', args: [40, 15, 25, 'close', 30] },
  })

  // move_delta with vector register v1
  assert.deepEqual(session.parseLine('move_delta v1 open'), {
    kind: 'action',
    action: { op: 'move_delta', args: [30, -5, 10, 'open'] },
  })

  // move_delta with scalar register in numeric slot
  assert.deepEqual(session.parseLine('move_delta 0 0 n3 close'), {
    kind: 'action',
    action: { op: 'move_delta', args: [0, 0, -4, 'close'] },
  })
})

test('Step 1: intermediate out-of-bounds point allowed if offset back in-bounds; direct submission rejected', () => {
  const session = new EbRegisterTurnSession({
    objects: freezeObjectsSnapshot({ 'object 1': [95, 50, 10] }),
  })
  // Intermediate point [105, 50, 10] is allowed!
  const p1 = session.parseLine('offset @1 10 0 0 into p1')
  assert.equal(p1.kind, 'computed')
  if (p1.kind === 'computed') assert.deepEqual(p1.result, { kind: 'point', value: [105, 50, 10] })

  // Direct submission of out-of-bounds p1 is rejected locally
  const badMove = session.parseLine('move_to p1 open')
  assert.equal(badMove.kind, 'invalid')

  // Offsetting back into [0, 99] succeeds!
  const p2 = session.parseLine('offset p1 -15 0 0 into p2')
  assert.equal(p2.kind, 'computed')
  const okMove = session.parseLine('move_to p2 open')
  assert.deepEqual(okMove, { kind: 'action', action: { op: 'move_to', args: [90, 50, 10, 'open'] } })
})

test('Step 1: rejects undefined refs, duplicate writes, type mismatches (v1 in move_to, p1 in move_delta), overflow, and budget limits', () => {
  const session = new EbRegisterTurnSession({
    objects: freezeObjectsSnapshot({ 'object 1': [40, 40, 20] }),
  })

  // Undefined register & unknown @9
  assert.equal(session.parseLine('move_to p1 open').kind, 'invalid')
  assert.equal(session.parseLine('offset @9 0 0 2 into p1').kind, 'invalid')

  // Valid definitions
  assert.equal(session.parseLine('offset @1 0 0 2 into p1').kind, 'computed')
  assert.equal(session.parseLine('diff p1 @1 into v1').kind, 'computed')

  // Duplicate assignment to p1
  assert.equal(session.parseLine('offset @1 0 0 4 into p1').kind, 'invalid')

  // Type mismatches: v1 in move_to, p1 in move_delta, n1 as point
  assert.equal(session.parseLine('move_to v1 open').kind, 'invalid')
  assert.equal(session.parseLine('move_delta p1 close').kind, 'invalid')
  assert.equal(session.parseLine('add 1 2 into p2').kind, 'invalid')

  // Overflow check
  assert.equal(session.parseLine('mul 9007199254740991 2 into n1').kind, 'invalid')

  // Compute budget (max 8): already used 2 (p1, v1), add 6 more -> 9th rejected
  for (let i = 1; i <= 6; i++) {
    assert.equal(session.parseLine(`add ${i} 1 into n${i}`).kind, 'computed')
  }
  assert.equal(session.parseLine('add 7 1 into n7').kind, 'invalid')

  // Motion budget (max 3): 4th motion rejected
  assert.equal(session.parseLine('move_to p1 open').kind, 'action')
  assert.equal(session.parseLine('move_to p1 close').kind, 'action')
  assert.equal(session.parseLine('move_delta v1 close').kind, 'action')
  assert.equal(session.parseLine('move_delta v1 open').kind, 'invalid')
})

test('Step 1: snapshot isolation and concurrent sessions do not interfere', () => {
  const mutable = { 'object 1': [10, 20, 30] as [number, number, number] }
  const sA = new EbRegisterTurnSession({ objects: freezeObjectsSnapshot(mutable) })
  const sB = new EbRegisterTurnSession({ objects: freezeObjectsSnapshot({ 'object 1': [80, 70, 60] }) })

  // Mutating original input after snapshot creation does NOT affect sA
  mutable['object 1'][0] = 99
  assert.deepEqual(sA.parseLine('offset @1 1 0 0 into p1'), {
    kind: 'computed',
    destination: 'p1',
    result: { kind: 'point', value: [11, 20, 30] },
  })
  assert.deepEqual(sB.parseLine('offset @1 1 0 0 into p1'), {
    kind: 'computed',
    destination: 'p1',
    result: { kind: 'point', value: [81, 70, 60] },
  })
})

import { spawn, type ChildProcess } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import net from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { BrainModel } from '../src/brain/agent.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import type { Goal } from '../src/contracts/robot-types.ts'
import {
  buildEbCerebellumPromptsForCapabilities,
  createEbEmbodimentAdapter,
  createEbRuaAgent,
  EbCapabilityConflictError,
} from '../src/embodiment/eb-harness.ts'
import type { Model } from '../src/models/llm.ts'
import { PerceptionRouter } from '../src/perception/router.ts'
import { DecisionScheduler } from '../src/runtime/decision-scheduler.ts'
import { GoalQueue } from '../src/runtime/goal-queue.ts'
import {
  EB_DEFAULT_CAPABILITIES,
  EmbodiedBenchRobotEnv,
} from '../src/transport/embodiedbench/index.ts'
import {
  EbResumeConfigMismatchError,
  runEbBenchmark,
  type EbEpisodeRecord,
  type EbEpisodeRunner,
} from '../src/benchmark/eb-bench.ts'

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
  const token = 'eb-reg-test-secret'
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
    objective: 'Compute and execute grasp.',
    visualAnchor: 'cube',
    constraints: {},
    successCriteria: 'Done.',
    abortConditions: [],
    timeoutMs: 30_000,
  }
}

test('Step 2 & 3: chunk-invariance + duplicate-write suffix truncation + early streaming dispatch', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    // Mock base:0 has object 1 at [40, 30, 12]
    const fullText = [
      'Computing approach and grasp points from @1.',
      'offset @1 0 0 6 into p1',
      'move_to p1 open',
      'offset @1 0 0 0 into p1', // duplicate write -> MUST error and drop trailing move_to!
      'move_to p1 close',
    ].join('\n') + '\n'

    const chunkers: Array<[string, (t: string) => string[]]> = [
      ['single_blob', (t) => [t]],
      ['line_by_line', (t) => t.split(/(?<=\n)/)],
      ['char_by_char', (t) => [...t]],
    ]

    for (const [name, chunker] of chunkers) {
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token, motionMode: 'compact' })
      const reset = await env.reset('base:0')
      const goals = new GoalQueue(reset.episodeId)
      const perception = new PerceptionRouter('sensors')
      perception.route(reset.observation!)

      let turns = 0
      const model: Pick<Model, 'chatStream'> = {
        async chatStream(_m, { onDelta }) {
          turns++
          if (turns === 1) {
            for (const c of chunker(fullText)) {
              onDelta(c)
              await Promise.resolve()
            }
          } else {
            onDelta('Completed cleanly.\ndone\n')
          }
          return {}
        },
      }
      const adapter = createEbEmbodimentAdapter(EB_DEFAULT_CAPABILITIES, {
        motionMode: 'compact',
        ebRegisters: true,
      })
      const scheduler = new DecisionScheduler({
        goals,
        perception,
        cerebellum: new Cerebellum(model, {
          embodiment: adapter,
          prompts: buildEbCerebellumPromptsForCapabilities(EB_DEFAULT_CAPABILITIES, undefined, 'compact', true),
        }),
        env,
        turnBased: true,
        extractTerminationState: adapter.extractTerminationState,
      })

      await scheduler.replaceGoals([makeGoal('G1', 1)], 1)
      await scheduler.idle()
      scheduler.stop()

      // ONLY the valid prefix [40, 30, 18, 0, 60, 60, 1] executed; duplicate write & trailing close were truncated!
      assert.deepEqual(
        env.auditLog.map((e) => e.sentDiscreteAction),
        [[40, 30, 18, 0, 60, 60, 1]],
        `Chunking '${name}' diverged`,
      )
      assert.equal(scheduler.auditSummary().parseRejected, 1)
      await env.close()
    }
  })
})

test('Step 3 & 4: compute-only turn triggers no-action recovery, cross-turn register isolation, and startup/resume guards', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    // Reject ebRegisters=true with native mode at startup!
    const nativeEnv = new EmbodiedBenchRobotEnv({ baseUrl, token, motionMode: 'native' })
    assert.throws(
      () =>
        createEbRuaAgent({
          env: nativeEnv,
          ebMotionMode: 'native',
          ebRegisters: true,
          brainModel: { async chat() { return { content: '{}' } } },
          cerebellumModel: { async chatStream() { return {} } },
        }),
      (err: unknown) => err instanceof EbCapabilityConflictError && err.message.includes('ebRegisters=true'),
    )
    await nativeEnv.close()

    // Full RuaAgent test: Turn 1 compute-only (0 steps -> active recovery), Turn 2 tries stale p1 (undefined -> active recovery), Turn 3 succeeds!
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token, motionMode: 'compact' })
    const brainModel: BrainModel = {
      async chat() {
        return {
          content: JSON.stringify({
            diagnosis: 'Release at target [50, 50, 15].',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G-reg',
                kind: 'PLACE',
                objective: 'Compute target and release.',
                visualAnchor: 'target',
                constraints: {},
                successCriteria: 'Terminated.',
                abortConditions: [],
                timeoutMs: 15_000,
              },
            ],
          }),
        }
      },
    }

    let cTurn = 0
    const cerebellumModel: Pick<Model, 'chatStream'> = {
      async chatStream(_m, { onDelta }) {
        cTurn++
        if (cTurn === 1) {
          // Compute-only (no motion, no control) -> 0 steps, triggers active recovery retry 1/2!
          onDelta('Only computing p1.\noffset @1 10 20 3 into p1\n')
        } else if (cTurn === 2) {
          // Trying to read p1 from Turn 1 MUST fail (cross-turn isolation!) -> 0 steps, retry 2/2!
          onDelta('Trying stale p1.\nmove_to p1 open\n')
        } else {
          // Fresh compute + valid winning move_to [50, 50, 15] open!
          onDelta('Computing target fresh.\noffset @1 10 20 3 into p1\nmove_to p1 open\n')
        }
        return {}
      },
    }

    const agent = createEbRuaAgent({
      env,
      brainModel,
      cerebellumModel,
      ebMotionMode: 'compact',
      ebRegisters: true,
      timeoutMs: 10_000,
    })
    const res = await agent.run('', 'base:0')
    assert.equal(cTurn, 3)
    assert.equal(res.status, 'done')
    assert.equal(res.evaluation?.success, true)
    assert.equal(env.auditLog.length, 1)
    assert.deepEqual(env.auditLog[0]?.sentDiscreteAction, [50, 50, 15, 0, 60, 60, 1])
    await env.close()
  })

  // Benchmark resume guard rejects mixing ebRegisters false vs true
  const tmp = mkdtempSync(join(tmpdir(), 'eb-reg-resume-'))
  try {
    const fakeRunner: EbEpisodeRunner = async ({ group, instance }): Promise<EbEpisodeRecord> => ({
      group,
      evalSet: instance.evalSet,
      episodeIndex: instance.episodeIndex,
      taskSpec: instance.taskSpec,
      taskVariation: 'pick_cube_shape',
      instruction: 'pick',
      runId: 'r-reg',
      startedAt: new Date().toISOString(),
      finishedAt: new Date().toISOString(),
      success: true,
      score: 1,
      steps: 5,
      maxSteps: 15,
      terminated: true,
      truncated: false,
      terminationReason: 'task_success',
      validActionCount: 5,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
      agentStatus: 'done',
      agentReason: null,
      falseDone: false,
      failureCategory: 'none',
      evaluationStatus: 'ok',
      wakes: 1,
      epoch: 1,
      wallMs: 1000,
      promptTokens: 100,
      completionTokens: 20,
      reasoningTokens: 0,
      cachedTokens: 0,
      usd: 0.001,
      llmCalls: 2,
      brainCalls: 1,
      cerebellumCalls: 1,
    })
    const baseMeta = {
      backendKind: 'mock' as const,
      resolution: 500,
      detectionBox: true,
      maxSteps: 15,
      brainModel: 'm',
      cerebellumModel: 'm',
      opcodeOnly: false,
      ebMotionMode: 'compact' as const,
      ebRegisters: false,
    }
    await runEbBenchmark(
      {
        groups: ['C'],
        instances: [{ evalSet: 'base', episodeIndex: 0, taskSpec: 'base:0' }],
        outDir: tmp,
        metadata: baseMeta,
      },
      fakeRunner,
    )
    await assert.rejects(
      () =>
        runEbBenchmark(
          {
            groups: ['C'],
            instances: [{ evalSet: 'base', episodeIndex: 0, taskSpec: 'base:0' }],
            outDir: tmp,
            resume: true,
            metadata: { ...baseMeta, ebRegisters: true },
          },
          fakeRunner,
        ),
      (err: unknown) => err instanceof EbResumeConfigMismatchError && err.message.includes('ebRegisters'),
    )
  } finally {
    rmSync(tmp, { recursive: true, force: true })
  }
})
