import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import net from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { BrainModel } from '../src/brain/agent.ts'
import type { Message, Model } from '../src/models/llm.ts'
import {
  classifyEbFailure,
  createLiveEbEpisodeRunner,
  EbExistingOutputError,
  EbResumeConfigMismatchError,
  parseEbInstanceList,
  resolveEbRunGroup,
  runEbBenchmark,
  type EbEpisodeRecord,
} from '../src/benchmark/eb-bench.ts'
import { createEbRuaAgent } from '../src/embodiment/eb-harness.ts'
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

function makeRecord(overrides: Partial<EbEpisodeRecord> = {}): EbEpisodeRecord {
  return {
    group: 'C',
    evalSet: 'base',
    episodeIndex: 0,
    taskSpec: 'base:0',
    taskVariation: 'pick_cube_shape',
    instruction: 'Pick up the star.',
    runId: 'run-1',
    startedAt: '2026-12-29T00:00:00.000Z',
    finishedAt: '2026-12-29T00:00:10.000Z',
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
    wallMs: 10_000,
    promptTokens: 1000,
    completionTokens: 200,
    reasoningTokens: 100,
    cachedTokens: 500,
    usd: 0.005,
    llmCalls: 2,
    ...overrides,
  }
}

test('R0: non-resume refuses to overwrite existing output directory and leaves prior files untouched', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eb-r0-no-overwrite-'))
  try {
    const priorJsonl = JSON.stringify(makeRecord({ taskSpec: 'base:0' })) + '\n'
    const priorConfig = JSON.stringify({ sentinel: 'keep-me' }) + '\n'
    writeFileSync(join(dir, 'episodes.jsonl'), priorJsonl, 'utf8')
    writeFileSync(join(dir, 'config.json'), priorConfig, 'utf8')

    let runnerCalled = false
    await assert.rejects(
      () =>
        runEbBenchmark(
          {
            groups: ['C'],
            instances: parseEbInstanceList('base:0'),
            outDir: dir,
            resume: false,
            saveFrames: true,
            metadata: {
              backendKind: 'mock',
              resolution: 500,
              detectionBox: true,
              maxSteps: 15,
              brainModel: 'mock-brain',
              cerebellumModel: 'mock-cereb',
              opcodeOnly: false,
              timeoutMs: 120_000,
              promptVersion: 'v1',
              executionPolicy: 'turn_based_streaming_v1',
            },
          },
          async () => {
            runnerCalled = true
            return makeRecord()
          },
        ),
      (err: unknown) => err instanceof EbExistingOutputError,
    )

    assert.equal(runnerCalled, false)
    assert.equal(readFileSync(join(dir, 'episodes.jsonl'), 'utf8'), priorJsonl)
    assert.equal(readFileSync(join(dir, 'config.json'), 'utf8'), priorConfig)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('R0: resume rejects changes to timeoutMs, promptVersion, executionPolicy, resolution, detectionBox, or backendKind', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eb-r0-resume-fp-'))
  try {
    const baseMeta = {
      backendKind: 'mock' as const,
      resolution: 500,
      detectionBox: true,
      maxSteps: 15,
      brainModel: 'mock-brain',
      cerebellumModel: 'mock-cereb',
      opcodeOnly: false,
      timeoutMs: 120_000,
      promptVersion: 'prompt-sha-aaa',
      executionPolicy: 'turn_based_streaming_v1',
    }
    await runEbBenchmark(
      {
        groups: ['C'],
        instances: parseEbInstanceList('base:0'),
        outDir: dir,
        metadata: baseMeta,
      },
      async ({ group, instance }) =>
        makeRecord({ group, evalSet: instance.evalSet, episodeIndex: instance.episodeIndex, taskSpec: instance.taskSpec }),
    )

    const mutations: Array<[string, Record<string, unknown>]> = [
      ['timeoutMs', { timeoutMs: 240_000 }],
      ['promptVersion', { promptVersion: 'prompt-sha-bbb' }],
      ['executionPolicy', { executionPolicy: 'turn_based_single_step_v1' }],
      ['resolution', { resolution: 300 }],
      ['detectionBox', { detectionBox: false }],
      ['backendKind', { backendKind: 'eb_manipulation' }],
    ]
    for (const [field, patch] of mutations) {
      await assert.rejects(
        () =>
          runEbBenchmark(
            {
              groups: ['C'],
              instances: parseEbInstanceList('base:0,base:1'),
              outDir: dir,
              resume: true,
              metadata: { ...baseMeta, ...patch },
            },
            async () => makeRecord(),
          ),
        (err: unknown) =>
          err instanceof EbResumeConfigMismatchError && err.diffs.some((d) => d.includes(field)),
        `Expected resume mismatch on ${field}`,
      )
    }

    // Same config expanding instance range runs ONLY the newly added instance base:1
    const ran: string[] = []
    const expanded = await runEbBenchmark(
      {
        groups: ['C'],
        instances: parseEbInstanceList('base:0,base:1'),
        outDir: dir,
        resume: true,
        metadata: baseMeta,
      },
      async ({ group, instance }) => {
        ran.push(`${group}::${instance.taskSpec}`)
        return makeRecord({ group, evalSet: instance.evalSet, episodeIndex: instance.episodeIndex, taskSpec: instance.taskSpec })
      },
    )
    assert.deepEqual(ran, ['C::base:1'])
    assert.equal(expanded.episodes.length, 2)
    assert.equal(expanded.groups.C?.total, 2)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('R0: evaluation timeout is classified separately from execution failure', () => {
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'failed',
      agentReason: 'evaluation_failed: Error: Evaluation timed out.',
      falseDone: false,
      truncated: false,
      steps: 4,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
      evaluationStatus: 'timeout',
    }),
    'evaluation_timeout',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'failed',
      agentReason: 'run_timeout',
      falseDone: false,
      truncated: false,
      steps: 4,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
      evaluationStatus: 'ok',
    }),
    'timeout_or_error',
  )
})

test('R0: resolveEbRunGroup produces consistent group labels and capability options across CLI modes', () => {
  assert.deepEqual(resolveEbRunGroup({ group: 'E' }), {
    ebGroup: 'E',
    allowDerived: true,
    allowEstimated: true,
  })
  assert.deepEqual(resolveEbRunGroup({ group: 'D' }), {
    ebGroup: 'D',
    allowDerived: true,
    allowEstimated: false,
  })
  assert.deepEqual(resolveEbRunGroup({ allowEstimated: true }), {
    ebGroup: 'E_est_only',
    allowDerived: false,
    allowEstimated: true,
  })
  assert.deepEqual(resolveEbRunGroup({}), {
    ebGroup: 'C',
    allowDerived: false,
    allowEstimated: false,
  })
})

test('R0: mutating hidden simulator fields produces identical Brain & Cerebellum final messages and history', async () => {
  async function runWithHiddenPayload(hiddenJson: string) {
    const port = await getFreePort()
    const token = 'r0-priv-secret'
    const baseUrl = `http://127.0.0.1:${port}`
    const script = [
      'import json, sys',
      'from eb_server.backend import MockEbBackend',
      'from eb_server.session import EbSessionManager',
      'from eb_server.server import create_http_server',
      `hidden = json.loads(${JSON.stringify(hiddenJson)})`,
      'backend = MockEbBackend(hidden_state_override=hidden)',
      'sess = EbSessionManager(backend)',
      `httpd = create_http_server(sess, host="127.0.0.1", port=${port}, token=${JSON.stringify(token)})`,
      'httpd.serve_forever()',
    ].join('\n')

    const proc: ChildProcess = spawn('python3', ['-c', script], {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
    })

    try {
      await waitForServerReady(baseUrl, token)
      const env = new EmbodiedBenchRobotEnv({ baseUrl, token })
      const brainSeen: Message[][] = []
      const cerebellumSeen: Message[][] = []

      const brainModel: BrainModel = {
        async chat(messages) {
          brainSeen.push(messages)
          return {
            content: JSON.stringify({
              diagnosis: 'Execute pick and release.',
              facts_patch: ['target: cube'],
              queue_op: 'REPLACE_ALL',
              request_recovery: false,
              goals: [
                {
                  goalId: 'G1',
                  kind: 'PLACE',
                  objective: 'Release at [50, 50, 15].',
                  visualAnchor: 'goal',
                  constraints: {},
                  successCriteria: 'Done.',
                  abortConditions: [],
                  timeoutMs: 15000,
                },
              ],
            }),
          }
        },
      }
      const cerebellumModel: Pick<Model, 'chatStream'> = {
        async chatStream(messages, { onDelta }) {
          cerebellumSeen.push(messages)
          onDelta('Releasing cube at target.\neb_act 50 50 15 0 60 60 1\n')
          return {}
        },
      }

      const agent = createEbRuaAgent({ env, brainModel, cerebellumModel, timeoutMs: 15_000 })
      const result = await agent.run('', 'base:0')
      const normalize = (msgs: Message[][]) =>
        JSON.stringify(msgs).replace(/\\?"captureMonoMs\\?":[0-9.]+/g, '"captureMonoMs":0')
      await env.close()
      return {
        status: result.status,
        success: result.evaluation?.success,
        facts: result.facts,
        brainNorm: normalize(brainSeen),
        cerebellumNorm: normalize(cerebellumSeen),
      }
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

  const runA = await runWithHiddenPayload(
    JSON.stringify({
      front_depth: [[0.11, 0.22]],
      object_informations: { secret: 'SECRET_ALPHA' },
      task_success: 0.0,
      reward: -99,
    }),
  )
  const runB = await runWithHiddenPayload(
    JSON.stringify({
      front_depth: [[9.99, 8.88]],
      object_informations: { secret: 'SECRET_OMEGA', cheat_pose: [1, 2, 3] },
      task_success: 1.0,
      reward: 999,
    }),
  )

  assert.equal(runA.status, 'done')
  assert.equal(runA.success, true)
  assert.deepEqual(runA.facts, runB.facts)
  assert.equal(runA.brainNorm, runB.brainNorm)
  assert.equal(runA.cerebellumNorm, runB.cerebellumNorm)
  assert.doesNotMatch(runA.brainNorm, /SECRET_ALPHA|SECRET_OMEGA|front_depth|object_informations|reward/i)
  assert.doesNotMatch(runA.cerebellumNorm, /SECRET_ALPHA|SECRET_OMEGA|front_depth|object_informations|reward/i)
})

test('R0: createLiveEbEpisodeRunner separates evaluation timeout from execution failure', async () => {
  const port = await getFreePort()
  const token = 'r0-eval-timeout'
  const baseUrl = `http://127.0.0.1:${port}`
  const proc: ChildProcess = spawn(
    'python3',
    ['-m', 'eb_server.server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'mock', '--token', token],
    { cwd: process.cwd(), stdio: ['ignore', 'pipe', 'pipe'] },
  )
  try {
    await waitForServerReady(baseUrl, token)
    // Intercept /evaluate to hang beyond evaluationTimeoutMs!
    const origFetch = globalThis.fetch
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/evaluate')) {
        await new Promise((r) => setTimeout(r, 1500))
      }
      return origFetch(input, init)
    }) as typeof fetch

    try {
      const runner = createLiveEbEpisodeRunner({
        baseUrl,
        token,
        evaluationTimeoutMs: 100,
        createBrainModel: () => ({
          async chat() {
            return {
              content: JSON.stringify({
                diagnosis: 'Place at target.',
                queue_op: 'REPLACE_ALL',
                request_recovery: false,
                goals: [
                  {
                    goalId: 'G1',
                    kind: 'PLACE',
                    objective: 'Release at [50, 50, 15].',
                    visualAnchor: 'goal',
                    constraints: {},
                    successCriteria: 'Done.',
                    abortConditions: [],
                    timeoutMs: 15000,
                  },
                ],
              }),
            }
          },
        }),
        createCerebellumModel: () => ({
          async chatStream(_m, { onDelta }) {
            onDelta('Releasing.\neb_act 50 50 15 0 60 60 1\n')
            return {}
          },
        }),
      })
      const rec = await runner({ group: 'C', instance: parseEbInstanceList('base:0')[0]! })
      assert.equal(rec.success, false)
      assert.equal(rec.evaluationStatus, 'timeout')
      assert.equal(rec.failureCategory, 'evaluation_timeout')
      assert.equal(rec.steps, 1)
    } finally {
      globalThis.fetch = origFetch
    }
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
})
