import test from 'node:test'
import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import net from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { BrainModel } from '../src/brain/agent.ts'
import type { Model } from '../src/models/llm.ts'
import {
  classifyEbFailure,
  createLiveEbEpisodeRunner,
  EbResumeConfigMismatchError,
  expandEbSets,
  formatEbBenchMarkdown,
  loadExistingEbEpisodes,
  parseEbGroups,
  parseEbInstanceList,
  runEbBenchmark,
  summarizeEbBenchmark,
  type EbEpisodeRecord,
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

function makeRecord(overrides: Partial<EbEpisodeRecord>): EbEpisodeRecord {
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
    wakes: 1,
    epoch: 1,
    wallMs: 10_000,
    promptTokens: 1000,
    completionTokens: 200,
    reasoningTokens: 100,
    cachedTokens: 500,
    usd: 0.005,
    llmCalls: 6,
    ...overrides,
  }
}

test('parseEbGroups, parseEbInstanceList, and expandEbSets validate and deduplicate inputs', () => {
  assert.deepEqual(parseEbGroups(undefined), ['C', 'E'])
  assert.deepEqual(parseEbGroups('c, d, e, C'), ['C', 'D', 'E'])
  assert.throws(() => parseEbGroups('A,C'))

  const list = parseEbInstanceList('base:0, spatial:2, base:0')
  assert.deepEqual(
    list.map((i) => i.taskSpec),
    ['base:0', 'spatial:2'],
  )
  assert.throws(() => parseEbInstanceList('invalid:0'))

  const expanded = expandEbSets(['base', 'visual', 'base'], [0, 3, 0])
  assert.deepEqual(
    expanded.map((i) => i.taskSpec),
    ['base:0', 'base:3', 'visual:0', 'visual:3'],
  )
})

test('classifyEbFailure distinguishes all failure categories cleanly', () => {
  assert.equal(
    classifyEbFailure({
      success: true,
      agentStatus: 'done',
      agentReason: null,
      falseDone: false,
      truncated: false,
      steps: 5,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
    }),
    'none',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'done',
      agentReason: null,
      falseDone: true,
      truncated: false,
      steps: 5,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
    }),
    'premature_done',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'failed',
      agentReason: 'budget_exhausted',
      falseDone: false,
      truncated: true,
      steps: 15,
      maxSteps: 15,
      invalidActionCount: 2,
      localRejectedActionCount: 0,
    }),
    'step_budget_exhausted',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'failed',
      agentReason: 'budget_exhausted',
      falseDone: false,
      truncated: true,
      steps: 15,
      maxSteps: 15,
      invalidActionCount: 10,
      localRejectedActionCount: 0,
    }),
    'execution_planning_fail',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'failed',
      agentReason: 'syntax_fail_streak',
      falseDone: false,
      truncated: false,
      steps: 0,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 3,
    }),
    'mapping_or_syntax',
  )
  assert.equal(
    classifyEbFailure({
      success: false,
      agentStatus: 'error',
      agentReason: 'runtime_exception',
      falseDone: false,
      truncated: false,
      steps: 1,
      maxSteps: 15,
      invalidActionCount: 0,
      localRejectedActionCount: 0,
      error: 'ECONNREFUSED',
    }),
    'timeout_or_error',
  )
})

test('summarizeEbBenchmark and formatEbBenchMarkdown compute paired flips, subsets, and comparability headers', () => {
  const instances = parseEbInstanceList('base:0,base:1,spatial:0')
  const episodes: EbEpisodeRecord[] = [
    makeRecord({ group: 'C', evalSet: 'base', episodeIndex: 0, taskSpec: 'base:0', success: true, steps: 9, usd: 0.01 }),
    makeRecord({ group: 'E', evalSet: 'base', episodeIndex: 0, taskSpec: 'base:0', success: true, steps: 5, usd: 0.007 }),
    makeRecord({ group: 'C', evalSet: 'base', episodeIndex: 1, taskSpec: 'base:1', success: false, score: 0, steps: 15, truncated: true, failureCategory: 'step_budget_exhausted', usd: 0.015 }),
    makeRecord({ group: 'E', evalSet: 'base', episodeIndex: 1, taskSpec: 'base:1', success: true, steps: 6, usd: 0.008 }),
    makeRecord({ group: 'C', evalSet: 'spatial', episodeIndex: 0, taskSpec: 'spatial:0', success: true, steps: 7, usd: 0.009 }),
    makeRecord({ group: 'E', evalSet: 'spatial', episodeIndex: 0, taskSpec: 'spatial:0', success: false, score: 0, steps: 5, falseDone: true, failureCategory: 'premature_done', usd: 0.006 }),
  ]

  const summary = summarizeEbBenchmark(episodes, {
    agentClassification: 'custom_agent',
    backendKind: 'eb_manipulation',
    upstreamCommit: '9be4e980',
    protocolVersion: 'eb-man-v1',
    resolution: 500,
    detectionBox: true,
    maxSteps: 15,
    brainModel: 'test-brain',
    cerebellumModel: 'test-cereb',
    opcodeOnly: false,
    groups: ['C', 'E'],
    instances,
    differencesFromOfficial: ['Dual-layer custom agent.'],
    generatedAt: '2026-12-29T00:00:00.000Z',
  })

  assert.equal(summary.groups.C?.successCount, 2)
  assert.equal(summary.groups.C?.total, 3)
  assert.equal(summary.groups.E?.successCount, 2)
  assert.equal(summary.groups.E?.falseDoneCount, 1)
  assert.equal(summary.groups.C?.bySubset.base?.successCount, 1)
  assert.equal(summary.groups.E?.bySubset.base?.successCount, 2)

  assert.equal(summary.pairedComparisons.length, 1)
  const flip = summary.pairedComparisons[0]!
  assert.equal(flip.bothPass, 1)
  assert.equal(flip.bothFail, 0)
  assert.deepEqual(flip.gainOnlyB, ['base:1'])
  assert.deepEqual(flip.lossOnlyA, ['spatial:0'])
  assert.equal(flip.netDelta, 0)
  assert.equal(flip.avgStepDeltaOnBothPass, -4) // 5 - 9 = -4

  const md = formatEbBenchMarkdown(summary)
  assert.match(md, /custom_agent/)
  assert.match(md, /EmbodiedBench@9be4e980/)
  assert.match(md, /C → E/)
  assert.match(md, /base:1/)
  assert.match(md, /spatial:0/)
})

test('runEbBenchmark supports crash-safe JSONL incremental persistence and resume without re-running completed pairs', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eb-bench-resume-'))
  try {
    const instances = parseEbInstanceList('base:0,base:1')
    const calls: string[] = []
    let failOnce = true

    const runner = async ({ group, instance }: { group: 'C' | 'D' | 'E'; instance: (typeof instances)[number] }) => {
      calls.push(`${group}::${instance.taskSpec}`)
      if (failOnce && group === 'E' && instance.taskSpec === 'base:0') {
        failOnce = false
        throw new Error('simulated crash mid-run')
      }
      return makeRecord({
        group,
        evalSet: instance.evalSet,
        episodeIndex: instance.episodeIndex,
        taskSpec: instance.taskSpec,
        success: group === 'E',
        score: group === 'E' ? 1 : 0,
        failureCategory: group === 'E' ? 'none' : 'step_budget_exhausted',
      })
    }

    // First attempt fails after completing C::base:0
    await assert.rejects(() =>
      runEbBenchmark(
        {
          groups: ['C', 'E'],
          instances,
          outDir: dir,
          metadata: {
            resolution: 500,
            detectionBox: true,
            maxSteps: 15,
            brainModel: 'mock',
            cerebellumModel: 'mock',
            opcodeOnly: false,
          },
        },
        runner,
      ),
    )
    assert.equal(loadExistingEbEpisodes(dir).length, 1)

    // Resume skips C::base:0 and finishes remaining 3 pairs
    const summary = await runEbBenchmark(
      {
        groups: ['C', 'E'],
        instances,
        outDir: dir,
        resume: true,
        metadata: {
          resolution: 500,
          detectionBox: true,
          maxSteps: 15,
          brainModel: 'mock',
          cerebellumModel: 'mock',
          opcodeOnly: false,
        },
      },
      runner,
    )
    assert.equal(summary.episodes.length, 4)
    assert.deepEqual(calls, ['C::base:0', 'E::base:0', 'E::base:0', 'C::base:1', 'E::base:1'])
    assert.ok(existsSync(join(dir, 'config.json')))
    assert.ok(existsSync(join(dir, 'summary.json')))
    assert.ok(existsSync(join(dir, 'report.md')))
    assert.match(readFileSync(join(dir, 'report.md'), 'utf8'), /Paired Flip Matrix/)

    // P1-2: resuming with a different model MUST throw EbResumeConfigMismatchError
    await assert.rejects(
      () =>
        runEbBenchmark(
          {
            groups: ['C', 'E'],
            instances: parseEbInstanceList('base:0'),
            outDir: dir,
            resume: true,
            metadata: {
              resolution: 500,
              detectionBox: true,
              maxSteps: 15,
              brainModel: 'different-brain-model',
              cerebellumModel: 'mock',
              opcodeOnly: false,
            },
          },
          runner,
        ),
      (err: unknown) => err instanceof EbResumeConfigMismatchError && err.diffs.some((d) => d.includes('brainModel')),
    )

    // P1-2: resuming with same config on narrowed instance subset MUST filter summary strictly to current scope
    const narrowed = await runEbBenchmark(
      {
        groups: ['C', 'E'],
        instances: parseEbInstanceList('base:0'),
        outDir: dir,
        resume: true,
        metadata: {
          resolution: 500,
          detectionBox: true,
          maxSteps: 15,
          brainModel: 'mock',
          cerebellumModel: 'mock',
          opcodeOnly: false,
        },
      },
      runner,
    )
    assert.equal(narrowed.episodes.length, 2)
    assert.equal(narrowed.groups.C?.total, 1)
    assert.equal(narrowed.groups.E?.total, 1)
    assert.equal(narrowed.pairedComparisons[0]?.pairedCount, 1)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('E5 live paired runner isolates reset failures, counts LLM calls without usage, and banners mock backend', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'eb-bench-e2e-'))
  const port = await getFreePort()
  const token = 'e5-wire-secret'
  const baseUrl = `http://127.0.0.1:${port}`
  const proc: ChildProcess = spawn(
    'python3',
    ['-m', 'eb_server.server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'mock', '--token', token],
    { cwd: process.cwd(), stdio: ['ignore', 'pipe', 'pipe'] },
  )

  try {
    await waitForServerReady(baseUrl, token)
    const createBrainModel = (): BrainModel => ({
      async chat() {
        // Deliberately omit `usage` to verify P2-5 (llmCalls must still count calls missing usage)
        return {
          content: JSON.stringify({
            diagnosis: 'Move directly to target [50, 50, 15] and open.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G1',
                kind: 'PLACE',
                objective: 'Release at [50, 50, 15].',
                visualAnchor: 'target',
                constraints: {},
                successCriteria: 'Done.',
                abortConditions: [],
                timeoutMs: 15000,
              },
            ],
          }),
        }
      },
    })
    const createCerebellumModel = (): Pick<Model, 'chatStream'> => ({
      async chatStream(_messages, { onDelta }) {
        onDelta('Moving to target and releasing.\neb_act 50 50 15 0 60 60 1\n')
        return {}
      },
    })

    const runner = createLiveEbEpisodeRunner({
      baseUrl,
      token,
      createBrainModel,
      createCerebellumModel,
    })

    // Include out-of-range base:4 right after succeeding base:0 to verify P1-1 regression!
    const summary = await runEbBenchmark(
      {
        groups: ['C', 'D', 'E'],
        instances: parseEbInstanceList('base:0,base:4'),
        outDir: dir,
        saveFrames: true,
        metadata: {
          backendKind: 'mock',
          resolution: 500,
          detectionBox: true,
          maxSteps: 15,
          brainModel: 'mock-brain',
          cerebellumModel: 'mock-cerebellum',
          opcodeOnly: false,
        },
      },
      runner,
    )

    assert.equal(summary.episodes.length, 6)
    // base:0 passed across all 3 groups; base:4 MUST fail with score=0, never inheriting base:0's score!
    const base0Eps = summary.episodes.filter((e) => e.taskSpec === 'base:0')
    const base4Eps = summary.episodes.filter((e) => e.taskSpec === 'base:4')
    assert.equal(base0Eps.every((e) => e.success && e.score === 1), true)
    assert.equal(
      base4Eps.every((e) => !e.success && e.score === 0 && e.failureCategory === 'timeout_or_error'),
      true,
    )

    // P2-5: llmCalls counted accurately even when model omits usage (1 brain + 1 cerebellum = 2)
    for (const ep of base0Eps) {
      assert.equal(ep.llmCalls, 2)
      assert.equal(ep.brainCalls, 1)
      assert.equal(ep.cerebellumCalls, 1)
      assert.equal(ep.usageCoverage, 0)
      assert.ok(ep.framesDir && existsSync(join(ep.framesDir, 'step_00.png')))
      assert.ok(existsSync(join(ep.framesDir, 'step_01.png')))
    }

    // P2-4: mock backend report displays explicit non-official warning banner
    const md = readFileSync(join(dir, 'report.md'), 'utf8')
    assert.match(md, /OFFLINE \/ NON-OFFICIAL BACKEND/)
    assert.doesNotMatch(md, /Calls the live upstream EmbodiedBench@9be4e980 CoppeliaSim/)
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
    rmSync(dir, { recursive: true, force: true })
  }
})
