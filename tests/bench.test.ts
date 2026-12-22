import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import {
  BenchStore,
  buildWorkerEnv,
  extractBridgePrompt,
  extractBridgeResult,
  formatStatusReport,
  type BenchConfig,
  type TaskMeta,
} from '../src/bench.ts'

function sampleTasks(): TaskMeta[] {
  return [
    {
      id: 'task_001',
      file: 'evaluation_examples/task_class/task_001.py',
      multiPhase: false,
      resources: [],
      requiresWebsite: false,
      requiresGitlab: false,
    },
    {
      id: 'task_005',
      file: 'evaluation_examples/task_class/task_005.py',
      multiPhase: false,
      resources: ['website:budgetwise'],
      requiresWebsite: true,
      requiresGitlab: false,
    },
    {
      id: 'task_007',
      file: 'evaluation_examples/task_class/task_007.py',
      multiPhase: false,
      resources: ['website:budgetwise'],
      requiresWebsite: true,
      requiresGitlab: false,
    },
    {
      id: 'task_008',
      file: 'evaluation_examples/task_class/task_008.py',
      multiPhase: false,
      resources: ['website:overleaf'],
      requiresWebsite: true,
      requiresGitlab: false,
    },
    {
      id: 'task_026',
      file: 'evaluation_examples/task_class/task_026.py',
      multiPhase: false,
      resources: ['gitlab'],
      requiresWebsite: false,
      requiresGitlab: true,
    },
  ]
}

test('BenchStore persists progress, recovers interrupted runs, and respects resource locks', () => {
  const dir = mkdtempSync(join(tmpdir(), 'bench-test-'))
  try {
    const stateFile = join(dir, 'state.json')
    const store = new BenchStore(stateFile, 'osworld-v2-108', 'mode2')
    store.syncTasks(sampleTasks(), { skipGitlab: true })

    assert.equal(store.state.tasks.task_026.status, 'skipped')

    const held = new Set<string>()
    const t1 = store.claimNext('w1-vertex', held)
    assert.equal(t1?.id, 'task_001')

    const t2 = store.claimNext('w2-openai', held)
    assert.equal(t2?.id, 'task_005')
    assert.ok(held.has('website:budgetwise'))

    // Finish task_001 with score 0.75
    store.finishTask(
      'task_001',
      {
        workerId: 'w1-vertex',
        providerOnly: ['google-vertex/global'],
        startedAt: '2026-12-22T00:00:00Z',
        finishedAt: '2026-12-22T00:05:00Z',
        wallMs: 300000,
        score: 0.75,
        usd: 0.05,
        frames: 80,
        result: 'done',
      },
      1,
      held,
    )

    // w1 asks for next task while w2 still holds website:budgetwise -> skips task_007 and claims task_008!
    const t3 = store.claimNext('w1-vertex', held)
    assert.equal(t3?.id, 'task_008')

    // Simulate process crash & reload from disk
    const reloaded = new BenchStore(stateFile, 'osworld-v2-108', 'mode2')
    const recovered = reloaded.recoverInterrupted()
    assert.deepEqual(recovered.sort(), ['task_005', 'task_008'])
    assert.equal(reloaded.state.tasks.task_001.status, 'done')
    assert.equal(reloaded.state.tasks.task_001.score, 0.75)
    assert.equal(reloaded.state.tasks.task_005.status, 'pending')
    assert.equal(reloaded.state.tasks.task_008.status, 'pending')

    // Retry logic: first failure re-queues to pending when maxRetries=1, second marks failed
    const held2 = new Set<string>()
    reloaded.claimNext('w1-vertex', held2) // task_005
    reloaded.finishTask(
      'task_005',
      {
        workerId: 'w1-vertex',
        providerOnly: ['google-vertex/global'],
        startedAt: '2026-12-22T00:10:00Z',
        finishedAt: '2026-12-22T00:11:00Z',
        wallMs: 60000,
        score: null,
        usd: 0.01,
        frames: 5,
        result: 'error',
        error: 'HTTP 429',
      },
      1,
      held2,
    )
    assert.equal(reloaded.state.tasks.task_005.status, 'pending')

    reloaded.claimNext('w2-openai', held2) // task_005 retry
    reloaded.finishTask(
      'task_005',
      {
        workerId: 'w2-openai',
        providerOnly: ['openai'],
        startedAt: '2026-12-22T00:12:00Z',
        finishedAt: '2026-12-22T00:13:00Z',
        wallMs: 60000,
        score: null,
        usd: 0.01,
        frames: 5,
        result: 'error',
        error: 'still failed',
      },
      1,
      held2,
    )
    assert.equal(reloaded.state.tasks.task_005.status, 'failed')

    const report = formatStatusReport(reloaded)
    assert.match(report, /done=1\/5/)
    assert.match(report, /Failed \(1\): task_005/)

    // Reset failed brings task_005 back to pending
    const reset = reloaded.resetTasks({ retryFailed: true })
    assert.deepEqual(reset, ['task_005'])
    assert.equal(reloaded.state.tasks.task_005.status, 'pending')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('buildWorkerEnv routes workers to distinct OpenRouter providers and local ports', () => {
  const cfg: BenchConfig = {
    suite: 'osworld-v2-108',
    mode: 'mode2',
    sshHost: 'winpc',
    remoteOsworldDir: 'D:\\PhysicalAI\\OSworld\\OSWorld-V2',
    taskDir: 'evaluation_examples/task_class',
    runsDir: 'runs',
    stateFile: 'runs/state.json',
    maxSteps: 500,
    maxWallTimeSec: 2400,
    maxRetries: 1,
    workers: [
      {
        id: 'w1-vertex',
        vmx: 'vm1.vmx',
        guestIp: '192.168.242.128',
        localPort: 5001,
        llm: { providerOnly: ['google-vertex/global'], providerAllowFallbacks: false },
      },
      {
        id: 'w2-openai',
        vmx: 'vm2.vmx',
        guestIp: '192.168.242.129',
        localPort: 5002,
        llm: { providerOnly: ['openai'], providerAllowFallbacks: false },
      },
    ],
  }
  const env1 = buildWorkerEnv({ LLM_API_KEY: 'sk-test' }, cfg, cfg.workers[0])
  const env2 = buildWorkerEnv({ LLM_API_KEY: 'sk-test' }, cfg, cfg.workers[1])

  assert.equal(env1.OSWORLD_URL, 'http://127.0.0.1:5001')
  assert.equal(env1.LLM_PROVIDER_ONLY, 'google-vertex/global')
  assert.equal(env1.LLM_PROVIDER_ALLOW_FALLBACKS, 'false')
  assert.equal(env1.MAX_STEPS, '500')

  assert.equal(env2.OSWORLD_URL, 'http://127.0.0.1:5002')
  assert.equal(env2.LLM_PROVIDER_ONLY, 'openai')
  assert.equal(env2.LLM_PROVIDER_ALLOW_FALLBACKS, 'false')
  assert.equal(env2.LLM_API_KEY, 'sk-test')
})

test('extractBridgePrompt and extractBridgeResult handle ConPTY ANSI and multi-phase outputs', () => {
  const raw =
    '\x1b[32mVM IP: 192.168.242.128\x1b[0m\r\n' +
    'TASK PROMPT:\r\nComplete phase 1\r\nof the task.\r\n' +
    'Press Enter when the MBP finishes mode2 / Phase 1: '
  const found = extractBridgePrompt(raw)
  assert.ok(found)
  assert.equal(found.prompt, 'Complete phase 1 of the task.')
  assert.equal(found.phaseLabel, 'mode2 / Phase 1')

  const resultOut = '[mode2] {"score": 0.85, "phases": [{"phase": "Phase 1", "score": 0.85}]}\r\n'
  const parsed = extractBridgeResult(resultOut, 'mode2')
  assert.equal(parsed?.score, 0.85)
})

test('BenchStore routes policy-flagged retries away from the failing worker', () => {
  const dir = mkdtempSync(join(tmpdir(), 'bench-policy-'))
  try {
    const store = new BenchStore(join(dir, 'state.json'), 'osworld-v2-108', 'mode2')
    store.syncTasks(sampleTasks().slice(0, 1))
    const held = new Set<string>()
    const allWorkerIds = ['w1-vertex', 'w2-openai']

    const claimed = store.claimNext('w2-openai', held, { allWorkerIds })
    assert.equal(claimed?.id, 'task_001')

    store.finishTask(
      'task_001',
      {
        workerId: 'w2-openai',
        providerOnly: ['openai'],
        startedAt: '2026-12-22T00:00:00Z',
        finishedAt: '2026-12-22T00:00:30Z',
        wallMs: 30000,
        score: 0,
        usd: 0.001,
        frames: 7,
        result: 'error',
        error: 'Error: Invalid prompt: your prompt was flagged as potentially violating our usage policy',
      },
      1,
      held,
    )
    assert.equal(store.state.tasks.task_001.status, 'pending')
    assert.deepEqual(store.state.tasks.task_001.avoidWorkers, ['w2-openai'])

    // w2-openai skips task_001 so w1-vertex picks it up instead
    assert.equal(store.claimNext('w2-openai', held, { allWorkerIds }), null)
    const retried = store.claimNext('w1-vertex', held, { allWorkerIds })
    assert.equal(retried?.id, 'task_001')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})
