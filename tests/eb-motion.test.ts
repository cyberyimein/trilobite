import test from 'node:test'
import assert from 'node:assert/strict'
import {
  compileEbMotionAction,
  compileYawDegToIndex,
  parseEbCompactMotionLine,
  updateCommandedTargetAfterStep,
  type EbCommandedTargetState,
} from '../src/embodiment/eb-motion.ts'

test('Stage 1: exact 5-step equivalence table from docs/RUA_EB_MOTION_PLAN.md', () => {
  const episodeId = 'ep-table-1'
  const sequence: Array<[string, readonly number[]]> = [
    ['move_to 38 59 21 open', [38, 59, 21, 0, 60, 60, 1]],
    ['move_to 38 59 15 close', [38, 59, 15, 0, 60, 60, 0]],
    ['move_delta 0 0 10 close', [38, 59, 25, 0, 60, 60, 0]],
    ['move_to 78 39 26 close 30', [78, 39, 26, 0, 60, 70, 0]],
    ['move_delta 0 0 -2 open', [78, 39, 24, 0, 60, 70, 1]],
  ]

  let lastTarget: EbCommandedTargetState | undefined
  for (let i = 0; i < sequence.length; i++) {
    const [line, expected] = sequence[i]!
    const parsed = parseEbCompactMotionLine(line)
    assert.equal(parsed.kind, 'action', `Expected '${line}' to parse as action`)
    if (parsed.kind !== 'action') continue

    const compiled = compileEbMotionAction(parsed.action, {
      motionMode: 'compact',
      episodeId,
      lastTarget,
    })
    assert.equal(compiled.ok, true, `Expected '${line}' to compile cleanly`)
    if (!compiled.ok) continue
    assert.deepEqual([...compiled.action], [...expected])

    lastTarget = updateCommandedTargetAfterStep({
      previous: lastTarget,
      episodeId,
      step: i + 1,
      sentAction: compiled.action,
      actionSuccess: true,
      taskVariation: 'pick_cube_shape',
    })
  }
})

test('Stage 1: exhaustive top-down yaw_deg mapping for all legal multiples of 3 in [-180, 180]', () => {
  for (let deg = -180; deg <= 180; deg += 3) {
    const res = compileYawDegToIndex(deg)
    assert.equal(res.ok, true, `Expected yaw_deg=${deg} to succeed`)
    if (res.ok) {
      assert.equal(res.index, 60 + deg / 3)
      assert.ok(res.index >= 0 && res.index <= 120)
    }
  }

  // Non-multiples of 3 and out-of-range angles MUST be rejected (no rounding / no clamping)
  for (const bad of [-183, -181, -1, 1, 2, 10, 46, 181, 183, 1.5, Number.NaN]) {
    const res = compileYawDegToIndex(bad)
    assert.equal(res.ok, false, `Expected yaw_deg=${bad} to fail`)
  }
})

test('Stage 1: move_to omits yaw -> resets to 0 deg (idx 60) without inheriting previous yaw', () => {
  const prevTarget: EbCommandedTargetState = {
    episodeId: 'ep-1',
    step: 1,
    action: [50, 50, 20, 0, 60, 90, 0],
    relativeRefValid: true,
  }
  const compiled = compileEbMotionAction(
    { op: 'move_to', args: [40, 40, 25, 'open'] },
    { motionMode: 'compact', episodeId: 'ep-1', lastTarget: prevTarget },
  )
  assert.equal(compiled.ok, true)
  if (compiled.ok) {
    assert.deepEqual([...compiled.action], [40, 40, 25, 0, 60, 60, 1])
  }
})

test('Stage 1: mixing native eb_act with custom orientation updates reference for subsequent move_delta', () => {
  const nativeAct = compileEbMotionAction(
    { op: 'eb_act', args: [45, 55, 22, 12, 54, 84, 0] },
    { motionMode: 'compact', episodeId: 'ep-mix' },
  )
  assert.equal(nativeAct.ok, true)
  if (!nativeAct.ok) return

  const ref = updateCommandedTargetAfterStep({
    episodeId: 'ep-mix',
    step: 1,
    sentAction: nativeAct.action,
    actionSuccess: true,
    taskVariation: 'place_into_shape_sorter_color',
  })

  const delta = compileEbMotionAction(
    { op: 'move_delta', args: [5, -5, -4, 'open'] },
    { motionMode: 'compact', episodeId: 'ep-mix', lastTarget: ref },
  )
  assert.equal(delta.ok, true)
  if (delta.ok) {
    assert.deepEqual([...delta.action], [50, 50, 18, 12, 54, 84, 1])
    assert.equal(delta.referenceStep, 1)
  }
})

test('Stage 1: rejects missing reference, cross-episode reference, failed-step reference, stack-open reference, out-of-bounds, and bad grippers', () => {
  // Missing reference
  const noRef = compileEbMotionAction(
    { op: 'move_delta', args: [0, 0, 5, 'close'] },
    { motionMode: 'compact', episodeId: 'ep-1' },
  )
  assert.equal(noRef.ok, false)
  if (!noRef.ok) assert.equal(noRef.code, 'MISSING_RELATIVE_REFERENCE')

  // Cross-episode reference MUST NOT leak
  const staleEpRef: EbCommandedTargetState = {
    episodeId: 'ep-OLD',
    step: 3,
    action: [50, 50, 20, 0, 60, 60, 0],
    relativeRefValid: true,
  }
  const crossEp = compileEbMotionAction(
    { op: 'move_delta', args: [0, 0, 5, 'close'] },
    { motionMode: 'compact', episodeId: 'ep-NEW', lastTarget: staleEpRef },
  )
  assert.equal(crossEp.ok, false)
  if (!crossEp.ok) assert.equal(crossEp.code, 'MISSING_RELATIVE_REFERENCE')

  // Failed action invalidates reference
  const okRef: EbCommandedTargetState = {
    episodeId: 'ep-1',
    step: 1,
    action: [50, 50, 20, 0, 60, 60, 0],
    relativeRefValid: true,
  }
  const failedRef = updateCommandedTargetAfterStep({
    previous: okRef,
    episodeId: 'ep-1',
    step: 2,
    sentAction: [99, 99, 99, 0, 60, 60, 0],
    actionSuccess: false,
    taskVariation: 'pick_cube_shape',
  })
  assert.equal(failedRef?.relativeRefValid, false)
  const afterFail = compileEbMotionAction(
    { op: 'move_delta', args: [0, 0, 2, 'open'] },
    { motionMode: 'compact', episodeId: 'ep-1', lastTarget: failedRef },
  )
  assert.equal(afterFail.ok, false)
  if (!afterFail.ok) assert.equal(afterFail.code, 'INVALID_RELATIVE_REFERENCE')

  // Stack open disables relative reference until next successful absolute close
  const afterStackOpen = updateCommandedTargetAfterStep({
    previous: okRef,
    episodeId: 'ep-1',
    step: 2,
    sentAction: [50, 50, 26, 0, 60, 60, 1],
    actionSuccess: true,
    taskVariation: 'stack_cubes_color',
  })
  assert.equal(afterStackOpen?.relativeRefValid, false)
  assert.equal(afterStackOpen?.invalidReason, 'stack_open_auto_lift_unknown_pose')
  const deltaAfterStackOpen = compileEbMotionAction(
    { op: 'move_delta', args: [0, 0, 0, 'open'] },
    { motionMode: 'compact', episodeId: 'ep-1', lastTarget: afterStackOpen },
  )
  assert.equal(deltaAfterStackOpen.ok, false)
  if (!deltaAfterStackOpen.ok) assert.equal(deltaAfterStackOpen.code, 'INVALID_RELATIVE_REFERENCE')

  // Re-enabled after absolute closed move succeeds
  const afterStackClose = updateCommandedTargetAfterStep({
    previous: afterStackOpen,
    episodeId: 'ep-1',
    step: 3,
    sentAction: [40, 40, 17, 0, 60, 60, 0],
    actionSuccess: true,
    taskVariation: 'stack_cubes_color',
  })
  assert.equal(afterStackClose?.relativeRefValid, true)

  // Out-of-bounds move_delta target rejected (no clamping)
  const oobDelta = compileEbMotionAction(
    { op: 'move_delta', args: [60, 0, 0, 'close'] },
    { motionMode: 'compact', episodeId: 'ep-1', lastTarget: okRef },
  )
  assert.equal(oobDelta.ok, false)
  if (!oobDelta.ok) assert.equal(oobDelta.code, 'POSITION_INDEX_OUT_OF_RANGE')

  // Native mode rejects compact ops
  const disabled = compileEbMotionAction(
    { op: 'move_to', args: [50, 50, 20, 'open'] },
    { motionMode: 'native', episodeId: 'ep-1' },
  )
  assert.equal(disabled.ok, false)
  if (!disabled.ok) assert.equal(disabled.code, 'COMPACT_MOTION_DISABLED')

  // Syntax parser rejects invalid gripper keywords, float args, bad yaw, and missing gripper
  for (const badLine of [
    'move_to 50 50 20 1',
    'move_to 50 50 20 hold',
    'move_to 50 50 20',
    'move_to 100 50 20 open',
    'move_to 50 50 20 open 10',
    'move_to 50 50 20 open 183',
    'move_delta 0.5 0 0 close',
    'move_delta 0 0 5',
    'move_delta 0 0 5 0',
  ]) {
    const p = parseEbCompactMotionLine(badLine)
    assert.equal(p.kind, 'invalid', `Expected '${badLine}' to fail syntax parsing`)
  }
})

import { spawn, type ChildProcess } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import net from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import type { BrainModel } from '../src/brain/agent.ts'
import { StreamingRobotOpcodeParser } from '../src/contracts/robot-opcode.ts'
import {
  buildEbBrainPromptsForCapabilities,
  createEbEmbodimentAdapter,
  createEbRuaAgent,
  EbCapabilityConflictError,
  formatEbSensorPacket,
  getEbCerebellumPrompts,
  isAmbiguousEbObservation,
  parseEbOpcodeLine,
} from '../src/embodiment/eb-harness.ts'
import type { Model } from '../src/models/llm.ts'
import { EmbodiedBenchRobotEnv } from '../src/transport/embodiedbench/index.ts'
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
  const token = 'eb-motion-test-secret'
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

test('Stage 2: compact parser guards against negated/quoted/example move_to & move_delta in observation line', () => {
  const opts = {
    parseActionLine: (line: string) => parseEbOpcodeLine(line, 'compact'),
    isAmbiguousLine: (text: string) => isAmbiguousEbObservation(text, 'compact'),
  }
  for (const obsLine of [
    'Do not execute move_to yet.',
    'Example: move_delta 0 0 5 close',
    'Never call "move_to" before inspecting.',
  ]) {
    const p = new StreamingRobotOpcodeParser(opts)
    p.feed(`${obsLine}\nmove_to 40 30 12 close\n`)
    p.flush()
    assert.ok(p.ambiguityError, `Expected ambiguity guard to trigger on '${obsLine}'`)
    assert.equal(p.actions.length, 0)
  }
})

test('Stage 2 & 4: native vs compact send byte-identical HTTP /step payloads and expose identical LAST_COMMANDED_TARGET', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const capturedNative: number[][] = []
    const capturedCompact: number[][] = []

    const makeCaptureFetch = (bucket: number[][]) => {
      const realFetch = globalThis.fetch.bind(globalThis)
      return async (input: string | URL | Request, init?: RequestInit) => {
        const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
        if (url.endsWith('/step') && typeof init?.body === 'string') {
          bucket.push(JSON.parse(init.body).action)
        }
        return realFetch(input, init)
      }
    }

    const brainModel: BrainModel = {
      async chat() {
        return {
          content: JSON.stringify({
            diagnosis: 'Grasp then place.',
            queue_op: 'REPLACE_ALL',
            request_recovery: false,
            goals: [
              {
                goalId: 'G1',
                kind: 'PLACE',
                objective: 'Move to [40, 30, 12] close, lift +8, then release at [50, 50, 15].',
                visualAnchor: 'cube',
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

    // Native run
    const envNative = new EmbodiedBenchRobotEnv({
      baseUrl,
      token,
      motionMode: 'native',
      fetchImpl: makeCaptureFetch(capturedNative),
    })
    const cerebNative: Pick<Model, 'chatStream'> = {
      async chatStream(_m, { onDelta }) {
        onDelta(
          'Executing 3 native steps.\neb_act 40 30 12 0 60 60 0\neb_act 40 30 20 0 60 60 0\neb_act 50 50 15 0 60 60 1\n',
        )
        return {}
      },
    }
    const agentNative = createEbRuaAgent({ env: envNative, brainModel, cerebellumModel: cerebNative, timeoutMs: 15_000 })
    const resNative = await agentNative.run('', 'base:0')

    // Compact run (chunked across irregular boundaries!)
    const envCompact = new EmbodiedBenchRobotEnv({
      baseUrl,
      token,
      motionMode: 'compact',
      fetchImpl: makeCaptureFetch(capturedCompact),
    })
    const compactText =
      'Executing 3 compact steps.\nmove_to 40 30 12 close\nmove_delta 0 0 8 close\nmove_to 50 50 15 open\n'
    const cerebCompact: Pick<Model, 'chatStream'> = {
      async chatStream(_m, { onDelta }) {
        for (let i = 0; i < compactText.length; i += 7) {
          onDelta(compactText.slice(i, i + 7))
          await Promise.resolve()
        }
        return {}
      },
    }
    const agentCompact = createEbRuaAgent({
      env: envCompact,
      brainModel,
      cerebellumModel: cerebCompact,
      timeoutMs: 15_000,
    })
    const resCompact = await agentCompact.run('', 'base:0')

    assert.equal(resNative.status, 'done')
    assert.equal(resCompact.status, 'done')
    assert.deepEqual(capturedCompact, capturedNative)
    assert.deepEqual(capturedCompact, [
      [40, 30, 12, 0, 60, 60, 0],
      [40, 30, 20, 0, 60, 60, 0],
      [50, 50, 15, 0, 60, 60, 1],
    ])
    // Audit log records compiledFrom and referenceStep cleanly
    assert.equal(envCompact.auditLog[0]?.compiledFrom, 'move_to')
    assert.equal(envCompact.auditLog[1]?.compiledFrom, 'move_delta')
    assert.equal(envCompact.auditLog[1]?.referenceStep, 1)
    assert.equal(envCompact.auditLog[2]?.compiledFrom, 'move_to')

    // Both native and compact expose identical LAST_COMMANDED_TARGET formatting including yaw_deg
    const pktNative = formatEbSensorPacket(envNative.latestTelemetry!)
    const pktCompact = formatEbSensorPacket(envCompact.latestTelemetry!)
    assert.match(pktNative, /LAST_COMMANDED_TARGET \(commanded target at step 3, NOT measured TCP or holding; relativeRef=valid, yaw_deg=0\): \[50, 50, 15, 0, 60, 60, 1\]/)
    assert.match(pktCompact, /LAST_COMMANDED_TARGET \(commanded target at step 3, NOT measured TCP or holding; relativeRef=valid, yaw_deg=0\): \[50, 50, 15, 0, 60, 60, 1\]/)

    // Brain prompt in compact mode explicitly prevents raw index Yaw=60 -> yaw_deg confusion; native stays untouched
    const brainNativePrompt = buildEbBrainPromptsForCapabilities(undefined, undefined, 'native').systemPrompt
    const brainCompactPrompt = buildEbBrainPromptsForCapabilities(undefined, undefined, 'compact').systemPrompt
    assert.doesNotMatch(brainNativePrompt, /Compact Motion Mode Active/)
    assert.match(brainCompactPrompt, /Compact Motion Mode Active/)
    assert.match(brainCompactPrompt, /do NOT write raw index `Yaw=60`/)

    await envNative.close()
    await envCompact.close()
  })
})

test('Stage 2 & 3: failed step invalidates move_delta, reset clears reference, mode mismatch throws, and benchmark resume guards motionMode', async () => {
  await withMockEbServer(async (baseUrl, token) => {
    const env = new EmbodiedBenchRobotEnv({ baseUrl, token, motionMode: 'compact' })

    // Conflict check between env.motionMode and createEbRuaAgent({ ebMotionMode })
    assert.throws(
      () =>
        createEbRuaAgent({
          env,
          ebMotionMode: 'native',
          brainModel: { async chat() { return { content: '{}' } } },
          cerebellumModel: { async chatStream() { return {} } },
        }),
      (err: unknown) => err instanceof EbCapabilityConflictError && err.message.includes('ebMotionMode conflict'),
    )

    const r1 = await env.reset('base:0')
    // Step 0 move_delta rejected locally (no sim step consumed!)
    const noRefRes = await env.submitOpcode({
      type: 'opcode',
      episodeId: r1.episodeId,
      epoch: 0,
      goalId: '',
      batchId: 'b0',
      id: 1,
      observationId: r1.observation!.observationId,
      validForMs: 5000,
      dependsOn: [],
      op: 'move_delta',
      args: [0, 0, 5, 'close'],
    })
    assert.equal(noRefRes.receipt.status, 'FAILED')
    assert.equal(noRefRes.receipt.note, 'MISSING_RELATIVE_REFERENCE')
    assert.equal(env.latestObservation!.step, 0)

    // Planning failure invalidates relative reference
    const ok1 = await env.submitOpcode({
      type: 'opcode',
      episodeId: r1.episodeId,
      epoch: 0,
      goalId: '',
      batchId: 'b1',
      id: 2,
      observationId: env.latestTelemetry!.observationId,
      validForMs: 5000,
      dependsOn: [],
      op: 'move_to',
      args: [40, 30, 12, 'close'],
    })
    assert.equal(ok1.receipt.status, 'COMPLETED')
    assert.equal(env.lastCommandedTarget?.relativeRefValid, true)

    const fail2 = await env.submitOpcode({
      type: 'opcode',
      episodeId: r1.episodeId,
      epoch: 0,
      goalId: '',
      batchId: 'b2',
      id: 3,
      observationId: env.latestTelemetry!.observationId,
      validForMs: 5000,
      dependsOn: [],
      op: 'move_to',
      args: [99, 99, 99, 'open'],
    })
    assert.equal(fail2.receipt.status, 'FAILED')
    assert.equal(env.lastCommandedTarget?.relativeRefValid, false)

    const blockedDelta = await env.submitOpcode({
      type: 'opcode',
      episodeId: r1.episodeId,
      epoch: 0,
      goalId: '',
      batchId: 'b3',
      id: 4,
      observationId: env.latestTelemetry!.observationId,
      validForMs: 5000,
      dependsOn: [],
      op: 'move_delta',
      args: [0, 0, 5, 'close'],
    })
    assert.equal(blockedDelta.receipt.status, 'FAILED')
    assert.equal(blockedDelta.receipt.note, 'INVALID_RELATIVE_REFERENCE')
    assert.equal(env.latestObservation!.step, 2) // Local rejection did NOT consume a step!

    // Reset clears reference completely
    const r2 = await env.reset('base:0')
    assert.equal(env.lastCommandedTarget, undefined)
    assert.notEqual(r2.episodeId, r1.episodeId)

    // Compact prompts exist for both default and opcode-only
    const compactPrompts = getEbCerebellumPrompts('compact')
    assert.match(compactPrompts.systemPrompt, /move_to <X> <Y> <Z> <open\|close> \[yaw_deg\]/)
    assert.match(compactPrompts.opcodeOnlySystemPrompt, /move_delta <dX> <dY> <dZ> <open\|close>/)
    assert.ok(createEbEmbodimentAdapter(undefined, { motionMode: 'compact' }).parseOpcodeLine)

    await env.close()
  })

  // Benchmark resume refuses mixing native and compact motionMode
  const tmp = mkdtempSync(join(tmpdir(), 'eb-motion-resume-'))
  try {
    const fakeRunner: EbEpisodeRunner = async ({ group, instance }): Promise<EbEpisodeRecord> => ({
      group,
      evalSet: instance.evalSet,
      episodeIndex: instance.episodeIndex,
      taskSpec: instance.taskSpec,
      taskVariation: 'pick_cube_shape',
      instruction: 'pick',
      runId: 'r-1',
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
      ebMotionMode: 'native' as const,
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
            metadata: { ...baseMeta, ebMotionMode: 'compact' },
          },
          fakeRunner,
        ),
      (err: unknown) => err instanceof EbResumeConfigMismatchError && err.message.includes('ebMotionMode'),
    )
  } finally {
    rmSync(tmp, { recursive: true, force: true })
  }
})
