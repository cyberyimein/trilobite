import test from 'node:test'
import assert from 'node:assert/strict'
import { MockDesktopEnv } from '../src/env.ts'
import { LoopGuard } from '../src/guard.ts'
import { mode1 } from '../src/mode1-agent.ts'
import { mergeFacts, mode2 } from '../src/mode2-agent.ts'
import { Trace } from '../src/trace.ts'

test('tool loop feeds back errors and success', async () => {
  const env = new MockDesktopEnv()
  let turn = 0
  await mode1(
    'test',
    env,
    {
      async chat(messages) {
        if (turn++) {
          assert.match(JSON.stringify(messages), /error:.*"ok"/)
          return { tool_calls: [call('finish', '{}')] }
        }
        return { tool_calls: [call('move', '{}'), call('move', '{"x":1,"y":2}')] }
      },
    },
    new Trace(),
  )
  assert.equal(env.actions.length, 1)
  function call(name: string, args: string) {
    return { id: name + args, type: 'function' as const, function: { name, arguments: args } }
  }
})

test('executes during stream, feeds back completed actions and rejection', async () => {
  const env = new MockDesktopEnv()
  let turn = 0
  await mode2(
    'test',
    env,
    {
      async chatStream(messages, { onDelta }) {
        if (turn++ === 0) {
          onDelta('mo')
          onDelta('ve 123,456\ninvalid\n')
          assert.equal(env.actions.length, 1)
          onDelta('sync\nclick left\n')
        } else {
          assert.match(JSON.stringify(messages), /#1 move 123,456 .*ok.*invalid/)
          onDelta('done')
        }
        return {}
      },
    },
    new Trace(),
  )
  assert.equal(turn, 2)
  assert.equal(env.actions.length, 1)
})

test('major change interrupts SSE and reports cancelled work', { timeout: 4000 }, async () => {
  const env = new MockDesktopEnv()
  const capture = env.captureScreenshot.bind(env)
  const sharp = (await import('sharp')).default
  let turn = 0
  env.captureScreenshot = async () => {
    const frame = await capture()
    if (turn) frame.jpeg = await sharp(frame.jpeg).negate().jpeg().toBuffer()
    return frame
  }
  await mode2(
    'test',
    env,
    {
      async chatStream(messages, { signal, onDelta }) {
        if (!turn++) {
          onDelta('wait 450\nclick left\n')
          await new Promise<void>((_, reject) =>
            signal.addEventListener('abort', () => reject(signal.reason)),
          )
        } else {
          assert.match(JSON.stringify(messages), /#2 click left .*CANCELLED/)
          onDelta('done\n')
        }
        return {}
      },
    },
    new Trace(),
    true,
  )
  assert.equal(env.actions.length, 1)
})

test('mode2 rolling script: zoom crop and verify-before-done gate', async () => {
  const env = new MockDesktopEnv()
  let turn = 0
  let sawZoomFrame = false
  let sawVerifyPrompt = false
  const trace = new Trace()
  let recordedFacts: string[] = []
  const origMemory = trace.memory.bind(trace)
  trace.memory = (recap, plan, facts = []) => {
    if (facts.length) recordedFacts = facts
    origMemory(recap, plan, facts)
  }
  const result = await mode2(
    'Save document',
    env,
    {
      async chatStream(messages, { onDelta }) {
        const text = JSON.stringify(messages)
        if (turn === 0) {
          onDelta(
            '@recap\n0. [milestone] start\n@act\nzoom 500,500 100\n@plan\n- next: inspect target\n@facts\n- target=save_button\nsync\n',
          )
        } else if (turn === 1) {
          sawZoomFrame = text.includes('[ZOOM_FRAME')
          onDelta('@recap\n1. [ok] zoomed center\n@act\nclick 500,500 # click save\ndone\n')
        } else {
          sawVerifyPrompt = text.includes('[VERIFY_DONE:')
          onDelta('@recap\n2. [ok] verified saved\n@act\ndone\n')
        }
        turn++
        return {}
      },
    },
    trace,
  )
  assert.equal(result, 'done')
  assert.equal(turn, 3)
  assert.equal(sawZoomFrame, true)
  assert.equal(sawVerifyPrompt, true)
  assert.deepEqual(recordedFacts, ['- target=save_button'])
  assert.equal(env.actions.length, 1)
})

test('mode1 supports zoom and verify-before-done interception', async () => {
  const env = new MockDesktopEnv()
  let turn = 0
  let sawZoom = false
  let sawVerify = false
  const call = (name: string, args: string) => ({
    id: name + turn + args,
    type: 'function' as const,
    function: { name, arguments: args },
  })
  const result = await mode1(
    'Click and finish',
    env,
    {
      async chat(messages) {
        const serialized = JSON.stringify(messages)
        if (turn === 0) {
          turn++
          return { tool_calls: [call('zoom', '{"x":400,"y":300,"radius":100}')] }
        }
        if (turn === 1) {
          sawZoom = serialized.includes('[ZOOM_FRAME')
          turn++
          return { tool_calls: [call('click', '{"x":400,"y":300}'), call('finish', '{}')] }
        }
        sawVerify = serialized.includes('[VERIFY_DONE:')
        turn++
        return { tool_calls: [call('finish', '{}')] }
      },
    },
    new Trace(),
  )
  assert.equal(result, 'done')
  assert.equal(turn, 3)
  assert.equal(sawZoom, true)
  assert.equal(sawVerify, true)
  assert.equal(env.actions.length, 1)
})

test('mode2 inspect returns text-only output without duplicate image and recovers from policy flag', async () => {
  const env = new MockDesktopEnv()
  let calls = 0
  let sawTextOnlyInspect = false
  let sawSanitizedRetry = false
  const res = await mode2(
    'Check Desktop files',
    env,
    {
      async chatStream(messages, { onDelta }) {
        calls++
        if (calls === 1) {
          onDelta('@recap\n0. start\n@act\ninspect "ls ~/Desktop"\n@plan\n- verify_next: read output\nsync\n')
        } else if (calls === 2) {
          const last = messages[messages.length - 1]
          sawTextOnlyInspect =
            typeof last.content === 'string' &&
            last.content.includes('[INSPECT_RESULT') &&
            last.content.includes('mock_inspect: ls ~/Desktop')
          onDelta(' ')
          throw Error('Invalid prompt: your prompt was flagged as potentially violating our usage policy')
        } else {
          const serialized = JSON.stringify(messages)
          sawSanitizedRetry = serialized.includes('[INSPECT_OUTPUT omitted after upstream safety filter')
          onDelta('@recap\n1. [ok] recovered\n@act\ndone\n')
        }
        return {}
      },
    },
    new Trace(),
  )
  assert.equal(res, 'done')
  assert.equal(sawTextOnlyInspect, true)
  assert.equal(sawSanitizedRetry, true)
  assert.equal(calls, 3)
})

test('LoopGuard flags zero-diff stuck streaks and repeated click loops', () => {
  const guard = new LoopGuard()
  assert.equal(guard.recordTurn([{ op: 'click', x: 300, y: 200 }]), true)
  assert.deepEqual(guard.check(false, true), {})
  assert.equal(guard.recordTurn([{ op: 'click', x: 304, y: 198 }]), true)
  const second = guard.check(false, true)
  assert.match(second.stuck ?? '', /STUCK_WARN/)
  assert.equal(second.loop, undefined)
  assert.equal(guard.recordTurn([{ op: 'click', x: 302, y: 201 }]), true)
  const third = guard.check(false, true)
  assert.match(third.stuck ?? '', /STUCK_WARN/)
  assert.match(third.loop ?? '', /LOOP_DETECTED/)
})

test('mergeFacts preserves earlier facts, updates matching keys in place, and deduplicates', () => {
  const step1 = mergeFacts([], [
    '- Earned credits: 198',
    '- Remaining English: CAES9542 (6 credits)',
    '- Grand Total: 50050.13',
  ])
  const step2 = mergeFacts(step1, [
    '- PSYC1001 1A conflicts with CAES9542',
    '- Grand Total: 50062.93',
    '- Earned credits: 198',
    '- none',
  ])
  assert.deepEqual(step2, [
    '- Earned credits: 198',
    '- Remaining English: CAES9542 (6 credits)',
    '- Grand Total: 50062.93',
    '- PSYC1001 1A conflicts with CAES9542',
  ])
})
