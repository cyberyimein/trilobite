import test from 'node:test'
import assert from 'node:assert/strict'
import { MockDesktopEnv } from '../src/env.ts'
import { mode1 } from '../src/mode1-agent.ts'
import { mode2 } from '../src/mode2-agent.ts'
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
