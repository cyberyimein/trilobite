import test from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import { OpenRouter, appendFrame, type Message } from '../src/llm.ts'
import { OSWorldEnv } from '../src/env.ts'
import { config } from '../src/config.ts'

test('SSE decodes split UTF-8 and extracts usage', async (t) => {
  const data = Buffer.from(
    'data: {"choices":[{"delta":{"content":"你好"}}]}\r\n\ndata: {"usage":{"cost":0.25}}\n\ndata: [DONE]\n',
  )
  t.mock.method(
    globalThis,
    'fetch',
    async () =>
      new Response(
        new ReadableStream({
          start(c) {
            for (const byte of data) c.enqueue(Uint8Array.of(byte))
            c.close()
          },
        }),
      ),
  )
  let output = ''
  const result = await new OpenRouter().chatStream([], {
    signal: AbortSignal.timeout(1000),
    onDelta: (text) => (output += text),
  })
  assert.equal(output, '你好')
  assert.equal(result.usage?.cost, 0.25)
  assert.ok(result.totalMs! >= result.ttftMs!)
})
test('OSWorld scales pixels, overlays cursor and preserves text history', async (t) => {
  const png = await sharp({ create: { width: 2560, height: 1440, channels: 3, background: 'black' } })
    .png()
    .toBuffer()
  let code = ''
  t.mock.method(globalThis, 'fetch', async (url: string, options: RequestInit) => {
    if (url.endsWith('/screenshot')) return new Response(new Uint8Array(png))
    if (url.endsWith('/cursor_position')) return Response.json({ x: 1280, y: 720 })
    code = JSON.parse(String(options.body)).command[2]
    return Response.json({ returncode: 0 })
  })
  const env = new OSWorldEnv()
  const frame = await env.captureScreenshot()
  assert.equal(frame.cursor, '500,500')
  const { data, info } = await sharp(frame.jpeg).raw().toBuffer({ resolveWithObject: true })
  assert.equal(info.width, Math.min(2560, config.width))
  const center = (Math.floor(info.height / 2) * info.width + Math.floor(info.width / 2)) * 3
  assert.ok(data[center] > data[center + 1] + 80)
  await env.executeAction({ op: 'move', x: 500, y: 1000 })
  assert.match(code, /moveTo\(1280,1439\)/)
  await env.executeAction({ op: 'move', x: 0, y: 0 })
  assert.match(code, /p\.FAILSAFE=False;p\.moveTo\(0,0\)/)
  await env.executeAction({ op: 'click', button: 'right', x: 500, y: 320 })
  assert.match(code, /p\.FAILSAFE=False;p\.click\(1280,461,button="right"\)/)
  const messages: Message[] = []
  for (let i = 0; i <= config.history; i++) appendFrame(messages, frame, 'frame ' + i)
  assert.match(JSON.stringify(messages[0]), /frame 0.*image omitted/)
  assert.equal(JSON.stringify(messages).split('base64,').length - 1, config.history)
})

test('only missing or unsupported evaluation falls back to host scoring', async (t) => {
  let status = 404
  t.mock.method(globalThis, 'fetch', async () =>
    status === 200 ? Response.json({ score: 1 }) : new Response('unavailable', { status }),
  )
  const env = new OSWorldEnv()
  for (status of [404, 405]) {
    assert.deepEqual(await env.evaluate(), { score: null, note: 'external evaluator required' })
  }
  status = 500
  await assert.rejects(env.evaluate(), /evaluate 500/)
  status = 200
  assert.deepEqual(await env.evaluate(), { score: 1 })
})
