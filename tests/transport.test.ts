import test from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import { OpenRouter, appendFrame, compactEpochMessages, stripRecapSection, type Message } from '../src/llm.ts'
import { OSWorldEnv, renderZoomCrop } from '../src/env.ts'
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
  assert.equal(frame.cursor, '640,360')
  assert.equal(frame.width, 1280)
  assert.equal(frame.height, 720)
  const { data, info } = await sharp(frame.jpeg).raw().toBuffer({ resolveWithObject: true })
  assert.equal(info.width, Math.min(2560, config.width))
  const center = (Math.floor(info.height / 2) * info.width + Math.floor(info.width / 2)) * 3
  assert.ok(data[center] > data[center + 1] + 80)
  await env.executeAction({ op: 'move', x: 640, y: 720 })
  assert.match(code, /moveTo\(1280,1439\)/)
  await env.executeAction({ op: 'move', x: 0, y: 0 })
  assert.match(code, /p\.FAILSAFE=False;p\.moveTo\(0,0\)/)
  await env.executeAction({ op: 'click', button: 'right', x: 640, y: 230 })
  assert.match(code, /p\.FAILSAFE=False;p\.click\(1280,460,button="right"\)/)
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

test('OSWorld smart clipboard type, hotkey interval, win key mapping, batching, and zoom crop', async (t) => {
  const png = await sharp({ create: { width: 1920, height: 1080, channels: 3, background: '#112233' } })
    .png()
    .toBuffer()
  const scripts: string[] = []
  t.mock.method(globalThis, 'fetch', async (url: string, options: RequestInit) => {
    if (url.endsWith('/screenshot')) return new Response(new Uint8Array(png))
    if (url.endsWith('/cursor_position')) return Response.json({ x: 960, y: 540 })
    scripts.push(JSON.parse(String(options.body)).command[2])
    return Response.json({ returncode: 0 })
  })
  const env = new OSWorldEnv()
  const frame = await env.captureScreenshot()
  assert.ok(frame.raw)

  await env.executeAction({ op: 'type', text: 'hello' })
  assert.match(scripts.at(-1)!, /p\.write\("hello",interval=0\.01\)/)

  await env.executeAction({ op: 'type', text: '你好世界\nline2' })
  assert.match(
    scripts.at(-1)!,
    /xclip.*clipboard[\s\S]*stdout=subprocess\.DEVNULL,stderr=subprocess\.DEVNULL,timeout=3[\s\S]*p\.hotkey\(\*\["ctrl","v"\],interval=0\.05\)/,
  )

  await env.executeAction({ op: 'paste_terminal', text: 'ls -la' })
  assert.match(scripts.at(-1)!, /p\.hotkey\(\*\["ctrl","shift","v"\],interval=0\.05\)/)

  await env.executeAction({ op: 'hotkey', keys: ['win', 'd'] })
  assert.match(scripts.at(-1)!, /p\.hotkey\(\*\["winleft","d"\],interval=0\.05\)/)

  await env.executeBatch([
    { op: 'click', x: 640, y: 360 },
    { op: 'hotkey', keys: ['ctrl', 's'] },
  ])
  assert.match(scripts.at(-1)!, /p\.click\(960,540\)\ntime\.sleep\(0\.05\)\np\.hotkey\(\*\["ctrl","s"\],interval=0\.05\)/)

  const zoomed = await renderZoomCrop(frame, 640, 360, 100)
  assert.deepEqual(zoomed.box, { x0: 540, y0: 260, x1: 740, y1: 460 })
  const meta = await sharp(zoomed.frame.jpeg).metadata()
  assert.equal(meta.width, 640)

  t.mock.method(globalThis, 'fetch', async (_url: string, options: RequestInit) => {
    const body = JSON.parse(String(options.body))
    assert.deepEqual(body.command, ['bash', '-lc', 'echo hi'])
    return Response.json({ output: 'hi\n', returncode: 0 })
  })
  assert.equal(await env.inspect('echo hi'), 'hi')
})

test('epoch compaction deduplicates recaps and caps frames', () => {
  const cleaned = stripRecapSection('@recap\n1. old\n@act\nclick 1,2\n@plan\n- next\nsync')
  assert.equal(cleaned, '@act\nclick 1,2\n@plan\n- next\nsync')

  const fakeFrame = { jpeg: Buffer.from('abc'), cursor: '0,0', width: 1280, height: 720 }
  const messages: Message[] = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: 'task' },
  ]
  for (let i = 1; i <= 5; i++) {
    appendFrame(messages, fakeFrame, '[FRAME #' + i + ']', false)
    messages.push({ role: 'assistant', content: '@recap\nstep ' + i + '\n@act\nclick 1,1\nsync' })
  }
  compactEpochMessages(messages, 'Recent trajectory:\nstep 5', 2)
  assert.equal(messages[0].role, 'system')
  assert.equal(messages[1].content, 'task')
  assert.match(String(messages[2].content), /\[EPISODE_MEMORY\]/)
  const serialized = JSON.stringify(messages)
  assert.doesNotMatch(serialized, /\[FRAME #1\]/)
  assert.match(serialized, /\[FRAME #4\]/)
  assert.match(serialized, /\[FRAME #5\]/)
  // Older assistant message inside kept window had its duplicate @recap stripped
  assert.doesNotMatch(String(messages[4].content), /@recap/)
  // Latest assistant message keeps its @recap
  assert.match(String(messages[6].content), /@recap/)
})

test('OpenRouter retries transient 429 before succeeding', async (t) => {
  let calls = 0
  t.mock.method(globalThis, 'fetch', async () => {
    calls++
    if (calls === 1) return new Response('rate limited', { status: 429 })
    return Response.json({ choices: [{ message: { content: 'ok' } }] })
  })
  const res = await new OpenRouter().chat([], [], AbortSignal.timeout(3000))
  assert.equal(calls, 2)
  assert.equal(res.content, 'ok')
})
