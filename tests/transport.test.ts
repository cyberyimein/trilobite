import test from 'node:test'
import assert from 'node:assert/strict'
import { OpenRouter, compactEpochMessages, pruneOldImages, stripRecapSection, type Message } from '../src/models/llm.ts'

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

test('epoch compaction deduplicates recaps, prunes old images, and caps frames', () => {
  const cleaned = stripRecapSection('@recap\n1. old\n@act\nclick 1,2\n@plan\n- next\nsync')
  assert.equal(cleaned, '@act\nclick 1,2\n@plan\n- next\nsync')

  const imgUrl = 'data:image/jpeg;base64,' + Buffer.from('abc').toString('base64')
  const messages: Message[] = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: 'task' },
  ]
  for (let i = 1; i <= 5; i++) {
    messages.push({
      role: 'user',
      content: [
        { type: 'text', text: '[FRAME #' + i + ']' },
        { type: 'image_url', image_url: { url: imgUrl } },
      ],
    })
    messages.push({ role: 'assistant', content: '@recap\nstep ' + i + '\n@act\nmove_delta 1 0 0' })
  }
  compactEpochMessages(messages, 'Recent trajectory:\nstep 5', 2)
  assert.equal(messages[0].role, 'system')
  assert.equal(messages[1].content, 'task')
  assert.match(String(messages[2].content), /\[EPISODE_MEMORY\]/)
  const serialized = JSON.stringify(messages)
  assert.doesNotMatch(serialized, /\[FRAME #1\]/)
  assert.match(serialized, /\[FRAME #4\]/)
  assert.match(serialized, /\[FRAME #5\]/)
  assert.doesNotMatch(String(messages[4].content), /@recap/)
  assert.match(String(messages[6].content), /@recap/)

  pruneOldImages(messages, 1)
  assert.match(JSON.stringify(messages[3]), /image omitted/)
  assert.equal(JSON.stringify(messages).split('base64,').length - 1, 1)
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
