import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DashboardServer, getRunDetail, isValidRunId, listRuns } from '../src/dashboard.ts'
import { Trace } from '../src/trace.ts'

function makeRunDir(root: string, id: string, lines: (object | string)[], frames: Record<number, Buffer> = {}) {
  const dir = join(root, id)
  mkdirSync(join(dir, 'frames'), { recursive: true })
  const content = lines.map((l) => (typeof l === 'string' ? l : JSON.stringify(l))).join('\n') + '\n'
  writeFileSync(join(dir, 'trace.jsonl'), content, 'utf8')
  for (const [n, buf] of Object.entries(frames)) {
    writeFileSync(join(dir, 'frames', `${n}.jpg`), buf)
  }
}

test('listRuns and getRunDetail parse completed, error, and in-progress runs with spans', () => {
  const root = mkdtempSync(join(tmpdir(), 'blobfish-dash-'))
  try {
    // Completed mode1 run
    makeRunDir(
      root,
      '2026-12-18T01-00-00.000Z_mode1_Open_calc',
      [
        { t: 1, event: 'start', mode: 'mode1', task: 'Open calc' },
        { t: 10, event: 'frame', id: 1, text: '[FRAME #1 cursor=100,100]' },
        { t: 12, event: 'inference_start' },
        { t: 112, event: 'usage', usage: { prompt_tokens: 120, completion_tokens: 30, cost: 0.002 } },
        { t: 115, event: 'inference_end' },
        { t: 120, event: 'validation', ok: true, detail: { op: 'move' } },
        { t: 125, event: 'action_start', action: { op: 'move', x: 200, y: 200 } },
        { t: 175, event: 'action_end', action: { op: 'move', x: 200, y: 200 } },
        {
          t: 200,
          event: 'summary',
          mode: 'mode1',
          task: 'Open calc',
          result: 'done',
          evaluation: { score: 1 },
          wallMs: 200,
          ttfaMs: 115,
          overlapRatio: 0,
          validActionRate: 1,
          frames: 1,
          promptTokens: 120,
          completionTokens: 30,
          usd: 0.002,
        },
      ],
      { 1: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) },
    )

    // In-progress mode2 run (no summary event, partial trailing line, overlapping spans + preempt)
    makeRunDir(root, '2026-12-18T02-00-00.000Z_mode2_Open_calc', [
      { t: 0, event: 'start', mode: 'mode2', task: 'Open calc' },
      { t: 10, event: 'frame', id: 1, text: '[FRAME #1 t=0.0s diff=0.0% cursor=500,500]' },
      { t: 20, event: 'inference_start' },
      { t: 30, event: 'validation', ok: true, detail: { op: 'move', x: 250, y: 300 } },
      { t: 35, event: 'validation', ok: false, detail: 'bad syntax' },
      { t: 40, event: 'action_start', action: { op: 'move', x: 250, y: 300 } },
      { t: 80, event: 'action_end', action: { op: 'move', x: 250, y: 300 } },
      { t: 90, event: 'preempt', ratio: 0.25 },
      { t: 100, event: 'usage', usage: { prompt_tokens: 200, completion_tokens: 50, cost: 0.003 } },
      { t: 120, event: 'inference_end' },
      { t: 140, event: 'inference_start' },
      { t: 160, event: 'frame', id: 2, text: '[FRAME #2 t=0.2s diff=25.0% cursor=250,300]' },
      '{"t":170,"event":"truncated_partial_line',
    ])

    // Error run
    makeRunDir(root, '2026-12-18T00-30-00.000Z_mode1_Fail_task', [
      { t: 1, event: 'start', mode: 'mode1', task: 'Fail task' },
      { t: 50, event: 'error', mode: 'mode1', task: 'Fail task', error: 'timeout', wallMs: 50 },
    ])

    const runs = listRuns(root)
    assert.equal(runs.length, 3)
    // Sorted newest-first
    assert.equal(runs[0].id, '2026-12-18T02-00-00.000Z_mode2_Open_calc')
    assert.equal(runs[1].id, '2026-12-18T01-00-00.000Z_mode1_Open_calc')
    assert.equal(runs[2].id, '2026-12-18T00-30-00.000Z_mode1_Fail_task')

    // In-progress metrics computed from raw events
    const running = runs[0]
    assert.equal(running.status, 'running')
    assert.equal(running.wallMs, 160)
    assert.equal(running.ttfaMs, 30) // action_start(40) - firstFrame(10)
    assert.equal(running.overlapRatio, 1) // execution [40,80] fully inside inference [20,120]
    assert.equal(running.validActionRate, 0.5) // 1 valid, 1 invalid
    assert.equal(running.frames, 2)
    assert.equal(running.promptTokens, 200)
    assert.equal(running.completionTokens, 50)
    assert.equal(running.usd, 0.003)
    assert.equal(running.score, null)

    // Completed run
    assert.equal(runs[1].status, 'done')
    assert.equal(runs[1].score, 1)

    // Error run
    assert.equal(runs[2].status, 'error')

    // Detail + spans
    const detail = getRunDetail(root, running.id)
    assert.ok(detail)
    assert.deepEqual(detail.spans.inferenceSpans, [
      [20, 120],
      [140, 160],
    ])
    assert.deepEqual(detail.spans.executionSpans, [[40, 80]])
    assert.deepEqual(detail.spans.frameMarkers, [
      { t: 10, id: 1 },
      { t: 160, id: 2 },
    ])
    assert.deepEqual(detail.spans.preemptMarkers, [{ t: 90, ratio: 0.25 }])
    assert.equal(detail.frames.length, 2)
    assert.equal(detail.frames[0].url, `/api/runs/${encodeURIComponent(running.id)}/frames/1`)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('path traversal run IDs are strictly rejected', () => {
  const root = mkdtempSync(join(tmpdir(), 'blobfish-trav-'))
  try {
    for (const bad of ['', '.', '..', '../secret', 'a/b', 'a\\b', 'foo..bar', 'abc\0def']) {
      assert.equal(isValidRunId(bad), false, `expected invalid: ${JSON.stringify(bad)}`)
      assert.throws(() => getRunDetail(root, bad), /Invalid run id/)
    }
    assert.equal(isValidRunId('2026-12-18T02-00-00.000Z_mode2_Task'), true)
    assert.equal(getRunDetail(root, '2026-12-18T02-00-00.000Z_mode2_Missing'), null)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('DashboardServer HTTP routes, error handling, and live SSE with Trace', async () => {
  const root = mkdtempSync(join(tmpdir(), 'blobfish-http-'))
  const runId = '2026-12-18T03-00-00.000Z_mode1_Test_HTTP'
  const fakeJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9])
  makeRunDir(
    root,
    runId,
    [
      { t: 0, event: 'start', mode: 'mode1', task: 'Test HTTP' },
      { t: 15, event: 'frame', id: 1, text: '[FRAME #1 cursor=10,20]' },
      { t: 30, event: 'summary', mode: 'mode1', task: 'Test HTTP', wallMs: 30, frames: 1, evaluation: { score: 1 } },
    ],
    { 1: fakeJpeg },
  )

  const server = new DashboardServer({ port: 0, runsDir: root, heartbeatMs: 60000 })
  const { url, port } = await server.start()
  assert.ok(port > 0)

  try {
    // GET /
    const htmlRes = await fetch(url + '/')
    assert.equal(htmlRes.status, 200)
    assert.match(htmlRes.headers.get('content-type') ?? '', /text\/html/)
    const html = await htmlRes.text()
    assert.match(html, /blobfish/)
    assert.match(html, /Telemetry Console/)
    assert.doesNotMatch(html, /view-compare|Compare \(Mode 1 vs Mode 2\)/)

    const iconRes = await fetch(url + '/blobfish-icon.png')
    assert.equal(iconRes.status, 200)
    assert.equal(iconRes.headers.get('content-type'), 'image/png')
    const icon = Buffer.from(await iconRes.arrayBuffer())
    assert.equal(icon.subarray(0, 8).toString('hex'), '89504e470d0a1a0a')

    // GET /api/runs
    const runsRes = await fetch(url + '/api/runs')
    assert.equal(runsRes.status, 200)
    const runs = (await runsRes.json()) as { id: string }[]
    assert.equal(runs.length, 1)
    assert.equal(runs[0].id, runId)

    // GET /api/runs/:id
    const detailRes = await fetch(`${url}/api/runs/${encodeURIComponent(runId)}`)
    assert.equal(detailRes.status, 200)
    const detail = (await detailRes.json()) as { meta: { id: string; score: number }; frames: unknown[] }
    assert.equal(detail.meta.id, runId)
    assert.equal(detail.meta.score, 1)
    assert.equal(detail.frames.length, 1)

    // GET /api/runs/:id/frames/:n
    const frameRes = await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/1`)
    assert.equal(frameRes.status, 200)
    assert.equal(frameRes.headers.get('content-type'), 'image/jpeg')
    assert.equal(frameRes.headers.get('cache-control'), 'public, max-age=60')
    const buf = Buffer.from(await frameRes.arrayBuffer())
    assert.deepEqual(buf, fakeJpeg)

    // 400 and 404 cases
    assert.equal((await fetch(`${url}/api/runs/..%2Fsecret`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/does-not-exist`)).status, 404)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/0`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/abc`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/99`)).status, 404)
    assert.equal((await fetch(`${url}/api/runs`, { method: 'POST' })).status, 405)

    // SSE /api/live receiving live Trace events
    const ac = new AbortController()
    const sseRes = await fetch(url + '/api/live', { signal: ac.signal })
    assert.equal(sseRes.status, 200)
    assert.match(sseRes.headers.get('content-type') ?? '', /text\/event-stream/)
    const reader = sseRes.body!.getReader()
    const decoder = new TextDecoder()

    // Read initial ": connected\n\n" comment
    const firstChunk = await reader.read()
    assert.match(decoder.decode(firstChunk.value), /: connected/)

    // Wire Trace onEvent -> server.publish
    const trace = new Trace(undefined, '', (record) => server.publish(record))
    trace.event('custom_ping', { hello: 'world' })

    const secondChunk = await reader.read()
    const payload = decoder.decode(secondChunk.value)
    assert.match(payload, /^data: /)
    const parsed = JSON.parse(payload.replace(/^data: /, '').trim())
    assert.equal(parsed.event, 'custom_ping')
    assert.equal(parsed.hello, 'world')
    assert.equal(typeof parsed.t, 'number')

    ac.abort()
    await reader.cancel().catch(() => {})
  } finally {
    await server.close()
    rmSync(root, { recursive: true, force: true })
  }
})
