import test from 'node:test'
import assert from 'node:assert/strict'
import { appendFileSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { DashboardServer, getRunDetail, isRobotRun, isValidRunId, listRuns } from '../dashboard/server/index.ts'

function makeRunDir(root: string, id: string, lines: (object | string)[], frames: Record<number, Buffer> = {}) {
  const dir = join(root, id)
  mkdirSync(join(dir, 'frames'), { recursive: true })
  const content = lines.map((l) => (typeof l === 'string' ? l : JSON.stringify(l))).join('\n') + '\n'
  writeFileSync(join(dir, 'trace.jsonl'), content, 'utf8')
  for (const [n, buf] of Object.entries(frames)) {
    writeFileSync(join(dir, 'frames', `${n}.jpg`), buf)
  }
}

test('listRuns and getRunDetail filter to robot (rua) runs and parse completed, error, in-progress, and fallback runs', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-dash-'))
  try {
    // Completed RUA run
    makeRunDir(
      root,
      '2026-12-18T01-00-00.000Z_rua_Pick_cube',
      [
        { t: 1, event: 'start', mode: 'rua', task: 'Pick cube' },
        { t: 10, event: 'frame', id: 1, text: '[FRAME #1]' },
        { t: 12, event: 'inference_start', layer: 'brain', spanId: 'brain-1' },
        { t: 112, event: 'usage', layer: 'brain', spanId: 'brain-1', usage: { prompt_tokens: 120, completion_tokens: 30, cost: 0.002 } },
        { t: 115, event: 'inference_end', layer: 'brain', spanId: 'brain-1' },
        {
          t: 200,
          event: 'summary',
          mode: 'rua',
          task: 'Pick cube',
          evaluation: { score: 1 },
          wallMs: 200,
          frames: 1,
          promptTokens: 120,
          completionTokens: 30,
          usd: 0.002,
        },
      ],
      { 1: Buffer.from([0xff, 0xd8, 0xff, 0xd9]) },
    )

    // In-progress RUA run (no summary event, partial trailing line)
    makeRunDir(root, '2026-12-18T02-00-00.000Z_rua_Stack_cube', [
      { t: 0, event: 'start', mode: 'rua', task: 'Stack cube' },
      { t: 10, event: 'frame', id: 1, text: '[FRAME #1]' },
      { t: 20, event: 'inference_start', layer: 'cerebellum', spanId: 'cerebellum-1' },
      { t: 100, event: 'usage', layer: 'cerebellum', spanId: 'cerebellum-1', usage: { prompt_tokens: 200, completion_tokens: 50, cost: 0.003 } },
      { t: 120, event: 'inference_end', layer: 'cerebellum', spanId: 'cerebellum-1' },
      { t: 160, event: 'frame', id: 2, text: '[FRAME #2]' },
      '{"t":170,"event":"truncated_partial_line',
    ])

    // Error RUA run recognized via runId fallback (no mode field in trace)
    makeRunDir(root, '2026-12-18T00-30-00.000Z_rua_Fallback_task', [
      { t: 50, event: 'error', task: 'Fallback task', error: 'timeout', wallMs: 50 },
    ])

    // Legacy desktop runs & unknown runs MUST be skipped
    makeRunDir(root, '2026-12-18T03-00-00.000Z_mode1_Desktop_task', [
      { t: 1, event: 'start', mode: 'mode1', task: 'Desktop task' },
      { t: 50, event: 'summary', mode: 'mode1', task: 'Desktop task', wallMs: 50 },
    ])
    makeRunDir(root, '2026-12-18T03-30-00.000Z_mode2_Desktop_task', [
      { t: 1, event: 'start', mode: 'mode2', task: 'Desktop task 2' },
    ])
    makeRunDir(root, '2026-12-18T04-00-00.000Z_unknown_Mystery', [
      { t: 1, event: 'custom_only', detail: 'no mode field and non-rua id' },
    ])

    const runs = await listRuns(root)
    assert.equal(runs.length, 3)
    assert.equal(runs[0].id, '2026-12-18T02-00-00.000Z_rua_Stack_cube')
    assert.equal(runs[1].id, '2026-12-18T01-00-00.000Z_rua_Pick_cube')
    assert.equal(runs[2].id, '2026-12-18T00-30-00.000Z_rua_Fallback_task')

    assert.equal(runs[0].status, 'running')
    assert.equal(runs[0].wallMs, 160)
    assert.equal(runs[0].frames, 2)
    assert.equal(runs[1].status, 'done')
    assert.equal(runs[1].score, 1)
    assert.equal(runs[2].status, 'error')

    // Non-robot runs return null from getRunDetail
    assert.equal(await getRunDetail(root, '2026-12-18T03-00-00.000Z_mode1_Desktop_task'), null)
    assert.equal(await getRunDetail(root, '2026-12-18T03-30-00.000Z_mode2_Desktop_task'), null)
    assert.equal(await getRunDetail(root, '2026-12-18T04-00-00.000Z_unknown_Mystery'), null)

    // Explicit mode takes precedence over runId
    assert.equal(isRobotRun('2026-12-18T01-00-00.000Z_rua_Fake', [{ t: 0, event: 'start', mode: 'mode1' }]), false)
    assert.equal(isRobotRun('custom-id', [{ t: 0, event: 'start', mode: 'rua' }]), true)
    assert.equal(isRobotRun('unknown-id', [{ t: 0, event: 'ping' }]), false)

    // Detail + frames for RUA run
    const detail = await getRunDetail(root, runs[0].id)
    assert.ok(detail)
    assert.equal(detail.frames.length, 2)
    assert.equal(detail.frames[0].url, `/api/runs/${encodeURIComponent(runs[0].id)}/frames/1`)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('path traversal run IDs are strictly rejected', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-trav-'))
  try {
    for (const bad of ['', '.', '..', '../secret', 'a/b', 'a\\b', 'foo..bar', 'abc\0def']) {
      assert.equal(isValidRunId(bad), false, `expected invalid: ${JSON.stringify(bad)}`)
      await assert.rejects(() => getRunDetail(root, bad), /Invalid run id/)
    }
    assert.equal(isValidRunId('2026-12-18T02-00-00.000Z_rua_Task'), true)
    assert.equal(await getRunDetail(root, '2026-12-18T02-00-00.000Z_rua_Missing'), null)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('DashboardServer HTTP routes, robot-only filtering, error handling, and read-only SSE notifications', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-http-'))
  const runId = '2026-12-18T03-00-00.000Z_rua_Test_HTTP'
  const desktopRunId = '2026-12-18T03-10-00.000Z_mode1_Ignored_Desktop'
  const fakeJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0xff, 0xd9])
  makeRunDir(
    root,
    runId,
    [
      { t: 0, event: 'start', mode: 'rua', task: 'Test HTTP' },
      { t: 15, event: 'frame', id: 1, text: '[FRAME #1]' },
      { t: 30, event: 'summary', mode: 'rua', task: 'Test HTTP', wallMs: 30, frames: 1, evaluation: { score: 1 } },
    ],
    { 1: fakeJpeg },
  )
  makeRunDir(
    root,
    desktopRunId,
    [{ t: 0, event: 'start', mode: 'mode1', task: 'Ignored Desktop' }],
    { 1: fakeJpeg },
  )

  const server = new DashboardServer({ port: 0, runsDir: root, heartbeatMs: 60000, watchDebounceMs: 30, resyncIntervalMs: 5000 })
  const { url, port } = await server.start()
  assert.ok(port > 0)

  try {
    // GET / and /favicon.svg
    const htmlRes = await fetch(url + '/')
    assert.equal(htmlRes.status, 200)
    assert.match(htmlRes.headers.get('content-type') ?? '', /text\/html/)
    const html = await htmlRes.text()
    assert.match(html, /RUA/)
    assert.match(html, /Telemetry Console/)

    const iconRes = await fetch(url + '/favicon.svg')
    assert.equal(iconRes.status, 200)
    assert.match(iconRes.headers.get('content-type') ?? '', /image\/svg\+xml/)

    // GET /web/* static assets (CSS + ES modules) and strict traversal rejection
    const cssRes = await fetch(url + '/web/styles.css')
    assert.equal(cssRes.status, 200)
    assert.match(cssRes.headers.get('content-type') ?? '', /text\/css/)
    const cssText = await cssRes.text()
    assert.doesNotMatch(cssText, /--mode1|--mode2|\.pill\.mode1|\.pill\.mode2/)

    for (const mod of ['app.js', 'api.js', 'timeline.js', 'sensors.js', 'playback.js']) {
      const jsRes = await fetch(`${url}/web/${mod}`)
      assert.equal(jsRes.status, 200, `expected 200 for /web/${mod}`)
      assert.match(jsRes.headers.get('content-type') ?? '', /javascript/)
    }
    assert.equal((await fetch(url + '/web/..%2Fserver%2Fserver.ts')).status, 400)
    assert.equal((await fetch(url + '/web/missing.js')).status, 404)

    // GET /api/runs lists only RUA run
    const runsRes = await fetch(url + '/api/runs')
    assert.equal(runsRes.status, 200)
    const runs = (await runsRes.json()) as { id: string }[]
    assert.equal(runs.length, 1)
    assert.equal(runs[0].id, runId)

    // GET /api/runs/:id returns 200 for RUA, 404 for desktop run
    const detailRes = await fetch(`${url}/api/runs/${encodeURIComponent(runId)}`)
    assert.equal(detailRes.status, 200)
    const detail = (await detailRes.json()) as { meta: { id: string; score: number }; frames: unknown[] }
    assert.equal(detail.meta.id, runId)
    assert.equal(detail.meta.score, 1)
    assert.equal(detail.frames.length, 1)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(desktopRunId)}`)).status, 404)

    // GET /api/runs/:id/frames/:n returns 200 for RUA, 404 for desktop run
    const frameRes = await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/1`)
    assert.equal(frameRes.status, 200)
    assert.equal(frameRes.headers.get('content-type'), 'image/jpeg')
    assert.deepEqual(Buffer.from(await frameRes.arrayBuffer()), fakeJpeg)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(desktopRunId)}/frames/1`)).status, 404)

    // 400, 404, 405 cases (strictly read-only)
    assert.equal((await fetch(`${url}/api/runs/..%2Fsecret`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/does-not-exist`)).status, 404)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/0`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/abc`)).status, 400)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}/frames/99`)).status, 404)
    assert.equal((await fetch(`${url}/api/runs`, { method: 'POST' })).status, 405)
    assert.equal((await fetch(`${url}/api/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' })).status, 405)

    // SSE /api/events receives coalesced runs_changed notification when trace file updates
    const ac = new AbortController()
    const sseRes = await fetch(url + '/api/events', { signal: ac.signal })
    assert.equal(sseRes.status, 200)
    assert.match(sseRes.headers.get('content-type') ?? '', /text\/event-stream/)
    const reader = sseRes.body!.getReader()
    const decoder = new TextDecoder()

    const firstChunk = await reader.read()
    assert.match(decoder.decode(firstChunk.value), /: connected/)

    appendFileSync(join(root, runId, 'trace.jsonl'), JSON.stringify({ t: 40, event: 'ping' }) + '\n')

    const secondChunk = await reader.read()
    const payload = decoder.decode(secondChunk.value)
    assert.match(payload, /^data: /)
    const parsed = JSON.parse(payload.replace(/^data: /, '').trim()) as { type: string; runIds: string[] }
    assert.equal(parsed.type, 'runs_changed')
    assert.ok(Array.isArray(parsed.runIds) && parsed.runIds.length >= 1)

    ac.abort()
    await reader.cancel().catch(() => {})
  } finally {
    await server.close()
    rmSync(root, { recursive: true, force: true })
  }
})

test('EB console indexes single and paired runs, tails receipts and closes on robot_outcome', async () => {
  const root = mkdtempSync(join(tmpdir(), 'dashboard-eb-'))
  const id = '2026-12-29T01-00-00.000Z_eb-e_base_36'
  const { RunIndex } = await import('../dashboard/server/run-index.ts')
  const index = new RunIndex({ runsDir: root })
  makeRunDir(root, id, [
    { t: 0, event: 'start', mode: 'eb-e', task: 'base:36' },
    { t: 1, event: 'frame', id: 1 },
    { t: 2, event: 'cerebellum_output', output: 'eb_act 1 2 3 0 60 60 1' },
    { t: 3, event: 'frame', id: 2 },
    { t: 4, event: 'robot_action', id: 1, op: 'eb_act', status: 'FAILED' },
  ], { 2: Buffer.from('front') })
  for (const mode of ['eb', 'eb-c', 'eb-d', 'eb-e']) {
    assert.equal(isRobotRun('custom', [{ t: 0, event: 'start', mode }]), true)
  }
  assert.equal(isRobotRun(id, []), true)
  assert.equal(isRobotRun(id, [{ t: 0, event: 'start', mode: 'eb-unknown' }]), false)
  const [live] = await index.listRuns()
  assert.equal(live.status, 'running')
  assert.equal(live.eb?.actions, 1)
  assert.equal(live.eb?.failed, 1)
  assert.equal((await index.readFrame(id, '2'))?.toString(), 'front')
  appendFileSync(join(root, id, 'trace.jsonl'), [
    { t: 5, event: 'robot_action', id: 2, op: 'eb_act', status: 'COMPLETED' },
    { t: 6, event: 'robot_outcome', success: true, terminationReason: 'task_success' },
    { t: 7, event: 'robot_summary', summary: {} },
  ].map(e => JSON.stringify(e) + '\n').join(''))
  const [done] = await index.listRuns()
  assert.equal(done.status, 'done')
  assert.equal(done.score, 1)
  assert.equal(done.eb?.actions, 2)
  assert.equal(done.eb?.reason, 'task_success')
  const detail = await index.getRunDetail(id)
  assert.deepEqual(detail?.meta, done)
  assert.equal(detail?.frames.length, 2)
  assert.equal(detail?.events.filter(e => e.event === 'robot_action').length, 2)
  makeRunDir(root, 'single', [
    { t: 0, event: 'start', mode: 'eb', task: 'base:0' },
    { t: 1, event: 'robot_outcome', success: false, terminationReason: 'max_steps_reached' },
    { t: 2, event: 'summary', ebGroup: 'D', task: 'Pick the cube', evaluation: { score: 0 } },
  ])
  const single = await getRunDetail(root, 'single')
  assert.equal(single?.meta.task, 'Pick the cube')
  assert.equal(single?.meta.score, 0)
  assert.equal(single?.meta.eb?.group, 'D')
})
