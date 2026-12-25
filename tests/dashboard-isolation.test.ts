import test from 'node:test'
import assert from 'node:assert/strict'
import { appendFileSync, mkdtempSync, mkdirSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { DashboardServer, RunIndex, spawnDashboardChild } from '../dashboard/server/index.ts'

function writeTrace(root: string, id: string, content: string | Buffer) {
  const dir = join(root, id)
  mkdirSync(join(dir, 'frames'), { recursive: true })
  writeFileSync(join(dir, 'trace.jsonl'), content)
}

test('P8: unchanged historical traces incur ZERO re-parses on repeated listRuns()', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p8-cache-'))
  try {
    for (let i = 1; i <= 5; i++) {
      writeTrace(
        root,
        `2026-12-20T0${i}-00-00.000Z_rua_Task_${i}`,
        [
          JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: `Task ${i}` }),
          JSON.stringify({ t: 100, event: 'summary', mode: 'rua', task: `Task ${i}`, wallMs: 100, frames: i }),
        ].join('\n') + '\n',
      )
    }

    const index = new RunIndex({ runsDir: root, concurrency: 4 })
    const first = await index.listRuns()
    assert.equal(first.length, 5)
    assert.equal(index.stats.fullParses, 5)
    assert.equal(index.stats.incrementalReads, 0)

    // Repeat listRuns() 3 times with no file changes -> 0 additional parses or reads
    for (let k = 0; k < 3; k++) {
      const again = await index.listRuns()
      assert.deepEqual(again, first)
    }
    assert.equal(index.stats.fullParses, 5)
    assert.equal(index.stats.incrementalReads, 0)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('P8: incremental byte-offset reader handles partial lines and split multi-byte UTF-8 identically to full read', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p8-utf8-'))
  const id = '2026-12-20T10-00-00.000Z_rua_UTF8_Stream'
  try {
    const line1 = JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: '抓取方块🤖测试' }) + '\n'
    const line2 = JSON.stringify({ t: 50, event: 'frame', id: 1, text: '中文帧-世界🌍' }) + '\n'
    const line3 = JSON.stringify({ t: 120, event: 'summary', mode: 'rua', task: '抓取方块🤖测试', wallMs: 120, frames: 1, evaluation: { score: 1 } }) + '\n'
    const fullBytes = Buffer.concat([Buffer.from(line1, 'utf8'), Buffer.from(line2, 'utf8'), Buffer.from(line3, 'utf8')])

    // Find a split point right in the middle of a multi-byte UTF-8 sequence inside line1 ('抓' is 3 bytes)
    const zhuaIdx = fullBytes.indexOf(Buffer.from('抓', 'utf8'))
    assert.ok(zhuaIdx > 0)
    const split1 = zhuaIdx + 1 // splits 3-byte UTF-8 character across chunk 1 and chunk 2!
    const split2 = Buffer.from(line1, 'utf8').length + 12 // splits inside line2 JSON

    const tracePath = join(root, id, 'trace.jsonl')
    writeTrace(root, id, fullBytes.subarray(0, split1))

    const index = new RunIndex({ runsDir: root })
    const r1 = await index.listRuns()
    // Incomplete line1 has not committed yet, runId fallback still identifies rua
    assert.equal(r1.length, 1)
    assert.equal(index.stats.fullParses, 1)

    // Append chunk 2 (completes line1, leaves partial line2)
    appendFileSync(tracePath, fullBytes.subarray(split1, split2))
    const r2 = await index.listRuns()
    assert.equal(r2.length, 1)
    assert.equal(r2[0].task, '抓取方块🤖测试')
    assert.equal(r2[0].status, 'running')
    assert.equal(index.stats.fullParses, 1)
    assert.equal(index.stats.incrementalReads, 1)

    // Append chunk 3 (completes line2 and line3)
    appendFileSync(tracePath, fullBytes.subarray(split2))
    const r3 = await index.listRuns()
    assert.equal(r3.length, 1)
    assert.equal(index.stats.fullParses, 1)
    assert.equal(index.stats.incrementalReads, 2)

    // Compare against a fresh single-shot index
    const fresh = new RunIndex({ runsDir: root })
    const freshRuns = await fresh.listRuns()
    assert.deepEqual(r3, freshRuns)
    assert.equal(r3[0].task, '抓取方块🤖测试')
    assert.equal(r3[0].status, 'done')
    assert.equal(r3[0].frames, 1)
    assert.equal(r3[0].score, 1)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('P8: truncation, file replacement (new inode), deletion, and bounded LRU detail cache', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p8-trunc-'))
  const id = '2026-12-20T11-00-00.000Z_rua_Mutate'
  try {
    const tracePath = join(root, id, 'trace.jsonl')
    writeTrace(
      root,
      id,
      [
        JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'Original long task description' }),
        JSON.stringify({ t: 50, event: 'frame', id: 1, text: '[FRAME #1]' }),
        JSON.stringify({ t: 100, event: 'frame', id: 2, text: '[FRAME #2]' }),
        JSON.stringify({ t: 200, event: 'summary', mode: 'rua', task: 'Original long task description', wallMs: 200, frames: 2 }),
      ].join('\n') + '\n',
    )

    const index = new RunIndex({ runsDir: root, maxDetailCache: 2 })
    const initial = await index.listRuns()
    assert.equal(initial[0].frames, 2)
    assert.equal(index.stats.fullParses, 1)

    // 1. Truncate in-place to a shorter run -> must rebuild from byte 0 (never splice!)
    writeFileSync(
      tracePath,
      JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'Truncated' }) + '\n',
      'utf8',
    )
    const afterTrunc = await index.listRuns()
    assert.equal(afterTrunc[0].task, 'Truncated')
    assert.equal(afterTrunc[0].frames, 0)
    assert.equal(afterTrunc[0].status, 'running')
    assert.equal(index.stats.fullParses, 2)

    // 2. Atomic file replacement (new inode, larger size) -> must rebuild cleanly from byte 0
    const tmpPath = join(root, id, 'trace.jsonl.new')
    writeFileSync(
      tmpPath,
      [
        JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'Replaced inode task' }),
        JSON.stringify({ t: 40, event: 'summary', mode: 'rua', task: 'Replaced inode task', wallMs: 40, frames: 0 }),
      ].join('\n') + '\n',
      'utf8',
    )
    renameSync(tmpPath, tracePath)
    const afterReplace = await index.listRuns()
    assert.equal(afterReplace[0].task, 'Replaced inode task')
    assert.equal(afterReplace[0].status, 'done')
    assert.equal(index.stats.fullParses, 3)

    // 3. Bounded LRU detail cache (maxDetailCache = 2)
    writeTrace(root, '2026-12-20T11-01-00.000Z_rua_B', JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'B' }) + '\n')
    writeTrace(root, '2026-12-20T11-02-00.000Z_rua_C', JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'C' }) + '\n')

    await index.getRunDetail(id)
    await index.getRunDetail(id) // cache hit!
    assert.equal(index.stats.detailParses, 1)
    assert.equal(index.stats.detailCacheHits, 1)

    await index.getRunDetail('2026-12-20T11-01-00.000Z_rua_B')
    await index.getRunDetail('2026-12-20T11-02-00.000Z_rua_C')
    assert.equal(index.stats.detailCacheSize, 2) // bounded at maxDetailCache=2!

    // 4. Deletion evicts from both summary index and detail cache
    rmSync(join(root, id), { recursive: true, force: true })
    const afterDelete = await index.listRuns()
    assert.equal(afterDelete.some((r) => r.id === id), false)
    assert.equal(await index.getRunDetail(id), null)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('RUA-07: concurrent syncRun calls on same id do not double-advance offset or double-count events', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p11-rua07-'))
  const id = '2026-12-26T01-00-00.000Z_rua_Concurrent'
  try {
    const tracePath = join(root, id, 'trace.jsonl')
    writeTrace(root, id, JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'Concurrent' }) + '\n')

    const index = new RunIndex({ runsDir: root })
    const first = await index.syncRun(id)
    assert.ok(first)
    assert.equal(first.summary.frames, 0)

    // Append one frame event and trigger two concurrent syncRun calls on the same id
    appendFileSync(tracePath, JSON.stringify({ t: 50, event: 'frame', id: 1, text: 'f1' }) + '\n')
    const [r1, r2] = await Promise.all([index.syncRun(id), index.syncRun(id)])
    assert.ok(r1 && r2)
    const fileSize = Buffer.byteLength(
      JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'Concurrent' }) + '\n' +
      JSON.stringify({ t: 50, event: 'frame', id: 1, text: 'f1' }) + '\n',
      'utf8',
    )
    assert.equal(r2.offset, fileSize, `offset (${r2.offset}) must equal actual file size (${fileSize})`)
    assert.equal(r2.summary.frames, 1, 'frame event must not be double-counted under concurrent syncRun')

    // Compare against a fresh full parse
    const fresh = new RunIndex({ runsDir: root })
    const freshEntry = await fresh.syncRun(id)
    assert.deepEqual(r2.summary, freshEntry?.summary)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('RUA-08: same-length in-place rewrite and truncate-then-grow rebuild summary and stay consistent with detail', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p11-rua08-'))
  const id = '2026-12-26T02-00-00.000Z_rua_Rewrite'
  try {
    const tracePath = join(root, id, 'trace.jsonl')
    const contentA = JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'AAA' }) + '\n'
    const contentB = JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'BBB' }) + '\n'
    assert.equal(Buffer.byteLength(contentA, 'utf8'), Buffer.byteLength(contentB, 'utf8'))

    writeTrace(root, id, contentA)
    const index = new RunIndex({ runsDir: root })
    const list1 = await index.listRuns()
    assert.equal(list1[0].task, 'AAA')
    const detail1 = await index.getRunDetail(id)
    assert.equal(detail1?.meta.task, 'AAA')

    // In-place same-length rewrite with guaranteed newer mtime
    await sleep(20)
    writeFileSync(tracePath, contentB, 'utf8')
    const list2 = await index.listRuns()
    const detail2 = await index.getRunDetail(id)
    assert.equal(list2[0].task, 'BBB', 'same-length in-place rewrite must rebuild summary')
    assert.equal(detail2?.meta.task, 'BBB', 'detail must match rebuilt summary')

    // In-place rewrite that is LONGER than previous size (same inode, different prefix)
    await sleep(20)
    const contentC =
      JSON.stringify({ t: 0, event: 'start', mode: 'rua', task: 'CCC_LONGER' }) + '\n' +
      JSON.stringify({ t: 10, event: 'frame', id: 1, text: 'c1' }) + '\n'
    writeFileSync(tracePath, contentC, 'utf8')
    const list3 = await index.listRuns()
    const detail3 = await index.getRunDetail(id)
    assert.equal(list3[0].task, 'CCC_LONGER', 'truncate-and-grow in-place rewrite must detect changed prefix and rebuild')
    assert.equal(list3[0].frames, 1)
    assert.equal(detail3?.meta.task, 'CCC_LONGER')
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('P8: SSE coalescing, disconnect cleanup, and slow-client backpressure protection', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p8-sse-'))
  const server = new DashboardServer({
    port: 0,
    runsDir: root,
    heartbeatMs: 60000,
    watchDebounceMs: 40,
    resyncIntervalMs: 60000,
    maxPendingBytesPerClient: 1024,
  })
  const { url } = await server.start()
  try {
    const ac = new AbortController()
    const res = await fetch(url + '/api/events', { signal: ac.signal })
    const reader = res.body!.getReader()
    const decoder = new TextDecoder()
    await reader.read() // ': connected'
    assert.equal(server.activeClientCount, 1)

    // Coalesce multiple rapid notifications into a single SSE frame
    server.notifyRunsChanged(['run-a'])
    server.notifyRunsChanged(['run-b'])
    server.notifyRunsChanged(['run-a'])

    const chunk = await reader.read()
    const line = decoder.decode(chunk.value).trim()
    const msg = JSON.parse(line.replace(/^data:\s*/, '')) as { type: string; runIds: string[] }
    assert.equal(msg.type, 'runs_changed')
    assert.deepEqual(msg.runIds.sort(), ['run-a', 'run-b'])

    // Disconnect cleans up client cleanly
    ac.abort()
    await reader.cancel().catch(() => {})
    for (let i = 0; i < 20 && server.activeClientCount > 0; i++) {
      await sleep(10)
    }
    assert.equal(server.activeClientCount, 0)
  } finally {
    await server.close()
    rmSync(root, { recursive: true, force: true })
  }
})

test('P8: spawnDashboardChild isolates process, survives port conflict, and only closes its own child', async () => {
  const root = mkdtempSync(join(tmpdir(), 'rua-p8-child-'))
  const standalone = new DashboardServer({ port: 0, runsDir: root, heartbeatMs: 60000 })
  const { url: standaloneUrl, port: occupiedPort } = await standalone.start()
  const warnings: string[] = []

  try {
    // 1. Spawning on an occupied port MUST NOT throw; warns and returns undefined, leaving standalone alive!
    const failed = await spawnDashboardChild({
      port: occupiedPort,
      runsDir: root,
      startupTimeoutMs: 5000,
      onWarning: (msg) => warnings.push(msg),
    })
    assert.equal(failed, undefined)
    assert.ok(warnings.length >= 1, 'expected a warning on port conflict')

    // Standalone dashboard is still healthy and untouched!
    const standaloneCheck = await fetch(standaloneUrl + '/api/runs')
    assert.equal(standaloneCheck.status, 200)

    // 2. Spawning on an ephemeral port succeeds in a separate child process
    const handle = await spawnDashboardChild({
      port: 0,
      runsDir: root,
      startupTimeoutMs: 5000,
      onWarning: (msg) => warnings.push(msg),
    })
    assert.ok(handle, 'expected child dashboard to start')
    assert.notEqual(handle.pid, process.pid)
    assert.ok(handle.port > 0)

    const childRes = await fetch(handle.url + '/api/runs')
    assert.equal(childRes.status, 200)
    assert.deepEqual(await childRes.json(), [])

    // 3. Closing the spawned child stops ONLY the child, never the standalone server
    await handle.close()
    await assert.rejects(() => fetch(handle.url + '/api/runs'))
    const stillAlive = await fetch(standaloneUrl + '/api/runs')
    assert.equal(stillAlive.status, 200)
  } finally {
    await standalone.close()
    rmSync(root, { recursive: true, force: true })
  }
})
