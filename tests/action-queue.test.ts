import test from 'node:test'
import assert from 'node:assert/strict'
import { ActionQueue } from '../src/action-queue.ts'

test('FIFO, live pending, failed and one-shot receipts', async () => {
  const order: string[] = []
  const q = new ActionQueue(async (a) => {
    order.push(a.op)
    if (a.op === 'up') throw Error('broken')
  })
  q.enqueue({ op: 'down', button: 'left' })
  q.enqueue({ op: 'up', button: 'left' })
  assert.match(q.drainReport(), /#1 down left \(RUNNING\)[\s\S]*#2 up left \(QUEUED\)/)
  await q.idle()
  assert.deepEqual(order, ['down', 'up'])
  assert.match(q.drainReport(), /#1 down left \(ok,[\s\S]*#2 up left .*broken/)
  assert.doesNotMatch(q.drainReport(), /#1/)
})
test('cancel skips queued work only', async () => {
  const q = new ActionQueue(async () => {})
  q.enqueue({ op: 'wait', ms: 1 })
  q.enqueue({ op: 'wait', ms: 2 })
  q.cancelQueued()
  await q.idle()
  assert.match(q.drainReport(), /#1 wait 1 .*ok[\s\S]*#2 wait 2 .*CANCELLED/)
})

test('fail-fast cancels subsequent queued actions after a failure', async () => {
  const ran: string[] = []
  const q = new ActionQueue(async (a) => {
    ran.push(a.op)
    if (a.op === 'click') throw Error('click failed')
  })
  q.enqueue({ op: 'click', x: 10, y: 20 })
  q.enqueue({ op: 'type', text: 'must not run' })
  q.enqueue({ op: 'key', keys: ['enter'] })
  await q.idle()
  assert.deepEqual(ran, ['click'])
  const report = q.drainReport()
  assert.match(report, /#1 click 10,20 .*click failed/)
  assert.match(report, /#2 type "must not run" .*CANCELLED after #1 failed/)
  assert.match(report, /#3 key enter .*CANCELLED after #1 failed/)
})

test('micro-batches consecutive batchable queued actions while isolating wait', async () => {
  const batches: string[][] = []
  const q = new ActionQueue(
    async (a) => {
      batches.push([a.op])
    },
    () => {},
    async (actions) => {
      batches.push(actions.map((a) => a.op))
    },
  )
  q.enqueue({ op: 'wait', ms: 5 })
  q.enqueue({ op: 'move', x: 10, y: 10 })
  q.enqueue({ op: 'click', x: 10, y: 10 })
  q.enqueue({ op: 'key', keys: ['enter'] })
  await q.idle()
  assert.deepEqual(batches, [['wait'], ['move', 'click', 'key']])
  const report = q.drainReport()
  assert.match(report, /#2 move 10,10 \(ok, batched/)
})
