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
