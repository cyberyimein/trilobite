import test from 'node:test'
import assert from 'node:assert/strict'
import { diff, grayscale, ScreenWatcher } from '../src/screen-watch.ts'
import sharp from 'sharp'

test('gray pixels, masked clock and tile threshold', async () => {
  const a = await grayscale(
    await sharp({ create: { width: 320, height: 180, channels: 3, background: 'black' } })
      .png()
      .toBuffer(),
  )
  assert.equal(a.length, 14400)
  const b = Buffer.from(a)
  b.fill(255, 14400 - 14)
  assert.equal(diff(a, b).ratio, 0)
  b[4000] = 255
  assert.equal(diff(a, b).changed, false)
  b[4050] = 255
  assert.equal(diff(a, b).changed, true)
})
test('stability, min interval, settle and heartbeat', () => {
  const w = new ScreenWatcher()
  const a = Buffer.alloc(14400),
    b = Buffer.alloc(14400, 255)
  w.sent(a, 0)
  assert.equal(w.observe(b, 450).reason, undefined)
  assert.equal(w.observe(b, 600).reason, undefined)
  assert.equal(w.observe(b, 650).reason, 'stable')
  w.sent(b, 650)
  w.settle(800)
  assert.equal(w.observe(b, 1099).reason, undefined)
  assert.equal(w.observe(b, 1100).reason, 'settled')
  w.sent(b, 1100)
  assert.equal(w.observe(b, 6100).reason, 'heartbeat')
})
