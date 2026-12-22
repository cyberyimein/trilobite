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

test('ROI local diff detects tiny UI changes inside focus area', () => {
  const a = Buffer.alloc(14400, 0)
  const b = Buffer.from(a)
  // Flip a tiny 3x3 patch (9 pixels = 0.06% of screen) strictly inside single tile (8,4): x=84..86, y=44..46
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      b[(45 + dy) * 160 + (85 + dx)] = 200
    }
  }
  assert.equal(diff(a, b).changed, false)
  const focused = diff(a, b, { x: 680, y: 360, width: 1280, height: 720 })
  assert.equal(focused.changed, true)
  assert.ok(focused.roiRatio >= 0.015)
})
