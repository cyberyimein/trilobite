import test from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import { diff, grayscale } from '../src/perception/image-diff.ts'

test('grayscale normalizes arbitrary sizes to 160x90 and diff detects identical, masked clock, tile threshold, and ROI changes', async () => {
  const a = await grayscale(
    await sharp({ create: { width: 320, height: 180, channels: 3, background: '#101010' } }).png().toBuffer(),
  )
  const b = await grayscale(
    await sharp({ create: { width: 640, height: 360, channels: 3, background: '#101010' } }).png().toBuffer(),
  )
  assert.equal(a.length, 14400)
  assert.equal(b.length, 14400)
  assert.equal(diff(a, b).changed, false)
  assert.equal(diff(a, b).ratio, 0)

  // Masked clock corner (x >= 140, y < 4 or y >= 86) is ignored
  const clockOnly = Buffer.from(a)
  for (let y = 0; y < 4; y++) {
    for (let x = 140; x < 160; x++) clockOnly[y * 160 + x] = 250
  }
  assert.equal(diff(a, clockOnly).changed, false)

  // Single tile below ratio threshold (0.003) does not trigger changed; 2 tiles does
  const oneTile = Buffer.from(a)
  oneTile[10 * 160 + 10] = 250
  assert.equal(diff(a, oneTile).changed, false)

  const twoTiles = Buffer.from(oneTile)
  twoTiles[25 * 160 + 25] = 250
  assert.equal(diff(a, twoTiles).changed, true)

  // ROI local diff detects tiny UI/target changes inside focus area
  const roiBuf = Buffer.from(a)
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      roiBuf[(45 + dy) * 160 + (80 + dx)] = 100
    }
  }
  const roiRes = diff(a, roiBuf, { x: 640, y: 360, width: 1280, height: 720 })
  assert.equal(roiRes.changed, true)
  assert.ok(roiRes.roiRatio >= 0.015)
})
