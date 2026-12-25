import sharp from 'sharp'

export function grayscale(image: Buffer) {
  return sharp(image).resize(160, 90, { fit: 'fill' }).greyscale().raw().toBuffer()
}

export function diff(
  a: Buffer,
  b: Buffer,
  roi?: { x: number; y: number; width?: number; height?: number },
) {
  const tiles = new Set<number>()
  let count = 0
  for (let i = 0; i < 14400; i++) {
    const x = i % 160,
      y = Math.floor(i / 160)
    if (x >= 140 && (y < 4 || y >= 86)) continue
    if (Math.abs(a[i] - b[i]) < 24) continue
    count++
    tiles.add(Math.floor(y / 10) * 16 + Math.floor(x / 10))
  }
  const ratio = count / 14400
  let roiRatio = 0
  if (roi) {
    const rw = roi.width ?? 1280
    const rh = roi.height ?? 720
    const cx = Math.round((roi.x * 160) / rw)
    const cy = Math.round((roi.y * 90) / rh)
    const x0 = Math.max(0, cx - 12)
    const x1 = Math.min(159, cx + 12)
    const y0 = Math.max(0, cy - 10)
    const y1 = Math.min(89, cy + 10)
    let roiCount = 0,
      roiTotal = 0
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        roiTotal++
        if (Math.abs(a[y * 160 + x] - b[y * 160 + x]) >= 20) roiCount++
      }
    }
    roiRatio = roiTotal ? roiCount / roiTotal : 0
  }
  return { ratio, roiRatio, changed: ratio >= 0.003 || tiles.size >= 2 || roiRatio >= 0.015 }
}
