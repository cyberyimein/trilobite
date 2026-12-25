function factKey(line: string): string | null {
  const m = line.match(/^[-*•]?\s*([^:：]{2,48})[:：]\s+\S/)
  return m ? m[1].trim().toLowerCase() : null
}

export function mergeFacts(existing: string[], incoming: string[], maxLines = 60, maxChars = 6000): string[] {
  const merged = existing.map((l) => l.trim()).filter(Boolean)
  for (const raw of incoming) {
    const line = raw.trim()
    if (!line || /^-?\s*none\.?$/i.test(line)) continue
    const norm = line.toLowerCase()
    if (merged.some((e) => e.toLowerCase() === norm)) continue
    const key = factKey(line)
    if (key) {
      const idx = merged.findIndex((e) => factKey(e) === key)
      if (idx >= 0) {
        merged[idx] = line
        continue
      }
    }
    merged.push(line)
  }
  while (merged.length > maxLines) merged.shift()
  let chars = merged.reduce((sum, l) => sum + l.length, 0)
  while (merged.length > 1 && chars > maxChars) {
    chars -= merged.shift()!.length
  }
  return merged
}
