export function esc(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '—'
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${Math.round(ms)}ms`
}

export function fmtPct(ratio) {
  if (ratio === null || ratio === undefined || Number.isNaN(ratio)) return '—'
  return `${(ratio * 100).toFixed(1)}%`
}

export function fmtUsd(usd) {
  if (usd === null || usd === undefined || Number.isNaN(usd)) return '—'
  if (usd === 0) return '$0.0000'
  return usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(3)}`
}

export function fmtTokens(tokens) {
  return tokens === null || tokens === undefined || Number.isNaN(tokens) ? '—' : Number(tokens).toLocaleString()
}

const inFlightDetails = new Map()
let inFlightRuns = null

export async function fetchRuns() {
  if (inFlightRuns) return inFlightRuns
  const req = (async () => {
    const res = await fetch('/api/runs', { cache: 'no-store' })
    if (!res.ok) throw new Error(`Failed to load runs (HTTP ${res.status})`)
    return await res.json()
  })()
  inFlightRuns = req
  try {
    return await req
  } finally {
    if (inFlightRuns === req) inFlightRuns = null
  }
}

/**
 * Fetches run detail while coalescing concurrent in-flight requests for the same runId.
 */
export async function fetchRunDetail(runId) {
  const existing = inFlightDetails.get(runId)
  if (existing) return existing
  const req = (async () => {
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`, { cache: 'no-store' })
    if (res.status === 404) return null
    if (!res.ok) throw new Error(`Failed to load run ${runId} (HTTP ${res.status})`)
    return await res.json()
  })()
  inFlightDetails.set(runId, req)
  try {
    return await req
  } finally {
    if (inFlightDetails.get(runId) === req) inFlightDetails.delete(runId)
  }
}

export function connectEvents({ onOpen, onError, onRunsChanged }) {
  let hadConnected = false
  const es = new EventSource('/api/events')
  es.onopen = () => {
    const isReconnect = hadConnected
    hadConnected = true
    onOpen?.(isReconnect)
    if (isReconnect) {
      onRunsChanged?.(['*'])
    }
  }
  es.onerror = () => {
    onError?.()
  }
  es.onmessage = (msg) => {
    try {
      const payload = JSON.parse(msg.data)
      if (payload && payload.type === 'runs_changed' && Array.isArray(payload.runIds)) {
        onRunsChanged?.(payload.runIds)
      } else if (payload && typeof payload.runId === 'string') {
        onRunsChanged?.([payload.runId])
      } else {
        onRunsChanged?.(['*'])
      }
    } catch {
      // Ignore non-JSON comments or malformed payloads.
    }
  }
  return () => es.close()
}
