import { esc, fmtMs, fmtPct, fmtTokens, fmtUsd } from './api.js'

function findSensorSample(series, targetT) {
  if (!series || !series.length) return null
  if (targetT === null || targetT === undefined) return series[series.length - 1]
  let best = series[0]
  let bestDiff = Math.abs(best.t - targetT)
  for (let i = 1; i < series.length; i++) {
    const diff = Math.abs(series[i].t - targetT)
    if (diff <= bestDiff) {
      bestDiff = diff
      best = series[i]
    }
  }
  return best
}

function summarizeTrackSpans(spans) {
  const calls = spans.length
  const usageCalls = spans.filter((s) => s.usagePresent).length
  const costCalls = spans.filter((s) => (s.usd || 0) > 0).length
  const promptTokens = spans.reduce((sum, s) => sum + (s.promptTokens || 0), 0)
  const completionTokens = spans.reduce((sum, s) => sum + (s.completionTokens || 0), 0)
  const cachedTokens = spans.reduce((sum, s) => sum + (s.cachedTokens || 0), 0)
  const images = spans.reduce((sum, s) => sum + (s.images || 0), 0)
  const usd = spans.reduce((sum, s) => sum + (s.usd || 0), 0)
  return {
    calls,
    promptTokens: usageCalls > 0 ? promptTokens : null,
    completionTokens: usageCalls > 0 ? completionTokens : null,
    images,
    usd: costCalls > 0 ? usd : null,
    cacheReadRatio: usageCalls > 0 && promptTokens > 0 ? cachedTokens / promptTokens : null,
    usageCoverage: calls > 0 ? usageCalls / calls : 0,
    costCoverage: calls > 0 ? costCalls / calls : 0,
  }
}

export function renderKpiStrip(meta, tracks) {
  const scoreTxt = meta.score === null ? 'n/a' : String(meta.score)
  const totalTok = (meta.promptTokens || 0) + (meta.completionTokens || 0)
  const eb = meta.eb
  const outcome = meta.status === 'done' && meta.score !== null ? (meta.score ? 'Passed' : 'Failed') : meta.status
  const cards = eb ? [
    { label: 'Episode', val: outcome, sub: eb.reason?.replaceAll('_', ' ') || eb.instance || meta.task },
    { label: 'Elapsed', val: fmtMs(meta.wallMs), sub: meta.frames + ' frames' },
    { label: 'Actions', val: eb.actions, sub: eb.failed + ' failed' },
    { label: 'Brain', val: tracks.brain.length, sub: 'planner calls' },
    { label: 'Cerebellum', val: tracks.cerebellum.length, sub: 'controller calls' },
    { label: 'Cost', val: fmtUsd(meta.usd), sub: fmtTokens(totalTok) + ' tokens' },
  ] : [
    {
      label: 'Status & Score',
      val: `${meta.status.toUpperCase()} · ${scoreTxt}`,
      sub: `${meta.frames} frames`,
    },
    {
      label: 'Wall Time',
      val: fmtMs(meta.wallMs),
      sub: `${Math.round(meta.wallMs)} ms`,
    },
    {
      label: 'TTFA',
      val: fmtMs(meta.ttfaMs),
      sub: 'first frame → action',
    },
    {
      label: 'Overlap Ratio',
      val: fmtPct(meta.overlapRatio),
      sub: 'exec during infer',
    },
    {
      label: 'Valid Action Rate',
      val: fmtPct(meta.validActionRate),
      sub: 'schema / grammar',
    },
    {
      label: 'Tokens & Cost',
      val: fmtUsd(meta.usd),
      sub: `${totalTok.toLocaleString()} tok (${meta.promptTokens}/${meta.completionTokens})`,
    },
  ]
  document.getElementById('kpi-strip').innerHTML = cards.map((k) => `
    <div class="kpi-card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-value">${esc(k.val)}</div>
      <div class="kpi-sub" title="${esc(k.sub)}">${esc(k.sub)}</div>
    </div>
  `).join('')
}

function renderEbState(detail, frameIdx) {
  // Frame ids are capture indices. They can skip unchanged images and are not simulator steps.
  const cutoff = detail.frames[frameIdx + 1]?.t ?? Infinity
  const visible = detail.events.filter(e => e.t < cutoff)
  const output = visible.findLast(e => e.event === 'cerebellum_output')
  const plan = visible.findLast(e => e.event === 'brain_plan')
  const action = visible.findLast(e => e.event === 'robot_action')
  const audit = detail.events.findLast(e => e.event === 'summary' && Array.isArray(e.auditLog))?.auditLog
  const sent = action && audit?.find(a => a.actionId === action.id && a.decision === 'SENT')
  let goals = plan?.goals
  try { if (plan?.output) goals = JSON.parse(plan.output).goals } catch { /* raw model output remains in the feed */ }
  const goal = Array.isArray(goals) && goals.find(g => g?.goalId === output?.goalId)
  const command = String(output?.output ?? '').split('\n').filter(line => /^eb_act\s/.test(line.trim()))
  const rows = [
    ['Goal', [output?.goalId, goal?.objective].filter(Boolean).join(' · ') || '—'],
    ['Model', command.join(' · ') || output?.output || '—'],
    ['Receipt', action ? ['#' + action.id, sent?.sentDiscreteAction?.join(' '), action.status].filter(Boolean).join(' · ') : '—'],
  ]
  document.getElementById('rua-sensor-time').textContent = detail.meta.eb.instance ?? ''
  document.getElementById('rua-sensor-state').innerHTML = rows.map(([label, text]) =>
    `<div class="eb-state"><span>${label}</span><strong title="${esc(text)}">${esc(text)}</strong></div>`).join('')
}

export function renderRuaSensorState(detail, frameIdx) {
  if (detail?.meta.eb) return renderEbState(detail, frameIdx)
  if (!detail) return
  const activeFrame = detail.frames.length
    ? detail.frames[Math.max(0, Math.min(frameIdx, detail.frames.length - 1))]
    : null
  const sample = findSensorSample(detail.sensorSeries, activeFrame ? activeFrame.t : null)
  document.getElementById('rua-sensor-time').textContent = sample
    ? `Obs ${sample.observationId} · ${fmtMs(sample.t)}`
    : 'No samples'
  const sensorCells = [
    ['Hold', sample?.holdState ?? '—', false],
    ['Contact', sample?.contactState ?? '—', false],
    ['Z', sample?.zCm === undefined ? '—' : `${sample.zCm.toFixed(2)} cm`, false],
    ['Depth', sample?.centerDepthCm === undefined ? '—' : `${sample.centerDepthCm.toFixed(2)} cm`, false],
    ['Locked', sample?.locked === undefined ? '—' : (sample.locked ? 'YES' : 'no'), sample?.locked === true],
  ]
  const reflexes = sample?.activeReflexes?.length
    ? sample.activeReflexes.map((r) => `<span class="rua-reflex-chip" title="${esc(r)}">${esc(r)}</span>`).join('')
    : '<span class="rua-reflex-none">none</span>'
  const stepTag = sample?.physicsStep !== undefined ? `<span class="rua-step-tag">step ${sample.physicsStep}</span>` : ''
  document.getElementById('rua-sensor-state').innerHTML = `
    <div class="rua-state-grid">${sensorCells.map(([label, value, alert]) => `
      <div class="rua-state-cell"><div class="rua-state-label">${esc(label)}</div><div class="rua-state-value${alert ? ' is-alert' : ''}" title="${esc(value)}">${esc(value)}</div></div>
    `).join('')}</div>
    <div class="rua-reflex-bar">
      <span class="rua-state-label">Reflexes</span>
      <div class="rua-reflex-list">${reflexes}</div>
      ${stepTag}
    </div>
  `
}

export function renderRuaCostTable(detail) {
  if (!detail) return
  const summary = detail.robotSummary
  const tracks = detail.tracks || { brain: [], cerebellum: [], reflex: [] }
  const isLiveFallback = !summary && (tracks.brain.length > 0 || tracks.cerebellum.length > 0)
  const brainLayer = summary ? summary.brain : isLiveFallback ? summarizeTrackSpans(tracks.brain) : null
  const cerebLayer = summary ? summary.cerebellum : isLiveFallback ? summarizeTrackSpans(tracks.cerebellum) : null
  const costSub = document.getElementById('rua-cost-sub')

  if (!brainLayer || !cerebLayer) {
    costSub.textContent = ''
    document.getElementById('rua-layer-cost').innerHTML =
      '<div class="rua-state-cell" style="color:var(--subtle);font:11px var(--font-ui)">Layer usage is unavailable.</div>'
    return
  }

  const totalCalls = (brainLayer.calls || 0) + (cerebLayer.calls || 0)
  const totalImages = Number(brainLayer.images || 0) + Number(cerebLayer.images || 0)
  const totalUsd = (brainLayer.usd || 0) + (cerebLayer.usd || 0)
  costSub.textContent = `${isLiveFallback ? 'Live · ' : ''}${totalCalls} calls · ${totalImages} img · ${fmtUsd(totalUsd)}`

  const rows = [
    ['Brain', 'var(--infer)', brainLayer],
    ['Cerebellum', 'var(--exec)', cerebLayer],
  ]
  document.getElementById('rua-layer-cost').innerHTML = `
    <table class="rua-cost-table">
      <thead><tr><th>Layer</th><th>Input</th><th>Output</th><th>Img</th><th>USD</th><th>Cache</th><th>Usage</th><th>Cost</th></tr></thead>
      <tbody>${rows.map(([label, color, layer]) => `
        <tr>
          <td><span class="rua-layer-dot" style="background:${color}"></span>${label}</td>
          <td>${fmtTokens(layer.promptTokens)}</td>
          <td>${fmtTokens(layer.completionTokens)}</td>
          <td>${Number(layer.images || 0)}</td>
          <td>${fmtUsd(layer.usd)}</td>
          <td>${fmtPct(layer.cacheReadRatio)}</td>
          <td>${fmtPct(layer.usageCoverage)}</td>
          <td>${fmtPct(layer.costCoverage)}</td>
        </tr>`).join('')}</tbody>
    </table>
  `
}
