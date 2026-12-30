import { esc, fmtMs, fmtTokens, fmtUsd } from './api.js'

const modelOutputLabels = new Map([
  ['brain_plan', 'Brain output'],
  ['cerebellum_output', 'Cerebellum output'],
])

export function findNearestFrameIdx(frames, targetT) {
  if (!frames || !frames.length) return -1
  let bestIdx = 0
  let bestDiff = Math.abs(frames[0].t - targetT)
  for (let i = 1; i < frames.length; i++) {
    const diff = Math.abs(frames[i].t - targetT)
    if (diff < bestDiff) {
      bestDiff = diff
      bestIdx = i
    }
  }
  return bestIdx
}

function isRobotActionEvent(ev) {
  return ev.event === 'robot_action' || ev.event.startsWith('robot_action_')
}

function isActionEvent(ev) {
  return ev.event.startsWith('action_') || isRobotActionEvent(ev)
}

const ebLabels = new Map([
  ['episode_reset', 'Episode'], ['brain_wake', 'Brain wake'], ['inference_start', 'Inference'],
  ['robot_action', 'Receipt'], ['robot_outcome', 'Outcome'], ['goal_verified', 'Goal verified'],
  ['robot_action_submit_error', 'Submit error'], ['plan_completed', 'Plan complete'],
])

function formatEventDetail(ev, eb, filter, sent) {
  if (sent && Array.isArray(sent.sentDiscreteAction)) {
    return [`#${ev.id} · eb_act ${sent.sentDiscreteAction.join(' ')} · ${ev.status}`, sent.envFeedback].filter(Boolean).join('\n')
  }
  if (eb && ev.event === 'brain_plan' && filter !== 'outputs') {
    try {
      const plan = JSON.parse(ev.output)
      return [plan.diagnosis, ...(plan.goals ?? []).map(g => [g.goalId, g.objective].join(' · '))].filter(Boolean).join('\n')
    } catch { /* show original output */ }
  }
  if (eb && ev.event === 'frame') return 'Front camera · #' + ev.id
  if (ev.event === 'robot_outcome') return [ev.success ? 'Passed' : 'Failed', ev.terminationReason].filter(Boolean).join(' · ')
  if (ev.event === 'goal_verified') return String(ev.goalId ?? '')
  if (ev.event === 'brain_wake' && Array.isArray(ev.events)) return ev.events.map(e => e.code).join(' · ')
  if (ev.event === 'episode_reset') return String(ev.task ?? '')
  if (ev.event === 'inference_start' || ev.event === 'inference_end') return ev.layer ?? ''
  if (ev.event === 'plan_completed') return ev.epoch == null ? '' : 'Epoch ' + ev.epoch
  if (ev.event === 'brain_plan') {
    if (typeof ev.output === 'string' && ev.output.trim()) return ev.output.trim()
    const goals = Array.isArray(ev.goals) ? ev.goals.map((goal) => [goal?.goalId, goal?.kind].filter(Boolean).join(' · ')) : []
    return [ev.queueOp, ev.diagnosis, ...goals].filter(Boolean).join('\n')
  }
  if (ev.event === 'cerebellum_output') {
    const context = [
      ev.goalId,
      ev.observationId == null ? '' : `Observation #${ev.observationId}`,
    ].filter(Boolean).join(' · ')
    const errors = Array.isArray(ev.errors) ? ev.errors : []
    const issues = [ev.ambiguityError, ...errors].filter(Boolean).join('\n')
    const output = typeof ev.output === 'string' ? ev.output.trim() : ''
    return [context, output || 'Empty response', issues].filter(Boolean).join('\n')
  }
  if (ev.event === 'frame') return (ev.text || '').split('\n')[0]
  if (ev.event === 'action_start' || ev.event === 'action_end') return JSON.stringify(ev.action ?? {})
  if (ev.event === 'action_error') return String(ev.error ?? '')
  if (isRobotActionEvent(ev)) {
    return [ev.id == null ? '' : `#${ev.id}`, ev.op, ev.status, ev.error].filter(Boolean).join(' · ')
  }
  if (ev.event === 'usage') {
    const u = ev.usage
    if (!u) return ev.ttftMs ? `ttft=${Math.round(ev.ttftMs)}ms` : 'no usage reported'
    return `in=${fmtTokens(u.prompt_tokens)} out=${fmtTokens(u.completion_tokens)} cost=${fmtUsd(u.cost)}`
  }
  if (ev.event === 'summary') return `score=${ev.evaluation?.score ?? 'n/a'} wall=${fmtMs(ev.wallMs)}`
  if (ev.event === 'error') return String(ev.error ?? '')
  if (ev.event === 'start') return `${ev.mode ?? ''} · ${ev.task ?? ''}`
  if (ev.event === 'robot_reflex') return `${ev.code ?? 'UNKNOWN'} · ${ev.severity ?? ''}${ev.locked ? ' · locked' : ''}`
  return ''
}

function eventClass(ev) {
  if (ev.event === 'robot_outcome') return ev.success ? 'ev-ok' : 'ev-err'
  if (ev.status === 'FAILED') return 'ev-err'
  if (ev.event === 'frame') return 'ev-frame'
  if (ev.event === 'brain_plan') return 'ev-infer'
  if (ev.event === 'cerebellum_output') return ev.ambiguityError || ev.errors?.length ? 'ev-err' : 'ev-action'
  if (ev.event === 'inference_start' || ev.event === 'inference_end' || ev.event === 'usage') return 'ev-infer'
  if (isActionEvent(ev)) return ev.event.endsWith('_error') ? 'ev-err' : 'ev-action'
  if (ev.event === 'robot_reflex') return ev.locked || String(ev.severity).toUpperCase() === 'CRITICAL' ? 'ev-err' : 'ev-preempt'
  if (ev.event === 'error') return 'ev-err'
  if (ev.event === 'summary') return 'ev-ok'
  return ''
}

export function renderEventFeed(events, frames, eventFilter, onSelectFrame, preserveScroll = false, eb) {
  const feed = document.getElementById('event-feed')
  const prevScrollTop = preserveScroll ? feed.scrollTop : 0
  const rows = []
  const audit = eb && events.findLast(e => Array.isArray(e.auditLog))?.auditLog
  const sentById = new Map((audit || []).filter(a => a?.decision === 'SENT').map(a => [a.actionId, a]))
  let visibleCount = 0
  let frameCursor = -1
  for (const ev of events) {
    const isFrame = ev.event === 'frame'
    if (isFrame) frameCursor++
    if (eb && ['robot_sensor', 'robot_clock', 'robot_summary', 'usage', 'inference_end', 'facts_committed', 'goal_plan_installed'].includes(ev.event)) continue
    visibleCount++
    const outputLabel = modelOutputLabels.get(ev.event)
    const label = outputLabel ?? (eb ? ebLabels.get(ev.event) : undefined) ?? ev.event
    const sent = ev.event === 'robot_action' ? sentById.get(ev.id) : undefined
    if (eventFilter === 'actions' && !isActionEvent(ev)) continue
    if (eventFilter === 'outputs' && !outputLabel) continue
    const fIdx = frames.length ? Math.max(0, Math.min(frameCursor < 0 ? 0 : frameCursor, frames.length - 1)) : -1
    rows.push(`
      <div class="ev-row ${eventClass(ev)}" data-frame-idx="${fIdx}"${isFrame ? ' data-is-frame="1"' : ''}>
        <span class="ev-t">${fmtMs(ev.t)}</span>
        <span class="ev-type${outputLabel ? ' ev-output-type' : ''}">${esc(label)}</span>
        <span class="ev-detail">${esc(formatEventDetail(ev, eb, eventFilter, sent))}</span>
      </div>
    `)
  }
  document.getElementById('event-count').textContent = eventFilter ? `${rows.length} / ${visibleCount} events` : `${visibleCount} events`
  const emptyMessage = { actions: 'No action events', outputs: 'No model outputs recorded' }[eventFilter] ?? 'No events'
  const missingCerebellumOutput = eventFilter === 'outputs' &&
    events.some((ev) => ev.event === 'inference_end' && ev.layer === 'cerebellum') &&
    !events.some((ev) => ev.event === 'cerebellum_output')
  const notice = missingCerebellumOutput ? 'No Cerebellum responses were saved for this run.' : !rows.length ? emptyMessage : ''
  feed.innerHTML = (notice ? `<div class="event-empty">${notice}</div>` : '') + rows.join('')
  if (preserveScroll) {
    feed.scrollTop = prevScrollTop
  }
  feed.querySelectorAll('.ev-row').forEach((row) => {
    row.addEventListener('click', () => {
      if (!frames.length) return
      const idx = Number(row.getAttribute('data-frame-idx'))
      if (!Number.isNaN(idx) && idx >= 0 && idx < frames.length) {
        onSelectFrame(idx, false)
      }
    })
  })
}

export function syncEventFeedHighlight(detail, frameIdx, playing, scrollToActive = true) {
  const feed = document.getElementById('event-feed')
  if (!feed || !detail || !detail.frames.length) return
  const targetIdx = String(Math.max(0, Math.min(frameIdx, detail.frames.length - 1)))
  let activeRow = null
  feed.querySelectorAll('.ev-row').forEach((row) => {
    const sameFrame = row.getAttribute('data-frame-idx') === targetIdx
    const isFrameRow = sameFrame && row.getAttribute('data-is-frame') === '1'
    row.classList.toggle('ev-in-window', sameFrame && !isFrameRow)
    row.classList.toggle('ev-active', isFrameRow)
    if (isFrameRow || (sameFrame && !activeRow)) activeRow = row
  })
  if (scrollToActive && activeRow) {
    const desiredTop = Math.max(0, activeRow.offsetTop - feed.offsetTop - 24)
    feed.scrollTo({ top: desiredTop, behavior: playing ? 'smooth' : 'auto' })
  }
}

export function renderRuaTimeline(detail, frameIdx, onSelectFrame) {
  if (!detail) return
  const tracks = detail.tracks || { brain: [], cerebellum: [], reflex: [] }
  const maxMs = Math.max(1, detail.meta.wallMs, ...tracks.reflex.map((event) => event.t))
  const pct = (time) => Math.max(0, Math.min(100, (time / maxMs) * 100))
  const totalDur = (spans) => spans.reduce((sum, s) => sum + Math.max(0, s.endMs - s.startMs), 0)
  const brainDur = totalDur(tracks.brain)
  const cerebDur = totalDur(tracks.cerebellum)
  const isDualArm = tracks.cerebellum.some((s) => s.armId === 'left' || s.armId === 'right')
  const leftCereb = isDualArm ? tracks.cerebellum.filter((s) => s.armId === 'left') : []
  const rightCereb = isDualArm ? tracks.cerebellum.filter((s) => s.armId === 'right') : []
  const leftDur = totalDur(leftCereb)
  const rightDur = totalDur(rightCereb)
  const activeFrame = detail.frames.length
    ? detail.frames[Math.max(0, Math.min(frameIdx, detail.frames.length - 1))]
    : null
  const playheadPct = activeFrame ? pct(activeFrame.t) : null
  const eb = detail.meta.eb
  const actions = eb ? detail.events.filter(ev => ev.event === 'robot_action' && ev.op === 'eb_act') : []
  const hasCritical = tracks.reflex.some((ev) => ev.severity.toUpperCase() === 'CRITICAL' || ev.locked)

  document.getElementById('rua-track-summary').innerHTML = `
    <span class="rua-meta-item"><span class="rua-swatch" style="background:var(--infer)"></span>Brain <strong>${tracks.brain.length}</strong> · ${esc(fmtMs(brainDur))}</span>
    ${isDualArm
      ? `<span class="rua-meta-item"><span class="rua-swatch" style="background:var(--exec)"></span>Cerebellum L <strong>${leftCereb.length}</strong> · ${esc(fmtMs(leftDur))}</span>
         <span class="rua-meta-item"><span class="rua-swatch" style="background:#38bdf8"></span>Cerebellum R <strong>${rightCereb.length}</strong> · ${esc(fmtMs(rightDur))}</span>`
      : `<span class="rua-meta-item"><span class="rua-swatch" style="background:var(--exec)"></span>Cerebellum <strong>${tracks.cerebellum.length}</strong> · ${esc(fmtMs(cerebDur))}</span>`}
    <span class="rua-meta-item"><span class="rua-swatch-diamond" style="background:${eb ? 'var(--exec)' : hasCritical ? 'var(--danger)' : 'var(--warning)'}"></span>${eb ? 'Actions' : 'Reflex'} <strong>${eb ? actions.length : tracks.reflex.length}</strong></span>
    ${activeFrame ? `<span class="rua-meta-item">Playhead <strong>#${activeFrame.id} · ${esc(fmtMs(activeFrame.t))}</strong></span>` : ''}
  `

  const gridTicks = [0, 25, 50, 75, 100]
  const gridLinesHtml = gridTicks.slice(1, -1).map((p) => `<span class="rua-gridline" style="left:${p}%"></span>`).join('')
  const playheadHtml = playheadPct !== null ? `<span class="rua-playhead" style="left:${playheadPct}%"></span>` : ''

  const renderSpanBars = (spans, cls, name) => spans.map((span) => {
    const leftPct = pct(span.startMs)
    const widthPct = Math.max(0.35, pct(Math.max(span.endMs, span.startMs + 2)) - leftPct)
    const durMs = Math.max(0, span.endMs - span.startMs)
    const tokTotal = (span.promptTokens || 0) + (span.completionTokens || 0)
    const tokShort = tokTotal >= 1000 ? `${(tokTotal / 1000).toFixed(1)}k` : tokTotal > 0 ? String(tokTotal) : ''
    const inlineLabel = widthPct >= 14 && tokShort
      ? `${fmtMs(durMs)} · ${tokShort}`
      : widthPct >= 7
        ? fmtMs(durMs)
        : ''
    const spanTitle = `${name}: ${fmtMs(span.startMs)} → ${fmtMs(span.endMs)} (${fmtMs(durMs)}) · ${fmtTokens(span.promptTokens)}/${fmtTokens(span.completionTokens)} tok${span.usd ? ` · ${fmtUsd(span.usd)}` : ''}`
    return `<div class="rua-span ${cls}" style="left:${leftPct}%;width:${widthPct}%" title="${esc(spanTitle)}">${esc(inlineLabel)}</div>`
  }).join('')

  const reflexHtml = (eb ? actions : tracks.reflex).map((ev) => {
    const leftPct = pct(ev.t)
    if (eb) {
      const color = ev.status === 'FAILED' ? 'var(--danger)' : 'var(--exec)'
      const title = `Action #${ev.id} · ${ev.status} · ${fmtMs(ev.t)}`
      return `<span class="rua-reflex-dot" data-reflex-t="${ev.t}" style="left:${leftPct}%;background:${color}" title="${esc(title)}"></span>`
    }
    const color = ev.severity.toUpperCase() === 'CRITICAL' || ev.locked ? 'var(--danger)' : 'var(--warning)'
    const title = `${ev.code} · ${ev.severity}${ev.locked ? ' · locked' : ''} @ ${fmtMs(ev.t)}`
    return `<span class="rua-reflex-dot" data-reflex-t="${ev.t}" style="left:${leftPct}%;background:${color}" title="${esc(title)}"></span>`
  }).join('')

  const axisHtml = gridTicks.map((p, i) => {
    const cls = i === 0 ? 'start' : i === gridTicks.length - 1 ? 'end' : ''
    return `<span class="rua-axis-tick ${cls}" style="left:${p}%">${esc(fmtMs((maxMs * p) / 100))}</span>`
  }).join('')

  const cerebellumLanesHtml = isDualArm
    ? `
      <div class="rua-lane-label" style="color:var(--exec)">Cereb · L</div>
      <div class="rua-lane-plot" data-scrub="1">${gridLinesHtml}${renderSpanBars(leftCereb, 'rua-span-cerebellum', 'Cerebellum (Left)')}${playheadHtml}</div>
      <div class="rua-lane-label" style="color:#38bdf8">Cereb · R</div>
      <div class="rua-lane-plot" data-scrub="1">${gridLinesHtml}${renderSpanBars(rightCereb, 'rua-span-cerebellum', 'Cerebellum (Right)').replaceAll('class="rua-span rua-span-cerebellum"', 'class="rua-span rua-span-cerebellum" style="background:#38bdf8"').replaceAll('style="background:#38bdf8" style="', 'style="background:#38bdf8;')}${playheadHtml}</div>
    `
    : `
      <div class="rua-lane-label" style="color:var(--exec)">Cerebellum</div>
      <div class="rua-lane-plot" data-scrub="1">${gridLinesHtml}${renderSpanBars(tracks.cerebellum, 'rua-span-cerebellum', 'Cerebellum')}${playheadHtml}</div>
    `

  const container = document.getElementById('rua-track')
  container.innerHTML = `
    <div class="rua-track-grid">
      <div class="rua-lane-label" style="color:var(--infer)">Brain</div>
      <div class="rua-lane-plot" data-scrub="1">${gridLinesHtml}${renderSpanBars(tracks.brain, 'rua-span-brain', 'Brain')}${playheadHtml}</div>
      ${cerebellumLanesHtml}
      <div class="rua-lane-label">${eb ? 'Actions' : 'Reflex'}</div>
      <div class="rua-lane-plot" data-scrub="1">${gridLinesHtml}${reflexHtml}${playheadHtml}</div>
      <div class="rua-axis-row">${axisHtml}</div>
    </div>
  `

  container.querySelectorAll('[data-scrub="1"]').forEach((lane) => {
    lane.addEventListener('click', (e) => {
      if (!detail.frames.length) return
      const reflexTarget = e.target.closest('[data-reflex-t]')
      const targetT = reflexTarget
        ? Number(reflexTarget.getAttribute('data-reflex-t'))
        : Math.max(0, Math.min(1, (e.clientX - lane.getBoundingClientRect().left) / Math.max(1, lane.getBoundingClientRect().width))) * maxMs
      const idx = findNearestFrameIdx(detail.frames, targetT)
      if (idx >= 0) onSelectFrame(idx, true)
    })
  })
}
