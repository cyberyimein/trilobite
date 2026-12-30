import { connectEvents, esc, fetchRunDetail, fetchRuns, fmtMs, fmtPct } from './api.js'
import { createPlaybackController, renderFrameViewer } from './playback.js'
import { renderKpiStrip, renderRuaCostTable, renderRuaSensorState } from './sensors.js'
import { renderEventFeed, renderRuaTimeline, syncEventFeedHighlight } from './timeline.js'

const state = {
  runs: [],
  body: 'all',
  selectedRunId: null,
  selectionGen: 0,
  detail: null,
  frameIdx: 0,
  followLive: false,
  eventFilter: '',
  playing: false,
  playTimer: null,
  listStatus: 'loading', // 'loading' | 'ready' | 'error'
  listError: '',
  detailStatus: 'idle', // 'idle' | 'loading' | 'ready' | 'error'
  detailError: '',
  promptOpen: false,
}

const $ = (id) => document.getElementById(id)

const playback = createPlaybackController(state, {
  onFrameChange: (scrollFeed) => syncActiveFrame(scrollFeed),
})

function syncActiveFrame(scrollFeed = true) {
  if (!state.detail) return
  renderFrameViewer(state.detail.frames, state.frameIdx, state.detail.meta.eb)
  renderStatusBanner()
  renderRuaSensorState(state.detail, state.frameIdx)
  renderRuaTimeline(state.detail, state.frameIdx, (idx, scroll) => {
    playback.seek(idx, { scrollFeed: scroll, fromUser: true })
  })
  syncEventFeedHighlight(state.detail, state.frameIdx, state.playing, scrollFeed)
}

function renderStatusBanner() {
  const banner = $('detail-status-banner')
  if (state.detailStatus === 'error') {
    banner.style.display = 'flex'
    banner.className = 'state-banner is-error'
    banner.textContent = `Read error: ${state.detailError || 'Failed to load run details.'}`
    return
  }
  if (state.detailStatus === 'loading' && !state.detail) {
    banner.style.display = 'flex'
    banner.className = 'state-banner'
    banner.textContent = 'Loading run telemetry…'
    return
  }
  if (state.detail?.meta.status === 'running') {
    banner.style.display = 'flex'
    banner.className = 'state-banner is-writing'
    banner.textContent = state.followLive
      ? 'Run is actively writing — following live tail.'
      : 'Run is actively writing — browsing history (click "Follow live" to auto-advance).'
    return
  }
  banner.style.display = 'none'
}

function visibleRuns() {
  return state.runs.filter(r => state.body === 'all' || (r.eb ? 'eb' : 'rua') === state.body)
}

function modeLabel(meta) {
  return meta.eb ? ['EB', meta.eb.group].filter(Boolean).join(' · ') : meta.mode
}

function renderRunList() {
  const runs = visibleRuns()
  const list = $('run-list')
  $('run-count').textContent = String(runs.length)

  if (state.listStatus === 'loading' && !state.runs.length) {
    list.innerHTML = '<div style="padding:20px 14px;color:var(--subtle);text-align:center;font-family:var(--font-ui);font-size:11.5px;">Loading runs…</div>'
    return
  }
  if (state.listStatus === 'error' && !state.runs.length) {
    list.innerHTML = `<div style="padding:20px 14px;color:var(--danger);text-align:center;font-family:var(--font-ui);font-size:11.5px;">${esc(state.listError || 'Failed to read runs/')}</div>`
    return
  }
  if (!runs.length) {
    list.innerHTML = '<div style="padding:20px 14px;color:var(--subtle);text-align:center;font-family:var(--font-ui);font-size:11.5px;">No robot runs found in runs/</div>'
    return
  }

  const prevScrollTop = list.scrollTop
  list.innerHTML = runs.map((r) => {
    const status = r.eb && r.status === 'done' && r.score !== null ? (r.score ? 'passed' : 'failed') : r.status
    const time = r.id.match(/T(\d{2})-(\d{2})-(\d{2})\./)
    const timestamp = time ? time.slice(1).join(':') + ' UTC' : ''
    const sel = r.id === state.selectedRunId ? 'selected' : ''
    return `
      <div class="run-item ${sel}" data-id="${esc(r.id)}">
        <div class="run-top">
          <span class="pill ${r.eb ? 'eb' : 'rua'}">${esc(modeLabel(r))}</span>
          ${r.eb ? `<time title="${esc(r.id)}">${esc(timestamp)}</time>` : ''}
          <span class="status-badge status-${esc(status)}">
            <span class="status-dot"></span>${esc(status)}
          </span>
        </div>
        <div class="run-task" title="${esc(r.task)}">${esc(r.task)}</div>
        <div class="run-meta">
          <span>${fmtMs(r.wallMs)}</span>
          <span>${r.eb ? `${r.eb.actions} ${r.eb.actions === 1 ? 'action' : 'actions'} · ${r.eb.failed} failed` : 'overlap ' + fmtPct(r.overlapRatio)}</span>
        </div>
      </div>
    `
  }).join('')
  list.scrollTop = prevScrollTop

  list.querySelectorAll('.run-item').forEach((el) => {
    el.addEventListener('click', () => {
      void selectRun(el.dataset.id)
    })
  })
}

function renderEmptyOrDetail({ preserveScroll = false, scrollFeed = true } = {}) {
  if (!state.detail) {
    $('live-empty').style.display = 'grid'
    $('live-content').style.display = 'none'
    const title = $('empty-title')
    const desc = $('empty-desc')
    if (state.listStatus === 'loading') {
      title.textContent = 'Loading RUA Runs…'
      desc.textContent = 'Indexing recorded robot experiments in runs/.'
    } else if (state.listStatus === 'error') {
      title.textContent = 'Unable to Load Runs'
      desc.textContent = state.listError || 'Check that the dashboard server is running.'
    } else if (state.detailStatus === 'error') {
      title.textContent = 'Run Read Error'
      desc.textContent = state.detailError || 'Failed to read selected run.'
    } else {
      title.textContent = 'RUA Console'
      desc.textContent = 'Select a recorded robot run from the sidebar or start a live session to inspect frames, events, sensors, and execution lanes.'
    }
    return
  }

  $('live-empty').style.display = 'none'
  $('live-content').style.display = 'flex'
  $('live-content').classList.add('is-rua')
  $('rua-dashboard').style.display = 'grid'

  renderStatusBanner()

  const { meta, events, frames } = state.detail
  const pill = $('detail-mode-pill')
  $('live-content').classList.toggle('is-eb', !!meta.eb)
  $('frame-viewer-title').textContent = meta.eb ? 'Front camera' : 'Dual-Camera Mosaic Frame Viewer'
  $('state-title').textContent = meta.eb ? 'Goal & action history' : 'Sensor & Reflex State'
  pill.className = meta.eb ? 'pill eb' : 'pill rua'
  pill.textContent = modeLabel(meta)
  const taskEl = $('detail-task')
  taskEl.textContent = meta.task
  taskEl.title = meta.task

  const drawer = $('detail-prompt-drawer')
  drawer.textContent = meta.task
  drawer.classList.toggle('open', state.promptOpen)
  const toggleBtn = $('btn-prompt-toggle')
  toggleBtn.style.display = meta.task.length > 56 ? 'inline-flex' : 'none'
  toggleBtn.setAttribute('aria-expanded', String(state.promptOpen))
  toggleBtn.textContent = state.promptOpen ? 'Hide Prompt ▴' : 'Full Prompt ▾'

  const idEl = $('detail-id')
  idEl.textContent = meta.id
  idEl.title = meta.id

  renderKpiStrip(meta, state.detail.tracks)
  renderEventFeed(
    events,
    frames,
    state.eventFilter,
    (idx, scroll) => playback.seek(idx, { scrollFeed: scroll, fromUser: true }),
    preserveScroll,
    meta.eb,
  )
  renderRuaCostTable(state.detail)
  syncActiveFrame(scrollFeed)
}

/**
 * Explicit user selection path: increments selectionGen, stops playback on run switch,
 * and discards any out-of-order response from an earlier selection.
 */
async function selectRun(id) {
  if (!id) return
  const switching = state.selectedRunId !== id
  if (switching) {
    playback.stopPlay()
    state.promptOpen = false
    const summary = state.runs.find((r) => r.id === id)
    playback.setFollowLive(summary?.status === 'running')
  }

  state.selectedRunId = id
  const gen = ++state.selectionGen
  state.detailStatus = 'loading'
  state.detailError = ''
  renderRunList()
  renderStatusBanner()

  try {
    const detail = await fetchRunDetail(id)
    // Selection generation guard: never let a stale response overwrite a newer selection!
    if (state.selectedRunId !== id || state.selectionGen !== gen) return
    if (!detail) {
      state.detail = null
      state.detailStatus = 'error'
      state.detailError = `Run ${id} is no longer available.`
      renderEmptyOrDetail()
      return
    }
    state.detail = detail
    state.detailStatus = 'ready'
    const n = detail.frames.length
    state.frameIdx = Math.max(0, n - 1)
    playback.setFollowLive(detail.meta.status === 'running')
    renderEmptyOrDetail({ preserveScroll: false, scrollFeed: true })
  } catch (err) {
    if (state.selectedRunId !== id || state.selectionGen !== gen) return
    state.detailStatus = 'error'
    state.detailError = err instanceof Error ? err.message : String(err)
    renderEmptyOrDetail()
  }
}

/**
 * Background detail refresh path (decoupled from manual selection):
 * NEVER stops playback, preserves scroll/drawer/frame position, and only advances
 * to the latest frame when followLive is explicitly active.
 */
async function refreshSelectedRunInBackground() {
  const id = state.selectedRunId
  const gen = state.selectionGen
  if (!id) return

  try {
    const nextDetail = await fetchRunDetail(id)
    if (state.selectedRunId !== id || state.selectionGen !== gen) return
    if (!nextDetail) return

    const prevFrameCount = state.detail?.frames.length ?? 0
    const newEvents = nextDetail.events.length > (state.detail?.events.length ?? 0)
    state.detail = nextDetail
    state.detailStatus = 'ready'
    const nextCount = nextDetail.frames.length

    if (state.followLive && !state.playing && nextCount > prevFrameCount) {
      state.frameIdx = Math.max(0, nextCount - 1)
      renderEmptyOrDetail({ preserveScroll: false, scrollFeed: true })
    } else if (nextDetail.meta.eb && state.followLive && newEvents) {
      renderEmptyOrDetail({ scrollFeed: false })
      $('event-feed').scrollTop = $('event-feed').scrollHeight
    } else {
      state.frameIdx = Math.max(0, Math.min(state.frameIdx, Math.max(0, nextCount - 1)))
      renderEmptyOrDetail({ preserveScroll: true, scrollFeed: false })
    }
  } catch {
    // Keep existing detail visible on transient background refresh error.
  }
}

async function loadRuns(autoSelect = false) {
  try {
    const runs = await fetchRuns()
    state.runs = runs
    state.listStatus = 'ready'
    state.listError = ''
    renderRunList()
    const first = visibleRuns()[0]
    if (autoSelect && !state.selectedRunId && first) {
      await selectRun(first.id)
    } else if (!state.detail) {
      renderEmptyOrDetail()
    }
  } catch (err) {
    state.listStatus = 'error'
    state.listError = err instanceof Error ? err.message : String(err)
    renderRunList()
    if (!state.detail) renderEmptyOrDetail()
  }
}

async function handleRunsChanged(runIds) {
  await loadRuns(false)
  const latest = visibleRuns()[0]
  if (!state.selectedRunId) {
    if (latest) await selectRun(latest.id)
    return
  }
  if (state.followLive && state.detail?.meta.eb && latest?.eb && latest.status === 'running'
      && latest.id > state.selectedRunId && state.detailStatus === 'ready') {
    await selectRun(latest.id)
    return
  }
  const affectsSelected = runIds.includes('*') || runIds.includes(state.selectedRunId)
  if (affectsSelected) {
    await refreshSelectedRunInBackground()
  }
}

const filters = document.querySelectorAll('[data-body]')
filters.forEach(button => button.addEventListener('click', () => {
  state.body = button.dataset.body
  filters.forEach(b => b.setAttribute('aria-pressed', String(b === button)))
  const runs = visibleRuns()
  $('run-list').scrollTop = 0
  renderRunList()
  if (runs.some(r => r.id === state.selectedRunId)) return
  if (runs.length) return void selectRun(runs[0].id)
  playback.stopPlay()
  state.selectionGen++
  state.selectedRunId = null
  state.detail = null
  renderEmptyOrDetail()
}))

// Prompt drawer toggle (preserves state across background updates)
$('btn-prompt-toggle').addEventListener('click', () => {
  state.promptOpen = !state.promptOpen
  const drawer = $('detail-prompt-drawer')
  const btn = $('btn-prompt-toggle')
  drawer.classList.toggle('open', state.promptOpen)
  btn.setAttribute('aria-expanded', String(state.promptOpen))
  btn.textContent = state.promptOpen ? 'Hide Prompt ▴' : 'Full Prompt ▾'
})

$('btn-refresh').addEventListener('click', () => void loadRuns(false))
$('btn-top-refresh').addEventListener('click', () => void loadRuns(false))

const eventFilters = document.querySelectorAll('[data-event-filter]')
eventFilters.forEach((button) => {
  button.addEventListener('click', () => {
    if (!state.detail) return
    const filter = button.dataset.eventFilter
    state.eventFilter = state.eventFilter === filter ? '' : filter
    eventFilters.forEach((item) => {
      item.setAttribute('aria-pressed', String(item.dataset.eventFilter === state.eventFilter))
    })
    renderEventFeed(
      state.detail.events,
      state.detail.frames,
      state.eventFilter,
      (idx, scroll) => playback.seek(idx, { scrollFeed: scroll, fromUser: true }),
      false,
      state.detail.meta.eb,
    )
    $('event-feed').scrollTop = 0
    syncEventFeedHighlight(state.detail, state.frameIdx, state.playing, false)
  })
})

connectEvents({
  onOpen: () => {
    $('live-pill').classList.add('connected')
    $('live-status').textContent = 'Live SSE'
  },
  onError: () => {
    $('live-pill').classList.remove('connected')
    $('live-status').textContent = 'Reconnecting…'
  },
  onRunsChanged: (runIds) => {
    void handleRunsChanged(runIds)
  },
})

void loadRuns(true)
