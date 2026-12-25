import { connectEvents, esc, fetchRunDetail, fetchRuns, fmtMs, fmtPct } from './api.js'
import { createPlaybackController, renderFrameViewer } from './playback.js'
import { renderKpiStrip, renderRuaCostTable, renderRuaSensorState } from './sensors.js'
import { renderEventFeed, renderRuaTimeline, syncEventFeedHighlight } from './timeline.js'

const state = {
  runs: [],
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
  renderFrameViewer(state.detail.frames, state.frameIdx)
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

function renderRunList() {
  const list = $('run-list')
  $('run-count').textContent = String(state.runs.length)

  if (state.listStatus === 'loading' && !state.runs.length) {
    list.innerHTML = '<div style="padding:20px 14px;color:var(--subtle);text-align:center;font-family:var(--font-ui);font-size:11.5px;">Loading runs…</div>'
    return
  }
  if (state.listStatus === 'error' && !state.runs.length) {
    list.innerHTML = `<div style="padding:20px 14px;color:var(--danger);text-align:center;font-family:var(--font-ui);font-size:11.5px;">${esc(state.listError || 'Failed to read runs/')}</div>`
    return
  }
  if (!state.runs.length) {
    list.innerHTML = '<div style="padding:20px 14px;color:var(--subtle);text-align:center;font-family:var(--font-ui);font-size:11.5px;">No robot runs found in runs/</div>'
    return
  }

  const prevScrollTop = list.scrollTop
  list.innerHTML = state.runs.map((r) => {
    const sel = r.id === state.selectedRunId ? 'selected' : ''
    return `
      <div class="run-item ${sel}" data-id="${esc(r.id)}">
        <div class="run-top">
          <span class="pill rua">${esc(r.mode)}</span>
          <span class="status-badge status-${esc(r.status)}">
            <span class="status-dot"></span>${esc(r.status)}
          </span>
        </div>
        <div class="run-task" title="${esc(r.task)}">${esc(r.task)}</div>
        <div class="run-meta">
          <span>${fmtMs(r.wallMs)}</span>
          <span>overlap ${fmtPct(r.overlapRatio)}</span>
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
  pill.className = 'pill rua'
  pill.textContent = meta.mode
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

  renderKpiStrip(meta)
  renderEventFeed(
    events,
    frames,
    state.eventFilter,
    (idx, scroll) => playback.seek(idx, { scrollFeed: scroll, fromUser: true }),
    preserveScroll,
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
    state.detail = nextDetail
    state.detailStatus = 'ready'
    const nextCount = nextDetail.frames.length

    if (state.followLive && !state.playing && nextCount > prevFrameCount) {
      state.frameIdx = Math.max(0, nextCount - 1)
      renderEmptyOrDetail({ preserveScroll: false, scrollFeed: true })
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
    if (autoSelect && !state.selectedRunId && runs.length) {
      await selectRun(runs[0].id)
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
  if (!state.selectedRunId) {
    if (state.runs.length) await selectRun(state.runs[0].id)
    return
  }
  const affectsSelected = runIds.includes('*') || runIds.includes(state.selectedRunId)
  if (affectsSelected) {
    await refreshSelectedRunInBackground()
  }
}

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
