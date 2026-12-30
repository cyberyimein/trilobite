import { esc, fmtMs } from './api.js'

export function renderFrameViewer(frames, idx, eb) {
  const stage = document.getElementById('frame-stage')
  const metaEl = document.getElementById('frame-meta')
  const counter = document.getElementById('frame-counter')
  const slider = document.getElementById('frame-slider')
  const prevBtn = document.getElementById('btn-prev')
  const nextBtn = document.getElementById('btn-next')

  if (!frames.length) {
    stage.innerHTML = '<span class="frame-placeholder">No frames captured</span>'
    metaEl.innerHTML = '<span>Frame <strong>—</strong></span><span>Time <strong>—</strong></span><span>Obs <strong>—</strong></span>'
    counter.textContent = '0 / 0'
    slider.max = '0'
    slider.value = '0'
    prevBtn.disabled = true
    nextBtn.disabled = true
    return
  }

  const clamped = Math.max(0, Math.min(idx, frames.length - 1))
  const f = frames[clamped]
  const firstLine = (f.text || '').split('\n')[0].trim()
  const obsMatch = firstLine.match(/^\[ROBOT OBSERVATION #(\d+)\]\s*(.*)$/i)
  const existingImg = stage.querySelector('img')
  if (existingImg && existingImg.getAttribute('src') === f.url) {
    existingImg.alt = `Frame #${f.id}`
  } else {
    stage.innerHTML = `<img src="${esc(f.url)}" alt="Frame #${f.id}" />`
  }

  if (obsMatch) {
    metaEl.innerHTML = `
      <span>Frame <strong>#${f.id}</strong></span>
      <span>Time <strong>${fmtMs(f.t)}</strong></span>
      <span>Obs <strong>#${esc(obsMatch[1])}</strong></span>
      ${!eb && obsMatch[2] ? `<span>State <strong>${esc(obsMatch[2])}</strong></span>` : ''}
    `
  } else {
    metaEl.innerHTML = `
      <span>Frame <strong>#${f.id}</strong></span>
      <span>Time <strong>${fmtMs(f.t)}</strong></span>
      <span>Obs <strong>—</strong></span>
    `
  }

  counter.textContent = `${clamped + 1} / ${frames.length}`
  slider.max = String(frames.length - 1)
  slider.value = String(clamped)
  prevBtn.disabled = clamped <= 0
  nextBtn.disabled = clamped >= frames.length - 1
}

export function createPlaybackController(state, { onFrameChange }) {
  const playBtn = document.getElementById('btn-play')
  const prevBtn = document.getElementById('btn-prev')
  const nextBtn = document.getElementById('btn-next')
  const followBtn = document.getElementById('btn-follow')
  const slider = document.getElementById('frame-slider')

  function updateFollowButton() {
    if (!followBtn) return
    followBtn.classList.toggle('follow-active', state.followLive)
    followBtn.setAttribute('aria-pressed', String(state.followLive))
    followBtn.textContent = state.followLive ? 'Following live' : 'Follow live'
  }

  function setFollowLive(enabled) {
    state.followLive = Boolean(enabled)
    updateFollowButton()
  }

  function stopPlay() {
    state.playing = false
    if (state.playTimer) {
      clearInterval(state.playTimer)
      state.playTimer = null
    }
    playBtn.textContent = 'Play'
  }

  function seek(idx, { scrollFeed = true, fromUser = true } = {}) {
    if (!state.detail || !state.detail.frames.length) return
    if (fromUser) {
      stopPlay()
      const atTail = idx >= state.detail.frames.length - 1
      if (!atTail) setFollowLive(false)
    }
    state.frameIdx = Math.max(0, Math.min(idx, state.detail.frames.length - 1))
    onFrameChange(scrollFeed)
  }

  prevBtn.addEventListener('click', () => {
    if (!state.detail) return
    seek(state.frameIdx - 1, { scrollFeed: true, fromUser: true })
  })

  nextBtn.addEventListener('click', () => {
    if (!state.detail) return
    seek(state.frameIdx + 1, { scrollFeed: true, fromUser: true })
  })

  slider.addEventListener('input', (e) => {
    if (!state.detail) return
    seek(Number(e.target.value), { scrollFeed: true, fromUser: true })
  })

  followBtn.addEventListener('click', () => {
    const next = !state.followLive
    if (next) {
      stopPlay()
      setFollowLive(true)
      if (state.detail && state.detail.frames.length) {
        state.frameIdx = state.detail.frames.length - 1
        onFrameChange(true)
      }
    } else {
      setFollowLive(false)
      onFrameChange(false)
    }
  })

  playBtn.addEventListener('click', () => {
    if (!state.detail || state.detail.frames.length < 2) return
    if (state.playing) {
      stopPlay()
      return
    }
    setFollowLive(false)
    state.playing = true
    playBtn.textContent = 'Pause'
    if (state.frameIdx >= state.detail.frames.length - 1) {
      state.frameIdx = 0
      onFrameChange(true)
    }
    state.playTimer = setInterval(() => {
      if (!state.detail || state.frameIdx >= state.detail.frames.length - 1) {
        stopPlay()
        return
      }
      state.frameIdx++
      onFrameChange(true)
    }, 650)
  })

  updateFollowButton()
  return { stopPlay, seek, setFollowLive, updateFollowButton }
}
