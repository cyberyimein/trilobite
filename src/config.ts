import { existsSync } from 'node:fs'
import { getBrainConfig } from './brain/context.ts'
import { getCerebellumConfig } from './cerebellum/context.ts'
if (existsSync('.env')) process.loadEnvFile('.env')
const e = process.env
function positive(name: string, fallback: number) {
  const value = Number(e[name] ?? fallback)
  if (!Number.isSafeInteger(value) || value < 1) throw Error('Invalid ' + name)
  return value
}
function positiveNumber(name: string, fallback: number) {
  const value = Number(e[name] ?? fallback)
  if (!Number.isFinite(value) || value <= 0) throw Error('Invalid ' + name)
  return value
}
function list(raw?: string) {
  return (raw ?? '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
}
const providerOnly = list(e.LLM_PROVIDER_ONLY)
const providerAllowFallbacks =
  e.LLM_PROVIDER_ALLOW_FALLBACKS !== undefined && e.LLM_PROVIDER_ALLOW_FALLBACKS !== ''
    ? e.LLM_PROVIDER_ALLOW_FALLBACKS === 'true'
    : providerOnly.length > 0
      ? false
      : undefined
const model = e.LLM_MODEL || 'google/gemini-2.5-flash'
const maxTokens = positive('LLM_MAX_TOKENS', 4096)
const cache = e.CACHE_CONTROL || 'auto'
const base = (e.LLM_BASE_URL || 'https://openrouter.ai/api/v1').replace(/\/$/, '')
const observationMode = e.OBSERVATION_MODE || 'sensors'
if (!['vision', 'sensors', 'oracle'].includes(observationMode)) throw Error('Invalid OBSERVATION_MODE')
const reflexDefaultHoldProfile = e.REFLEX_DEFAULT_HOLD_PROFILE || 'normal'
if (!['off', 'fragile', 'normal', 'firm'].includes(reflexDefaultHoldProfile)) {
  throw Error('Invalid REFLEX_DEFAULT_HOLD_PROFILE')
}
const sharedProfile = {
  base,
  key: e.LLM_API_KEY,
  model,
  providerOnly,
  providerAllowFallbacks,
  cache,
}
const brainMaxTokensOverride = e.BRAIN_MAX_TOKENS !== undefined ? positive('BRAIN_MAX_TOKENS', 4096) : undefined
const cerebellumMaxTokensOverride = e.CEREBELLUM_MAX_TOKENS !== undefined ? positive('CEREBELLUM_MAX_TOKENS', 256) : undefined
let cachedBrainProfile:
  | (typeof sharedProfile & { reasoningEffort: string; maxTokens: number })
  | undefined
let cachedCerebellumProfile:
  | (typeof sharedProfile & { reasoningEffort: string; maxTokens: number })
  | undefined

export const config = {
  base,
  key: e.LLM_API_KEY,
  model,
  providerOnly,
  providerAllowFallbacks,
  reasoningEffort: e.LLM_REASONING_EFFORT?.trim() || undefined,
  url: (e.OSWORLD_URL || 'http://localhost:5000').replace(/\/$/, ''),
  width: positive('IMAGE_MAX_WIDTH', 1280),
  history: positive('IMAGE_HISTORY_LIMIT', 4),
  steps: positive('MAX_STEPS', 50),
  timeout: positive('MAX_WALL_TIME_SEC', 180) * 1000,
  preempt: e.PREEMPT_ON_MAJOR_CHANGE === 'true',
  cache,
  dashboardPort: positive('DASHBOARD_PORT', 3456),
  epochSize: positive('EPOCH_SIZE', 6),
  maxTokens,
  recapWindow: positive('RECAP_WINDOW', 5),
  allowMidflight: e.ALLOW_MIDFLIGHT_FRAME === 'true',
  batchActions: e.BATCH_ACTIONS !== 'false',
  rulerOverlay: e.RULER_OVERLAY !== 'false',
  verifyBeforeDone: e.VERIFY_BEFORE_DONE !== 'false',
  protocol: (e.MODE2_PROTOCOL || 'rolling') as 'rolling' | 'plain',
  get brain() {
    if (!cachedBrainProfile) {
      const defaults = getBrainConfig().model
      cachedBrainProfile = {
        ...sharedProfile,
        model: e.BRAIN_MODEL || model,
        reasoningEffort: e.BRAIN_REASONING_EFFORT?.trim() || defaults.reasoningEffort,
        maxTokens: brainMaxTokensOverride ?? defaults.maxTokens,
      }
    }
    return cachedBrainProfile
  },
  get cerebellum() {
    if (!cachedCerebellumProfile) {
      const defaults = getCerebellumConfig().model
      cachedCerebellumProfile = {
        ...sharedProfile,
        model: e.CEREBELLUM_MODEL || model,
        reasoningEffort: e.CEREBELLUM_REASONING_EFFORT?.trim() || defaults.reasoningEffort,
        maxTokens: cerebellumMaxTokensOverride ?? defaults.maxTokens,
      }
    }
    return cachedCerebellumProfile
  },
  maniskillUrl: (e.MANISKILL_URL || 'http://127.0.0.1:8000').replace(/\/$/, ''),
  maniskillTask: e.MANISKILL_TASK || 'PickCube-v1',
  ruaServerToken: e.RUA_SERVER_TOKEN || undefined,
  fastFps: positiveNumber('FAST_FPS', 3),
  wakeCoalesceMs: positive('WAKE_COALESCE_MS', 400),
  maxStepCm: positiveNumber('MAX_STEP_CM', 8),
  reflexForceStopN: positiveNumber('REFLEX_FORCE_STOP_N', 15),
  reflexTouchStopN: positiveNumber('REFLEX_TOUCH_STOP_N', 2.5),
  reflexDefaultHoldProfile: reflexDefaultHoldProfile as 'off' | 'fragile' | 'normal' | 'firm',
  observationMode: observationMode as 'vision' | 'sensors' | 'oracle',
}
