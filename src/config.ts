import { existsSync } from 'node:fs'
if (existsSync('.env')) process.loadEnvFile('.env')
const e = process.env
function positive(name: string, fallback: number) {
  const value = Number(e[name] ?? fallback)
  if (!Number.isSafeInteger(value) || value < 1) throw Error('Invalid ' + name)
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
export const config = {
  base: (e.LLM_BASE_URL || 'https://openrouter.ai/api/v1').replace(/\/$/, ''),
  key: e.LLM_API_KEY,
  model: e.LLM_MODEL || 'google/gemini-2.5-flash',
  providerOnly,
  providerAllowFallbacks,
  reasoningEffort: e.LLM_REASONING_EFFORT?.trim() || undefined,
  url: (e.OSWORLD_URL || 'http://localhost:5000').replace(/\/$/, ''),
  width: positive('IMAGE_MAX_WIDTH', 1280),
  history: positive('IMAGE_HISTORY_LIMIT', 4),
  steps: positive('MAX_STEPS', 50),
  timeout: positive('MAX_WALL_TIME_SEC', 180) * 1000,
  preempt: e.PREEMPT_ON_MAJOR_CHANGE === 'true',
  cache: e.CACHE_CONTROL || 'auto',
  dashboardPort: positive('DASHBOARD_PORT', 3456),
  epochSize: positive('EPOCH_SIZE', 6),
  maxTokens: positive('LLM_MAX_TOKENS', 4096),
  recapWindow: positive('RECAP_WINDOW', 5),
  allowMidflight: e.ALLOW_MIDFLIGHT_FRAME === 'true',
  batchActions: e.BATCH_ACTIONS !== 'false',
  rulerOverlay: e.RULER_OVERLAY !== 'false',
  verifyBeforeDone: e.VERIFY_BEFORE_DONE !== 'false',
  protocol: (e.MODE2_PROTOCOL || 'rolling') as 'rolling' | 'plain',
}
