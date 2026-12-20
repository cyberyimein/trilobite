import { existsSync } from 'node:fs'
if (existsSync('.env')) process.loadEnvFile('.env')
const e = process.env
function positive(name: string, fallback: number) {
  const value = Number(e[name] ?? fallback)
  if (!Number.isSafeInteger(value) || value < 1) throw Error('Invalid ' + name)
  return value
}
export const config = {
  base: (e.LLM_BASE_URL || 'https://openrouter.ai/api/v1').replace(/\/$/, ''),
  key: e.LLM_API_KEY,
  model: e.LLM_MODEL || 'google/gemini-2.5-flash',
  url: (e.OSWORLD_URL || 'http://localhost:5000').replace(/\/$/, ''),
  width: positive('IMAGE_MAX_WIDTH', 1280),
  history: positive('IMAGE_HISTORY_LIMIT', 4),
  steps: positive('MAX_STEPS', 50),
  timeout: positive('MAX_WALL_TIME_SEC', 180) * 1000,
  preempt: e.PREEMPT_ON_MAJOR_CHANGE === 'true',
  cache: e.CACHE_CONTROL || 'auto',
  dashboardPort: positive('DASHBOARD_PORT', 3456),
}
