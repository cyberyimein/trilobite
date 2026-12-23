import { setTimeout as sleep } from 'node:timers/promises'
import { config } from './config.ts'
import type { Frame } from './env.ts'
export type Call = { id: string; type: 'function'; function: { name: string; arguments: string } }
type Part = { type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }
export type Message = {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string | Part[] | null
  tool_calls?: Call[]
  tool_call_id?: string
}
export type Stats = {
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
    reasoning_tokens?: number
    completion_tokens_details?: { reasoning_tokens?: number }
    cost?: number
    prompt_tokens_details?: { cached_tokens?: number }
  }
  provider?: string
  ttftMs?: number
  totalMs?: number
}
export type LlmProfile = {
  base?: string
  key?: string
  model?: string
  providerOnly?: string[]
  providerAllowFallbacks?: boolean
  reasoningEffort?: string
  maxTokens?: number
  cache?: string
}
type Stream = { signal: AbortSignal; onDelta: (text: string) => void }
export interface Model {
  chat(
    messages: Message[],
    tools: object[],
    signal: AbortSignal,
  ): Promise<Stats & { content?: string | null; tool_calls?: Call[] }>
  chatStream(messages: Message[], options: Stream): Promise<Stats>
}
export function pruneOldImages(messages: Message[], limit = config.history) {
  let remaining = limit
  for (const m of messages.slice().reverse()) {
    if (Array.isArray(m.content))
      m.content = m.content.map((p) =>
        p.type === 'image_url' && remaining-- <= 0 ? { type: 'text', text: '[image omitted]' } : p,
      )
  }
}
export function estimateTextChars(messages: Message[]): number {
  let total = 0
  for (let i = 2; i < messages.length; i++) {
    const c = messages[i].content
    if (typeof c === 'string') total += c.length
    else if (Array.isArray(c)) {
      for (const p of c) if (p.type === 'text') total += p.text.length
    }
  }
  return total
}
export function countUserTurns(messages: Message[]): number {
  let count = 0
  for (let i = 2; i < messages.length; i++) {
    const m = messages[i]
    if (m.role === 'user' && !(typeof m.content === 'string' && m.content.startsWith('[EPISODE_MEMORY]'))) {
      count++
    }
  }
  return count
}
export function sanitizeLatestInspectOutput(messages: Message[]) {
  for (let i = messages.length - 1; i >= 2; i--) {
    const m = messages[i]
    if (m.role !== 'user') continue
    const strip = (t: string) => {
      const idx = t.indexOf('[INSPECT_OUTPUT]')
      if (idx < 0) return t
      return (
        t.slice(0, idx) +
        '[INSPECT_OUTPUT omitted after upstream safety filter; re-query a smaller targeted slice if needed]'
      )
    }
    if (typeof m.content === 'string') m.content = strip(m.content)
    else if (Array.isArray(m.content)) {
      m.content = m.content.map((p) => (p.type === 'text' ? { ...p, text: strip(p.text) } : p))
    }
    break
  }
}
export function appendFrame(messages: Message[], frame: Frame, text: string, prune = true) {
  messages.push({
    role: 'user',
    content: [
      { type: 'text', text },
      {
        type: 'image_url',
        image_url: { url: 'data:image/jpeg;base64,' + frame.jpeg.toString('base64') },
      },
    ],
  })
  if (prune) pruneOldImages(messages, config.history)
}
export function stripRecapSection(text: string): string {
  const lines = text.split('\n')
  const out: string[] = []
  let skipping = false
  for (const line of lines) {
    const trimmed = line.trim()
    if (/^@(?:recap|facts):?$/i.test(trimmed)) {
      skipping = true
      continue
    }
    if (/^@(?:act|plan):?$/i.test(trimmed)) {
      skipping = false
      out.push(line)
      continue
    }
    if (!skipping) out.push(line)
  }
  return out.join('\n').trim() || text.trim()
}
export function compactEpochMessages(
  messages: Message[],
  memoryText: string,
  keepRecentFrames = 2,
) {
  if (messages.length <= 2) return
  const head = messages.slice(0, 2)
  const rest = messages.slice(2).filter((m) => !(m.role === 'user' && typeof m.content === 'string' && m.content.startsWith('[EPISODE_MEMORY]')))
  const frameIndices: number[] = []
  for (let i = 0; i < rest.length; i++) {
    if (rest[i].role === 'user') frameIndices.push(i)
  }
  const keepFrom =
    frameIndices.length > keepRecentFrames ? frameIndices[frameIndices.length - keepRecentFrames] : 0
  const kept = rest.slice(keepFrom).map((m, idx, arr) => {
    if (m.role === 'assistant' && typeof m.content === 'string' && idx < arr.length - 1) {
      return { ...m, content: stripRecapSection(m.content) }
    }
    return m
  })
  const next: Message[] = [...head]
  if (memoryText.trim()) next.push({ role: 'user', content: '[EPISODE_MEMORY]\n' + memoryText.trim() })
  next.push(...kept)
  pruneOldImages(next, config.history)
  messages.splice(0, messages.length, ...next)
}
export class LlmError extends Error {}
function isRetryableStatus(status: number) {
  return status === 408 || status === 429 || (status >= 500 && status <= 504)
}
export class OpenRouter implements Model {
  constructor(private profile?: LlmProfile) {}
  private settings(): Required<Pick<LlmProfile, 'base' | 'model' | 'providerOnly' | 'cache' | 'maxTokens'>> &
    Pick<LlmProfile, 'key' | 'providerAllowFallbacks' | 'reasoningEffort'> {
    return {
      base: this.profile?.base ?? config.base,
      key: this.profile?.key ?? config.key,
      model: this.profile?.model ?? config.model,
      providerOnly: this.profile?.providerOnly ?? config.providerOnly,
      providerAllowFallbacks: this.profile?.providerAllowFallbacks ?? config.providerAllowFallbacks,
      reasoningEffort: this.profile?.reasoningEffort ?? config.reasoningEffort,
      maxTokens: this.profile?.maxTokens ?? config.maxTokens,
      cache: this.profile?.cache ?? config.cache,
    }
  }
  private async request(messages: Message[], signal: AbortSignal, params: object) {
    const settings = this.settings()
    const cache =
      settings.cache === 'true' ||
      (settings.cache === 'auto' &&
        (/claude|gemini/i.test(settings.model) ||
          settings.providerOnly.some((p) => /vertex|anthropic/i.test(p))))
    let prevUserIdx = -1
    if (cache) {
      let seen = 0
      for (let i = messages.length - 1; i >= 0; i--) {
        if (messages[i].role === 'user' && ++seen === 2) {
          prevUserIdx = i
          break
        }
      }
    }
    const input = messages.map((m, idx) => {
      if (!cache) return m
      if (m.role === 'system') {
        return { ...m, content: [{ type: 'text', text: m.content, cache_control: { type: 'ephemeral' } }] }
      }
      if (idx === prevUserIdx) {
        if (typeof m.content === 'string') {
          return { ...m, content: [{ type: 'text', text: m.content, cache_control: { type: 'ephemeral' } }] }
        }
        if (Array.isArray(m.content) && m.content.length) {
          return {
            ...m,
            content: m.content.map((part, pIdx) =>
              pIdx === m.content!.length - 1 ? { ...part, cache_control: { type: 'ephemeral' } } : part,
            ),
          }
        }
      }
      return m
    })
    const provider =
      settings.providerOnly.length || settings.providerAllowFallbacks !== undefined
        ? {
            ...(settings.providerOnly.length && { only: settings.providerOnly }),
            ...(settings.providerAllowFallbacks !== undefined && {
              allow_fallbacks: settings.providerAllowFallbacks,
            }),
          }
        : undefined
    let lastError: unknown
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const res = await fetch(settings.base + '/chat/completions', {
          method: 'POST',
          signal,
          headers: { Authorization: 'Bearer ' + settings.key, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: settings.model,
            messages: input,
            ...(provider && { provider }),
            ...(settings.reasoningEffort && { reasoning: { effort: settings.reasoningEffort } }),
            ...params,
          }),
        })
        if (res.ok) return res
        const body = await res.text()
        const err = new LlmError(res.status + ' ' + body)
        if (!isRetryableStatus(res.status) || attempt === 2) throw err
        lastError = err
      } catch (err) {
        signal.throwIfAborted()
        if (err instanceof LlmError && attempt === 2) throw err
        if (err instanceof LlmError && !/^(?:408|429|50[0-4])\b/.test(err.message)) throw err
        lastError = err
        if (attempt === 2) throw err instanceof LlmError ? err : new LlmError(String(err))
      }
      await sleep(300 * 3 ** attempt, undefined, { signal })
    }
    throw lastError instanceof LlmError ? lastError : new LlmError(String(lastError))
  }
  async chat(messages: Message[], tools: object[], signal: AbortSignal) {
    const start = performance.now()
    try {
      const data = await (await this.request(messages, signal, { tools })).json()
      const message = data.choices?.[0]?.message
      if (!message) throw new LlmError(data.error?.message ?? 'Missing response')
      return {
        content: message.content,
        tool_calls: message.tool_calls,
        usage: data.usage,
        provider: typeof data.provider === 'string' ? data.provider : undefined,
        totalMs: performance.now() - start,
      }
    } catch (e) {
      signal.throwIfAborted()
      throw e instanceof LlmError ? e : new LlmError(String(e))
    }
  }
  async chatStream(messages: Message[], { signal, onDelta }: Stream) {
    const start = performance.now()
    let lastError: unknown
    for (let attempt = 0; attempt < 3; attempt++) {
      let emitted = false
      try {
        const res = await this.request(messages, signal, {
          stream: true,
          max_tokens: this.settings().maxTokens,
          stream_options: { include_usage: true },
        })
        if (!res.body) throw new LlmError('Missing SSE body')
        const stats: Stats = {}
        const decoder = new TextDecoder()
        let buffer = ''
        function handle(line: string) {
          if (!line.startsWith('data:')) return
          const value = line.slice(5).trim()
          if (value === '[DONE]') return true
          if (!value) return
          const data = JSON.parse(value)
          if (data.error) throw new LlmError(data.error.message || JSON.stringify(data.error))
          if (typeof data.provider === 'string') stats.provider = data.provider
          if (data.usage) stats.usage = data.usage
          const text = data.choices?.[0]?.delta?.content
          if (text) {
            emitted = true
            stats.ttftMs ??= performance.now() - start
            onDelta(text)
          }
        }
        outer: for await (const chunk of res.body) {
          const lines = (buffer + decoder.decode(chunk, { stream: true })).split('\n')
          buffer = lines.pop()!
          for (const line of lines)
            if (handle(line)) {
              buffer = ''
              break outer
            }
        }
        handle(buffer + decoder.decode())
        stats.totalMs = performance.now() - start
        return stats
      } catch (err) {
        signal.throwIfAborted()
        lastError = err
        const policyFlag = /usage policy|flagged|Invalid prompt/i.test(String(err))
        if (emitted || policyFlag || attempt === 2)
          throw err instanceof LlmError ? err : new LlmError(String(err))
        await sleep(400 * 2 ** attempt, undefined, { signal })
      }
    }
    throw lastError instanceof LlmError ? lastError : new LlmError(String(lastError))
  }
}
