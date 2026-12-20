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
  usage?: { prompt_tokens?: number; completion_tokens?: number; cost?: number }
  ttftMs?: number
  totalMs?: number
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
export function appendFrame(messages: Message[], frame: Frame, text: string) {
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
  let remaining = config.history
  for (const m of messages.slice().reverse()) {
    if (Array.isArray(m.content))
      m.content = m.content.map((p) =>
        p.type === 'image_url' && remaining-- <= 0 ? { type: 'text', text: '[image omitted]' } : p,
      )
  }
}
export class LlmError extends Error {}
export class OpenRouter implements Model {
  private async request(messages: Message[], signal: AbortSignal, params: object) {
    const cache =
      config.cache === 'true' || (config.cache === 'auto' && /claude|gemini/i.test(config.model))
    const input = messages.map((m) =>
      cache && m.role === 'system'
        ? { ...m, content: [{ type: 'text', text: m.content, cache_control: { type: 'ephemeral' } }] }
        : m,
    )
    const res = await fetch(config.base + '/chat/completions', {
      method: 'POST',
      signal,
      headers: { Authorization: 'Bearer ' + config.key, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: config.model, messages: input, ...params }),
    })
    if (!res.ok) throw new LlmError(res.status + ' ' + (await res.text()))
    return res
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
        totalMs: performance.now() - start,
      }
    } catch (e) {
      signal.throwIfAborted()
      throw new LlmError(String(e))
    }
  }
  async chatStream(messages: Message[], { signal, onDelta }: Stream) {
    const start = performance.now()
    const res = await this.request(messages, signal, {
      stream: true,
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
      if (data.error) throw new LlmError(data.error.message)
      if (data.usage) stats.usage = data.usage
      const text = data.choices?.[0]?.delta?.content
      if (text) {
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
  }
}
