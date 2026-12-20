import { setTimeout as sleep } from 'node:timers/promises'
import { config } from './config.ts'
import { appendFrame, type Message, type Model } from './llm.ts'
import { ToolRegistry } from './tools.ts'
import type { DesktopEnv } from './env.ts'
import type { Trace } from './trace.ts'

export async function mode1(task: string, env: DesktopEnv, llm: Pick<Model, 'chat'>, trace: Trace) {
  const signal = AbortSignal.timeout(config.timeout)
  const tools = new ToolRegistry(
    (a) => trace.execute(env, a, signal),
    (ok, detail) => trace.validation(ok, detail),
  )
  const messages: Message[] = [
    {
      role: 'system',
      content:
        'Control the desktop using tools. Coordinates are 0..1000 from top left. Red crosshair marks cursor. Call finish after verifying success.',
    },
    { role: 'user', content: task },
  ]
  for (let step = 1; step <= config.steps; step++) {
    const frame = await env.captureScreenshot(signal)
    const text = '[FRAME #' + step + ' cursor=' + frame.cursor + ']'
    trace.frame(frame, text)
    appendFrame(messages, frame, text)
    const result = await trace.infer(() => llm.chat(messages, tools.openaiSpecs(), signal))
    const calls = result.tool_calls ?? []
    messages.push({
      role: 'assistant',
      content: result.content ?? null,
      ...(calls.length && { tool_calls: calls }),
    })
    for (const call of calls) {
      signal.throwIfAborted()
      const content = await tools.run(call)
      messages.push({ role: 'tool', tool_call_id: call.id, content })
      if (tools.finished) return 'done'
      await sleep(400, undefined, { signal })
    }
  }
  return 'step limit'
}
