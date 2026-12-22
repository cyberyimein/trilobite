import { setTimeout as sleep } from 'node:timers/promises'
import { config } from './config.ts'
import { renderZoomCrop, type DesktopEnv, type Frame } from './env.ts'
import { LoopGuard, OSWORLD_DESKTOP_TIPS, VERIFY_DONE_PROMPT } from './guard.ts'
import { appendFrame, type Message, type Model } from './llm.ts'
import { actionPoint } from './opcode.ts'
import { diff, grayscale } from './screen-watch.ts'
import { ToolRegistry } from './tools.ts'
import type { Trace } from './trace.ts'

const mode1Prompt = `Control the Ubuntu desktop using tools to complete the user task accurately.
${OSWORLD_DESKTOP_TIPS}
Call finish only after visually verifying that all task requirements are complete and saved.`

export async function mode1(task: string, env: DesktopEnv, llm: Pick<Model, 'chat'>, trace: Trace) {
  const signal = AbortSignal.timeout(config.timeout)
  const tools = new ToolRegistry(
    (a) => trace.execute(env, a, signal),
    (ok, detail) => trace.validation(ok, detail),
    async (cmd) => {
      const out = env.inspect ? await env.inspect(cmd, signal) : '(inspect unavailable)'
      trace.guard('inspect', `$ ${cmd.slice(0, 120)}\n${out.slice(0, 400)}`)
      return out
    },
  )
  const guard = new LoopGuard()
  const messages: Message[] = [
    { role: 'system', content: mode1Prompt },
    { role: 'user', content: task },
  ]
  let prevGray: Buffer | undefined
  let lastFrame: Frame | undefined
  let lastPoint: { x: number; y: number } | undefined
  let hadMutatingLastTurn = false
  let verifiedSinceLastMutation = true
  let pendingVerify = false

  for (let step = 1; step <= config.steps; step++) {
    let frame: Frame
    let text: string
    if (tools.pendingZoom && lastFrame) {
      const z = tools.pendingZoom
      tools.pendingZoom = undefined
      const zoomed = await renderZoomCrop(lastFrame, z.x, z.y, z.radius)
      frame = zoomed.frame
      const { x0, y0, x1, y1 } = zoomed.box
      text = `[ZOOM_FRAME #${step} screen=${frame.width}x${frame.height} region=${x0},${y0}..${x1},${y1} cursor=${frame.cursor}]\nGlobal pixel coordinates (0..${frame.width}, 0..${frame.height}) are labeled on the grid.`
      trace.guard('zoom', `${z.x},${z.y} r=${z.radius}`)
    } else {
      frame = await env.captureScreenshot(signal)
      lastFrame = frame
      tools.setBounds({ width: frame.width, height: frame.height })
      const gray = await grayscale(frame.raw ?? frame.jpeg)
      const lines = [`[FRAME #${step} screen=${frame.width}x${frame.height} cursor=${frame.cursor}]`]
      if (prevGray && hadMutatingLastTurn) {
        const d = diff(
          prevGray,
          gray,
          lastPoint ? { ...lastPoint, width: frame.width, height: frame.height } : undefined,
        )
        lines[0] = `[FRAME #${step} diff=${(d.ratio * 100).toFixed(1)}% screen=${frame.width}x${frame.height} cursor=${frame.cursor}]`
        const { stuck, loop } = guard.check(d.changed, true)
        if (stuck) {
          trace.guard('stuck', stuck)
          lines.push(stuck)
        }
        if (loop) {
          trace.guard('loop', loop)
          lines.push(loop)
        }
      }
      if (pendingVerify) {
        lines.push(VERIFY_DONE_PROMPT)
        pendingVerify = false
      }
      prevGray = gray
      text = lines.join('\n')
    }
    trace.frame(frame, text)
    appendFrame(messages, frame, text)
    const result = await trace.infer(() => llm.chat(messages, tools.openaiSpecs(), signal))
    const calls = result.tool_calls ?? []
    messages.push({
      role: 'assistant',
      content: result.content ?? null,
      ...(calls.length && { tool_calls: calls }),
    })
    tools.resetTurn()
    for (const call of calls) {
      signal.throwIfAborted()
      const hasPriorActions = tools.lastActions.length > 0
      const interceptFinish =
        call.function.name === 'finish' &&
        config.verifyBeforeDone &&
        step < config.steps &&
        (hasPriorActions || (!verifiedSinceLastMutation && step >= 4))
      const content = await tools.run(call, { interceptFinish })
      messages.push({ role: 'tool', tool_call_id: call.id, content })
      if (interceptFinish) {
        pendingVerify = true
        verifiedSinceLastMutation = true
        trace.guard('verify_done', 'intercepted premature finish for final verification')
      }
      if (tools.finished) return 'done'
      if (call.function.name !== 'zoom' && call.function.name !== 'inspect')
        await sleep(400, undefined, { signal })
    }
    hadMutatingLastTurn = guard.recordTurn(tools.lastActions)
    if (hadMutatingLastTurn) verifiedSinceLastMutation = false
    for (const a of tools.lastActions) {
      const pt = actionPoint(a)
      if (pt) lastPoint = pt
    }
  }
  return 'step limit'
}
