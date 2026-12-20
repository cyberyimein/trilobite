import { config } from './config.ts'
import { appendFrame, type Message, type Model } from './llm.ts'
import { StreamingOpcodeParser } from './opcode.ts'
import { ActionQueue } from './action-queue.ts'
import { ScreenWatcher } from './screen-watch.ts'
import type { DesktopEnv, Frame } from './env.ts'
import type { Trace } from './trace.ts'

const prompt = `Operate the desktop. Return only one command per line. Coordinates are 0..1000 from top left. Red crosshair marks cursor. Do not repeat pending actions.
Examples of allowed syntax:
move 500,320
click left
click 500,320
double_click 500,320
right_click 500,320
down left
up left
drag 100,200 500,400
type "hello world"
key enter
hotkey ctrl+c
scroll 0,-3
wait 500
sync
done
fail "reason"
Use JSON strings. Wait at most 5000 ms. End a batch with sync to inspect results. Use done only after verifying success.`

export async function mode2(
  task: string,
  env: DesktopEnv,
  llm: Pick<Model, 'chatStream'>,
  trace: Trace,
  preempt = config.preempt,
) {
  const messages: Message[] = [
    { role: 'system', content: prompt },
    { role: 'user', content: task },
  ]
  const stop = new AbortController()
  const signal = AbortSignal.any([stop.signal, AbortSignal.timeout(config.timeout)])
  const watcher = new ScreenWatcher()
  const settle = () => watcher.settle(performance.now())
  const queue = new ActionQueue((a) => trace.execute(env, a, signal), settle)
  let step = 0
  let current: AbortController | undefined
  let active: Promise<void> | undefined
  let streaming = false
  let finish!: (result: string) => void, fail!: (error: unknown) => void
  const outcome = new Promise<string>((resolve, reject) => {
    finish = resolve
    fail = reject
  })

  async function generate(controller: AbortController) {
    const streamSignal = AbortSignal.any([signal, controller.signal])
    const parser = new StreamingOpcodeParser()
    let syncing = false
    let output = '',
      terminal: string | undefined
    function onDelta(chunk: string) {
      if (streamSignal.aborted) return
      output += chunk
      for (const item of parser.feed(chunk)) {
        if ('error' in item) {
          trace.validation(false, item.error)
          queue.reject(item.error)
        } else if (item.op === 'sync') syncing = true
        else if (item.op === 'done' || item.op === 'fail') {
          terminal = item.op === 'done' ? 'done' : 'fail ' + item.text
          syncing = true
        } else {
          trace.validation(true, item)
          watcher.busy()
          queue.enqueue(item)
        }
      }
    }
    try {
      streaming = true
      await trace.infer(() => llm.chatStream(messages, { signal: streamSignal, onDelta }))
      onDelta('\n')
    } catch (error) {
      if (!controller.signal.aborted) throw error
    }
    streaming = false
    if (output) messages.push({ role: 'assistant', content: output })
    if (controller.signal.aborted) terminal = undefined
    if (syncing || terminal || step >= config.steps) await queue.idle()
    if (terminal || step >= config.steps) finish(terminal ?? 'step limit')
    else if (syncing && !queue.busy) settle()
    current = undefined
  }
  function visit(frame: Frame, gray: Buffer, { reason, ratio }: ReturnType<ScreenWatcher['observe']>) {
    if (current) {
      if (streaming && preempt && ratio > 0.15 && !current.signal.aborted) {
        current.abort()
        queue.cancelQueued()
        trace.event('preempt', { ratio })
      }
      return
    }
    if (!reason || step >= config.steps) return
    watcher.sent(gray, performance.now())
    step++
    const seconds = (trace.elapsed() / 1000).toFixed(1)
    const percent = (ratio * 100).toFixed(1)
    const text = `[FRAME #${step} t=${seconds}s diff=${percent}% cursor=${frame.cursor}]\n${queue.drainReport()}`
    trace.frame(frame, text)
    appendFrame(messages, frame, text)
    current = new AbortController()
    active = generate(current).catch(fail)
  }
  const polling = watcher.poll(env, signal, visit).then(() => fail(signal.reason), fail)
  try {
    return await outcome
  } finally {
    stop.abort()
    queue.cancelQueued()
    await Promise.all([polling, active, queue.idle()])
  }
}
