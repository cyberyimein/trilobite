import { config } from './config.ts'
import { renderZoomCrop, type DesktopEnv, type Frame } from './env.ts'
import { LoopGuard, OSWORLD_DESKTOP_TIPS, VERIFY_DONE_PROMPT } from './guard.ts'
import {
  appendFrame,
  compactEpochMessages,
  countUserTurns,
  estimateTextChars,
  pruneOldImages,
  sanitizeLatestInspectOutput,
  type Message,
  type Model,
} from './llm.ts'
import { actionPoint, format, StreamingOpcodeParser, type Action } from './opcode.ts'
import { ActionQueue } from './action-queue.ts'
import { ScreenWatcher } from './screen-watch.ts'
import type { Trace } from './trace.ts'

function buildPrompt() {
  const syntax = `Allowed commands in @act (one per line, JSON strings for text, inline # comments allowed):
move 500,320
click left
click 500,320
click right 500,320
double_click 500,320
triple_click 500,320
right_click 500,320
down left
up left
drag 100,200 500,400
type "hello world"
paste "long text, Unicode, or multiline\\nstring"
paste_terminal "command or text for terminal"
key enter
hotkey ctrl+s
key_down ctrl
key_up ctrl
scroll 500,500 0,-3
scroll 0,-3
wait 500
zoom 500,320 150
inspect "ls -la ~/Desktop"
sync
done
fail "reason"
Notes: Coordinates are exact screenshot pixels matching screen=WxH (0..width, 0..height). Never write prose inside @act (put thoughts in @recap/@plan or prefix with #). scroll dy is wheel notches (negative scrolls down). Wait at most 5000 ms. Do not repeat pending actions.`

  if (config.protocol === 'plain') {
    return `Operate the Ubuntu desktop. Return one command per line.
${OSWORLD_DESKTOP_TIPS}
${syntax}
End a batch with sync to inspect results. Use done only after visually verifying success.`
  }

  return `Operate the Ubuntu desktop using the Rolling Script streaming protocol.
${OSWORLD_DESKTOP_TIPS}

Output format for each turn:
@recap
0. [milestone] <one-line summary of earlier completed milestones, if any>
1. [ok|fail] <brief semantic summary of recent step, aligned with COMPLETED_ACTIONS / diff>
(Keep @recap concise: at most ${config.recapWindow} recent steps. Never fake [ok] when an action failed or diff was 0.0%.)
@act
<1 to 5 streaming commands, optionally with trailing # short semantic comment>
@plan
- in_flight: <what this @act batch is attempting>
- verify_next: <what visual change to confirm on the next frame>
- remaining: <short list of remaining subgoals>
@facts
<Append or update newly extracted task data (IDs, dates, times, locations, paths, rules, values, checklist [ ]/[x]). Earlier facts are preserved automatically—you only need to write new or updated lines; omit @facts if nothing changed.>
sync

Batching & pacing rules:
- Stream deterministic combos together (e.g. click input -> hotkey ctrl+a -> type "..." -> key enter -> @plan -> sync).
- Always sync right after opening an app, menu, dialog, or clicking an uncertain target—never guess coordinates of UI that is not yet visible.
- Write @plan (and @facts when updated) after @act and before sync so memory updates overlap with GUI execution.
- CRITICAL: Output ONLY ONE turn per response and stop generating IMMEDIATELY after sync (or done / fail). Never emit a second @recap, @act, @plan, or @facts block in the same response.
- Use done ONLY after seeing an updated screen that confirms every task requirement (and all edits saved).

${syntax}`
}

function factKey(line: string): string | null {
  const m = line.match(/^[-*•]?\s*([^:：]{2,48})[:：]\s+\S/)
  return m ? m[1].trim().toLowerCase() : null
}

export function mergeFacts(existing: string[], incoming: string[], maxLines = 60, maxChars = 6000): string[] {
  const merged = existing.map((l) => l.trim()).filter(Boolean)
  for (const raw of incoming) {
    const line = raw.trim()
    if (!line || /^-?\s*none\.?$/i.test(line)) continue
    const norm = line.toLowerCase()
    if (merged.some((e) => e.toLowerCase() === norm)) continue
    const key = factKey(line)
    if (key) {
      const idx = merged.findIndex((e) => factKey(e) === key)
      if (idx >= 0) {
        merged[idx] = line
        continue
      }
    }
    merged.push(line)
  }
  while (merged.length > maxLines) merged.shift()
  let chars = merged.reduce((sum, l) => sum + l.length, 0)
  while (merged.length > 1 && chars > maxChars) {
    chars -= merged.shift()!.length
  }
  return merged
}

function buildEpisodeMemory(facts: string[], recap: string[], plan: string[], recentActions: string[]) {
  const parts: string[] = []
  if (facts.length) parts.push('Verified facts (persistent ledger):\n' + facts.join('\n'))
  if (recap.length) parts.push('Recent trajectory:\n' + recap.slice(-config.recapWindow - 1).join('\n'))
  if (plan.length) parts.push('Latest plan:\n' + plan.slice(-6).join('\n'))
  if (!recap.length && recentActions.length)
    parts.push('Recent executed actions:\n- ' + recentActions.slice(-8).join('\n- '))
  return parts.join('\n\n')
}

export async function mode2(
  task: string,
  env: DesktopEnv,
  llm: Pick<Model, 'chatStream'>,
  trace: Trace,
  preempt = config.preempt,
) {
  const messages: Message[] = [
    { role: 'system', content: buildPrompt() },
    { role: 'user', content: task },
  ]
  const stop = new AbortController()
  const signal = AbortSignal.any([stop.signal, AbortSignal.timeout(config.timeout)])
  const watcher = new ScreenWatcher()
  const guard = new LoopGuard()
  const settle = () => watcher.settle(performance.now())
  const executeBatch =
    config.batchActions && env.executeBatch
      ? (actions: Action[]) => trace.executeBatch(env, actions, signal)
      : undefined
  const inspectOutputs: { command: string; output: string }[] = []
  const queue = new ActionQueue(
    async (a) => {
      if (a.op === 'inspect') {
        const out = env.inspect ? await env.inspect(a.command, signal) : '(inspect unavailable)'
        inspectOutputs.push({ command: a.command, output: out })
        trace.guard('inspect', `$ ${a.command.slice(0, 120)}\n${out.slice(0, 400)}`)
        return
      }
      await trace.execute(env, a, signal)
    },
    settle,
    executeBatch,
    (a) => {
      const pt = actionPoint(a)
      if (pt) watcher.setFocus({ ...pt, width: latestFrame?.width, height: latestFrame?.height })
    },
  )

  let step = 0
  let zoomCount = 0
  let epochImages = 0
  let current: AbortController | undefined
  let active: Promise<void> | undefined
  let streaming = false
  let latestFrame: Frame | undefined
  let pendingZoom: { x: number; y: number; radius: number } | undefined
  let pendingVerify = false
  let verifiedSinceLastMutation = true
  let hadMutatingLastTurn = false
  let latestFacts: string[] = []
  let latestRecap: string[] = []
  let latestPlan: string[] = []
  const epochActions: string[] = []
  let finish!: (result: string) => void, fail!: (error: unknown) => void
  const outcome = new Promise<string>((resolve, reject) => {
    finish = resolve
    fail = reject
  })

  async function generate(controller: AbortController) {
    const streamSignal = AbortSignal.any([signal, controller.signal])
    let parser = new StreamingOpcodeParser(
      latestFrame ? { width: latestFrame.width, height: latestFrame.height } : undefined,
    )
    const turnActions: Action[] = []
    let turnZoom: { x: number; y: number; radius: number } | undefined
    let syncing = false
    let output = '',
      cleanOutput = '',
      runawayAborted = false,
      terminal: string | undefined

    function onDelta(chunk: string) {
      if (streamSignal.aborted) return
      output += chunk
      if (output.length > 10000) {
        runawayAborted = true
        controller.abort()
        return
      }
      for (const item of parser.feed(chunk)) {
        if ('error' in item) {
          trace.validation(false, item.error)
          queue.reject(item.error)
        } else if (item.op === 'sync') syncing = true
        else if (item.op === 'done' || item.op === 'fail') {
          terminal = item.op === 'done' ? 'done' : 'fail ' + item.text
          syncing = true
        } else if (item.op === 'zoom') {
          trace.validation(true, item)
          turnZoom = { x: item.x, y: item.y, radius: item.radius }
        } else {
          trace.validation(true, item)
          watcher.busy()
          turnActions.push(item)
          epochActions.push(format(item))
          queue.enqueue(item)
        }
      }
      if (parser.duplicateTurn) {
        runawayAborted = true
        controller.abort()
        return
      }
      cleanOutput += chunk
    }

    try {
      streaming = true
      await trace.infer(() => llm.chatStream(messages, { signal: streamSignal, onDelta }))
      onDelta('\n')
    } catch (error) {
      const msg = String(error)
      if (!controller.signal.aborted && /usage policy|flagged|Invalid prompt/i.test(msg)) {
        const memory = buildEpisodeMemory(latestFacts, latestRecap, latestPlan, epochActions)
        compactEpochMessages(messages, memory, 1)
        sanitizeLatestInspectOutput(messages)
        epochImages = 2
        if (turnActions.length === 0) {
          trace.guard('policy_retry', 'compacting context and sanitizing inspect output after upstream policy flag')
          parser = new StreamingOpcodeParser(
            latestFrame ? { width: latestFrame.width, height: latestFrame.height } : undefined,
          )
          output = ''
          cleanOutput = ''
          syncing = false
          runawayAborted = false
          terminal = undefined
          turnZoom = undefined
          await trace.infer(() => llm.chatStream(messages, { signal: streamSignal, onDelta }))
          onDelta('\n')
        } else {
          trace.guard(
            'policy_retry',
            `recovered from mid-stream policy flag after queueing ${turnActions.length} action(s)`,
          )
        }
      } else if (!controller.signal.aborted) {
        throw error
      }
    }
    streaming = false

    const realFacts = parser.facts.filter((l) => !/^-?\s*none\.?$/i.test(l.trim()))
    if (realFacts.length) latestFacts = mergeFacts(latestFacts, realFacts)
    if (parser.recap.length) latestRecap = parser.recap.slice()
    if (parser.plan.length) latestPlan = parser.plan.slice()
    trace.memory(parser.recap, parser.plan, realFacts)

    const preempted = controller.signal.aborted && !runawayAborted
    if (runawayAborted) {
      trace.guard(
        parser.duplicateTurn ? 'duplicate_turn' : 'loop',
        parser.duplicateTurn ? 'stopped duplicate section block after sync' : 'aborted runaway stream (>10k chars)',
      )
    }
    const saved = (cleanOutput || output)
      .replace(/\n@(?:recap|act|plan|facts):?\s*$/i, '')
      .slice(0, 6000)
      .trim()
    if (saved) {
      messages.push({
        role: 'assistant',
        content: preempted ? saved + '\n[STREAM_INTERRUPTED_BY_SCREEN_CHANGE]' : saved,
      })
    }
    if (preempted) {
      terminal = undefined
      turnZoom = undefined
    }

    hadMutatingLastTurn = guard.recordTurn(turnActions)
    if (hadMutatingLastTurn) verifiedSinceLastMutation = false
    const shouldWait =
      syncing ||
      Boolean(terminal) ||
      Boolean(turnZoom) ||
      step >= config.steps ||
      (!config.allowMidflight && turnActions.length > 0)
    if (shouldWait) await queue.idle()

    const needsVerify =
      terminal === 'done' &&
      config.verifyBeforeDone &&
      step < config.steps &&
      (turnActions.length > 0 || (!verifiedSinceLastMutation && step >= 4))
    if (needsVerify) {
      terminal = undefined
      pendingVerify = true
      verifiedSinceLastMutation = true
      trace.guard('verify_done', 'intercepted done for final deliverable verification')
      settle()
    }

    const maxZooms = Math.max(40, Math.floor(config.steps / 4))
    if (terminal || step >= config.steps) finish(terminal ?? 'step limit')
    else if (turnZoom && zoomCount < maxZooms) pendingZoom = turnZoom
    else if ((syncing || !config.allowMidflight) && !queue.busy) settle()
    current = undefined
  }

  function drainInspectSection() {
    if (!inspectOutputs.length) return undefined
    const drained = inspectOutputs.splice(0)
    return '[INSPECT_OUTPUT]\n' + drained.map((x) => `$ ${x.command}\n${x.output}`).join('\n---\n')
  }

  function maybeCompactEpoch() {
    const maxEpochImages = Math.max(config.epochSize, config.history + 2)
    const tooMuchText = countUserTurns(messages) > 22 || estimateTextChars(messages) > 52000
    if (tooMuchText) {
      const memory = buildEpisodeMemory(latestFacts, latestRecap, latestPlan, epochActions)
      compactEpochMessages(messages, memory, 10)
      pruneOldImages(messages, 2)
      epochImages = 3
      epochActions.length = 0
    } else if (epochImages > maxEpochImages) {
      pruneOldImages(messages, 2)
      epochImages = 3
    }
  }

  async function dispatchZoom(
    controller: AbortController,
    gray: Buffer,
    z: { x: number; y: number; radius: number },
  ) {
    if (!latestFrame) {
      current = undefined
      return
    }
    watcher.sent(gray, performance.now())
    zoomCount++
    epochImages++
    maybeCompactEpoch()
    const { frame: zoomed, box } = await renderZoomCrop(latestFrame, z.x, z.y, z.radius)
    if (signal.aborted) {
      current = undefined
      return
    }
    trace.guard('zoom', `${z.x},${z.y} r=${z.radius}`)
    const seconds = (trace.elapsed() / 1000).toFixed(1)
    const parts = [
      `[ZOOM_FRAME #${step}.${zoomCount} t=${seconds}s screen=${zoomed.width}x${zoomed.height} region=${box.x0},${box.y0}..${box.x1},${box.y1} cursor=${zoomed.cursor}]`,
      `High-res crop with global pixel grid (0..${zoomed.width}, 0..${zoomed.height}). Use exact global pixel coordinates for your next action.`,
      queue.drainReport(),
    ]
    const inspectBlock = drainInspectSection()
    if (inspectBlock) parts.push(inspectBlock)
    const text = parts.join('\n')
    trace.frame(zoomed, text)
    appendFrame(messages, zoomed, text, false)
    await generate(controller)
  }

  function visit(frame: Frame, gray: Buffer, { reason, ratio, roiRatio }: ReturnType<ScreenWatcher['observe']>) {
    latestFrame = frame
    if (current) {
      const activeGrace = !queue.runningPassive && performance.now() - queue.lastActiveAt < 1200
      if (streaming && preempt && ratio > 0.15 && !activeGrace && !current.signal.aborted) {
        current.abort()
        queue.cancelQueued()
        trace.event('preempt', { ratio })
      }
      return
    }
    if (step >= config.steps) return
    if (pendingZoom) {
      const z = pendingZoom
      pendingZoom = undefined
      current = new AbortController()
      active = dispatchZoom(current, gray, z).catch(fail)
      return
    }
    if (!reason) return

    watcher.sent(gray, performance.now())
    step++

    const seconds = (trace.elapsed() / 1000).toFixed(1)
    const percent = (ratio * 100).toFixed(1)
    const roiPart = roiRatio > 0 ? ` roi=${(roiRatio * 100).toFixed(1)}%` : ''
    const inspectBlock = drainInspectSection()
    const diffChanged = ratio >= 0.003 || roiRatio >= 0.015
    const textOnlyInspect = Boolean(inspectBlock) && !hadMutatingLastTurn && !diffChanged && !pendingVerify

    if (!textOnlyInspect) epochImages++
    maybeCompactEpoch()

    const header = textOnlyInspect
      ? `[INSPECT_RESULT #${step} t=${seconds}s screen=unchanged cursor=${frame.cursor}]`
      : `[FRAME #${step} t=${seconds}s diff=${percent}%${roiPart} screen=${frame.width}x${frame.height} cursor=${frame.cursor}]`
    const parts = [header, queue.drainReport()]
    if (inspectBlock) parts.push(inspectBlock)

    if (step > 1) {
      const { stuck, loop } = guard.check(diffChanged, hadMutatingLastTurn)
      if (stuck) {
        trace.guard('stuck', stuck)
        parts.push(stuck)
      }
      if (loop) {
        trace.guard('loop', loop)
        parts.push(loop)
      }
    }
    if (pendingVerify) {
      parts.push(VERIFY_DONE_PROMPT)
      pendingVerify = false
    }

    const text = parts.join('\n')
    trace.frame(frame, text)
    if (textOnlyInspect) messages.push({ role: 'user', content: text })
    else appendFrame(messages, frame, text, false)
    current = new AbortController()
    active = generate(current).catch(fail)
  }

  const polling = watcher
    .poll(env, signal, visit, (err, n) => trace.guard('poll_retry', `#${n}: ${String(err)}`))
    .then(() => fail(signal.reason), fail)

  try {
    return await outcome
  } finally {
    stop.abort()
    queue.cancelQueued()
    await Promise.all([polling, active, queue.idle()])
  }
}
