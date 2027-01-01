import assert from 'node:assert/strict'
import test from 'node:test'
import type { ActionReceipt, EvaluateResult, ResetResponse, RobotAction, TelemetryFrame } from '../src/contracts/robot-types.ts'
import type { Call, ChatOptions, Message, Model } from '../src/models/llm.ts'
import { SingleAgent, pruneImagesByRecentUserTurns } from '../src/runtime/single-agent.ts'
import type { RobotEnv, SubmitResult } from '../src/transport/robot-env.ts'
import { createEbCapabilities, EbUncertainOutcomeError } from '../src/transport/embodiedbench/index.ts'
import { createEbSingleAgentAdapter, parseEbActToolCall } from '../src/embodiment/eb-single-adapter.ts'

class MockSingleEbEnv implements RobotEnv {
  latestTelemetry?: TelemetryFrame
  submittedActions: RobotAction[] = []
  evaluateCalls = 0
  private step = 0
  private readonly maxSteps: number
  private readonly succeedOnStep: number
  private readonly failActionOnStep?: number
  private readonly uncertainOnStep?: number
  private readonly hiddenState: Record<string, unknown>
  private terminated = false
  private truncated = false

  constructor(opts: {
    maxSteps?: number
    succeedOnStep?: number
    failActionOnStep?: number
    uncertainOnStep?: number
    hiddenState?: Record<string, unknown>
  } = {}) {
    this.maxSteps = opts.maxSteps ?? 15
    this.succeedOnStep = opts.succeedOnStep ?? 3
    this.failActionOnStep = opts.failActionOnStep
    this.uncertainOnStep = opts.uncertainOnStep
    this.hiddenState = opts.hiddenState ?? {}
  }

  private makeFrame(actionSuccess: boolean | null, envFeedback?: string): TelemetryFrame {
    return {
      episodeId: 'ep-single-1',
      epoch: 0,
      goalId: 'single',
      observationId: this.step,
      captureMonoMs: this.step * 1000,
      mosaicJpegB64: Buffer.from(`fake-jpeg-step-${this.step}`).toString('base64'),
      sensor: {
        timestampMs: this.step * 1000,
        frameId: this.step,
        worldRevision: this.step,
        clock: { mode: 'turn_based', step: this.step, maxSteps: this.maxSteps },
        eb: {
          episodeId: 'ep-single-1',
          evalSet: 'base',
          episodeIndex: 0,
          taskVariation: 'pick_cube_shape',
          instruction: 'Pick up the star and place it into the silver container.',
          step: this.step,
          maxSteps: this.maxSteps,
          terminated: this.terminated,
          truncated: this.truncated,
          actionSuccess,
          envFeedback,
          imageFormat: 'jpeg',
          avgObjCoord: {
            'object 1': [40 + this.step, 30, 17],
            'object 2': [60, 70, 17],
          },
          // Hidden fields that MUST NEVER leak into model messages
          ...this.hiddenState,
        },
      },
    }
  }

  async reset(): Promise<ResetResponse> {
    this.step = 0
    this.terminated = false
    this.truncated = false
    this.latestTelemetry = this.makeFrame(null)
    return {
      episodeId: 'ep-single-1',
      task: 'Pick up the star and place it into the silver container.',
      maxSteps: this.maxSteps,
      clockMode: 'paused',
      capabilities: ['eb_act'],
    }
  }

  async syncGoal(): Promise<never> {
    throw new Error('SingleAgent must not call syncGoal')
  }
  async requestRecovery(): Promise<never> {
    throw new Error('SingleAgent must not call requestRecovery')
  }
  async preempt(): Promise<never> {
    throw new Error('SingleAgent must not call preempt')
  }
  async highResSnapshot(): Promise<never> {
    throw new Error('SingleAgent must not call highResSnapshot')
  }
  async health(): Promise<Record<string, unknown>> {
    return { ok: true }
  }
  subscribeTelemetry() {
    return () => {}
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    this.submittedActions.push(action)
    const nextStep = this.step + 1
    if (this.uncertainOnStep === nextStep) {
      throw new EbUncertainOutcomeError(action.id, [50, 50, 20, 0, 60, 60, 1], 'socket hang up')
    }
    this.step = nextStep
    const accepted = this.failActionOnStep !== this.step
    const succeeded = accepted && this.step >= this.succeedOnStep
    this.terminated = succeeded
    this.truncated = !succeeded && this.step >= this.maxSteps
    const envFeedback = accepted
      ? `At this moment, you have completed executing ${this.step} steps. Last action is valid.`
      : `At this moment, you have completed executing ${this.step} steps. Last action is invalid.`
    this.latestTelemetry = this.makeFrame(accepted, envFeedback)
    const receipt: ActionReceipt = {
      episodeId: 'ep-single-1',
      epoch: 0,
      goalId: 'single',
      id: action.id,
      status: accepted ? 'COMPLETED' : 'FAILED',
      note: accepted ? 'EB_STEP_VALID' : 'EB_PLANNING_FAILED',
      detail: envFeedback,
      worldRevision: this.step,
    }
    return { receipt, telemetry: this.latestTelemetry }
  }

  async evaluate(): Promise<EvaluateResult> {
    this.evaluateCalls++
    return {
      success: this.terminated,
      score: this.terminated ? 1 : 0,
      terminated: this.terminated,
      truncated: this.truncated,
      terminationReason: this.terminated ? 'task_success' : 'max_steps_reached',
      raw: {
        steps: this.step,
        maxSteps: this.maxSteps,
        validActionCount: this.submittedActions.length - (this.failActionOnStep && this.step >= this.failActionOnStep ? 1 : 0),
        invalidActionCount: this.failActionOnStep && this.step >= this.failActionOnStep ? 1 : 0,
      },
    }
  }

  async close(): Promise<void> {}
}

function makeCall(id: string, args: unknown, name = 'eb_act'): Call {
  return {
    id,
    type: 'function',
    function: {
      name,
      arguments: typeof args === 'string' ? args : JSON.stringify(args),
    },
  }
}

test('B++ single agent: legal native eb_act flow, tool_choice options, image pruning (last 2 turns), and immediate stop on termination', async () => {
  const env = new MockSingleEbEnv({ succeedOnStep: 4 })
  const adapter = createEbSingleAgentAdapter(createEbCapabilities({ multiview: true }))
  const observedOptions: Array<ChatOptions | undefined> = []
  const observedImageCounts: number[] = []
  let turn = 0

  const model: Pick<Model, 'chat'> = {
    async chat(messages, tools, _signal, options) {
      turn++
      observedOptions.push(options)
      assert.equal(tools.length, 1)
      let imgs = 0
      for (const m of messages) {
        if (Array.isArray(m.content)) {
          imgs += m.content.filter((p) => p.type === 'image_url').length
        }
      }
      observedImageCounts.push(imgs)
      return {
        content: null,
        tool_calls: [
          makeCall(`call-${turn}`, { x: 40 + turn, y: 30, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: turn % 2 }),
        ],
        model: 'deepseek/deepseek-v4.1-flash-1214',
        provider: 'Doubleword',
        usage: { prompt_tokens: 100, completion_tokens: 20, cost: 0.001 },
      }
    },
  }

  const agent = new SingleAgent({ env, model, adapter })
  const res = await agent.run('', 'base:0')

  assert.equal(res.status, 'done')
  assert.equal(res.reason, 'task_success')
  assert.equal(res.steps, 4)
  assert.equal(res.toolCalls, 4)
  assert.equal(res.localRejects, 0)
  assert.equal(res.envValidActions, 4)
  assert.equal(res.envInvalidActions, 0)
  assert.equal(res.actualModel, 'deepseek/deepseek-v4.1-flash-1214')
  assert.equal(res.provider, 'Doubleword')
  assert.equal(env.submittedActions.length, 4)
  assert.equal(env.evaluateCalls, 1)
  assert.deepEqual(observedOptions[0], { toolChoice: 'required', parallelToolCalls: false })
  // Turn 1: 1 image, Turn 2: 2 images, Turn 3: pruned to 2 images, Turn 4: pruned to 2 images
  assert.deepEqual(observedImageCounts, [1, 2, 2, 2])
})

test('B++ single agent: bad arguments rejected locally without consuming env step, recovers within 2 retries, and fails with tool_error after 3 consecutive invalid turns', async () => {
  // Part A: recover after 2 invalid attempts (extra key + out-of-range)
  const env1 = new MockSingleEbEnv({ succeedOnStep: 1 })
  const adapter = createEbSingleAgentAdapter(createEbCapabilities())
  let t1 = 0
  const model1: Pick<Model, 'chat'> = {
    async chat() {
      t1++
      if (t1 === 1) {
        return {
          content: null,
          tool_calls: [makeCall('c1', { x: 50, y: 50, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: 1, extra: 9 })],
        }
      }
      if (t1 === 2) {
        return {
          content: null,
          tool_calls: [makeCall('c2', { x: 100, y: 50, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: 1 })],
        }
      }
      return {
        content: null,
        tool_calls: [makeCall('c3', { x: 50, y: 50, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: 1 })],
      }
    },
  }
  const res1 = await new SingleAgent({ env: env1, model: model1, adapter }).run('', 'base:0')
  assert.equal(res1.status, 'done')
  assert.equal(res1.localRejects, 2)
  assert.equal(res1.steps, 1)
  assert.equal(res1.envValidActions, 1)
  assert.equal(res1.envInvalidActions, 0)

  // Part B: 3 consecutive invalid turns -> stops with tool_error and 0 env steps
  const env2 = new MockSingleEbEnv({ succeedOnStep: 1 })
  let t2 = 0
  const model2: Pick<Model, 'chat'> = {
    async chat() {
      t2++
      // Plain-text JSON in content MUST NOT be parsed as an action
      return {
        content: '{"x":50,"y":50,"z":20,"roll":0,"pitch":60,"yaw":60,"gripper":1}',
        tool_calls: [],
      }
    },
  }
  const res2 = await new SingleAgent({ env: env2, model: model2, adapter }).run('', 'base:0')
  assert.equal(res2.status, 'failed')
  assert.equal(res2.reason, 'tool_error')
  assert.equal(res2.localRejects, 3)
  assert.equal(res2.steps, 0)
  assert.equal(env2.submittedActions.length, 0)
  assert.equal(env2.evaluateCalls, 1)
})

test('B++ single agent: rejects multiple tool_calls in one turn, replies to every tool_call_id, and does not call env', async () => {
  const env = new MockSingleEbEnv({ succeedOnStep: 1 })
  const adapter = createEbSingleAgentAdapter(createEbCapabilities())
  let turn = 0
  let secondTurnMessages: Message[] = []

  const model: Pick<Model, 'chat'> = {
    async chat(messages) {
      turn++
      if (turn === 1) {
        return {
          content: null,
          tool_calls: [
            makeCall('multi-1', { x: 40, y: 30, z: 25, roll: 0, pitch: 60, yaw: 60, gripper: 1 }),
            makeCall('multi-2', { x: 40, y: 30, z: 18, roll: 0, pitch: 60, yaw: 60, gripper: 0 }),
          ],
        }
      }
      secondTurnMessages = messages.map((m) => ({ ...m }))
      return {
        content: null,
        tool_calls: [makeCall('single-ok', { x: 40, y: 30, z: 18, roll: 0, pitch: 60, yaw: 60, gripper: 0 })],
      }
    },
  }

  const res = await new SingleAgent({ env, model, adapter }).run('', 'base:0')
  assert.equal(res.status, 'done')
  assert.equal(res.localRejects, 1)
  assert.equal(env.submittedActions.length, 1)
  const toolReplies = secondTurnMessages.filter((m) => m.role === 'tool')
  assert.deepEqual(
    toolReplies.map((m) => m.tool_call_id),
    ['multi-1', 'multi-2'],
  )
})

test('B++ single agent: stops cleanly on wall-clock timeout and still calls evaluate', async () => {
  const env = new MockSingleEbEnv({ succeedOnStep: 10 })
  const adapter = createEbSingleAgentAdapter(createEbCapabilities())
  const model: Pick<Model, 'chat'> = {
    async chat(_messages, _tools, signal) {
      await new Promise((_res, rej) => {
        signal.addEventListener('abort', () => rej(Object.assign(new Error('aborted'), { name: 'AbortError' })), {
          once: true,
        })
      })
      return { content: null }
    },
  }
  const res = await new SingleAgent({ env, model, adapter, timeoutMs: 40 }).run('', 'base:0')
  assert.equal(res.status, 'failed')
  assert.equal(res.reason, 'run_timeout')
  assert.equal(env.submittedActions.length, 0)
  assert.equal(env.evaluateCalls, 1)
})

test('B++ single agent: strict Group C observation isolation (hidden-field mutation invariance) and forbids D/E capabilities', async () => {
  assert.throws(() => createEbSingleAgentAdapter(createEbCapabilities({ allowDerived: true })), /Group C/)
  assert.throws(() => createEbSingleAgentAdapter(createEbCapabilities({ allowEstimated: true })), /Group C/)

  async function capturePromptMessages(hiddenState: Record<string, unknown>): Promise<string> {
    const env = new MockSingleEbEnv({ succeedOnStep: 1, hiddenState })
    const adapter = createEbSingleAgentAdapter(createEbCapabilities())
    let captured = ''
    const model: Pick<Model, 'chat'> = {
      async chat(messages) {
        captured = JSON.stringify(messages)
        return {
          content: null,
          tool_calls: [makeCall('c1', { x: 40, y: 30, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: 1 })],
        }
      },
    }
    await new SingleAgent({ env, model, adapter }).run('', 'base:0')
    return captured
  }

  const msgA = await capturePromptMessages({
    front_depth: [[0.1, 0.2]],
    object_informations: { secret_star: [0.1, 0.2, 0.8] },
    gripper_pose: [0.1, 0.2, 0.9, 0, 0, 0, 1],
    task_success: 0,
  })
  const msgB = await capturePromptMessages({
    front_depth: [[9.9, 8.8]],
    object_informations: { secret_star: [9.9, 8.8, 7.7] },
    gripper_pose: [9, 9, 9, 1, 0, 0, 0],
    task_success: 1,
  })
  assert.equal(msgA, msgB)
  assert.ok(!msgA.includes('secret_star'))
  assert.ok(!msgA.includes('front_depth'))
  assert.ok(!msgA.includes('tracked'))
  assert.ok(!msgA.includes('estimated'))
})

test('B++ single agent: uncertain transport outcome halts immediately without blind resend', async () => {
  const env = new MockSingleEbEnv({ succeedOnStep: 5, uncertainOnStep: 1 })
  const adapter = createEbSingleAgentAdapter(createEbCapabilities())
  let chatCalls = 0
  const model: Pick<Model, 'chat'> = {
    async chat() {
      chatCalls++
      return {
        content: null,
        tool_calls: [makeCall(`c-${chatCalls}`, { x: 50, y: 50, z: 20, roll: 0, pitch: 60, yaw: 60, gripper: 1 })],
      }
    },
  }
  const res = await new SingleAgent({ env, model, adapter }).run('', 'base:0')
  assert.equal(res.status, 'failed')
  assert.equal(res.reason, 'step_outcome_unknown')
  assert.equal(chatCalls, 1)
  assert.equal(env.submittedActions.length, 1)
  assert.equal(env.evaluateCalls, 0)
})

test('parseEbActToolCall enforces strict 7-integer schema with zero auto-fix', () => {
  assert.equal(parseEbActToolCall(makeCall('1', { x: 10, y: 20, z: 30, roll: 0, pitch: 60, yaw: 60, gripper: 1 })).ok, true)
  assert.equal(parseEbActToolCall(makeCall('2', { x: 10.5, y: 20, z: 30, roll: 0, pitch: 60, yaw: 60, gripper: 1 })).ok, false)
  assert.equal(parseEbActToolCall(makeCall('3', { x: 10, y: 20, z: 30, roll: 0, pitch: 60, yaw: 60 })).ok, false)
  assert.equal(parseEbActToolCall(makeCall('4', { x: 10, y: 20, z: 30, roll: 0, pitch: 60, yaw: 60, gripper: 1 }, 'move_to')).ok, false)
})

test('pruneImagesByRecentUserTurns preserves text and keeps only latest N image-bearing user turns', () => {
  const messages: Message[] = [
    { role: 'system', content: 'sys' },
    { role: 'user', content: [{ type: 'text', text: 't1' }, { type: 'image_url', image_url: { url: 'u1' } }] },
    { role: 'user', content: [{ type: 'text', text: 't2' }, { type: 'image_url', image_url: { url: 'u2' } }] },
    { role: 'user', content: [{ type: 'text', text: 't3' }, { type: 'image_url', image_url: { url: 'u3' } }] },
  ]
  const active = pruneImagesByRecentUserTurns(messages, 2)
  assert.equal(active, 2)
  assert.deepEqual(messages[1].content, [
    { type: 'text', text: 't1' },
    { type: 'text', text: '[image omitted]' },
  ])
  assert.equal((messages[2].content as Array<{ type: string }>)[1].type, 'image_url')
  assert.equal((messages[3].content as Array<{ type: string }>)[1].type, 'image_url')
})
