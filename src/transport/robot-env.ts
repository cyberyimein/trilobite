import { config } from '../config/config.ts'
import type {
  ActionReceipt,
  EvaluateResult,
  ExploreActionAck,
  ExploreResult,
  ExploreStartAck,
  ExploreSummaryAck,
  ExploreSummaryPayload,
  Goal,
  GoalAck,
  HighResSnapshot,
  MotionPreviewCandidate,
  MotionPreviewResult,
  PreemptAck,
  PreemptRequest,
  ReflexEvent,
  RecoveryAck,
  RegionMeasurement,
  ResetResponse,
  RobotAction,
  SensorPacket,
  SpatialMemoryAck,
  SpatialMemoryEntry,
  SpatialMemoryPatch,
  TelemetryFrame,
} from '../contracts/robot-types.ts'

export type SubmitResult = { receipt: ActionReceipt; telemetry: TelemetryFrame }
export interface RobotEnv {
  readonly latestTelemetry?: TelemetryFrame
  reset(task?: string, signal?: AbortSignal, seed?: number): Promise<ResetResponse>
  syncGoal(goal: Goal, goalSeq: number): Promise<GoalAck>
  syncSpatialMemory?(episodeId: string, patch: SpatialMemoryPatch): Promise<SpatialMemoryAck>
  exploreStart?(req: {
    requestId: string
    episodeId: string
    epoch: number
    goalId: string
    objective: string
    allowMotion?: boolean
  }): Promise<ExploreStartAck>
  exploreAction?(req: {
    sessionId: string
    episodeId: string
    epoch: number
    actionId: number
    observationId: number
    op: string
    args: unknown[]
  }): Promise<ExploreActionAck>
  exploreEnd?(req: { sessionId: string; requestId: string; reason: string }): Promise<ExploreResult>
  exploreSummary?(payload: ExploreSummaryPayload): Promise<ExploreSummaryAck>
  previewMotion?(
    req: { episodeId: string; candidates: MotionPreviewCandidate[]; keepLevel?: boolean },
    signal?: AbortSignal,
  ): Promise<MotionPreviewResult>
  submitOpcode(action: RobotAction): Promise<SubmitResult>
  requestRecovery(episodeId: string, requestId: string, lockId: string): Promise<RecoveryAck>
  preempt(req: PreemptRequest): Promise<PreemptAck>
  highResSnapshot(signal?: AbortSignal, options?: { includeBaseDepth?: boolean }): Promise<HighResSnapshot>
  evaluate(signal?: AbortSignal): Promise<EvaluateResult>
  health(signal?: AbortSignal): Promise<Record<string, unknown>>
  close(): Promise<void> | void
  subscribeTelemetry?(listener: (frame: TelemetryFrame) => void): () => void
  onReflexEvent?(listener: (event: ReflexEvent) => void): () => void
}

type WireMessage = Record<string, unknown>
function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object'
}
function parseWire(data: unknown): WireMessage | undefined {
  if (isRecord(data)) return data
  try {
    const text = typeof data === 'string' ? data : String(data)
    const parsed: unknown = JSON.parse(text)
    return isRecord(parsed) ? parsed : undefined
  } catch {
    return undefined
  }
}

const terminalReceiptStatuses = new Set(['COMPLETED', 'FAILED', 'CANCELLED', 'STALE'])

export function websocketControlUrl(baseUrl: string, token?: string) {
  const address = new URL('/ws/control', baseUrl)
  address.protocol = address.protocol === 'https:' ? 'wss:' : 'ws:'
  if (token) address.searchParams.set('token', token)
  return address.toString()
}

export function normalizeResetResponse(value: unknown): ResetResponse {
  if (!isRecord(value) || typeof value.episodeId !== 'string' || !value.episodeId) {
    throw new Error('Reset response is missing episodeId.')
  }
  return {
    ...value,
    episodeId: value.episodeId,
    task: typeof value.task === 'string' ? value.task : config.maniskillTask,
    clock: isRecord(value.clock) ? value.clock : {},
    observation: isRecord(value.observation) ? value.observation as unknown as TelemetryFrame : undefined,
  }
}

export function normalizeEvaluateResult(value: unknown): EvaluateResult {
  if (!isRecord(value)) return { success: undefined, score: null, terminated: false, truncated: false, raw: value }
  const raw = isRecord(value.raw) ? value.raw : isRecord(value.result) ? value.result : value
  const success = typeof value.success === 'boolean'
    ? value.success
    : typeof raw.success === 'boolean'
      ? raw.success
      : typeof raw.score === 'number'
        ? raw.score >= 1
        : undefined
  const score = typeof value.score === 'number' || value.score === null
    ? value.score
    : typeof raw.score === 'number'
      ? raw.score
      : typeof success === 'boolean'
        ? Number(success)
        : null
  return {
    success,
    score,
    terminated: value.terminated === true,
    truncated: value.truncated === true,
    terminationReason: typeof value.terminationReason === 'string' ? value.terminationReason : null,
    raw,
  }
}

export function normalizeHighResSnapshot(value: unknown): HighResSnapshot {
  if (!isRecord(value)) return { type: 'snapshot' }
  const cameraViews = isRecord(value.cameraViews) ? value.cameraViews : {}
  const views = Object.entries(cameraViews).flatMap(([name, view]) =>
    isRecord(view) && view.rgb !== undefined ? [{ name: name.toLowerCase(), rgb: view.rgb }] : [],
  )
  const findRgb = (...terms: string[]) => views.find((view) => terms.some((term) => view.name.includes(term)))?.rgb
  const wristRgb = value.wristRgb ?? findRgb('wrist', 'hand')
  const sideRgb = value.sideRgb ?? findRgb('side')
  const baseRgb = value.baseRgb ?? findRgb('base', 'main', 'external', 'agent') ??
    views.find((view) => !/wrist|hand|side/.test(view.name))?.rgb ?? views[0]?.rgb
  return {
    ...value,
    type: 'snapshot',
    ...(baseRgb !== undefined && { baseRgb: baseRgb as HighResSnapshot['baseRgb'] }),
    ...(value.baseHeightRgb !== undefined && { baseHeightRgb: value.baseHeightRgb as HighResSnapshot['baseHeightRgb'] }),
    ...(wristRgb !== undefined && { wristRgb: wristRgb as HighResSnapshot['wristRgb'] }),
    ...(sideRgb !== undefined && { sideRgb: sideRgb as HighResSnapshot['sideRgb'] }),
  }
}

export function matchesTerminalReceipt(action: RobotAction, message: WireMessage) {
  return message.type === 'receipt' && terminalReceiptStatuses.has(String(message.status)) &&
    message.episodeId === action.episodeId && message.epoch === action.epoch &&
    (action.armId === undefined || message.armId === action.armId) &&
    message.goalId === action.goalId && message.id === action.id
}

export function matchesRecoveryAck(episodeId: string, requestId: string, lockId: string, message: WireMessage) {
  return message.type === 'recovery_ack' && message.episodeId === episodeId &&
    message.requestId === requestId && message.lockId === lockId
}

export function matchesPreemptAck(req: PreemptRequest, requestId: string, message: WireMessage) {
  return message.type === 'preempt_ack' && message.requestId === requestId &&
    message.episodeId === req.episodeId && message.epoch === req.epoch && message.goalId === req.goalId &&
    (req.batchId === undefined ? message.batchId === undefined || message.batchId === null : message.batchId === req.batchId)
}

type MessageWaiter = {
  predicate: (message: WireMessage) => boolean
  resolve: (message: WireMessage) => void
  reject: (error: Error) => void
  timer: ReturnType<typeof setTimeout>
}

export class ManiSkillRobotEnv implements RobotEnv {
  private socket?: WebSocket
  private connectingSocket?: WebSocket
  private connecting?: Promise<WebSocket>
  private connectingReject?: (error: Error) => void
  private sequence = 0
  private heartbeat?: ReturnType<typeof setInterval>
  private listeners = new Set<(frame: TelemetryFrame) => void>()
  private reflexListeners = new Set<(event: ReflexEvent) => void>()
  private waiters = new Set<MessageWaiter>()
  private latestFrame?: TelemetryFrame
  private readonly baseUrl: string
  private readonly token?: string
  private episodeId = ''
  private closed = false
  private hasConnectedOnce = false

  constructor(baseUrl = config.maniskillUrl, token = config.ruaServerToken) {
    this.baseUrl = baseUrl.replace(/\/$/, '')
    this.token = token
  }

  private headers() {
    return {
      'Content-Type': 'application/json',
      ...(this.token && { Authorization: 'Bearer ' + this.token }),
    }
  }

  private async http(path: string, init?: RequestInit) {
    const response = await fetch(this.baseUrl + path, {
      ...init,
      headers: { ...this.headers(), ...(init?.headers ?? {}) },
    })
    if (!response.ok) throw new Error('ManiSkill request failed: ' + response.status + ' ' + path)
    return response.json()
  }

  private async connect() {
    if (this.closed) throw new Error('ManiSkill environment is closed.')
    if (this.socket?.readyState === WebSocket.OPEN) return this.socket
    if (this.connecting) return this.connecting
    this.connecting = new Promise<WebSocket>((resolve, reject) => {
      this.connectingReject = reject
      const socket = new WebSocket(websocketControlUrl(this.baseUrl, this.token))
      this.connectingSocket = socket
      let connectionSettled = false
      const onOpen = () => {
        if (this.closed) {
          socket.close(1000, 'Environment closed.')
          if (!connectionSettled) {
            connectionSettled = true
            this.connectingReject = undefined
            reject(new Error('ManiSkill environment is closed.'))
          }
          return
        }
        connectionSettled = true
        this.connectingReject = undefined
        this.connectingSocket = undefined
        socket.removeEventListener('error', onError)
        socket.removeEventListener('open', onOpen)
        this.socket = socket
        const isReconnect = this.hasConnectedOnce
        this.hasConnectedOnce = true
        this.startHeartbeat(socket)
        socket.addEventListener('message', (event) => this.receiveWireMessage(event.data))
        if (isReconnect) void this.reconcileAfterReconnect()
        resolve(socket)
      }
      const onError = () => {
        if (connectionSettled) return
        connectionSettled = true
        this.connectingReject = undefined
        this.connectingSocket = undefined
        socket.removeEventListener('open', onOpen)
        reject(new Error('Unable to connect to ManiSkill control WebSocket.'))
      }
      socket.addEventListener('open', onOpen, { once: true })
      socket.addEventListener('error', onError, { once: true })
      socket.addEventListener('close', () => {
        if (!connectionSettled) {
          connectionSettled = true
          this.connectingReject = undefined
          this.connectingSocket = undefined
          reject(new Error('ManiSkill control WebSocket closed before connection.'))
        }
        if (this.socket === socket) this.socket = undefined
        if (this.heartbeat) clearInterval(this.heartbeat)
        for (const waiter of this.waiters) {
          clearTimeout(waiter.timer)
          waiter.reject(new Error('ManiSkill control WebSocket closed.'))
        }
        this.waiters.clear()
      })
    }).finally(() => {
      this.connecting = undefined
    })
    return this.connecting
  }

  private startHeartbeat(socket: WebSocket) {
    if (this.heartbeat) clearInterval(this.heartbeat)
    this.heartbeat = setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping', at: performance.now() }))
    }, 500)
    this.heartbeat.unref?.()
  }

  private async reconcileAfterReconnect() {
    try {
      const state = await this.health()
      if (this.closed) return
      const serverEpisode = typeof state.episodeId === 'string' ? state.episodeId : this.episodeId
      const reflex = isRecord(state.reflex) ? state.reflex : undefined
      const locked = state.locked === true || reflex?.locked === true
      const lockId = typeof state.lockId === 'string'
        ? state.lockId
        : typeof reflex?.lockId === 'string'
          ? reflex.lockId
          : undefined
      if (serverEpisode && this.episodeId && serverEpisode !== this.episodeId) {
        const event: ReflexEvent = {
          episodeId: this.episodeId,
          epoch: typeof state.epoch === 'number' ? state.epoch : 0,
          goalId: typeof state.goalId === 'string' ? state.goalId : '',
          code: 'DISCONNECTED',
          severity: 'CRITICAL',
          locked: true,
          ...(lockId && { lockId }),
          detail: `Server episode changed during reconnect (${this.episodeId} -> ${serverEpisode}).`,
        }
        this.reflexListeners.forEach((listener) => listener(event))
        return
      }
      if (locked) {
        const event: ReflexEvent = {
          episodeId: this.episodeId || serverEpisode,
          epoch: typeof state.epoch === 'number' ? state.epoch : 0,
          goalId: typeof state.goalId === 'string' ? state.goalId : '',
          code: 'WATCHDOG_STOP',
          severity: 'CRITICAL',
          locked: true,
          ...(lockId && { lockId }),
          detail: 'PC server is locked after WebSocket reconnect; Brain recovery is required.',
        }
        this.reflexListeners.forEach((listener) => listener(event))
      }
    } catch {
      // Ignore transient health errors during reconnect; heartbeat/watchdog will surface disconnects.
    }
  }

  waitForWireMessage(predicate: (message: WireMessage) => boolean, timeoutMs = 30_000) {
    return new Promise<WireMessage>((resolve, reject) => {
      if (this.closed) {
        reject(new Error('ManiSkill environment is closed.'))
        return
      }
      if (this.latestFrame && predicate(this.latestFrame as unknown as WireMessage)) {
        resolve(this.latestFrame as unknown as WireMessage)
        return
      }
      const waiter: MessageWaiter = {
        predicate,
        resolve,
        reject,
        timer: setTimeout(() => {
          this.waiters.delete(waiter)
          reject(new Error('Timed out waiting for ManiSkill response.'))
        }, timeoutMs),
      }
      const timer = waiter.timer
      timer.unref?.()
      this.waiters.add(waiter)
    })
  }

  receiveWireMessage(data: unknown) {
    const message = parseWire(data)
    if (!message) return
    if (message.type === 'telemetry' && typeof message.episodeId === 'string' && typeof message.observationId === 'number' && isRecord(message.sensor)) {
      if (
        this.latestFrame &&
        this.latestFrame.episodeId === message.episodeId &&
        message.observationId <= this.latestFrame.observationId
      ) {
        return
      }
      this.latestFrame = message as unknown as TelemetryFrame
      this.listeners.forEach((listener) => listener(this.latestFrame!))
    } else if (message.type === 'reflex_event') {
      this.reflexListeners.forEach((listener) => listener(message as unknown as ReflexEvent))
    }
    for (const waiter of [...this.waiters]) {
      if (!waiter.predicate(message)) continue
      clearTimeout(waiter.timer)
      this.waiters.delete(waiter)
      waiter.resolve(message)
    }
  }

  async reset(task = config.maniskillTask, signal?: AbortSignal, seed?: number) {
    if (this.closed) throw new Error('ManiSkill environment is closed.')
    const result = (await this.http('/reset', {
      method: 'POST',
      body: JSON.stringify({ task, observationMode: config.observationMode, seed }),
      ...(signal && { signal }),
    }))
    const normalized = normalizeResetResponse(result)
    this.episodeId = normalized.episodeId
    if (normalized.observation) this.receiveWireMessage(normalized.observation)
    return normalized
  }

  async syncGoal(goal: Goal, goalSeq: number) {
    const socket = await this.connect()
    const requestId = 'goal-' + ++this.sequence
    const response = this.waitForWireMessage((message) => message.type === 'goal_ack' && message.requestId === requestId)
    socket.send(
      JSON.stringify({
        type: 'sync_goal',
        requestId,
        episodeId: this.episodeId,
        epoch: goal.epoch,
        goalSeq,
        goalId: goal.goalId,
        ...(goal.armId ? { armId: goal.armId } : {}),
        constraints: goal.constraints,
      }),
    )
    return (await response) as unknown as GoalAck
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    const socket = await this.connect()
    const receiptWait = this.waitForWireMessage((message) => matchesTerminalReceipt(action, message))
    socket.send(JSON.stringify(action))
    const receipt = await receiptWait
    if (receipt.status !== 'COMPLETED') {
      const fallbackFrame: TelemetryFrame = this.latestFrame ?? {
        episodeId: action.episodeId,
        epoch: action.epoch,
        goalId: action.goalId,
        observationId: action.observationId,
        captureMonoMs: performance.now(),
        sensor: {},
      }
      return {
        receipt: receipt as unknown as ActionReceipt,
        telemetry: fallbackFrame,
      }
    }
    if (typeof receipt.completionObservationId !== 'number') {
      throw new Error('Completed receipt is missing completionObservationId.')
    }
    const completionObservationId = typeof receipt.completionObservationId === 'number'
      ? receipt.completionObservationId
      : action.observationId + 1
    const telemetry = await this.waitForWireMessage((message) =>
      message.type === 'telemetry' &&
      message.episodeId === receipt.episodeId &&
      message.epoch === receipt.epoch &&
      message.goalId === receipt.goalId &&
      typeof message.observationId === 'number' &&
      message.observationId >= completionObservationId,
    )
    this.validateReceiptTiming(action, receipt, telemetry)
    return {
      receipt: receipt as unknown as ActionReceipt,
      telemetry: telemetry as unknown as TelemetryFrame,
    }
  }

  private validateReceiptTiming(action: RobotAction, receipt: WireMessage, telemetry: WireMessage) {
    const actionObservationId = receipt.actionObservationId
    if (receipt.status === 'COMPLETED' && typeof actionObservationId !== 'number') {
      throw new Error('Completed receipt is missing actionObservationId.')
    }
    if (typeof actionObservationId === 'number' && actionObservationId !== action.observationId) {
      throw new Error('Receipt action observation does not match the submitted opcode.')
    }
    const validForMs = receipt.validForMs
    if (receipt.status === 'COMPLETED' && (typeof validForMs !== 'number' || !Number.isFinite(validForMs) || validForMs <= 0 || validForMs > action.validForMs)) {
      throw new Error('Receipt validity window is invalid or exceeds the submitted opcode window.')
    }
    const actionCaptureMonoMs = receipt.actionCaptureMonoMs
    const startedMonoMs = receipt.startedMonoMs
    if (receipt.status === 'COMPLETED' && (typeof actionCaptureMonoMs !== 'number' || typeof startedMonoMs !== 'number')) {
      throw new Error('Completed receipt is missing action timing fields.')
    }
    if (receipt.status === 'COMPLETED' && (typeof receipt.completedMonoMs !== 'number' || !Number.isFinite(receipt.completedMonoMs))) {
      throw new Error('Completed receipt is missing completedMonoMs.')
    }
    if (receipt.status === 'COMPLETED' && typeof actionCaptureMonoMs === 'number' && typeof startedMonoMs === 'number' && typeof validForMs === 'number') {
      if (!Number.isFinite(actionCaptureMonoMs) || !Number.isFinite(startedMonoMs) || startedMonoMs < actionCaptureMonoMs || startedMonoMs - actionCaptureMonoMs > validForMs) {
        throw new Error('Receipt was started after the action validity window expired.')
      }
    }
    if (receipt.status === 'COMPLETED' && typeof telemetry.captureMonoMs === 'number' &&
      (!Number.isFinite(telemetry.captureMonoMs) || telemetry.captureMonoMs < Number(receipt.completedMonoMs))) {
      throw new Error('Completion telemetry predates its terminal receipt.')
    }
  }

  async requestRecovery(episodeId: string, requestId: string, lockId: string) {
    const socket = await this.connect()
    const response = this.waitForWireMessage((message) => matchesRecoveryAck(episodeId, requestId, lockId, message))
    socket.send(JSON.stringify({ type: 'request_recovery', episodeId, requestId, lockId }))
    return (await response) as unknown as RecoveryAck
  }

  async preempt(req: PreemptRequest): Promise<PreemptAck> {
    const socket = await this.connect()
    const requestId = 'preempt-' + ++this.sequence
    const response = this.waitForWireMessage((message) => matchesPreemptAck(req, requestId, message))
    socket.send(JSON.stringify({ type: 'preempt', ...req, requestId }))
    return (await response) as unknown as PreemptAck
  }

  async syncSpatialMemory(episodeId: string, patch: SpatialMemoryPatch): Promise<SpatialMemoryAck> {
    const socket = await this.connect()
    const requestId = 'smem-' + ++this.sequence
    const response = this.waitForWireMessage(
      (message) => message.type === 'spatial_memory_ack' && message.requestId === requestId && message.episodeId === episodeId,
    )
    socket.send(JSON.stringify({ type: 'sync_spatial_memory', requestId, episodeId, patch }))
    return (await response) as unknown as SpatialMemoryAck
  }

  async exploreStart(req: {
    requestId: string
    episodeId: string
    epoch: number
    goalId: string
    objective: string
    allowMotion?: boolean
  }): Promise<ExploreStartAck> {
    const socket = await this.connect()
    const response = this.waitForWireMessage(
      (message) => message.type === 'explore_start_ack' && message.requestId === req.requestId,
      60_000,
    )
    socket.send(JSON.stringify({ type: 'explore_start', ...req }))
    return (await response) as unknown as ExploreStartAck
  }

  async exploreAction(req: {
    sessionId: string
    episodeId: string
    epoch: number
    actionId: number
    observationId: number
    op: string
    args: unknown[]
  }): Promise<ExploreActionAck> {
    const socket = await this.connect()
    const response = this.waitForWireMessage(
      (message) =>
        message.type === 'explore_action_ack' &&
        message.sessionId === req.sessionId &&
        message.actionId === req.actionId,
      60_000,
    )
    socket.send(JSON.stringify({ type: 'explore_action', ...req }))
    return (await response) as unknown as ExploreActionAck
  }

  async exploreEnd(req: { sessionId: string; requestId: string; reason: string }): Promise<ExploreResult> {
    const socket = await this.connect()
    const response = this.waitForWireMessage(
      (message) =>
        message.type === 'explore_result' &&
        message.sessionId === req.sessionId &&
        message.requestId === req.requestId,
      120_000,
    )
    socket.send(JSON.stringify({ type: 'explore_end', ...req }))
    return (await response) as unknown as ExploreResult
  }

  async exploreSummary(payload: ExploreSummaryPayload): Promise<ExploreSummaryAck> {
    const socket = await this.connect()
    const response = this.waitForWireMessage(
      (message) => message.type === 'explore_summary_ack' && message.sessionId === payload.sessionId,
      30_000,
    )
    socket.send(JSON.stringify({ type: 'explore_summary', ...payload }))
    return (await response) as unknown as ExploreSummaryAck
  }

  async previewMotion(
    req: { episodeId: string; candidates: MotionPreviewCandidate[]; keepLevel?: boolean },
    signal?: AbortSignal,
  ): Promise<MotionPreviewResult> {
    return (await this.http('/preview/motion', {
      method: 'POST',
      body: JSON.stringify(req),
      ...(signal && { signal }),
    })) as MotionPreviewResult
  }

  async highResSnapshot(signal?: AbortSignal, options?: { includeBaseDepth?: boolean }) {
    const path = options?.includeBaseDepth ? '/snapshot/highres?include_base_depth=1' : '/snapshot/highres'
    return normalizeHighResSnapshot(await this.http(path, signal ? { signal } : undefined))
  }

  async evaluate(signal?: AbortSignal) {
    return normalizeEvaluateResult(await this.http('/evaluate', { method: 'POST', body: '{}', ...(signal && { signal }) }))
  }

  async health(signal?: AbortSignal) {
    return (await this.http('/health', signal ? { signal } : undefined)) as Record<string, unknown>
  }

  subscribeTelemetry(listener: (frame: TelemetryFrame) => void) {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  onReflexEvent(listener: (event: ReflexEvent) => void) {
    this.reflexListeners.add(listener)
    return () => this.reflexListeners.delete(listener)
  }

  get latestTelemetry() {
    return this.latestFrame
  }

  close() {
    if (this.closed) return
    this.closed = true
    if (this.heartbeat) clearInterval(this.heartbeat)
    this.heartbeat = undefined
    const closeError = new Error('ManiSkill environment closed before a response arrived.')
    for (const waiter of this.waiters) {
      clearTimeout(waiter.timer)
      waiter.reject(closeError)
    }
    this.waiters.clear()
    this.listeners.clear()
    this.reflexListeners.clear()
    this.latestFrame = undefined
    const socket = this.socket ?? this.connectingSocket
    this.socket = undefined
    this.connectingSocket = undefined
    const rejectConnection = this.connectingReject
    this.connectingReject = undefined
    rejectConnection?.(new Error('ManiSkill environment closed before connecting.'))
    if (socket && socket.readyState !== WebSocket.CLOSED) {
      try {
        socket.close(1000, 'Environment closed.')
      } catch {
        // The connection may already be closing; close() still released local resources.
      }
    }
  }
}

type MockOptions = { graspSucceeds?: boolean; recoveryApproved?: boolean }
// The protocol mock has no depth image to segment.
function unknownRegion(episodeId: string, observationId: number, actionId: number,
  args: (string | number)[], size: number): RegionMeasurement {
  const [camera, u, v, side] = args
  const left = Number(u) - Math.floor(Number(side) / 2)
  const top = Number(v) - Math.floor(Number(side) / 2)
  const x = Math.max(0, left)
  const y = Math.max(0, top)
  const w = Math.min(size, left + Number(side)) - x
  const h = Math.min(size, top + Number(side)) - y
  return {
    episodeId, observationId, actionId, camera: camera === 'base' ? 'base' : 'wrist',
    imageSize: [size, size], windowXYWH: [x, y, w, h], surfaces: [],
    status: 'UNKNOWN', centerSurfaceId: null, unknownFraction: 1, clippedFraction: 1 - w * h / Number(side) ** 2,
  }
}

export class MockRobotEnv implements RobotEnv {
  private static nextEpisode = 1
  readonly submittedActions: RobotAction[] = []
  readonly preemptHistory: PreemptRequest[] = []
  private listeners = new Set<(frame: TelemetryFrame) => void>()
  private reflexListeners = new Set<(event: ReflexEvent) => void>()
  private receipts = new Map<number, ActionReceipt>()
  private actionPayloads = new Map<number, string>()
  private observationTimes = new Map<number, number>()
  private sensor: SensorPacket = {
    eePosCm: [0, 0, 10],
    eeRpyDeg: [0, 0, 0],
    eeVelCmS: [0, 0, 0],
    holdState: 'OPEN',
    holdProfile: 'off',
    contactState: 'FREE',
    contactDir: 'none',
    contactSurface: 'none',
    activeReflexes: [],
    reflexLocked: false,
    signals: ['stationary'],
  }
  private episodeId = ''
  private epoch = 0
  private goalSeq = 0
  private goalId = ''
  private activeArmId?: Goal['armId']
  private observationId = 0
  private captureMonoMs = 0
  private locked = false
  private lockId = ''
  private graspSucceeds: boolean
  private recoveryApproved: boolean
  private currentFrame?: TelemetryFrame
  private closed = false
  private spatialAnchors = new Map<string, SpatialMemoryEntry>()
  private exploreActive = false
  private exploreSessionId = ''
  private exploreStartPos: [number, number, number] = [0, 0, 10]
  private exploreState: 'NORMAL' | 'EXPLORING' | 'REVIEWING' | 'RECOVERY_REQUIRED' = 'NORMAL'
  private exploreNextMeasurementId = 1
  private exploreMeasurements = new Map<number, { xCm: number; yCm: number; surfaceZCm: number; camera: string }>()

  constructor(options: MockOptions = {}) {
    this.graspSucceeds = options.graspSucceeds ?? true
    this.recoveryApproved = options.recoveryApproved ?? false
  }

  async reset(task = config.maniskillTask): Promise<ResetResponse> {
    this.closed = false
    this.episodeId = 'mock-E' + MockRobotEnv.nextEpisode++
    this.epoch = 0
    this.goalSeq = 0
    this.goalId = ''
    this.activeArmId = undefined
    this.observationId = 0
    this.captureMonoMs = 0
    this.locked = false
    this.lockId = ''
    this.receipts.clear()
    this.actionPayloads.clear()
    this.observationTimes.clear()
    this.submittedActions.length = 0
    this.spatialAnchors.clear()
    this.exploreActive = false
    this.exploreSessionId = ''
    this.exploreMeasurements.clear()
    this.sensor = {
      eePosCm: [0, 0, 10],
      eeRpyDeg: [0, 0, 0],
      eeVelCmS: [0, 0, 0],
      holdState: 'OPEN',
      holdProfile: 'off',
      contactState: 'FREE',
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      signals: ['stationary'],
    }
    this.currentFrame = this.makeTelemetry()
    return {
      episodeId: this.episodeId,
      task,
      clock: { mode: 'paused', scale: 1, physicsSteps: 0, controlSteps: 0 },
      observation: this.currentFrame,
      physicsHz: 100,
      controlHz: 20,
      maxSteps: 50,
      clockMode: 'paused',
      timeScale: 1,
    }
  }

  async syncGoal(goal: Goal, goalSeq: number): Promise<GoalAck> {
    if (!this.episodeId) await this.reset()
    if (goal.epoch < this.epoch || (goal.epoch === this.epoch && goalSeq < this.goalSeq)) {
      throw new Error('Stale goal synchronization.')
    }
    if (goal.epoch === this.epoch && goalSeq === this.goalSeq) {
      if (goal.goalId !== this.goalId) throw new Error('Conflicting goal synchronization.')
      return {
        episodeId: this.episodeId,
        epoch: this.epoch,
        goalSeq,
        goalId: goal.goalId,
        ...(this.activeArmId && { armId: this.activeArmId }),
        locked: this.locked,
      }
    }
    this.epoch = goal.epoch
    this.goalSeq = goalSeq
    this.goalId = goal.goalId
    this.activeArmId = goal.armId
    this.currentFrame = this.makeTelemetry()
    return {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalSeq,
      goalId: goal.goalId,
      ...(this.activeArmId && { armId: this.activeArmId }),
      locked: this.locked,
    }
  }

  async syncSpatialMemory(episodeId: string, patch: SpatialMemoryPatch): Promise<SpatialMemoryAck> {
    if (episodeId !== this.episodeId) {
      return { type: 'spatial_memory_ack', episodeId, ok: false, reason: 'episode_mismatch', spatialMemory: [] }
    }
    for (const id of patch.delete ?? []) this.spatialAnchors.delete(id)
    for (const item of patch.upsert ?? []) {
      const attached = Boolean(item.attached && this.sensor.holdState === 'HOLDING')
      this.spatialAnchors.set(item.id, {
        id: item.id,
        posCm: [...item.posCm] as [number, number, number],
        state: attached ? 'ATTACHED' : 'VISIBLE',
        source: item.source ?? (attached ? 'tracked_from_grasp' : 'brain_recorded'),
        lastSeenObsId: this.observationId,
        uncertaintyCm: 0.4,
        radiusCm: item.radiusCm ?? 2.0,
        attached,
        ...(item.notes ? { notes: item.notes } : {}),
      })
    }
    const spatialMemory = [...this.spatialAnchors.values()]
    this.sensor.spatialMemory = spatialMemory
    this.publish(this.makeTelemetry())
    return { type: 'spatial_memory_ack', episodeId, ok: true, spatialMemory }
  }

  async exploreStart(req: {
    requestId: string
    episodeId: string
    epoch: number
    goalId: string
    objective: string
    allowMotion?: boolean
  }): Promise<ExploreStartAck> {
    if (this.sensor.holdState !== 'OPEN') {
      return { type: 'explore_start_ack', requestId: req.requestId, episodeId: req.episodeId, ok: false, state: 'NORMAL', reason: 'gripper_not_empty' }
    }
    this.exploreActive = true
    this.exploreState = 'EXPLORING'
    this.exploreSessionId = 'exp-' + req.requestId
    this.exploreStartPos = [...this.position()] as [number, number, number]
    const obs = { ...this.makeTelemetry(), imageSize: 512 }
    return {
      type: 'explore_start_ack',
      requestId: req.requestId,
      sessionId: this.exploreSessionId,
      episodeId: req.episodeId,
      epoch: req.epoch,
      goalId: req.goalId,
      ok: true,
      state: 'EXPLORING',
      imageSize: 512,
      canMove: req.allowMotion !== false,
      startObservationId: obs.observationId,
      observation: obs,
    }
  }

  async exploreAction(req: {
    sessionId: string
    episodeId: string
    epoch: number
    actionId: number
    observationId: number
    op: string
    args: unknown[]
  }): Promise<ExploreActionAck> {
    if (!this.exploreActive || req.sessionId !== this.exploreSessionId) {
      return { type: 'explore_action_ack', sessionId: req.sessionId, actionId: req.actionId, status: 'FAILED', note: 'session_mismatch' }
    }
    const prev = this.position()
    if (req.op === 'move_delta' && req.args.length >= 3) {
      this.sensor.eePosCm = [prev[0] + Number(req.args[0]), prev[1] + Number(req.args[1]), prev[2] + Number(req.args[2])]
    }
    const cur = this.position()
    const obs = { ...this.makeTelemetry(), imageSize: 512 }
    if (req.op === 'preview_motion') {
      const motionPreview = await this.previewMotion({
        episodeId: req.episodeId,
        candidates: req.args as MotionPreviewCandidate[],
      })
      return {
        type: 'explore_action_ack',
        sessionId: req.sessionId,
        actionId: req.actionId,
        op: req.op,
        status: 'COMPLETED',
        note: 'PREVIEWED',
        state: 'EXPLORING',
        observationId: obs.observationId,
        observation: obs,
        motionPreview,
      }
    }
    if (req.op === 'measure_pixel') {
      if (req.args.length === 4) {
        return {
          type: 'explore_action_ack', sessionId: req.sessionId, actionId: req.actionId,
          op: req.op, status: 'COMPLETED', note: 'UNKNOWN', state: 'EXPLORING',
          observationId: obs.observationId, observation: obs,
          regionMeasurement: unknownRegion(req.episodeId, req.observationId, req.actionId, req.args as (number | string)[], obs.imageSize),
        }
      }
      const cam = req.args.length === 3 ? String(req.args[0]) : 'wrist'
      const u = Number(req.args.length === 3 ? req.args[1] : req.args[0])
      const v = Number(req.args.length === 3 ? req.args[2] : req.args[1])
      const mid = this.exploreNextMeasurementId++
      const meas = {
        camera: (cam === 'base' ? 'base' : 'wrist') as 'wrist' | 'base',
        u,
        v,
        xCm: Number((cur[0] + (u - 256) / 100).toFixed(2)),
        yCm: Number((cur[1] + (256 - v) / 100).toFixed(2)),
        surfaceZCm: 4.0,
        tcpZCm: cur[2],
        verticalGapCm: Number((cur[2] - 4.0).toFixed(2)),
        confidence: 'high' as const,
        measurementId: mid,
      }
      this.exploreMeasurements.set(mid, { xCm: meas.xCm, yCm: meas.yCm, surfaceZCm: meas.surfaceZCm, camera: meas.camera })
      return {
        type: 'explore_action_ack',
        sessionId: req.sessionId,
        actionId: req.actionId,
        op: req.op,
        status: 'COMPLETED',
        note: 'MEASURED',
        state: 'EXPLORING',
        actualDeltaCm: [0, 0, 0],
        actualYawDeltaDeg: 0,
        observationId: obs.observationId,
        observation: obs,
        measurement: meas,
        measurementId: mid,
      }
    }
    return {
      type: 'explore_action_ack',
      sessionId: req.sessionId,
      actionId: req.actionId,
      op: req.op,
      status: 'COMPLETED',
      note: 'COMPLETED',
      state: 'EXPLORING',
      actualDeltaCm: [cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]],
      actualYawDeltaDeg: req.op === 'rotate' ? Number(req.args[0] ?? 0) : 0,
      observationId: obs.observationId,
      observation: obs,
    }
  }

  async exploreEnd(req: { sessionId: string; requestId: string; reason: string }): Promise<ExploreResult> {
    this.sensor.eePosCm = [...this.exploreStartPos] as [number, number, number]
    this.exploreState = 'REVIEWING'
    const obs = this.makeTelemetry()
    this.publish(obs)
    return {
      type: 'explore_result',
      requestId: req.requestId,
      sessionId: req.sessionId,
      episodeId: this.episodeId,
      ok: true,
      state: 'REVIEWING',
      endReason: req.reason,
      observationResult: this.exploreMeasurements.size ? 'EVIDENCE_COLLECTED' : 'NO_MEASUREMENTS',
      returnResult: 'VERIFIED',
      sceneCheck: 'UNVERIFIED',
      resumeObservationId: obs.observationId,
      measurementIds: [...this.exploreMeasurements.keys()],
      returnMetrics: { finalJointErrDeg: 0, finalPosErrCm: 0, finalRotErrDeg: 0 },
      observation: obs,
    }
  }

  async exploreSummary(payload: ExploreSummaryPayload): Promise<ExploreSummaryAck> {
    this.exploreActive = false
    this.exploreState = 'NORMAL'
    this.exploreSessionId = ''
    const verifiedObs = (payload.observations ?? [])
      .filter((o) => this.exploreMeasurements.has(o.measurementId))
      .map((o) => {
        const ref = this.exploreMeasurements.get(o.measurementId)!
        return { object: o.object, measurementId: o.measurementId, frame: 'base', camera: ref.camera, posCm: [ref.xCm, ref.yCm, ref.surfaceZCm] }
      })
    return {
      type: 'explore_summary_ack',
      sessionId: payload.sessionId,
      episodeId: this.episodeId,
      ok: true,
      state: 'NORMAL',
      summary: {
        sessionId: payload.sessionId,
        observations: verifiedObs,
        viewpoints: payload.viewpoints ?? [],
        inferences: payload.inferences ?? [],
        experience: payload.experience ?? [],
        nextSteps: payload.nextSteps ?? [],
      },
    }
  }

  async submitOpcode(action: RobotAction): Promise<SubmitResult> {
    this.submittedActions.push(action)
    const priorPayload = this.actionPayloads.get(action.id)
    if (priorPayload !== undefined) {
      if (priorPayload === JSON.stringify(action)) {
        return { receipt: this.receipts.get(action.id)!, telemetry: this.currentFrame ?? this.makeTelemetry() }
      }
      return {
        receipt: {
          episodeId: action.episodeId,
          epoch: action.epoch,
          goalId: action.goalId,
          id: action.id,
          status: 'FAILED',
          note: 'Action id was reused with a different payload.',
        },
        telemetry: this.currentFrame ?? this.makeTelemetry(),
      }
    }
    if (!this.episodeId || action.episodeId !== this.episodeId) return this.failedReceipt(action, 'STALE', 'Episode mismatch.')
    if (action.epoch !== this.epoch || action.goalId !== this.goalId) return this.failedReceipt(action, 'STALE', 'Goal version mismatch.')
    if (this.locked) return this.failedReceipt(action, 'FAILED', 'REFLEX_LOCKED')
    const newestId = this.currentFrame?.observationId ?? 0
    if (action.observationId !== newestId) return this.failedReceipt(action, 'STALE', 'Observation is stale or unknown.')
    if (!Number.isFinite(action.validForMs) || action.validForMs <= 0) {
      return this.failedReceipt(action, 'STALE', 'Action validity window is invalid.')
    }
    const capturedAt = this.observationTimes.get(action.observationId)
    if (capturedAt === undefined || performance.now() - capturedAt > action.validForMs) {
      return this.failedReceipt(action, 'STALE', 'Action observation expired before start.')
    }
    for (const dependency of action.dependsOn) {
      if (this.receipts.get(dependency)?.status !== 'COMPLETED') {
        return this.failedReceipt(action, 'FAILED', 'Action dependency is not completed.')
      }
    }
    if (action.requires?.holdState && this.sensor.holdState !== action.requires.holdState) {
      return this.failedReceipt(action, 'FAILED', 'Required hold state is not satisfied.')
    }

    const started = performance.now()
    const actionFrameCaptureMonoMs = this.currentFrame?.captureMonoMs ?? 0
    this.actionPayloads.set(action.id, JSON.stringify(action))
    const [first, second, third] = action.args
    let measurement: ActionReceipt['measurement']
    let regionMeasurement: RegionMeasurement | undefined
    const camera = first === 'base' ? 'base' : 'wrist'
    const u = Number(action.args.length === 3 ? second : first)
    const v = Number(action.args.length === 3 ? third : second)
    if (action.op === 'measure_pixel' && action.args.length === 4) {
      regionMeasurement = unknownRegion(action.episodeId, action.observationId, action.id, action.args, 256)
    } else if (action.op === 'measure_pixel') {
      const position = this.position()
      const surfaceZ = 2.0
      measurement = {
        camera, u, v,
        xCm: Number((position[0] + (u - 128) / 100).toFixed(2)),
        yCm: Number((position[1] + (128 - v) / 100).toFixed(2)),
        surfaceZCm: surfaceZ,
        tcpZCm: Number(position[2].toFixed(2)),
        verticalGapCm: Number((position[2] - surfaceZ).toFixed(2)),
        confidence: 'high',
      }
    } else if (action.op === 'align_pixel') {
      const position = this.position()
      position[0] += (u - 128) / 100
      position[1] += (128 - v) / 100
      this.sensor.eePosCm = position
      const surfaceZ = 2.0
      measurement = {
        camera, u, v,
        xCm: Number(position[0].toFixed(2)),
        yCm: Number(position[1].toFixed(2)),
        surfaceZCm: surfaceZ,
        tcpZCm: Number(position[2].toFixed(2)),
        verticalGapCm: Number((position[2] - surfaceZ).toFixed(2)),
        confidence: 'high',
      }
    } else if (action.op === 'move_delta' || action.op === 'move_ee' || action.op === 'insert') {
      const position = this.position()
      position[0] += Number(first)
      position[1] += Number(second)
      position[2] += Number(third)
      this.sensor.eePosCm = position
    } else if (action.op === 'move_to') {
      this.sensor.eePosCm = [Number(first), Number(second), Number(third)]
    } else if (action.op === 'descend') {
      const position = this.position()
      position[2] = Math.max(0, position[2] + Number(first))
      this.sensor.eePosCm = position
      this.sensor.contactState = 'SOFT_TOUCH'
      this.sensor.contactDir = 'bottom'
      this.sensor.contactSurface = 'table'
      this.sensor.signals = ['soft_touch_bottom']
    } else if (action.op === 'grip' && first === 'hold') {
      this.sensor.holdState = 'CLOSING'
      this.sensor.holdProfile = typeof second === 'string' ? (second as SensorPacket['holdProfile']) : 'normal'
      this.sensor.activeReflexes = ['GRASP_HOLD:' + this.sensor.holdProfile]
      this.sensor.signals = ['grip_closing']
      this.publish(this.makeTelemetry())
      this.sensor.holdState = this.graspSucceeds ? 'HOLDING' : 'EMPTY'
      this.sensor.signals = [this.graspSucceeds ? 'holding_stable' : 'grip_empty']
    } else if (action.op === 'grip' && first === 'release') {
      this.sensor.holdState = 'OPEN'
      this.sensor.holdProfile = 'off'
      this.sensor.activeReflexes = []
      this.sensor.signals = ['grip_open']
    } else if (action.op === 'grip' && first === 'set') {
      this.sensor.gripWidthCm = Number(second)
    } else if (action.op === 'home') {
      this.sensor.eePosCm = [0, 0, 10]
    } else if (action.op === 'rotate') {
      const rpy = this.sensor.eeRpyDeg
      this.sensor.eeRpyDeg = Array.isArray(rpy) ? [rpy[0], rpy[1], rpy[2] + Number(first)] : [0, 0, Number(first)]
    } else if (action.op === 'orient') {
      this.sensor.eeRpyDeg = [Number(first), Number(second), Number(third)]
    }

    this.sensor.reflexLocked = this.locked
    const telemetry = this.makeTelemetry()
    this.publish(telemetry)
    const receipt: ActionReceipt = {
      episodeId: this.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      ...(action.armId && { armId: action.armId }),
      id: action.id,
      status: 'COMPLETED',
      note: this.sensor.holdState === 'CLOSING' ? 'CLOSING' : String(this.sensor.holdState ?? 'completed'),
      elapsedMs: Math.round(performance.now() - started),
      actionObservationId: action.observationId,
      completionObservationId: telemetry.observationId,
      actionCaptureMonoMs: actionFrameCaptureMonoMs,
      startedMonoMs: actionFrameCaptureMonoMs,
      completedMonoMs: telemetry.captureMonoMs,
      observationId: telemetry.observationId,
      validForMs: action.validForMs,
      ...(measurement && { measurement }),
      ...(regionMeasurement && { regionMeasurement }),
    }
    this.receipts.set(action.id, receipt)
    return { receipt, telemetry }
  }

  private failedReceipt(action: RobotAction, status: ActionReceipt['status'], note: string): SubmitResult {
    const prior = this.receipts.get(action.id)
    if (prior) return { receipt: prior, telemetry: this.currentFrame ?? this.makeTelemetry() }
    const telemetry = this.makeTelemetry()
    this.publish(telemetry)
    const receipt: ActionReceipt = {
      episodeId: action.episodeId,
      epoch: action.epoch,
      goalId: action.goalId,
      ...(action.armId && { armId: action.armId }),
      id: action.id,
      status,
      note,
      actionObservationId: action.observationId,
      completionObservationId: telemetry.observationId,
      actionCaptureMonoMs: telemetry.captureMonoMs - 500,
      startedMonoMs: telemetry.captureMonoMs - 500,
      completedMonoMs: telemetry.captureMonoMs,
      observationId: telemetry.observationId,
      validForMs: action.validForMs,
    }
    this.receipts.set(action.id, receipt)
    this.actionPayloads.set(action.id, JSON.stringify(action))
    return { receipt, telemetry }
  }

  private position(): [number, number, number] {
    const current = this.sensor.eePosCm
    return Array.isArray(current) ? [...current] as [number, number, number] : [0, 0, 0]
  }

  private makeTelemetry(): TelemetryFrame {
    this.observationId++
    this.captureMonoMs += 500
    const frame: TelemetryFrame = {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalId: this.goalId,
      ...(this.activeArmId && { armId: this.activeArmId }),
      observationId: this.observationId,
      captureMonoMs: this.captureMonoMs,
      physicsStep: this.observationId * 10,
      sensor: { ...this.sensor },
    }
    this.currentFrame = frame
    this.observationTimes.set(frame.observationId, performance.now())
    while (this.observationTimes.size > 100) this.observationTimes.delete(this.observationTimes.keys().next().value!)
    return frame
  }

  private publish(frame: TelemetryFrame) {
    this.listeners.forEach((listener) => listener(frame))
  }

  subscribeTelemetry(listener: (frame: TelemetryFrame) => void) {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  onReflexEvent(listener: (event: ReflexEvent) => void) {
    this.reflexListeners.add(listener)
    return () => this.reflexListeners.delete(listener)
  }

  async requestRecovery(episodeId: string, requestId: string, lockId: string): Promise<RecoveryAck> {
    if (episodeId !== this.episodeId) {
      return { episodeId, requestId, lockId, approved: false, locked: this.locked, reason: 'episode_mismatch' }
    }
    const approved = this.locked && lockId === this.lockId && this.recoveryApproved
    if (approved) {
      this.locked = false
      this.sensor.reflexLocked = false
      this.currentFrame = this.makeTelemetry()
      this.publish(this.currentFrame)
    }
    return {
      episodeId: this.episodeId,
      requestId,
      lockId,
      approved,
      locked: this.locked,
      reason: approved ? undefined : 'state_unverified',
    }
  }

  triggerCollision(code = 'COLLISION') {
    this.locked = true
    this.lockId = 'mock-lock-' + this.observationId
    this.sensor.reflexLocked = true
    this.sensor.contactState = 'COLLISION'
    this.sensor.signals = [code.toLowerCase()]
    const frame = this.makeTelemetry()
    this.publish(frame)
    const event: ReflexEvent = {
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalId: this.goalId,
      lockId: this.lockId,
      code,
      severity: 'CRITICAL',
      locked: true,
      observationId: frame.observationId,
    }
    this.reflexListeners.forEach((listener) => listener(event))
    return event
  }

  async preempt(req: PreemptRequest): Promise<PreemptAck> {
    this.preemptHistory.push({ ...req })
    const cancelled = req.episodeId === this.episodeId && req.epoch === this.epoch && req.goalId === this.goalId
    return { ...req, cancelled }
  }

  setHoldState(state: SensorPacket['holdState']) {
    this.sensor.holdState = state
    this.sensor.signals = [state === 'SLIP_COMPENSATING' ? 'slip_compensating' : String(state).toLowerCase()]
    const frame = this.makeTelemetry()
    this.publish(frame)
    return frame
  }

  sampleTelemetry() {
    const frame = this.makeTelemetry()
    this.publish(frame)
    return frame
  }

  async highResSnapshot(_signal?: AbortSignal, options?: { includeBaseDepth?: boolean }): Promise<HighResSnapshot> {
    return {
      type: 'snapshot',
      episodeId: this.episodeId,
      observationId: this.currentFrame?.observationId,
      captureMonoMs: this.currentFrame?.captureMonoMs,
      physicsStep: this.currentFrame?.physicsStep,
      sensor: { ...this.sensor },
      mosaicJpegB64: this.currentFrame?.mosaicJpegB64,
      ...(options?.includeBaseDepth && this.currentFrame?.mosaicJpegB64
        ? { baseHeightRgb: this.currentFrame.mosaicJpegB64 }
        : {}),
    }
  }

  async previewMotion(
    req: { episodeId: string; candidates: MotionPreviewCandidate[]; keepLevel?: boolean },
  ): Promise<MotionPreviewResult> {
    const startPos = Array.isArray(this.sensor.eePosCm) ? (this.sensor.eePosCm as [number, number, number]) : ([0, 0, 15] as [number, number, number])
    const startRpy = Array.isArray(this.sensor.eeRpyDeg) ? (this.sensor.eeRpyDeg as [number, number, number]) : ([180, 0, 0] as [number, number, number])
    return {
      type: 'preview_motion_result',
      ok: true,
      episodeId: req.episodeId || this.episodeId,
      observationId: this.currentFrame?.observationId ?? 0,
      physicsStep: this.currentFrame?.physicsStep ?? 0,
      startPosCm: startPos,
      startRpyDeg: startRpy,
      startMinJointMarginDeg: 25,
      collisionChecked: false,
      results: req.candidates.map((cand) => ({
        id: cand.id,
        reachable: true,
        completedSteps: cand.steps.length,
        totalSteps: cand.steps.length,
        failedStepIndex: null,
        blockedReason: null,
        reachedPosCm: startPos,
        reachedRpyDeg: startRpy,
        reachedFraction: 1,
        minJointMarginDeg: 20,
        limitingJoint: { joint: 6, side: 'upper', marginDeg: 20 },
        workspaceClamped: false,
      })),
    }
  }

  async evaluate(): Promise<EvaluateResult> {
    return { success: false, score: 0, terminated: false, truncated: false, terminationReason: null, raw: { detail: 'Mock evaluator has no task truth.' } }
  }

  async health() {
    return {
      healthy: true,
      episodeId: this.episodeId,
      epoch: this.epoch,
      goalId: this.goalId,
      locked: this.locked,
      exploreState: this.exploreState,
      exploreSessionId: this.exploreSessionId ?? null,
      observationId: this.currentFrame?.observationId,
    }
  }

  get latestTelemetry() {
    return this.currentFrame
  }

  close() {
    if (this.closed) return
    this.closed = true
    this.listeners.clear()
    this.reflexListeners.clear()
    this.receipts.clear()
    this.actionPayloads.clear()
    this.observationTimes.clear()
    this.currentFrame = undefined
  }
}
