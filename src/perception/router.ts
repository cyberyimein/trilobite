import { config } from '../config/config.ts'
import type { ObservationMode, TelemetryFrame } from '../contracts/robot-types.ts'
import { formatSensorPacket } from './format.ts'

const UNKNOWN = 'unknown'

const PRIVILEGED_KEYS = [
  'oracleFields',
  'targetTruth',
  'targetIsGrasped',
  'isGrasping',
  'objectPoseCm',
  'cubePoseCm',
  'slipVelocity',
  'slipRate',
  'extra',
  'oracle',
] as const

export function filterTelemetryByMode(frame: TelemetryFrame, mode: ObservationMode): TelemetryFrame {
  const clone: TelemetryFrame = { ...frame, sensor: { ...frame.sensor } }
  if (mode !== 'oracle') {
    delete clone.oracle
    for (const key of PRIVILEGED_KEYS) {
      delete clone[key]
      delete clone.sensor[key]
    }
    if (mode === 'sensors' && clone.rawSummary && typeof clone.rawSummary === 'object') {
      const sanitized: Record<string, unknown> = { ...clone.rawSummary }
      for (const key of PRIVILEGED_KEYS) delete sanitized[key]
      if (Object.keys(sanitized).length > 0) clone.rawSummary = sanitized
      else delete clone.rawSummary
    } else {
      delete clone.rawSummary
    }
  }
  if (mode === 'vision') {
    delete clone.arms
    clone.sensor = {
      eePosCm: UNKNOWN,
      eeRpyDeg: UNKNOWN,
      eeVelCmS: UNKNOWN,
      depthGridCm: UNKNOWN,
      centerDepthCm: UNKNOWN,
      objReliefCm: UNKNOWN,
      tcpSurfaceZCm: UNKNOWN,
      tcpClearanceCm: UNKNOWN,
      localHeightmap: UNKNOWN,
      lastMeasurement: UNKNOWN,
      bodyMemory: UNKNOWN,
      spatialMemory: UNKNOWN,
      holdState: 'unknown',
      holdProfile: 'unknown',
      gripWidthCm: UNKNOWN,
      contactState: 'unknown',
      contactForceN: UNKNOWN,
      contactDir: 'unknown',
      contactSurface: 'unknown',
      activeReflexes: UNKNOWN,
      wsWarn: UNKNOWN,
      minJointMargin: UNKNOWN,
      motionState: UNKNOWN,
      reflexLocked: UNKNOWN,
      signals: UNKNOWN,
    }
  }
  if (mode === 'sensors') {
    delete clone.sensor.oracle
  }
  return clone
}

export type PerceptionRouterOptions = {
  filterFrame?: (frame: TelemetryFrame) => TelemetryFrame
  keyframeStepKey?: (frame: TelemetryFrame) => number | string | undefined
}

export class PerceptionRouter {
  private latestByEpisode = new Map<string, TelemetryFrame>()
  private frames: TelemetryFrame[] = []
  private causalFrames: TelemetryFrame[] = []
  private frameStepKeys: Array<number | string> = []
  private anomalies: Array<{ frame?: TelemetryFrame; receipt?: unknown }> = []
  private readonly customFilter?: (frame: TelemetryFrame) => TelemetryFrame
  private readonly keyframeStepKey?: (frame: TelemetryFrame) => number | string | undefined

  constructor(
    readonly mode: ObservationMode = config.observationMode,
    readonly maxFrames = 20,
    readonly retentionMs = 10_000,
    readonly sampleIntervalMs = 500,
    options: PerceptionRouterOptions = {},
  ) {
    this.customFilter = options.filterFrame
    this.keyframeStepKey = options.keyframeStepKey
  }

  route(frame: TelemetryFrame): TelemetryFrame | undefined {
    const prior = this.latestByEpisode.get(frame.episodeId)
    if (prior && frame.observationId <= prior.observationId) return undefined
    const filtered = this.filter(frame)
    this.latestByEpisode.set(frame.episodeId, filtered)
    if (this.frames.at(-1)?.episodeId !== frame.episodeId) {
      this.frames = []
      this.causalFrames = []
      this.frameStepKeys = []
    }
    const stepKey = this.keyframeStepKey?.(filtered)
    if (stepKey !== undefined) {
      // Step-based retention (turn-based embodiments): deduplicate by official step and keep most recent N
      // regardless of wall-clock LLM inference latency!
      const existingIdx = this.frameStepKeys.indexOf(stepKey)
      if (existingIdx >= 0) {
        this.frames[existingIdx] = filtered
        this.causalFrames[existingIdx] = filtered
      } else {
        this.frameStepKeys.push(stepKey)
        this.frames.push(filtered)
        this.causalFrames.push(filtered)
        while (this.frames.length > this.maxFrames) {
          this.frameStepKeys.shift()
          this.frames.shift()
          this.causalFrames.shift()
        }
      }
      return filtered
    }
    const lastFrame = this.frames.at(-1)
    if (!lastFrame || frame.captureMonoMs - lastFrame.captureMonoMs >= this.sampleIntervalMs) {
      this.frames.push(filtered)
      this.causalFrames.push(this.mode === 'oracle' ? { ...frame, sensor: { ...frame.sensor } } : filtered)
      const cutoff = frame.captureMonoMs - this.retentionMs
      while (this.frames.length > this.maxFrames || (this.frames[0] && this.frames[0].captureMonoMs < cutoff)) {
        this.frames.shift()
        this.causalFrames.shift()
      }
    }
    return filtered
  }

  ingest(frame: TelemetryFrame) {
    return this.route(frame)
  }

  latest(episodeId?: string) {
    if (episodeId) return this.latestByEpisode.get(episodeId)
    let latest: TelemetryFrame | undefined
    for (const frame of this.latestByEpisode.values()) {
      if (!latest || frame.captureMonoMs > latest.captureMonoMs) latest = frame
    }
    return latest
  }

  get keyframes() {
    return [...this.frames]
  }

  get causalKeyframes() {
    return [...this.causalFrames]
  }

  retainAnomaly(frame?: TelemetryFrame, receipt?: unknown) {
    this.anomalies.push({ frame: frame ? this.filter(frame) : undefined, receipt })
    if (this.anomalies.length > 100) this.anomalies.shift()
  }

  get anomalyFrames() {
    return [...this.anomalies]
  }

  format(frame: TelemetryFrame) {
    return formatSensorPacket(this.filter(frame))
  }

  private filter(frame: TelemetryFrame): TelemetryFrame {
    return this.customFilter ? this.customFilter(frame) : filterTelemetryByMode(frame, this.mode)
  }
}
