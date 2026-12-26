export type ObservationMode = 'vision' | 'sensors' | 'oracle'
export type HoldProfile = 'off' | 'fragile' | 'normal' | 'firm'
export type HoldState =
  | 'OPEN'
  | 'CLOSING'
  | 'COMPLIANT_SEAT'
  | 'RELEASING'
  | 'HOLDING'
  | 'SLIP_COMPENSATING'
  | 'EMPTY'
  | 'LOST'
  | 'unknown'
export type ContactState = 'FREE' | 'SOFT_TOUCH' | 'HARD_CONTACT' | 'SIDE_BRUSH' | 'BLOCKED' | 'COLLISION' | 'unknown'
export type GoalKind =
  | 'APPROACH'
  | 'ALIGN'
  | 'GRASP'
  | 'TRANSPORT'
  | 'PLACE'
  | 'PUSH'
  | 'INSPECT'
  | 'RECOVER'
export type SuccessCheck =
  | { field: 'holdState'; op: 'eq'; value: string }
  | { field: 'zCm'; op: 'gte'; value: number }

export type Goal = {
  goalId: string
  armId?: ArmId
  epoch: number
  kind: GoalKind
  objective: string
  visualAnchor: string
  relevantFacts?: string[]
  approxTargetCm?: [number, number, number]
  approachHint?: 'top_down' | 'front' | 'side' | 'any'
  constraints: {
    maxStepCm?: number
    speedScale?: number
    holdProfile?: HoldProfile
    keepLevel?: boolean
    includeBaseDepth?: boolean
    forceStopN?: number
    touchStopN?: number
  }
  successCriteria: string
  successChecks?: SuccessCheck[]
  abortConditions: string[]
  timeoutMs: number
}

export type RobotAction = {
  type: 'opcode'
  episodeId: string
  armId?: ArmId
  epoch: number
  goalId: string
  batchId: string
  id: number
  observationId: number
  validForMs: number
  dependsOn: number[]
  requires?: { holdState?: 'HOLDING' | 'OPEN' }
  op: string
  args: (number | string)[]
}

export type Vec3 = [number, number, number]
export type RegionMeasurement = {
  actionId?: number
  episodeId: string
  observationId: number
  captureMonoMs?: number
  calibrationVersion?: string
  camera: 'wrist' | 'base'
  imageSize: [number, number]
  windowXYWH: [number, number, number, number]
  clippedFraction: number
  unknownFraction: number
  status: 'SINGLE' | 'MULTIPLE' | 'UNKNOWN'
  centerSurfaceId: string | null
  centerDepthCm?: number | null
  omittedSurfaces?: number
  surfaces: Array<{
    id: string
    measurementId?: number
    sampleUV: [number, number]
    posCm: Vec3
    cameraDepthCm: number
    coverage: number
    axisDeg: number | null
    axis3D?: Vec3 | null
    inclinationDeg?: number | null
    zRangeCm?: number | null
    normalBase: Vec3 | null
    planeResidualCm: number | null
    touchesBoundary: boolean
  }>
}
export type GraspDepth = {
  observationId: number
  leftClearanceCm: number | null
  rightClearanceCm: number | null
  centerSurfaceZCm: number | null
  leftObservedMinCm?: number
  rightObservedMinCm?: number
  leftCoverage?: number
  rightCoverage?: number
  reason?: string
}
type PathStatus = 'BLOCKED' | 'UNKNOWN' | 'CLEAR'
export type PathCheck = {
  observationId: number | null
  advisory: boolean
  requestedDzCm: number
  boundedDzCm: number
  left: PathStatus
  right: PathStatus
  result: PathStatus
}
export type PixelMeasurement = {
  camera?: 'wrist' | 'base'
  u: number
  v: number
  xCm: number | null
  yCm: number | null
  surfaceZCm: number | null
  tcpZCm: number
  verticalGapCm: number | null
  confidence: 'high' | 'medium' | 'low' | 'unknown'
}
export type LocalHeightmap = {
  size: number
  cellCm: number
  originBaseCm: [number, number]
  gridCm: (number | null)[][]
}
export type MotionFeedback = {
  executed?: boolean
  recoveryDeltaCm?: Vec3
  requestedDeltaCm?: Vec3
  boundedDeltaCm?: Vec3
  actualDeltaCm?: Vec3
  actualRpyDeltaDeg?: Vec3
  requestedRpyDeltaDeg?: Vec3
  remainingCm?: number
  remainingDeg?: Vec3
  contactStopOpposingN?: number
  contactStopDir?: string
  joint?: {
    joint?: number
    side?: 'lower' | 'upper'
    marginDeg: number
    predictedMarginDeg?: number
    actualMarginDeg?: number
    trend: string
  }
}
export type LastActionFeedback = {
  motionFeedback?: MotionFeedback
  op: string
  args?: (number | string)[]
  status: string
  note?: string
  deltaCm?: Vec3
}
export type SpatialMemoryState = 'VISIBLE' | 'PARTIAL' | 'OCCLUDED' | 'ATTACHED' | 'DISTURBED' | 'LOST'
export type SpatialMemoryEntry = {
  id: string
  posCm: Vec3
  state: SpatialMemoryState
  source: string
  lastSeenObsId: number
  uncertaintyCm: number
  radiusCm?: number
  attached?: boolean
  attachedArmId?: ArmId
  holders?: ArmId[]
  axis3D?: Vec3
  normalBase?: Vec3
  endpointsCm?: [Vec3, Vec3]
  sizeCm?: Vec3
  notes?: string
}
export type SpatialMemoryUpsert = {
  id: string
  posCm: Vec3
  source?: string
  radiusCm?: number
  attached?: boolean
  axis3D?: Vec3
  normalBase?: Vec3
  endpointsCm?: [Vec3, Vec3]
  sizeCm?: Vec3
  notes?: string
}
export type HeldObjectMemory = {
  id: string
  source: string
  shape: string
  confidence: 'HIGH' | 'MEDIUM' | 'LOW' | string
  disturbed: boolean
  clipped: boolean
  graspObsId: number
  rotSinceGraspDeg: number
  tcpDeltaSinceGraspCm: Vec3
  centerCm?: Vec3
  longAxisBase?: Vec3
  axisYawDeg?: number
  inclinationDeg?: number
  endpointACm?: Vec3
  endpointBCm?: Vec3
  lengthCm?: number
  notes?: string
}
export type BodyMemory = {
  tcpPosCm: Vec3
  tcpRpyDeg: Vec3
  jawAxisBase: Vec3
  approachAxisBase: Vec3
  holding: boolean
  gripWidthCm: number
  minJointMarginDeg: number | null
  tightestJoint: { joint: number; side: 'lower' | 'upper'; marginDeg: number } | null
  heldObject: HeldObjectMemory | null
}
export type SpatialMemoryPatch = {
  upsert?: SpatialMemoryUpsert[]
  delete?: string[]
}
export type SpatialMemoryAck = {
  type?: 'spatial_memory_ack'
  requestId?: string
  episodeId: string
  ok: boolean
  reason?: string
  spatialMemory: SpatialMemoryEntry[]
}
export type ExploreState =
  | 'NORMAL'
  | 'ACQUIRING'
  | 'EXPLORING'
  | 'RETURNING'
  | 'VERIFYING'
  | 'REVIEWING'
  | 'RECOVERY_REQUIRED'
export type ExploreStartAck = {
  type?: 'explore_start_ack'
  requestId?: string
  sessionId?: string
  episodeId: string
  epoch?: number
  goalId?: string
  ok: boolean
  state: ExploreState
  reason?: string
  imageSize?: number
  canMove?: boolean
  startObservationId?: number
  observation?: TelemetryFrame
}
export type MotionPreviewOp = 'move_delta' | 'move_to' | 'move_ee' | 'descend' | 'rotate' | 'orient'
export type MotionPreviewStep = {
  op: MotionPreviewOp
  args: number[]
}
export type MotionPreviewCandidate = {
  id: string
  steps: MotionPreviewStep[]
}
export type MotionPreviewCandidateResult = {
  id: string
  reachable: boolean
  completedSteps: number
  totalSteps: number
  failedStepIndex: number | null
  blockedReason: string | null
  reachedPosCm: Vec3
  reachedRpyDeg: Vec3
  reachedFraction: number
  minJointMarginDeg: number
  limitingJoint: {
    joint?: number
    side?: 'lower' | 'upper'
    marginDeg: number
    predictedMarginDeg?: number
    trend?: string
  } | null
  workspaceClamped: boolean
}
export type MotionPreviewResult = {
  type?: 'preview_motion_result'
  ok: boolean
  episodeId?: string
  observationId?: number
  physicsStep?: number
  startPosCm?: Vec3
  startRpyDeg?: Vec3
  startMinJointMarginDeg?: number
  collisionChecked: boolean
  reason?: string
  results: MotionPreviewCandidateResult[]
}
export type ExploreActionAck = {
  type?: 'explore_action_ack'
  sessionId: string
  episodeId?: string
  epoch?: number
  actionId: number
  op?: string
  status: 'COMPLETED' | 'FAILED' | 'STALE'
  note?: string
  state?: ExploreState
  actualDeltaCm?: Vec3
  actualYawDeltaDeg?: number
  observationId?: number
  observation?: TelemetryFrame
  regionMeasurement?: RegionMeasurement
  motionFeedback?: MotionFeedback
  motionPreview?: MotionPreviewResult
  pathCheck?: PathCheck
  measurement?: PixelMeasurement & { measurementId?: number }
  measurementId?: number
}
export type ExploreResult = {
  type?: 'explore_result'
  requestId?: string
  sessionId: string
  episodeId?: string
  ok: boolean
  state: ExploreState
  reason?: string
  endReason?: string
  observationResult?: string
  returnResult?: 'VERIFIED' | 'BLOCKED' | 'VERIFICATION_FAILED'
  sceneCheck?: string
  resumeObservationId?: number
  measurementIds?: number[]
  returnMetrics?: Record<string, unknown>
  observation?: TelemetryFrame
}
export type ExploreSummaryPayload = {
  sessionId: string
  episodeId?: string
  readiness?: 'COMPLETE' | 'INCOMPLETE'
  unresolved?: string[]
  observations?: Array<{ object: string; measurementId: number; surfaceId?: string; posCm?: Vec3; frame?: string }>
  viewpoints?: Array<{ observationId: number; actionId?: number; actualYawDeltaDeg?: number; purpose: string }>
  inferences?: string[]
  experience?: string[]
  nextSteps?: string[]
}
export type ExploreSummaryAck = {
  type?: 'explore_summary_ack'
  sessionId: string
  episodeId?: string
  ok: boolean
  state: ExploreState
  reason?: string
  summary?: Record<string, unknown>
}
export type SensorPacket = {
  eePosCm?: Vec3 | 'unknown'
  eeRpyDeg?: Vec3 | 'unknown'
  eeVelCmS?: Vec3 | 'unknown'
  depthGridCm?: (number | 'unknown')[] | 'unknown'
  centerDepthCm?: number | 'unknown'
  objReliefCm?: number | 'unknown'
  tcpSurfaceZCm?: number | null | 'unknown'
  tcpClearanceCm?: number | null | 'unknown'
  localHeightmap?: LocalHeightmap | null | 'unknown'
  graspDepth?: GraspDepth
  lastRegion?: RegionMeasurement
  recentRegions?: RegionMeasurement[]
  lastPathCheck?: PathCheck
  lastMeasurement?: PixelMeasurement | 'unknown'
  lastAction?: LastActionFeedback
  bodyMemory?: BodyMemory | 'unknown'
  spatialMemory?: SpatialMemoryEntry[] | 'unknown'
  holdState?: HoldState
  holdProfile?: HoldProfile | 'unknown'
  gripWidthCm?: number | 'unknown'
  contactState?: ContactState
  contactForceN?: number | 'unknown'
  contactDir?: 'none' | 'bottom' | 'top' | 'left' | 'right' | 'front' | 'back' | 'unknown'
  contactSurface?: 'none' | 'table' | 'object' | 'obstacle' | 'unknown'
  activeReflexes?: string[] | 'unknown'
  wsWarn?: string | 'none' | 'unknown'
  minJointMargin?: number | string | 'unknown'
  motionState?: string | 'unknown'
  reflexLocked?: boolean | 'unknown'
  signals?: string[] | 'unknown'
  activeArmId?: DualArmId
  arms?: Partial<Record<DualArmId, ArmStateSnapshot>>
  [key: string]: unknown
}

export type RawSummary = {
  fingerForceN?: [number, number]
  forceVectorN?: Vec3
  slipRate?: number
  jointTorqueNm?: number[]
  peaks?: Record<string, number>
  [key: string]: unknown
}

export type TelemetryFrame = {
  episodeId: string
  armId?: ArmId
  worldRevision?: number
  arms?: Partial<Record<DualArmId, ArmStateSnapshot>>
  epoch: number
  goalId: string
  observationId: number
  captureMonoMs: number
  physicsStep?: number
  sensor: SensorPacket
  mosaicJpeg?: Uint8Array
  mosaicJpegB64?: string
  imageSize?: number
  rawSummary?: RawSummary
  oracle?: Record<string, unknown>
  capturedAt?: string
  [key: string]: unknown
}

export type ActionReceipt = {
  episodeId: string
  armId?: ArmId
  worldRevision?: number
  epoch: number
  goalId: string
  id: number
  status: 'COMPLETED' | 'FAILED' | 'CANCELLED' | 'STALE'
  note?: string
  deltaCm?: Vec3
  elapsedMs?: number
  regionMeasurement?: RegionMeasurement
  motionFeedback?: MotionFeedback
  pathCheck?: PathCheck
  measurement?: PixelMeasurement
  actionObservationId?: number
  completionObservationId?: number
  actionCaptureMonoMs?: number
  startedMonoMs?: number
  completedMonoMs?: number
  observationId?: number
  validForMs?: number
  detail?: string
}

export type PreemptRequest = {
  episodeId: string
  epoch: number
  goalId: string
  batchId?: string
  reason?: string
}

export type PreemptAck = PreemptRequest & { type?: 'preempt_ack'; cancelled: boolean }

export type ReflexEvent = {
  episodeId: string
  armId?: ArmId
  epoch: number
  goalId: string
  lockId?: string
  code: string
  severity: 'MINOR' | 'CRITICAL'
  locked: boolean
  observationId?: number
  detail?: string
}

export type GoalAck = {
  armId?: ArmId
  status?: 'FAILED' | 'STALE'
  note?: string
  episodeId: string
  requestId?: string
  epoch: number
  goalSeq: number
  goalId: string
  locked: boolean
}

export type RecoveryAck = {
  episodeId: string
  requestId: string
  lockId: string
  approved: boolean
  locked: boolean
  reason?: string
}

export type ResetResponse = {
  arms?: DualArmId[]
  armDescriptors?: Partial<Record<DualArmId, string>>
  episodeId: string
  task?: string
  clock?: Record<string, unknown>
  observation?: TelemetryFrame
  physicsHz?: number
  controlHz?: number
  maxSteps?: number
  clockMode?: 'paused' | 'real_time' | 'scaled_time'
  timeScale?: number
  workspace?: Record<string, unknown>
  calibration?: Record<string, unknown>
  initialSnapshot?: HighResSnapshot
  [key: string]: unknown
}

export type RgbImageData = Uint8Array | string | number[][][] | number[][][][]

export type HighResSnapshot = {
  episodeId?: string
  type?: 'snapshot'
  baseRgb?: RgbImageData
  baseHeightRgb?: RgbImageData
  wristRgb?: RgbImageData
  sideRgb?: RgbImageData
  sensor?: SensorPacket
  rawSummary?: RawSummary
  observationId?: number
  captureMonoMs?: number
  physicsStep?: number
  mosaicJpegB64?: string
  observation?: TelemetryFrame
  [key: string]: unknown
}

export type EvaluateResult = {
  success?: boolean
  score?: number | null
  terminated?: boolean
  truncated?: boolean
  detail?: string
  terminationReason?: string | null
  raw?: unknown
  [key: string]: unknown
}

export type ArmId = 'left' | 'right' | 'arm'

export type DualArmId = 'left' | 'right'

export type ArmIntent = {
  state: string
  actionId?: number | null
}

export type ArmStateSnapshot = {
  armId: DualArmId
  agentUid: string
  tcpWorldCm: [number, number, number] | null
  tcpBaseCm?: [number, number, number] | null
  tcpRpyDeg?: [number, number, number] | null
  gripWidthCm: number | null
  grasped: boolean
  holdState?: HoldState
  holdProfile?: HoldProfile | 'unknown'
  contactForceN?: number | null
  minJointMarginDeg?: number | null
  heldObjectId?: string | null
  epoch?: number
  goalId?: string | null
  locked?: boolean
  sensorValid?: boolean
  includeBaseDepth?: boolean
  mosaicJpegB64?: string
  intent?: ArmIntent
}

export type SharedObjectSnapshot = {
  posWorldCm: [number, number, number]
  sizeCm?: number
  holders: DualArmId[]
  source?: string
  observedAtStep?: number
}

export type WorldSnapshot = {
  episodeId: string
  worldRevision: number
  physicsStep: number
  controlStep: number
  frame: 'WORLD'
  worldLocked: boolean
  worldLockReason?: string | null
  brainTriViewJpegB64?: string
  arms: Record<DualArmId, ArmStateSnapshot>
  objects: Record<string, SharedObjectSnapshot>
}

export type DualArmGoal = Goal & {
  episodeId?: string
  armId: DualArmId
  dependsOnGoalIds?: string[]
}

export type DualArmAction = RobotAction & {
  armId: DualArmId
}

export type DualArmReceipt = ActionReceipt & {
  armId: DualArmId
  worldRevision: number
  physicsStep: number
  snapshot?: WorldSnapshot
}
