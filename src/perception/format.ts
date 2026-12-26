import { filterSensorByBodyConfig, getBodyConfig, type BodyConfig } from '../config/body-config.ts'
import type { TelemetryFrame } from '../contracts/robot-types.ts'

const UNKNOWN = 'unknown'

function value(value: unknown, suffix = ''): string {
  if (typeof value === 'number' && Number.isFinite(value)) return String(Number(value.toFixed(2))) + suffix
  if (typeof value === 'string') return value
  return UNKNOWN
}

function valueNumber(value: unknown, suffix = '') {
  return typeof value === 'number' && Number.isFinite(value) ? String(Number(value.toFixed(2))) + suffix : UNKNOWN
}

function vector(value: unknown, suffix = '') {
  return Array.isArray(value) && value.length === 3 ? value.map((part) => valueNumber(part, suffix)).join(', ') : UNKNOWN
}

function depthGrid(value: unknown) {
  if (!Array.isArray(value) || value.length !== 9) return UNKNOWN
  return `[${value.slice(0, 3).map((n) => valueNumber(n)).join(', ')} | ${value.slice(3, 6).map((n) => valueNumber(n)).join(', ')} | ${value.slice(6, 9).map((n) => valueNumber(n)).join(', ')}]`
}

export function formatSensorPacket(frame: TelemetryFrame, bodyConfig: BodyConfig = getBodyConfig()) {
  const sensor = filterSensorByBodyConfig(frame.sensor, bodyConfig) ?? frame.sensor
  const time = value(frame.captureMonoMs / 1000, 's')
  const position = vector(sensor.eePosCm)
  const rpy = vector(sensor.eeRpyDeg)
  const velocity = vector(sensor.eeVelCmS)
  const depth = depthGrid(sensor.depthGridCm)
  const gripState = value(sensor.holdState)
  const gripProfile = value(sensor.holdProfile)
  const width = value(sensor.gripWidthCm, 'cm')
  const contact = value(sensor.contactState)
  const contactForce = value(sensor.contactForceN, 'N')
  const direction = value(sensor.contactDir)
  const surface = value(sensor.contactSurface)
  const reflexes = Array.isArray(sensor.activeReflexes) ? sensor.activeReflexes.join(', ') || 'none' : UNKNOWN
  const locked = typeof sensor.reflexLocked === 'boolean' ? String(sensor.reflexLocked) : UNKNOWN
  const margin = value(sensor.minJointMargin)
  const warning = value(sensor.wsWarn)
  const signals = Array.isArray(sensor.signals) ? sensor.signals.join(', ') || 'none' : UNKNOWN
  const armTag = frame.armId ? ` arm=${frame.armId}` : ''
  const revTag = typeof frame.worldRevision === 'number' ? ` rev=${frame.worldRevision}` : ''
  const lines = [
    `[SENSOR_PACKET #${frame.observationId} t=${time} epoch=${frame.epoch}${armTag}${revTag} goal=${frame.goalId} state=${value(sensor.motionState)}]`,
    `POSE: pos=(${position})cm rpy=(${rpy})deg vel=(${velocity})cm/s`,
    `DEPTH_3x3(cm): ${depth} (center=${value(sensor.centerDepthCm, 'cm')}, relief=${value(sensor.objReliefCm, 'cm')}, tcp_surface_z=${value(sensor.tcpSurfaceZCm, 'cm')}, tcp_clearance=${value(sensor.tcpClearanceCm, 'cm')})`,
    `GRIP: state=${gripState} profile=${gripProfile} width=${width}`,
    `CONTACT: state=${contact} force=${contactForce} dir=${direction} surface=${surface}`,
    `REFLEX: active=[${reflexes}] locked=${locked}`,
    `LIMITS: min_joint_margin=${margin} ws_warn=${warning}`,
    `SIGNALS: ${signals}`,
  ]
  const g = sensor.graspDepth
  if (g) {
    if (bodyConfig.advisory.fingerDescentClearance) {
      lines.push(`GRASP_DEPTH #${g.observationId}: left=${value(g.leftClearanceCm, 'cm')} center_z=${value(g.centerSurfaceZCm, 'cm')} right=${value(g.rightClearanceCm, 'cm')}`)
    } else {
      lines.push(`GRASP_DEPTH #${g.observationId}: center_z=${value(g.centerSurfaceZCm, 'cm')}`)
    }
  }
  if (bodyConfig.advisory.fingerDescentClearance && sensor.lastPathCheck) {
    lines.push(`LAST_PATH_CHECK: ${JSON.stringify(sensor.lastPathCheck)}`)
  }
  if (Array.isArray(sensor.recentRegions) && sensor.recentRegions.length > 1) {
    for (const region of sensor.recentRegions) {
      lines.push(`REGION #${region.observationId}: ${JSON.stringify(region)}`)
    }
  } else if (sensor.lastRegion) {
    lines.push(`LAST_REGION #${sensor.lastRegion.observationId}: ${JSON.stringify(sensor.lastRegion)}`)
  }
  const m = sensor.lastMeasurement
  if (m && typeof m === 'object') {
    lines.push(
      `LAST_MEASURE: cam=${value(m.camera ?? 'wrist')} pixel=(${value(m.u)},${value(m.v)}) pos=(${value(m.xCm)},${value(m.yCm)})cm surface_z=${value(m.surfaceZCm, 'cm')} tcp_z=${value(m.tcpZCm, 'cm')} vertical_gap=${value(m.verticalGapCm, 'cm')} conf=${value(m.confidence)}`,
    )
  }
  const lastAction = sensor.lastAction
  if (lastAction && typeof lastAction === 'object') {
    if (lastAction.motionFeedback) lines.push(`MOTION_FEEDBACK: ${JSON.stringify(lastAction.motionFeedback)}`)
    const argsStr = Array.isArray(lastAction.args) && lastAction.args.length ? ' ' + lastAction.args.join(' ') : ''
    const noteStr = lastAction.note ? ` (${lastAction.note})` : ''
    const deltaStr = Array.isArray(lastAction.deltaCm) && lastAction.deltaCm.length === 3 ? ` delta=(${vector(lastAction.deltaCm)})cm` : ''
    lines.push(`LAST_ACTION: ${lastAction.op}${argsStr} -> ${lastAction.status}${noteStr}${deltaStr}`)
  }
  const bm = sensor.bodyMemory
  if (bm && typeof bm === 'object') {
    const tj = bm.tightestJoint
      ? `J${bm.tightestJoint.joint}_${bm.tightestJoint.side}(${value(bm.tightestJoint.marginDeg, 'deg')})`
      : UNKNOWN
    lines.push(
      `BODY_MEMORY: jaw_axis=(${vector(bm.jawAxisBase)}) approach=(${vector(bm.approachAxisBase)}) holding=${bm.holding} tightest_joint=${tj}`,
    )
    const ho = bm.heldObject
    if (ho && typeof ho === 'object') {
      const parts = [
        `id=${ho.id}`,
        `src=${ho.source}`,
        `shape=${ho.shape}`,
        `conf=${ho.confidence}${ho.disturbed ? '(DISTURBED)' : ''}${ho.clipped ? '(CLIPPED)' : ''}`,
        `rot_since_grasp=${value(ho.rotSinceGraspDeg, 'deg')}`,
      ]
      if (ho.longAxisBase) {
        parts.push(`axis=(${vector(ho.longAxisBase)}) yaw=${value(ho.axisYawDeg, 'deg')} incl=${value(ho.inclinationDeg, 'deg')}`)
      }
      if (ho.endpointACm && ho.endpointBCm) {
        parts.push(`endA=(${vector(ho.endpointACm)})cm endB=(${vector(ho.endpointBCm)})cm`)
      }
      if (typeof ho.lengthCm === 'number') parts.push(`len=${value(ho.lengthCm, 'cm')}`)
      lines.push(`HELD_OBJECT: ${parts.join(' ')}`)
    }
  }
  const sm = sensor.spatialMemory
  if (Array.isArray(sm) && sm.length > 0) {
    const entries = sm.map((e) => {
      const pos = Array.isArray(e.posCm) && e.posCm.length === 3 ? vector(e.posCm) : UNKNOWN
      const unc = value(e.uncertaintyCm, 'cm')
      const axis = Array.isArray(e.axis3D) ? ` axis=(${vector(e.axis3D)})` : ''
      const norm = Array.isArray(e.normalBase) ? ` normal=(${vector(e.normalBase)})` : ''
      const ends = Array.isArray(e.endpointsCm) && e.endpointsCm.length === 2
        ? ` ends=[(${vector(e.endpointsCm[0])}),(${vector(e.endpointsCm[1])})]cm`
        : ''
      const holder = e.attachedArmId ? ` holder=${e.attachedArmId}` : ''
      const note = e.notes ? ` note="${e.notes}"` : ''
      return `${e.id}: pos=(${pos})cm state=${value(e.state)}${holder} src=${value(e.source)} seen=#${value(e.lastSeenObsId)} unc=±${unc}${axis}${norm}${ends}${note}`
    })
    lines.push(`SPATIAL_MEMORY: ${entries.join(' ; ')}`)
  }
  const arms = sensor.arms
  if (arms && typeof arms === 'object' && !Array.isArray(arms)) {
    const activeArm = typeof sensor.activeArmId === 'string' ? sensor.activeArmId : ''
    const armParts = Object.entries(arms).map(([aid, st]) => {
      if (!st) return ''
      const pos = Array.isArray(st.tcpWorldCm) ? vector(st.tcpWorldCm) : UNKNOWN
      const grip = typeof st.holdState === 'string' ? st.holdState : (st.grasped ? 'HOLDING' : 'OPEN')
      const lockSuffix = st.locked === true ? ' LOCKED' : ''
      const invalidSuffix = st.sensorValid === false ? ' SENSOR_INVALID' : ''
      const tag = aid === activeArm ? `${aid}(SELF)` : `${aid}(PEER)`
      return `${tag}: tcp=(${pos})cm grip=${grip}${lockSuffix}${invalidSuffix}`
    }).filter(Boolean)
    if (armParts.length) lines.push(`DUAL_ARMS: ${armParts.join(' | ')}`)
  }
  const hm = sensor.localHeightmap
  if (hm && typeof hm === 'object' && Array.isArray(hm.gridCm)) {
    const rows = hm.gridCm.map((row) =>
      Array.isArray(row)
        ? row.map((cell) => (typeof cell === 'number' && Number.isFinite(cell) ? String(Math.round(cell)) : '.')).join(' ')
        : '',
    )
    lines.push(`HEIGHTMAP_${hm.size}x${hm.size}(${hm.cellCm}cm/cell, +Y up, +X right, cm, .=unknown): ${rows.join(' | ')}`)
  }
  return lines.join('\n')
}
