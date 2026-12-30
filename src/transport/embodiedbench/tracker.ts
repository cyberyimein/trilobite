/**
 * E4 Group E: Cross-frame persistent object tracker & verifiable hold-state estimator.
 *
 * Strict provenance rules (docs/RUA_EMBODIMENT_ADAPTATION.md §3 & §6):
 * - Every output is tagged `source: 'estimated'` with explicit `validity` and `assumptions`.
 * - NEVER overwrites native `avgObjCoord`, `eePosCm`, or `holdState`.
 * - Explicitly surfaces cross-frame Y-axis label drift (`previousLabel -> currentLabel`),
 *   occlusions (`validity: 'missing' | 'stale'`), and grasp/lift contradictions
 *   (`holdHypothesis.state === 'CONFLICTING'`).
 */

import type { DiscreteAction7D } from './action-codec.ts'
import type { EvidenceValidity } from './capabilities.ts'

export type Voxel3 = readonly [number, number, number]

export type TrackedObjectRecord = Readonly<{
  trackId: string
  currentLabel: string | null
  previousLabel: string | null
  labelChanged: boolean
  coord: Voxel3
  initialCoord: Voxel3
  displacementFromResetCells: Voxel3
  displacementFromPrevStepCells: Voxel3
  lastSeenStep: number
  missingFrames: number
  source: 'estimated'
  validity: EvidenceValidity
  inputs: readonly string[]
  assumptions: readonly string[]
}>

export type HoldHypothesisState =
  | 'LIKELY_OPEN'
  | 'CANDIDATE_GRASP'
  | 'LIKELY_HOLDING'
  | 'CONFLICTING'
  | 'UNKNOWN'

export type HoldHypothesis = Readonly<{
  state: HoldHypothesisState
  confidence: 'high' | 'medium' | 'low'
  candidateTrackId: string | null
  source: 'estimated'
  validity: EvidenceValidity
  evidence: readonly string[]
  assumptions: readonly string[]
}>

export type CommandedPoseHypothesis = Readonly<{
  lastValidAction: DiscreteAction7D | null
  lastValidStep: number | null
  source: 'estimated'
  validity: EvidenceValidity
  neverMeasured: true
  assumptions: readonly string[]
}>

export type EbEstimatedSnapshot = Readonly<{
  observationId: number
  step: number
  trackedObjects: readonly TrackedObjectRecord[]
  labelSwapsThisStep: readonly Readonly<{ trackId: string; from: string; to: string }>[]
  holdHypothesis: HoldHypothesis
  commandedPoseHypothesis: CommandedPoseHypothesis
}>

type MutableTrack = {
  trackId: string
  currentLabel: string | null
  previousLabel: string | null
  labelChanged: boolean
  coord: Voxel3
  initialCoord: Voxel3
  prevCoord: Voxel3
  lastSeenStep: number
  missingFrames: number
}

export type EbTrackerOptions = {
  /** Max 3D Euclidean cell distance for matching unheld objects across consecutive frames. */
  maxMatchDistCells?: number
  /** Max 3D Euclidean cell distance for matching a held/candidate object to the commanded gripper target. */
  maxHeldMatchDistCells?: number
  /** Proximity threshold (cells) to treat a gripper-close command as targeting a tracked object. */
  graspProximityXyCells?: number
  graspProximityZCells?: number
}

function dist3(a: Voxel3, b: Voxel3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
}

function sub3(a: Voxel3, b: Voxel3): Voxel3 {
  return Object.freeze([a[0] - b[0], a[1] - b[1], a[2] - b[2]] as const)
}

/**
 * Exact minimum-cost bipartite matching for small N (EB scenes have ~1..10 objects).
 * Returns pairs [trackIdx, detIdx] minimizing total finite cost, skipping entries with cost === Infinity.
 */
function solveOptimalAssignment(costMatrix: readonly (readonly number[])[]): Array<[number, number]> {
  const numRows = costMatrix.length
  if (numRows === 0) return []
  const numCols = costMatrix[0]!.length
  if (numCols === 0) return []

  // For typical EB sizes (<= 10), branch-and-bound DP over column bitmask is exact and <0.1 ms.
  // Fallback to greedy sorted-edge assignment if a synthetic test passes > 12 objects.
  if (numCols > 12 || numRows > 12) {
    const edges: Array<{ r: number; c: number; cost: number }> = []
    for (let r = 0; r < numRows; r++) {
      for (let c = 0; c < numCols; c++) {
        const cost = costMatrix[r]![c]!
        if (Number.isFinite(cost)) edges.push({ r, c, cost })
      }
    }
    edges.sort((a, b) => a.cost - b.cost)
    const usedR = new Set<number>()
    const usedC = new Set<number>()
    const out: Array<[number, number]> = []
    for (const e of edges) {
      if (usedR.has(e.r) || usedC.has(e.c)) continue
      usedR.add(e.r)
      usedC.add(e.c)
      out.push([e.r, e.c])
    }
    return out
  }

  // Maximize number of valid matches first, then minimize total distance cost.
  // Encode score as (-matches * 1e6 + totalCost).
  const memo = new Map<number, { score: number; pairs: Array<[number, number]> }>()
  const dfs = (row: number, usedMask: number): { score: number; pairs: Array<[number, number]> } => {
    if (row === numRows) return { score: 0, pairs: [] }
    const key = (row << 13) | usedMask
    const cached = memo.get(key)
    if (cached) return cached

    // Option 1: leave this track unmatched
    let best = dfs(row + 1, usedMask)

    // Option 2: match row -> col
    for (let col = 0; col < numCols; col++) {
      if (usedMask & (1 << col)) continue
      const cost = costMatrix[row]![col]!
      if (!Number.isFinite(cost)) continue
      const sub = dfs(row + 1, usedMask | (1 << col))
      const candidateScore = sub.score - 1_000_000 + cost
      if (candidateScore < best.score) {
        best = { score: candidateScore, pairs: [[row, col], ...sub.pairs] }
      }
    }
    memo.set(key, best)
    return best
  }

  return dfs(0, 0).pairs
}

export class EbCrossFrameEstimator {
  private readonly maxMatchDistCells: number
  private readonly maxHeldMatchDistCells: number
  private readonly graspProximityXyCells: number
  private readonly graspProximityZCells: number

  private nextTrackNum = 1
  private tracks: MutableTrack[] = []
  private lastValidAction: DiscreteAction7D | null = null
  private lastValidStep: number | null = null
  private holdState: HoldHypothesis = Object.freeze({
    state: 'LIKELY_OPEN',
    confidence: 'high',
    candidateTrackId: null,
    source: 'estimated',
    validity: 'current',
    evidence: Object.freeze(['episode_reset_initial_state']),
    assumptions: Object.freeze(['gripper_starts_open_at_reset']),
  })

  constructor(options: EbTrackerOptions = {}) {
    this.maxMatchDistCells = options.maxMatchDistCells ?? 12
    this.maxHeldMatchDistCells = options.maxHeldMatchDistCells ?? 15
    this.graspProximityXyCells = options.graspProximityXyCells ?? 6
    this.graspProximityZCells = options.graspProximityZCells ?? 5
  }

  reset(
    observationId: number,
    step: number,
    avgObjCoord: Readonly<Record<string, Voxel3>>,
  ): EbEstimatedSnapshot {
    this.nextTrackNum = 1
    this.tracks = []
    this.lastValidAction = null
    this.lastValidStep = null

    for (const [label, coord] of Object.entries(avgObjCoord)) {
      const frozen: Voxel3 = Object.freeze([coord[0], coord[1], coord[2]] as const)
      this.tracks.push({
        trackId: `track_${this.nextTrackNum++}`,
        currentLabel: label,
        previousLabel: null,
        labelChanged: false,
        coord: frozen,
        initialCoord: frozen,
        prevCoord: frozen,
        lastSeenStep: step,
        missingFrames: 0,
      })
    }

    this.holdState = Object.freeze({
      state: 'LIKELY_OPEN',
      confidence: 'high',
      candidateTrackId: null,
      source: 'estimated',
      validity: 'current',
      evidence: Object.freeze([`obs${observationId}:initial_reset`]),
      assumptions: Object.freeze(['gripper_starts_open_at_reset']),
    })

    return this.buildSnapshot(observationId, step, [], 'missing')
  }

  update(params: {
    observationId: number
    step: number
    avgObjCoord: Readonly<Record<string, Voxel3>>
    sentAction: DiscreteAction7D
    actionSuccess: boolean
  }): EbEstimatedSnapshot {
    const { observationId, step, avgObjCoord, sentAction, actionSuccess } = params
    const prevAction = this.lastValidAction
    if (actionSuccess) {
      this.lastValidAction = sentAction
      this.lastValidStep = step
    }

    const detections = Object.entries(avgObjCoord).map(([label, coord]) => ({
      label,
      coord: Object.freeze([coord[0], coord[1], coord[2]] as const),
    }))

    const heldCandidateId =
      this.holdState.state === 'CANDIDATE_GRASP' || this.holdState.state === 'LIKELY_HOLDING'
        ? this.holdState.candidateTrackId
        : null
    const cmdTarget: Voxel3 = Object.freeze([sentAction[0], sentAction[1], sentAction[2]] as const)

    // Build cost matrix between existing tracks and current detections.
    // For a candidate/held track during a valid closed-gripper move, allow motion-assisted
    // association toward the commanded gripper target!
    const costMatrix: number[][] = this.tracks.map((track) =>
      detections.map((det) => {
        const directDist = dist3(track.coord, det.coord)
        if (directDist <= this.maxMatchDistCells) return directDist
        if (actionSuccess && sentAction[6] === 0 && track.trackId === heldCandidateId) {
          const distToCmd = dist3(det.coord, cmdTarget)
          if (distToCmd <= this.maxHeldMatchDistCells) {
            return distToCmd + 0.5 // slight tie-break preference for direct static match
          }
        }
        // Also allow matching a track that moved directly to a closed-gripper command on the grasp/move step
        if (actionSuccess && sentAction[6] === 0 && this.tracks.length === detections.length) {
          const distToCmd = dist3(det.coord, cmdTarget)
          if (distToCmd <= this.maxHeldMatchDistCells) {
            return distToCmd + 2.0
          }
        }
        return Number.POSITIVE_INFINITY
      }),
    )

    const pairs = solveOptimalAssignment(costMatrix)
    const matchedTracks = new Set<number>()
    const matchedDets = new Set<number>()
    const swaps: Array<Readonly<{ trackId: string; from: string; to: string }>> = []

    for (const [ti, di] of pairs) {
      matchedTracks.add(ti)
      matchedDets.add(di)
      const track = this.tracks[ti]!
      const det = detections[di]!
      const prevLabel = track.currentLabel
      track.prevCoord = track.coord
      track.coord = det.coord
      track.previousLabel = prevLabel
      track.currentLabel = det.label
      track.labelChanged = prevLabel !== null && prevLabel !== det.label
      track.lastSeenStep = step
      track.missingFrames = 0
      if (track.labelChanged && prevLabel !== null) {
        swaps.push(Object.freeze({ trackId: track.trackId, from: prevLabel, to: det.label }))
      }
    }

    // Mark unmatched tracks as missing (do NOT silently drop — preserve occlusion memory)
    for (let ti = 0; ti < this.tracks.length; ti++) {
      if (matchedTracks.has(ti)) continue
      const track = this.tracks[ti]!
      track.prevCoord = track.coord
      track.previousLabel = track.currentLabel
      track.currentLabel = null
      track.labelChanged = false
      track.missingFrames++
    }

    // Spawn new tracks for unmatched detections
    for (let di = 0; di < detections.length; di++) {
      if (matchedDets.has(di)) continue
      const det = detections[di]!
      this.tracks.push({
        trackId: `track_${this.nextTrackNum++}`,
        currentLabel: det.label,
        previousLabel: null,
        labelChanged: false,
        coord: det.coord,
        initialCoord: det.coord,
        prevCoord: det.coord,
        lastSeenStep: step,
        missingFrames: 0,
      })
    }

    // Update verifiable hold hypothesis (strictly estimated!)
    this.updateHoldHypothesis({
      observationId,
      step,
      sentAction,
      prevValidAction: prevAction,
      actionSuccess,
    })

    const cmdValidity: EvidenceValidity = actionSuccess
      ? 'current'
      : this.lastValidAction
        ? 'stale'
        : 'missing'
    return this.buildSnapshot(observationId, step, swaps, cmdValidity)
  }

  private updateHoldHypothesis(params: {
    observationId: number
    step: number
    sentAction: DiscreteAction7D
    prevValidAction: DiscreteAction7D | null
    actionSuccess: boolean
  }): void {
    const { observationId, sentAction, prevValidAction, actionSuccess } = params
    const cmdPos: Voxel3 = [sentAction[0], sentAction[1], sentAction[2]]
    const gripper = sentAction[6]

    if (!actionSuccess) {
      this.holdState = Object.freeze({
        ...this.holdState,
        validity: 'stale',
        evidence: Object.freeze([
          ...this.holdState.evidence.slice(-2),
          `obs${observationId}:planning_failed_state_uncertain`,
        ]),
      })
      return
    }

    if (gripper === 1) {
      this.holdState = Object.freeze({
        state: 'LIKELY_OPEN',
        confidence: 'high',
        candidateTrackId: null,
        source: 'estimated',
        validity: 'current',
        evidence: Object.freeze([`obs${observationId}:valid_open_gripper_command`]),
        assumptions: Object.freeze(['valid_gripper_open_releases_object']),
      })
      return
    }

    // Gripper is CLOSED (0) on a valid step.
    const prevWasHolding =
      this.holdState.state === 'CANDIDATE_GRASP' || this.holdState.state === 'LIKELY_HOLDING'
    const prevCandidate = prevWasHolding && this.holdState.candidateTrackId
      ? this.tracks.find((t) => t.trackId === this.holdState.candidateTrackId)
      : undefined

    if (prevCandidate && prevValidAction && prevValidAction[6] === 0) {
      const cmdDeltaZ = sentAction[2] - prevValidAction[2]
      const cmdDeltaDist = dist3(cmdPos, [prevValidAction[0], prevValidAction[1], prevValidAction[2]])
      const objDisp = sub3(prevCandidate.coord, prevCandidate.prevCoord)
      const objMovedDist = Math.hypot(objDisp[0], objDisp[1], objDisp[2])

      if (prevCandidate.missingFrames > 0) {
        // Occluded after closing — uncertain, cannot prove holding
        this.holdState = Object.freeze({
          state: 'CANDIDATE_GRASP',
          confidence: 'low',
          candidateTrackId: prevCandidate.trackId,
          source: 'estimated',
          validity: 'stale',
          evidence: Object.freeze([
            `obs${observationId}:${prevCandidate.trackId}_occluded_during_closed_move`,
          ]),
          assumptions: Object.freeze(['object_may_be_occluded_by_gripper_verify_visually']),
        })
        return
      }

      // Contradiction check: gripper commanded a significant lift/transport while object stayed put!
      if ((cmdDeltaZ >= 5 || cmdDeltaDist >= 8) && objMovedDist < 2) {
        this.holdState = Object.freeze({
          state: 'CONFLICTING',
          confidence: 'high',
          candidateTrackId: prevCandidate.trackId,
          source: 'estimated',
          validity: 'conflicting',
          evidence: Object.freeze([
            `obs${observationId}:grasp_likely_missed_${prevCandidate.trackId}_stayed_at_[${prevCandidate.coord.join(',')}]_while_gripper_moved_to_[${cmdPos.join(',')}]`,
          ]),
          assumptions: Object.freeze(['held_object_should_move_with_closed_gripper']),
        })
        return
      }

      // Coherent lift or transport observed!
      if (objDisp[2] >= 3 || (cmdDeltaDist >= 4 && objMovedDist >= 3)) {
        this.holdState = Object.freeze({
          state: 'LIKELY_HOLDING',
          confidence: 'high',
          candidateTrackId: prevCandidate.trackId,
          source: 'estimated',
          validity: 'current',
          evidence: Object.freeze([
            `obs${observationId}:${prevCandidate.trackId}_moved_by_[${objDisp.join(',')}]_with_closed_gripper`,
          ]),
          assumptions: Object.freeze(['rigid_co_motion_indicates_grasp_without_force_sensor']),
        })
        return
      }
    }

    // Fresh close command (or retrying grasp): find closest track to closed gripper position
    let closest: MutableTrack | undefined
    let bestScore = Number.POSITIVE_INFINITY
    for (const track of this.tracks) {
      const xy = Math.hypot(track.coord[0] - cmdPos[0], track.coord[1] - cmdPos[1])
      const dz = Math.abs(track.coord[2] - cmdPos[2])
      if (xy <= this.graspProximityXyCells && dz <= this.graspProximityZCells) {
        const d = dist3(track.coord, cmdPos)
        if (d < bestScore) {
          bestScore = d
          closest = track
        }
      }
    }

    if (closest) {
      const disp = sub3(closest.coord, closest.prevCoord)
      const liftedNow = disp[2] >= 3
      this.holdState = Object.freeze({
        state: liftedNow ? 'LIKELY_HOLDING' : 'CANDIDATE_GRASP',
        confidence: liftedNow ? 'high' : 'medium',
        candidateTrackId: closest.trackId,
        source: 'estimated',
        validity: 'current',
        evidence: Object.freeze([
          `obs${observationId}:closed_gripper_near_${closest.trackId}_dist=${bestScore.toFixed(1)}_cells`,
        ]),
        assumptions: Object.freeze(['proximity_at_close_is_unverified_without_contact_force']),
      })
      return
    }

    this.holdState = Object.freeze({
      state: 'UNKNOWN',
      confidence: 'low',
      candidateTrackId: null,
      source: 'estimated',
      validity: 'current',
      evidence: Object.freeze([`obs${observationId}:closed_gripper_with_no_nearby_track`]),
      assumptions: Object.freeze(['no_force_sensor_available']),
    })
  }

  private buildSnapshot(
    observationId: number,
    step: number,
    swaps: readonly Readonly<{ trackId: string; from: string; to: string }>[],
    cmdValidity: EvidenceValidity,
  ): EbEstimatedSnapshot {
    const records: TrackedObjectRecord[] = this.tracks.map((t) => {
      const validity: EvidenceValidity =
        t.missingFrames === 0 ? 'current' : t.missingFrames <= 2 ? 'missing' : 'stale'
      const inputs = t.currentLabel
        ? [`obs${observationId}.${t.currentLabel}`, `prev.${t.trackId}`]
        : [`prev.${t.trackId}`]
      const assumptions =
        t.missingFrames === 0
          ? ['min_cost_3d_voxel_association_across_frames']
          : ['object_permanence_under_occlusion']
      return Object.freeze({
        trackId: t.trackId,
        currentLabel: t.currentLabel,
        previousLabel: t.previousLabel,
        labelChanged: t.labelChanged,
        coord: t.coord,
        initialCoord: t.initialCoord,
        displacementFromResetCells: sub3(t.coord, t.initialCoord),
        displacementFromPrevStepCells: sub3(t.coord, t.prevCoord),
        lastSeenStep: t.lastSeenStep,
        missingFrames: t.missingFrames,
        source: 'estimated',
        validity,
        inputs: Object.freeze(inputs),
        assumptions: Object.freeze(assumptions),
      })
    })

    const commandedPoseHypothesis: CommandedPoseHypothesis = Object.freeze({
      lastValidAction: this.lastValidAction,
      lastValidStep: this.lastValidStep,
      source: 'estimated',
      validity: cmdValidity,
      neverMeasured: true,
      assumptions: Object.freeze([
        'official_planner_reached_last_valid_commanded_pose',
        'no_tcp_telemetry_available_in_eb_manipulation',
      ]),
    })

    return Object.freeze({
      observationId,
      step,
      trackedObjects: Object.freeze(records),
      labelSwapsThisStep: Object.freeze([...swaps]),
      holdHypothesis: this.holdState,
      commandedPoseHypothesis,
    })
  }
}
