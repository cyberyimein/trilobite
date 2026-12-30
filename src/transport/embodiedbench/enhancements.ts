/**
 * E4 Capability-Gated Enhancement Pipeline for EmbodiedBench (EB-Manipulation).
 *
 * - Group C (allowDerived=false, allowEstimated=false): produces `undefined` (zero extra data;
 *   restores byte-identical native Group C inputs).
 * - Group D (allowDerived=true): deterministic derived quantities (`relativeVectors`,
 *   `lastActionAnalysis`) strictly computed from native `avgObjCoord` and sent actions,
 *   preserving exact voxel uncertainty (±0.005 m per endpoint -> ±0.01 m for pairwise diffs).
 * - Group E (allowEstimated=true): cross-frame object tracking & verifiable hold-state
 *   hypotheses from `EbCrossFrameEstimator`, strictly tagged `source: 'estimated'`.
 */

import {
  discreteActionToContinuousPose,
  EB_CELL_HALF_WIDTH_M,
  EB_CELL_WIDTH_M,
  isDiscreteActionIndistinguishable,
  type DiscreteAction7D,
  type EbContinuousPose,
} from './action-codec.ts'
import {
  isCapabilityUsable,
  type EbCapabilitiesManifest,
  type EvidenceRecord,
  type EvidenceValidity,
} from './capabilities.ts'
import type { EbPublicObservation } from './privacy.ts'
import { EbCrossFrameEstimator, type EbEstimatedSnapshot, type Voxel3 } from './tracker.ts'

export type RelativeVectorEntry = Readonly<{
  from: string
  to: string
  deltaCells: Voxel3
  distCells: number
  distMetersApprox: number
  uncertaintyMeters: number
  evidence: EvidenceRecord<Voxel3>
}>

export type LastActionDerivedAnalysis = Readonly<{
  sentAction: DiscreteAction7D
  continuousPose: EbContinuousPose
  actionSuccess: boolean
  indistinguishableFromPrevious: boolean
  deltaFromPreviousCells: Voxel3 | null
  deltaFromPreviousRotDeg: readonly [number, number, number] | null
  actionToVisibleObjects: Readonly<Record<string, Voxel3>>
  source: 'derived'
  validity: EvidenceValidity
  inputs: readonly string[]
}>

export type EbDerivedSnapshot = Readonly<{
  observationId: number
  step: number
  relativeVectors: readonly RelativeVectorEntry[]
  lastActionAnalysis: LastActionDerivedAnalysis | null
}>

export type EbEnhancementsPayload = Readonly<{
  derived?: EbDerivedSnapshot
  estimated?: EbEstimatedSnapshot
}>

/**
 * Pure deterministic Group D computation of pairwise relative vectors from native avgObjCoord.
 * Never depends on hidden state or cross-frame assumptions.
 */
export function computeDerivedRelativeVectors(
  observationId: number,
  avgObjCoord: Readonly<Record<string, Voxel3>>,
): readonly RelativeVectorEntry[] {
  const entries = Object.entries(avgObjCoord)
  const results: RelativeVectorEntry[] = []
  for (let i = 0; i < entries.length; i++) {
    const [fromLabel, fromCoord] = entries[i]!
    for (let j = i + 1; j < entries.length; j++) {
      const [toLabel, toCoord] = entries[j]!
      const dx = toCoord[0] - fromCoord[0]
      const dy = toCoord[1] - fromCoord[1]
      const dz = toCoord[2] - fromCoord[2]
      const deltaCells: Voxel3 = Object.freeze([dx, dy, dz] as const)
      const distCells = Number(Math.hypot(dx, dy, dz).toFixed(2))
      const distMetersApprox = Number((distCells * EB_CELL_WIDTH_M).toFixed(4))
      // Sum of two +/-0.005 m per-axis quantization uncertainties -> +/-0.01 m per axis
      const uncertaintyMeters = Number((2 * EB_CELL_HALF_WIDTH_M).toFixed(4))
      const evidence: EvidenceRecord<Voxel3> = Object.freeze({
        observationId,
        quantity: 'relativeVector',
        source: 'derived',
        frame: 'eb_voxel',
        unit: 'cell',
        value: deltaCells,
        inputs: Object.freeze([`obs${observationId}.${fromLabel}`, `obs${observationId}.${toLabel}`]),
        validity: 'current',
        uncertainty: Object.freeze({
          perAxisMeters: uncertaintyMeters,
          endpointHalfCellMeters: EB_CELL_HALF_WIDTH_M,
        }),
      })
      results.push(
        Object.freeze({
          from: fromLabel,
          to: toLabel,
          deltaCells,
          distCells,
          distMetersApprox,
          uncertaintyMeters,
          evidence,
        }),
      )
    }
  }
  // Sort deterministically by shortest distance, then label
  results.sort((a, b) => a.distCells - b.distCells || a.from.localeCompare(b.from) || a.to.localeCompare(b.to))
  return Object.freeze(results)
}

/**
 * Pure deterministic Group D analysis of a sent discrete action vs previous action & current objects.
 */
export function computeDerivedLastActionAnalysis(params: {
  observationId: number
  sentAction: DiscreteAction7D
  previousSentAction: DiscreteAction7D | null
  actionSuccess: boolean
  avgObjCoord: Readonly<Record<string, Voxel3>>
}): LastActionDerivedAnalysis {
  const { observationId, sentAction, previousSentAction, actionSuccess, avgObjCoord } = params
  const continuousPose = discreteActionToContinuousPose(sentAction)
  const indistinguishableFromPrevious =
    previousSentAction !== null && isDiscreteActionIndistinguishable(sentAction, previousSentAction)
  const deltaFromPreviousCells: Voxel3 | null = previousSentAction
    ? Object.freeze([
        sentAction[0] - previousSentAction[0],
        sentAction[1] - previousSentAction[1],
        sentAction[2] - previousSentAction[2],
      ] as const)
    : null
  const deltaFromPreviousRotDeg: readonly [number, number, number] | null = previousSentAction
    ? Object.freeze([
        (sentAction[3] - previousSentAction[3]) * 3,
        (sentAction[4] - previousSentAction[4]) * 3,
        (sentAction[5] - previousSentAction[5]) * 3,
      ] as const)
    : null

  const actionToVisibleObjects: Record<string, Voxel3> = {}
  for (const [label, coord] of Object.entries(avgObjCoord)) {
    actionToVisibleObjects[label] = Object.freeze([
      coord[0] - sentAction[0],
      coord[1] - sentAction[1],
      coord[2] - sentAction[2],
    ] as const)
  }

  return Object.freeze({
    sentAction,
    continuousPose,
    actionSuccess,
    indistinguishableFromPrevious,
    deltaFromPreviousCells,
    deltaFromPreviousRotDeg,
    actionToVisibleObjects: Object.freeze(actionToVisibleObjects),
    source: 'derived',
    validity: actionSuccess ? 'current' : 'stale',
    inputs: Object.freeze([
      `obs${observationId}.sentDiscreteAction`,
      ...(previousSentAction ? [`obs${Math.max(0, observationId - 1)}.sentDiscreteAction`] : []),
      `obs${observationId}.avgObjCoord`,
    ]),
  })
}

export class EbEnhancementPipeline {
  private readonly enableDerived: boolean
  private readonly enableEstimated: boolean
  private readonly estimator: EbCrossFrameEstimator
  private previousSentAction: DiscreteAction7D | null = null

  constructor(readonly manifest: EbCapabilitiesManifest) {
    this.enableDerived =
      isCapabilityUsable(manifest, 'relativeVector') ||
      isCapabilityUsable(manifest, 'quantizationResidual')
    this.enableEstimated =
      isCapabilityUsable(manifest, 'trackedObjectPose') ||
      isCapabilityUsable(manifest, 'estimatedHoldState')
    this.estimator = new EbCrossFrameEstimator()
  }

  get enabled(): boolean {
    return this.enableDerived || this.enableEstimated
  }

  onReset(obs: EbPublicObservation): EbEnhancementsPayload | undefined {
    this.previousSentAction = null
    if (!this.enabled) return undefined

    const out: { derived?: EbDerivedSnapshot; estimated?: EbEstimatedSnapshot } = {}
    if (this.enableDerived) {
      out.derived = Object.freeze({
        observationId: obs.observationId,
        step: obs.step,
        relativeVectors: computeDerivedRelativeVectors(obs.observationId, obs.avgObjCoord),
        lastActionAnalysis: null,
      })
    }
    if (this.enableEstimated) {
      out.estimated = this.estimator.reset(obs.observationId, obs.step, obs.avgObjCoord)
    }
    return Object.freeze(out)
  }

  onStep(obs: EbPublicObservation, sentAction: DiscreteAction7D): EbEnhancementsPayload | undefined {
    const prev = this.previousSentAction
    this.previousSentAction = sentAction
    if (!this.enabled) return undefined

    const out: { derived?: EbDerivedSnapshot; estimated?: EbEstimatedSnapshot } = {}
    if (this.enableDerived) {
      out.derived = Object.freeze({
        observationId: obs.observationId,
        step: obs.step,
        relativeVectors: computeDerivedRelativeVectors(obs.observationId, obs.avgObjCoord),
        lastActionAnalysis: computeDerivedLastActionAnalysis({
          observationId: obs.observationId,
          sentAction,
          previousSentAction: prev,
          actionSuccess: obs.actionSuccess === true,
          avgObjCoord: obs.avgObjCoord,
        }),
      })
    }
    if (this.enableEstimated) {
      out.estimated = this.estimator.update({
        observationId: obs.observationId,
        step: obs.step,
        avgObjCoord: obs.avgObjCoord,
        sentAction,
        actionSuccess: obs.actionSuccess === true,
      })
    }
    return Object.freeze(out)
  }
}
