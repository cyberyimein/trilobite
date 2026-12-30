/**
 * EmbodiedBench (EB-Manipulation) capability manifest and evidence provenance model.
 *
 * Strictly distinguishes:
 * - native: exposed directly by official EB-Manipulation protocol / preprocessing
 * - derived: deterministically computed from native inputs (opt-in for E4 Group D)
 * - estimated: relies on cross-frame tracking / motion assumptions (opt-in for E4 Group E)
 * - unavailable: absent from EB-Manipulation or disallowed by evaluation rules
 */

export type CapabilitySource = 'native' | 'derived' | 'estimated' | 'unavailable'

export type EvidenceValidity = 'current' | 'missing' | 'stale' | 'conflicting'

export type EvidenceRecord<T = unknown> = Readonly<{
  observationId: number
  quantity: string
  source: CapabilitySource
  frame: string
  unit: string
  value: T
  inputs: readonly string[]
  validity: EvidenceValidity
  uncertainty?: Record<string, number>
}>

export type EbCapabilityKey =
  | 'frontImage'
  | 'indexedObjectPositions'
  | 'discrete7DofAction'
  | 'stepActionFeedback'
  | 'relativeVector'
  | 'quantizationResidual'
  | 'trackedObjectPose'
  | 'estimatedHoldState'
  | 'wristImage'
  | 'measuredTcpPose'
  | 'measuredJointState'
  | 'contactForce'
  | 'compliantTouchStop'
  | 'jointPreview'
  | 'pixelDepthMeasurement'
  | 'highFreqTelemetryStream'
  | 'reflexRecoveryLock'

export type EbCapabilitiesMap = Readonly<Record<EbCapabilityKey, CapabilitySource>>

export type EbCapabilitiesManifest = Readonly<{
  body: 'eb-manipulation'
  protocolVersion: 'eb-man-v1'
  upstreamCommit: '9be4e980'
  capabilities: EbCapabilitiesMap
  allowedOpcodes: readonly string[]
}>

export type EbCapabilityOptions = {
  /** Enable deterministic derived quantities (E4 Group D). Default: false. */
  allowDerived?: boolean
  /** Enable state estimation quantities (E4 Group E). Default: false. */
  allowEstimated?: boolean
  /** Official EB multiview setting (default: false -> front_rgb only). */
  multiview?: boolean
}

export class UnsupportedCapabilityError extends Error {
  readonly code = 'UNSUPPORTED_CAPABILITY'
  readonly capability: EbCapabilityKey
  readonly source: CapabilitySource = 'unavailable'

  constructor(capability: EbCapabilityKey, detail?: string) {
    super(detail ?? `EmbodiedBench capability '${capability}' is unavailable and cannot be fabricated.`)
    this.name = 'UnsupportedCapabilityError'
    this.capability = capability
  }
}

export function createEbCapabilities(options: EbCapabilityOptions = {}): EbCapabilitiesManifest {
  const allowDerived = options.allowDerived === true
  const allowEstimated = options.allowEstimated === true
  const multiview = options.multiview === true

  const capabilities: EbCapabilitiesMap = Object.freeze({
    // Official EB-Manipulation native signals
    frontImage: 'native',
    indexedObjectPositions: 'native',
    discrete7DofAction: 'native',
    stepActionFeedback: 'native',

    // Deterministic derived quantities (gated by experiment switch)
    relativeVector: allowDerived ? 'derived' : 'unavailable',
    quantizationResidual: allowDerived ? 'derived' : 'unavailable',

    // Cross-frame / assumption-based estimates (gated by experiment switch)
    trackedObjectPose: allowEstimated ? 'estimated' : 'unavailable',
    estimatedHoldState: allowEstimated ? 'estimated' : 'unavailable',

    // Multiview wrist camera only if explicitly enabled by benchmark config
    wristImage: multiview ? 'native' : 'unavailable',

    // Hardware/simulator capabilities absent from EB-Manipulation (NEVER fabricated)
    measuredTcpPose: 'unavailable',
    measuredJointState: 'unavailable',
    contactForce: 'unavailable',
    compliantTouchStop: 'unavailable',
    jointPreview: 'unavailable',
    pixelDepthMeasurement: 'unavailable',
    highFreqTelemetryStream: 'unavailable',
    reflexRecoveryLock: 'unavailable',
  })

  return Object.freeze({
    body: 'eb-manipulation',
    protocolVersion: 'eb-man-v1',
    upstreamCommit: '9be4e980',
    capabilities,
    allowedOpcodes: Object.freeze(['eb_act']),
  })
}

export const EB_DEFAULT_CAPABILITIES: EbCapabilitiesManifest = createEbCapabilities()

export function isCapabilityUsable(manifest: EbCapabilitiesManifest, key: EbCapabilityKey): boolean {
  return manifest.capabilities[key] !== 'unavailable'
}

export function requireCapability(manifest: EbCapabilitiesManifest, key: EbCapabilityKey, detail?: string): CapabilitySource {
  const source = manifest.capabilities[key]
  if (source === 'unavailable') {
    throw new UnsupportedCapabilityError(key, detail)
  }
  return source
}
