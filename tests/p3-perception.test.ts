import test from 'node:test'
import assert from 'node:assert/strict'
import * as compatPerception from '../src/perception.ts'
import { PerceptionRouter, filterTelemetryByMode, formatSensorPacket } from '../src/perception/index.ts'
import type { TelemetryFrame } from '../src/robot-types.ts'

test('P3: src/perception.ts re-exports src/perception/index.ts identically and enforces permission boundaries', () => {
  assert.equal(compatPerception.PerceptionRouter, PerceptionRouter)
  assert.equal(compatPerception.formatSensorPacket, formatSensorPacket)

  const raw: TelemetryFrame = {
    episodeId: 'ep-p3',
    epoch: 1,
    goalId: 'G1',
    observationId: 1,
    captureMonoMs: 1000,
    oracle: { secret: true },
    rawSummary: { fingerForceN: [1.5, 1.5], targetTruth: [0, 0, 0] } as TelemetryFrame['rawSummary'],
    sensor: {
      eePosCm: [0, 0, 0],
      eeRpyDeg: [0, 0, 0],
      eeVelCmS: [0, 0, 0],
      centerDepthCm: 0,
      tcpSurfaceZCm: 0,
      tcpClearanceCm: undefined,
      holdState: 'OPEN',
      holdProfile: 'off',
      gripWidthCm: 8,
      contactState: 'FREE',
      contactForceN: 0,
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      minJointMargin: 30,
      wsWarn: 'none',
      motionState: 'IDLE',
      signals: [],
    },
  }

  // sensors mode preserves explicit 0 vs unknown and strips privileged keys
  const sensorFiltered = filterTelemetryByMode(raw, 'sensors')
  assert.equal(sensorFiltered.oracle, undefined)
  assert.deepEqual(sensorFiltered.rawSummary, { fingerForceN: [1.5, 1.5] })
  const packet = formatSensorPacket(sensorFiltered)
  assert.match(packet, /pos=\(0, 0, 0\)cm/)
  assert.match(packet, /center=0cm/)
  assert.match(packet, /tcp_surface_z=0cm, tcp_clearance=unknown/)

  // vision mode masks all sensors and strips rawSummary & oracle
  const visionFiltered = filterTelemetryByMode(raw, 'vision')
  assert.equal(visionFiltered.oracle, undefined)
  assert.equal(visionFiltered.rawSummary, undefined)
  assert.equal(visionFiltered.sensor.eePosCm, 'unknown')

  // oracle mode preserves oracle & rawSummary
  const oracleFiltered = filterTelemetryByMode(raw, 'oracle')
  assert.deepEqual(oracleFiltered.oracle, { secret: true })
  assert.deepEqual(oracleFiltered.rawSummary, raw.rawSummary)
})
