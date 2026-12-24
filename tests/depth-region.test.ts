import test from 'node:test'
import assert from 'node:assert/strict'
import { formatSensorPacket, PerceptionRouter } from '../src/perception.ts'
import type { TelemetryFrame } from '../src/robot-types.ts'

test('depth diagnostics keep the original frame id and disappear in vision mode', () => {
  const frame: TelemetryFrame = {
    episodeId: 'ep', observationId: 9, captureMonoMs: 20, epoch: 1, goalId: 'g',
    sensor: {
      lastAction: { op: 'rotate', status: 'FAILED', note: 'JOINT_LIMIT',
        motionFeedback: { executed: false, joint: { joint: 7, side: 'upper', marginDeg: .23, trend: 'worsening' } } },
      graspDepth: { observationId: 9, leftClearanceCm: null, rightClearanceCm: 2, centerSurfaceZCm: 4 },
      lastRegion: { episodeId: 'ep', observationId: 7, camera: 'base', status: 'UNKNOWN',
        imageSize: [256, 256], windowXYWH: [0, 0, 20, 20], surfaces: [],
        centerSurfaceId: null, unknownFraction: 1, clippedFraction: 0 },
    },
  }
  const text = formatSensorPacket(frame)
  assert.match(text, /MOTION_FEEDBACK.*worsening/)
  assert.match(text, /LAST_REGION #7/)
  assert.match(text, /GRASP_DEPTH.*left=unknown/)
  const filtered = new PerceptionRouter('vision').route(frame)!
  assert.doesNotMatch(formatSensorPacket(filtered), /LAST_REGION|GRASP_DEPTH|MOTION_FEEDBACK/)
})

import { MockRobotEnv } from '../src/robot-env.ts'

test('mock queries never turn a region into a synthetic single point', async () => {
  const env = new MockRobotEnv()
  const { episodeId, observation } = await env.reset()
  const args = ['base', 128, 128, 32]
  const { receipt } = await env.submitOpcode({
    type: 'opcode', episodeId, epoch: 0, goalId: '', batchId: 'b', id: 1,
    observationId: observation!.observationId, validForMs: 1000, dependsOn: [], op: 'measure_pixel', args,
  })
  assert.equal(receipt.regionMeasurement?.status, 'UNKNOWN')
  assert.equal(receipt.measurement, undefined)
  const start = await env.exploreStart({ episodeId, epoch: 0, goalId: '', requestId: 'r', objective: 'inspect' })
  const ack = await env.exploreAction({ episodeId, epoch: 0, sessionId: start.sessionId!,
    observationId: start.startObservationId!, actionId: 1, op: 'measure_pixel', args })
  assert.equal(ack.regionMeasurement?.status, 'UNKNOWN')
  assert.equal(ack.measurement, undefined)
  env.close()
})
