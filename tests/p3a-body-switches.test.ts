import test from 'node:test'
import assert from 'node:assert/strict'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import {
  filterSensorByBodyConfig,
  getBodyConfig,
  loadBodyConfig,
  parseBodyConfig,
  type BodyConfig,
} from '../src/config/body-config.ts'
import { Brain } from '../src/brain/agent.ts'
import { Cerebellum } from '../src/cerebellum/agent.ts'
import { formatSensorPacket } from '../src/perception/format.ts'
import type { Message } from '../src/models/llm.ts'
import type { Goal, TelemetryFrame } from '../src/contracts/robot-types.ts'

const DISABLED_CFG: BodyConfig = Object.freeze({
  advisory: Object.freeze({ fingerDescentClearance: false }),
})
const ENABLED_CFG: BodyConfig = Object.freeze({
  advisory: Object.freeze({ fingerDescentClearance: true }),
})

test('P3a: contracts/body.json loads from any cwd, is frozen, and strictly rejects invalid configs', () => {
  const prevCwd = process.cwd()
  try {
    process.chdir(tmpdir())
    const cfg = loadBodyConfig()
    assert.equal(cfg.advisory.fingerDescentClearance, true)
    assert.ok(Object.isFrozen(cfg))
    assert.ok(Object.isFrozen(cfg.advisory))
    assert.equal(getBodyConfig(), getBodyConfig())
  } finally {
    process.chdir(prevCwd)
  }

  // Missing file rejected
  assert.throws(() => loadBodyConfig(pathToFileURL(resolve(tmpdir(), 'missing-body-config.json'))))

  // Unknown keys / non-boolean values rejected
  for (const bad of [
    null,
    [],
    { advisory: { fingerDescentClearance: true }, extra: true },
    { advisory: { fingerDescentClearance: true, bogus: false } },
    { advisory: {} },
    { advisory: { fingerDescentClearance: 'true' } },
    { advisory: { fingerDescentClearance: 1 } },
  ]) {
    assert.throws(() => parseBodyConfig(bad), /Invalid body config/)
  }
})

test('P3a: disabled fingerDescentClearance strips finger clearance and pathCheck from Brain & Cerebellum while keeping centerSurfaceZCm', async () => {
  const frame: TelemetryFrame = {
    episodeId: 'ep-p3a',
    epoch: 1,
    goalId: 'G1',
    observationId: 10,
    captureMonoMs: 5000,
    sensor: {
      eePosCm: [10, 2, 8],
      eeRpyDeg: [180, 0, 0],
      eeVelCmS: [0, 0, 0],
      holdState: 'OPEN',
      holdProfile: 'off',
      gripWidthCm: 6.0,
      contactState: 'FREE',
      contactForceN: 0.0,
      contactDir: 'none',
      contactSurface: 'none',
      activeReflexes: [],
      reflexLocked: false,
      minJointMargin: 25,
      wsWarn: 'none',
      motionState: 'IDLE',
      signals: ['stationary'],
      graspDepth: {
        observationId: 10,
        leftClearanceCm: 4.5,
        rightClearanceCm: 4.6,
        centerSurfaceZCm: 2.1,
        leftObservedMinCm: 4.4,
        rightObservedMinCm: 4.5,
        leftCoverage: 0.9,
        rightCoverage: 0.95,
      },
      lastPathCheck: {
        observationId: 10,
        advisory: true,
        requestedDzCm: -2,
        boundedDzCm: -2,
        left: 'CLEAR',
        right: 'CLEAR',
        result: 'CLEAR',
      },
    },
  }

  // 1. Sensor filter preserves required nulls + centerSurfaceZCm and strips optional finger fields & lastPathCheck
  const filtered = filterSensorByBodyConfig(frame.sensor, DISABLED_CFG)!
  assert.equal(filtered.lastPathCheck, undefined)
  assert.deepEqual(filtered.graspDepth, {
    observationId: 10,
    leftClearanceCm: null,
    rightClearanceCm: null,
    centerSurfaceZCm: 2.1,
  })
  // Original frame sensor untouched
  assert.equal(frame.sensor.graspDepth?.leftClearanceCm, 4.5)

  // 2. SENSOR_PACKET formatting
  const packetOn = formatSensorPacket(frame, ENABLED_CFG)
  assert.match(packetOn, /GRASP_DEPTH #10: left=4\.5cm center_z=2\.1cm right=4\.6cm/)
  assert.match(packetOn, /LAST_PATH_CHECK:/)

  const packetOff = formatSensorPacket(frame, DISABLED_CFG)
  assert.match(packetOff, /GRASP_DEPTH #10: center_z=2\.1cm/)
  assert.doesNotMatch(packetOff, /left=/)
  assert.doesNotMatch(packetOff, /right=/)
  assert.doesNotMatch(packetOff, /LAST_PATH_CHECK:/)
  assert.doesNotMatch(packetOff, /CLEAR/)

  // 3. Brain with disabled bodyConfig omits disabled prompt prose and WakeBundle fields
  const brainSent: Message[][] = []
  const brain = new Brain(
    {
      async chat(messages) {
        brainSent.push(structuredClone(messages))
        return {
          content: JSON.stringify({
            diagnosis: 'ok',
            queue_op: 'TASK_DONE',
            request_recovery: false,
            goals: [],
          }),
        }
      },
    },
    { bodyConfig: DISABLED_CFG },
  )
  brain.reset('Test task', { episodeId: 'ep-p3a' })
  await brain.plan({
    episodeId: 'ep-p3a',
    epoch: 1,
    events: [{ code: 'TASK_START', priority: 'P2' }],
    latestSensor: frame.sensor,
  })
  const brainSys = String(brainSent[0][0].content)
  assert.match(brainSys, /GRASP_DEPTH reports center surface Z in cm/)
  assert.doesNotMatch(brainSys, /LAST_PATH_CHECK describes/)
  const wakeText = Array.isArray(brainSent[0][2].content) && brainSent[0][2].content[0]?.type === 'text'
    ? brainSent[0][2].content[0].text
    : ''
  assert.doesNotMatch(wakeText, /"lastPathCheck"/)
  assert.doesNotMatch(wakeText, /"leftCoverage"/)
  assert.match(wakeText, /"centerSurfaceZCm":2\.1/)
  assert.match(wakeText, /"leftClearanceCm":null/)
  assert.match(wakeText, /"rightClearanceCm":null/)

  // 4. Cerebellum with disabled bodyConfig omits disabled prompt prose and packet fields
  const cerebSent: Message[][] = []
  const cereb = new Cerebellum(
    {
      async chatStream(messages, { onDelta }) {
        cerebSent.push(structuredClone(messages))
        onDelta('Centered.\nwait\n')
        return {}
      },
    },
    { bodyConfig: DISABLED_CFG },
  )
  const goal: Goal = {
    goalId: 'G1',
    epoch: 1,
    kind: 'APPROACH',
    objective: 'Approach.',
    visualAnchor: 'cube',
    constraints: { maxStepCm: 4, holdProfile: 'off' },
    successCriteria: 'ok',
    abortConditions: [],
    timeoutMs: 5000,
  }
  await cereb.run(goal, frame)
  const cerebSys = String(cerebSent[0][0].content)
  assert.match(cerebSys, /GRASP_DEPTH reports center surface Z in cm/)
  assert.doesNotMatch(cerebSys, /LAST_PATH_CHECK describes/)
  const cerebPacket = Array.isArray(cerebSent[0][2].content) && cerebSent[0][2].content[0]?.type === 'text'
    ? cerebSent[0][2].content[0].text
    : ''
  assert.match(cerebPacket, /GRASP_DEPTH #10: center_z=2\.1cm/)
  assert.doesNotMatch(cerebPacket, /LAST_PATH_CHECK:/)
})
