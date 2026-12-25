import test from 'node:test'
import assert from 'node:assert/strict'
import { StreamingRobotOpcodeParser } from '../src/contracts/robot-opcode.ts'

test('captures free-form observation without treating it as a syntax error', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('The red cube is just right of the crosshair.\nmove_delta 1 0 0\n')
  parser.flush()
  assert.equal(parser.observation, 'The red cube is just right of the crosshair.')
  assert.deepEqual(parser.errors, [])
  assert.equal(parser.actions.length, 1)
})

test('handles arbitrary chunks and flushes a final line without a newline', () => {
  const parser = new StreamingRobotOpcodeParser()
  for (const chunk of ['@ob', 's The cube is centered.\nali', 'gn_pixel 128 ', '128']) parser.feed(chunk)
  assert.equal(parser.actions.length, 0)
  parser.flush()
  assert.equal(parser.observation, 'The cube is centered.')
  assert.deepEqual(parser.actions, [{ op: 'align_pixel', args: [128, 128] }])
})

test('abort discards only the incomplete trailing fragment', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('move_delta 1 0 0\nmove_delta 2 0')
  parser.abort()
  assert.deepEqual(parser.actions, [{ op: 'move_delta', args: [1, 0, 0] }])
})

test('negated and example command directives stop the complete turn', () => {
  for (const text of [
    'The note says do not execute grip release.\ngrip hold\n',
    "The note says don't run move_delta.\nmove_delta 1 0 0\n",
    'Never call grip release.\ngrip hold\n',
    'Example: grip hold\ngrip release\n',
  ]) {
    const parser = new StreamingRobotOpcodeParser()
    parser.feed(text)
    parser.flush()
    assert.ok(parser.ambiguityError)
    assert.deepEqual(parser.actions, [])
  }

  for (const text of [
    'Do not grip release; the object is still held.\n',
    'Don’t move_delta right now\n',
    'Never align_pixel blindly\n',
  ]) {
    const parser = new StreamingRobotOpcodeParser()
    parser.feed(text)
    parser.flush()
    assert.ok(parser.ambiguityError, text)
    assert.deepEqual(parser.actions, [], text)
  }
})

test('alert reason accepts tab separators', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('alert\tgrip_empty\n')
  parser.flush()
  assert.equal(parser.control, 'alert')
  assert.equal(parser.alertReason, 'grip_empty')
})

test('quoted, blockquoted, and fenced commands are never emitted', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('The user wrote "grip release" in a note.\n> move_delta 1 0 0\n```text\ngrip hold\n```\n')
  parser.flush()
  assert.deepEqual(parser.actions, [])
  assert.deepEqual(parser.errors, [])
})

test('tracks a missing observation in opcode-only output', () => {
  const parser = new StreamingRobotOpcodeParser({ requireObservation: true })
  parser.feed('home\n')
  parser.flush()
  assert.equal(parser.observationMissing, true)
  assert.deepEqual(parser.actions, [{ op: 'home', args: [] }])
})

test('stops on interleaved prose and rejects invalid arguments and ranges', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('move_delta 1 0 0\nA little more to the left.\nmove_delta 2 0 0\n')
  parser.flush()
  assert.equal(parser.actions.length, 1)
  assert.equal(parser.errors.length, 1)

  for (const line of ['move_delta 11 0 0', 'move_delta 1 0', 'rotate 181', 'descend 0', 'grip set 1.1']) {
    const invalid = new StreamingRobotOpcodeParser()
    invalid.feed(line + '\n')
    invalid.flush()
    assert.equal(invalid.actions.length, 0, line)
    assert.equal(invalid.errors.length, 1, line)
  }
})

test('done preserves preceding actions and all control markers stop later lines', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('move_delta 0 0 1\ndone\nhome\n')
  parser.flush()
  assert.equal(parser.doneRequested, true)
  assert.equal(parser.actions.length, 1)
  assert.equal(parser.control, 'done')

  for (const marker of ['wait', 'alert blocked', 'done']) {
    const stopped = new StreamingRobotOpcodeParser()
    stopped.feed(marker + '\nhome\n')
    stopped.flush()
    assert.equal(stopped.actions.length, 0, marker)
    assert.equal(stopped.control, marker.startsWith('alert') ? 'alert' : marker)
  }
})

test('prefixed negated observation blocks streaming opcode exposure before flush', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('@obs do not execute grip release\ngrip release\n')
  assert.equal(parser.actions.length, 0, 'negated observation must block action before flush')
  assert.ok(parser.ambiguityError)
})

test('measure_pixel opcode validates 0..255 bounds and parses cleanly', () => {
  const ok = new StreamingRobotOpcodeParser()
  ok.feed('Checking the cube height before descending.\nmeasure_pixel 148 103\n')
  ok.flush()
  assert.equal(ok.errors.length, 0)
  assert.deepEqual(ok.actions, [{ op: 'measure_pixel', args: [148, 103] }])

  const bad = new StreamingRobotOpcodeParser()
  bad.feed('measure_pixel 300 103\n')
  bad.flush()
  assert.equal(bad.actions.length, 0)
  assert.equal(bad.errors.length, 1)

  const dual = new StreamingRobotOpcodeParser()
  dual.feed('Measuring green cube from base camera.\nmeasure_pixel base 145 167\nalign_pixel base 145 167\n')
  dual.flush()
  assert.equal(dual.errors.length, 0)
  assert.deepEqual(dual.actions, [
    { op: 'measure_pixel', args: ['base', 145, 167] },
    { op: 'align_pixel', args: ['base', 145, 167] },
  ])

  const badCam = new StreamingRobotOpcodeParser()
  badCam.feed('measure_pixel side 100 100\n')
  badCam.flush()
  assert.equal(badCam.actions.length, 0)
  assert.equal(badCam.errors.length, 1)
})


test('region size is explicit and read-only, without changing point alignment', () => {
  const parser = new StreamingRobotOpcodeParser()
  parser.feed('measure_pixel wrist 185 211 32\n')
  parser.flush()
  assert.deepEqual(parser.actions, [{ op: 'measure_pixel', args: ['wrist', 185, 211, 32] }])
  for (const line of ['align_pixel wrist 185 211 32', 'measure_pixel 185 211 32', 'measure_pixel base 1 2 1', 'measure_pixel base 1 2 -1', 'measure_pixel base 1 2 2.5']) {
    const invalid = new StreamingRobotOpcodeParser()
    invalid.feed(line + '\n')
    invalid.flush()
    assert.equal(invalid.actions.length, 0)
  }
})
