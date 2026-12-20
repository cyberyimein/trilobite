import test from 'node:test'
import assert from 'node:assert/strict'
import { format, parse, StreamingOpcodeParser } from '../src/opcode.ts'

test('button clicks preserve both coordinates and button in receipts', () => {
  for (const button of ['left', 'middle', 'right'] as const) {
    const line = 'click ' + button + ' 500,320'
    const action = parse(line)
    assert.deepEqual(action, { op: 'click', button, x: 500, y: 320 })
    assert.ok('op' in action && action.op === 'click')
    assert.equal(format(action), line)
  }
  for (const line of ['click right 1001,0', 'click bad 0,0', 'click 1,2 3,4', 'click left 1,2 extra'])
    assert.ok('error' in parse(line), line)
})

test('ignore split slash comments and preserve quoted slashes', () => {
  const parser = new StreamingOpcodeParser()
  assert.deepEqual(parser.feed('  /'), [])
  assert.deepEqual(parser.feed('/ click right\ntype "//"\n'), [{ op: 'type', text: '//' }])
})

test('split noise, reasoning and commands at arbitrary boundaries', () => {
  const parser = new StreamingOpcodeParser()
  const input =
    '# ignore\n\n<think>\nclick left\n</think>\n```text\nmove 0,1000\r\nkey return\n```\nsync\ndone\n'
  assert.deepEqual(
    [...input].flatMap((c) => parser.feed(c)),
    [{ op: 'move', x: 0, y: 1000 }, { op: 'key', keys: ['enter'] }, { op: 'sync' }],
  )
})

test('strict grammar and aliases', () => {
  for (const line of [
    'down left',
    'up right',
    'click left',
    'right_click 1,2',
    'double_click 2,3',
    'drag 1,2 3,4',
    'type "a b"',
    'scroll 0,-300',
    'wait 5000',
    'done',
    'fail "oops"',
  ])
    assert.ok('op' in parse(line), line)
  for (const line of [
    'click -1,0',
    'move 1,1001',
    'drag 0,0 0,1002',
    'key unknown',
    'key constructor',
    'hotkey ctrl++',
    'wait 5001',
    'wait 1.2',
    'type unquoted',
    'done now',
    'exec foo',
  ])
    assert.ok('error' in parse(line), line)
  assert.deepEqual(parse('hotkey control+esc'), { op: 'hotkey', keys: ['ctrl', 'escape'] })
})
