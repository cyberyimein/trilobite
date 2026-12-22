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
  for (const line of ['click right 1281,0', 'click bad 0,0', 'click 1,2 3,4', 'click left 1,2 extra'])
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
    '# ignore\n\n<think>\nclick left\n</think>\n```text\nmove 0,720\r\nkey return\n```\nsync\ndone\n'
  assert.deepEqual(
    [...input].flatMap((c) => parser.feed(c)),
    [{ op: 'move', x: 0, y: 720 }, { op: 'key', keys: ['enter'] }, { op: 'sync' }],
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
    'move 1,721',
    'drag 0,0 1281,0',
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

test('rolling script sections, inline comments, and extended opcodes', () => {
  assert.deepEqual(parse('triple_click 120,340 # select URL'), { op: 'triple_click', x: 120, y: 340 })
  assert.deepEqual(parse('scroll 500,400 0,-5 # scroll down'), { op: 'scroll', x: 500, y: 400, dx: 0, dy: -5 })
  assert.deepEqual(parse('paste "hello # world" # keep hash inside quotes'), { op: 'paste', text: 'hello # world' })
  assert.deepEqual(parse('paste_terminal "echo hi\\n"'), { op: 'paste_terminal', text: 'echo hi\n' })
  assert.deepEqual(parse('inspect "ls -la ~/Desktop" # check files'), { op: 'inspect', command: 'ls -la ~/Desktop' })
  assert.equal(format({ op: 'inspect', command: 'ls -la' }), 'inspect "ls -la"')
  assert.deepEqual(parse('key_down ctrl'), { op: 'key_down', key: 'ctrl' })
  assert.deepEqual(parse('key_up control'), { op: 'key_up', key: 'ctrl' })
  assert.deepEqual(parse('hotkey enter'), { op: 'key', keys: ['enter'] })
  assert.deepEqual(parse('alt+tab'), { op: 'hotkey', keys: ['alt', 'tab'] })
  assert.deepEqual(parse('zoom 600,300'), { op: 'zoom', x: 600, y: 300, radius: 150 })
  assert.deepEqual(parse('zoom 600,300 80'), { op: 'zoom', x: 600, y: 300, radius: 80 })
  assert.ok('error' in parse('zoom 600,300 10'))
  assert.ok('error' in parse('zoom 600,300 900'))

  const parser = new StreamingOpcodeParser()
  const script = [
    '@recap',
    '1. [ok] click 100,100 should NOT execute',
    '2. [fail] missed button',
    '@act',
    'Alt+Tab returned to Chrome. Clicking Settings now.',
    'click 420,180 # open Settings',
    'hotkey ctrl+s # save file',
    '@plan',
    '- in_flight: opening settings and saving',
    '- verify_next: confirm settings visible',
    '@facts',
    '- fyp47021 | 2026-04-23 | 10:00-10:30 | CB313 | [ ]',
    'sync',
    'click 999,999',
    '',
  ].join('\n')
  const items = parser.feed(script)
  assert.deepEqual(items, [
    { op: 'click', x: 420, y: 180 },
    { op: 'hotkey', keys: ['ctrl', 's'] },
    { op: 'sync' },
  ])
  assert.deepEqual(parser.recap, ['1. [ok] click 100,100 should NOT execute', '2. [fail] missed button'])
  assert.deepEqual(parser.plan, [
    '- in_flight: opening settings and saving',
    '- verify_next: confirm settings visible',
  ])
  assert.deepEqual(parser.facts, ['- fyp47021 | 2026-04-23 | 10:00-10:30 | CB313 | [ ]'])
})
