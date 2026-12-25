import test from 'node:test'
import assert from 'node:assert/strict'
import { mergeFacts } from '../src/brain/facts.ts'

test('mergeFacts preserves earlier facts, updates matching keys in place, ignores none/empty, and deduplicates', () => {
  const initial = ['peg_axis: horizontal +X', 'hole_entry: [18.4, 2.1, 7.6]cm']
  assert.deepEqual(mergeFacts(initial, []), initial)
  assert.deepEqual(mergeFacts(initial, ['', '  ', 'none', '- None.']), initial)

  const updated = mergeFacts(initial, [
    'PEG_AXIS: horizontal +X', // case-insensitive duplicate ignored
    'hole_entry: [18.4, 2.1, 7.45]cm', // updates existing key in place
    'contact_stop: paused at x=17.3cm', // appends new key
  ])
  assert.deepEqual(updated, [
    'peg_axis: horizontal +X',
    'hole_entry: [18.4, 2.1, 7.45]cm',
    'contact_stop: paused at x=17.3cm',
  ])

  // Enforces maxLines and maxChars FIFO eviction
  const capped = mergeFacts(['a: 1', 'b: 2', 'c: 3'], ['d: 4'], 3, 6000)
  assert.deepEqual(capped, ['b: 2', 'c: 3', 'd: 4'])

  const charCapped = mergeFacts(['first: 111111', 'second: 222222'], ['third: 333333'], 60, 20)
  assert.deepEqual(charCapped, ['third: 333333'])
})
