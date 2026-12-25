import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { getBrainConfig, getBrainPrompts } from '../src/brain/context.ts'
import { getCerebellumConfig, getCerebellumPrompts } from '../src/cerebellum/context.ts'

const BRAIN_SYSTEM_PROMPT = getBrainPrompts().systemPrompt
const CEREBELLUM_SYSTEM_PROMPT = getCerebellumPrompts().systemPrompt
import {
  BRAIN_FIXTURE_PATH,
  CEREBELLUM_FIXTURE_PATH,
  extractRawStructure,
  loadScenario,
  renderContextMarkdown,
  replayScenario,
} from './helpers/rua-context-harness.ts'

function assertNoForbiddenLeakage(markdown: string, label: string) {
  assert.doesNotMatch(markdown, /data:image\//i, `${label} must not contain raw data:image/ URLs`)
  assert.doesNotMatch(markdown, /\/Users\/|\/home\/|[A-Z]:\\/, `${label} must not contain absolute paths`)
  assert.doesNotMatch(markdown, /\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/, `${label} must not contain ISO timestamps`)
  assert.doesNotMatch(markdown, /Bearer\s+\S+|sk-or-v1-|LLM_API_KEY/i, `${label} must not contain secrets`)
}

test('P0 context fixture replay is deterministic and matches frozen brain.md and cerebellum.md', async () => {
  const scenario = loadScenario()

  // Consecutive generations must be byte-identical in both Markdown and raw structure.
  const run1 = await replayScenario(scenario)
  const run2 = await replayScenario(scenario)

  assert.equal(run1.result.status, 'done')
  assert.equal(run1.result.evaluation?.success, true)
  assert.equal(run2.result.status, 'done')

  const brainMd1 = renderContextMarkdown(run1.brainCapture, run1.assets)
  const brainMd2 = renderContextMarkdown(run2.brainCapture, run2.assets)
  const cerebellumMd1 = renderContextMarkdown(run1.cerebellumCapture, run1.assets)
  const cerebellumMd2 = renderContextMarkdown(run2.cerebellumCapture, run2.assets)

  assert.equal(brainMd1, brainMd2, 'Two consecutive Brain fixture generations must be byte-identical')
  assert.equal(cerebellumMd1, cerebellumMd2, 'Two consecutive Cerebellum fixture generations must be byte-identical')

  const brainRaw1 = extractRawStructure(run1.brainCapture, run1.assets)
  const brainRaw2 = extractRawStructure(run2.brainCapture, run2.assets)
  const cerebellumRaw1 = extractRawStructure(run1.cerebellumCapture, run1.assets)
  const cerebellumRaw2 = extractRawStructure(run2.cerebellumCapture, run2.assets)

  assert.deepEqual(brainRaw1, brainRaw2, 'Raw Brain message structures and image bytes must be identical across runs')
  assert.deepEqual(
    cerebellumRaw1,
    cerebellumRaw2,
    'Raw Cerebellum message structures and image bytes must be identical across runs',
  )

  assertNoForbiddenLeakage(brainMd1, 'brain.md')
  assertNoForbiddenLeakage(cerebellumMd1, 'cerebellum.md')

  // Verify raw Brain message structure & domain invariants directly (never relying solely on Markdown).
  assert.equal(brainRaw1.messages.length, 5)
  assert.deepEqual(
    brainRaw1.messages.map((m) => m.role),
    ['system', 'user', 'user', 'assistant', 'user'],
  )
  assert.equal(brainRaw1.messages[0].text, BRAIN_SYSTEM_PROMPT)

  const brainWake2 = brainRaw1.messages[4]
  assert.equal(brainWake2.contentKind, 'parts')
  assert.ok(brainWake2.parts && brainWake2.parts.length > 0)

  const brainWake2Text = brainWake2.parts[0]
  assert.equal(brainWake2Text.type, 'text')
  assert.match(brainWake2Text.text, /^WakeBundle\n/)
  assert.match(brainWake2Text.text, /"code":"ALERT_SOFT"/)
  assert.match(brainWake2Text.text, /"note":"CONTACT_STOP"/)
  assert.match(brainWake2Text.text, /"actualDeltaCm":\[0\.85,0\.02,-0\.01\]/)
  assert.match(brainWake2Text.text, /"longAxisBase":\[0\.999,0\.04,0\]/)
  assert.match(brainWake2Text.text, /"endpointACm":\[6\.8,1\.94,7\.8\]/)
  assert.match(brainWake2Text.text, /"endpointBCm":\[17\.3,2\.36,7\.8\]/)
  assert.match(brainWake2Text.text, /"id":"hole_entry"/)
  assert.match(brainWake2Text.text, /"recentMeasurements":\[/)

  const brainWake2Images = brainWake2.parts.filter((p) => p.type === 'image_url')
  assert.deepEqual(
    brainWake2Images.map((img) => img.asset),
    [
      'base_hole_visible_obs13.jpg',
      'wrist_occluded_obs13.jpg',
      'side_view_obs13.jpg',
      'mosaic_obs10.jpg',
      'mosaic_obs11.jpg',
      'mosaic_obs12.jpg',
      'mosaic_obs13.jpg',
    ],
  )
  for (const img of brainWake2Images) {
    const expected = run1.assets.byName.get(img.asset)!
    assert.equal(img.sha256, expected.sha256)
    assert.deepEqual(img.rawBytes, expected.bytes)
  }

  // Causal keyframes in Brain wake #2 must have compact sensors (no bodyMemory/spatialMemory/localHeightmap/graspDepth).
  const keyframeTexts = brainWake2.parts
    .filter((p): p is { type: 'text'; text: string; utf8Bytes: number } => p.type === 'text' && p.text.startsWith('Causal keyframe #'))
  assert.equal(keyframeTexts.length, 4)
  for (const kf of keyframeTexts) {
    assert.doesNotMatch(kf.text, /"bodyMemory"/)
    assert.doesNotMatch(kf.text, /"spatialMemory"/)
    assert.doesNotMatch(kf.text, /"localHeightmap"/)
    assert.doesNotMatch(kf.text, /"graspDepth"/)
  }

  // Verify raw Cerebellum message structure & post-goal-switch filtering invariants.
  assert.equal(cerebellumRaw1.messages.length, 3)
  assert.deepEqual(
    cerebellumRaw1.messages.map((m) => m.role),
    ['system', 'user', 'user'],
  )
  assert.equal(cerebellumRaw1.messages[0].text, CEREBELLUM_SYSTEM_PROMPT)
  assert.match(cerebellumRaw1.messages[1].text ?? '', /^Active Goal:\n/)
  assert.match(cerebellumRaw1.messages[1].text ?? '', /"goalId":"G2_MICRO_ALIGN_INSERT"/)
  assert.match(cerebellumRaw1.messages[1].text ?? '', /"relevantFacts":\[/)

  const cerebFrame = cerebellumRaw1.messages[2]
  assert.equal(cerebFrame.contentKind, 'parts')
  assert.equal(cerebFrame.parts?.length, 2)
  assert.equal(cerebFrame.parts![0].type, 'text')
  assert.match(cerebFrame.parts![0].text, /^\[SENSOR_PACKET #14 /)
  assert.match(cerebFrame.parts![0].text, /BODY_MEMORY: /)
  assert.match(cerebFrame.parts![0].text, /HELD_OBJECT: id=peg /)
  assert.match(cerebFrame.parts![0].text, /SPATIAL_MEMORY: peg: /)
  assert.match(cerebFrame.parts![0].text, /GRASP_DEPTH #14: /)
  assert.match(cerebFrame.parts![0].text, /HEIGHTMAP_3x3/)
  // Goal switched from G1_ALIGN_INSERT (epoch 1) to G2_MICRO_ALIGN_INSERT (epoch 2):
  // previous goal's LAST_ACTION / MOTION_FEEDBACK must be filtered out.
  assert.doesNotMatch(cerebFrame.parts![0].text, /LAST_ACTION:/)
  assert.doesNotMatch(cerebFrame.parts![0].text, /MOTION_FEEDBACK:/)

  assert.equal(cerebFrame.parts![1].type, 'image_url')
  assert.equal(cerebFrame.parts![1].asset, 'mosaic_obs14.jpg')
  assert.equal(cerebFrame.parts![1].sha256, run1.assets.byName.get('mosaic_obs14.jpg')!.sha256)
  assert.deepEqual(cerebFrame.parts![1].rawBytes, run1.assets.byName.get('mosaic_obs14.jpg')!.bytes)

  if (process.env.UPDATE_RUA_FIXTURES === '1') {
    writeFileSync(BRAIN_FIXTURE_PATH, brainMd1, 'utf8')
    writeFileSync(CEREBELLUM_FIXTURE_PATH, cerebellumMd1, 'utf8')
  }

  assert.ok(existsSync(BRAIN_FIXTURE_PATH), 'Frozen fixtures/rua/context/brain.md must exist')
  assert.ok(existsSync(CEREBELLUM_FIXTURE_PATH), 'Frozen fixtures/rua/context/cerebellum.md must exist')

  const expectedBrainMd = readFileSync(BRAIN_FIXTURE_PATH, 'utf8')
  const expectedCerebellumMd = readFileSync(CEREBELLUM_FIXTURE_PATH, 'utf8')

  assert.equal(brainMd1, expectedBrainMd, 'Rebuilt Brain context must exactly match fixtures/rua/context/brain.md')
  assert.equal(
    cerebellumMd1,
    expectedCerebellumMd,
    'Rebuilt Cerebellum context must exactly match fixtures/rua/context/cerebellum.md',
  )
})

test('P0 context fixture harness resolves model parameters from role configs rather than static scenario fields', async () => {
  const scenario = loadScenario()
  const customBrainCfg = {
    ...getBrainConfig(),
    model: { reasoningEffort: 'medium', maxTokens: 2048 },
  }
  const customCerebCfg = {
    ...getCerebellumConfig(),
    model: { reasoningEffort: 'high', maxTokens: 512 },
    context: { ...getCerebellumConfig().context, compactAfterFrames: 6 },
  }
  const replayed = await replayScenario(scenario, {
    brainConfig: customBrainCfg,
    cerebellumConfig: customCerebCfg,
  })
  assert.equal(replayed.brainCapture.params.reasoningEffort, 'medium')
  assert.equal(replayed.brainCapture.params.maxTokens, 2048)
  assert.equal(replayed.cerebellumCapture.params.reasoningEffort, 'high')
  assert.equal(replayed.cerebellumCapture.params.maxTokens, 512)
  assert.equal(replayed.cerebellumCapture.params.compactAfterFrames, 6)
})
