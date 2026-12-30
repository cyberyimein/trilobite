/**
 * E5: Paired Batch Benchmark Runner & Reporter for EmbodiedBench (EB-Manipulation).
 *
 * Implements the evaluation protocol from docs/RUA_EMBODIMENT_ADAPTATION.md §5 & §6:
 * - Paired evaluation across groups C (native dual-layer), D (C + derived), E (D + estimated)
 * - Explicit `custom_agent` comparability metadata & disclosures
 * - Crash-safe incremental JSONL persistence + resume support
 * - Zero selective dropping: timeouts & runtime errors are always recorded as failed episodes
 * - Automatic failure taxonomy, per-subset breakdown, paired flip matrix, and optional frame/MP4 export
 */

import { spawnSync } from 'node:child_process'
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import type { BrainModel } from '../brain/agent.ts'
import type { Model } from '../models/llm.ts'
import { Trace } from '../observability/trace.ts'
import {
  createEbRuaAgent,
  DEFAULT_EB_MOTION_MODE,
  getEbPromptVersion,
  type EbMotionMode,
} from '../embodiment/eb-harness.ts'
import {
  EB_MAX_EPISODE_STEPS,
  EB_VALID_EVAL_SETS,
  EmbodiedBenchRobotEnv,
  parseEbTaskSpec,
  type EbCapabilityOptions,
  type EbEvalSet,
} from '../transport/embodiedbench/index.ts'

export type EbBenchGroup = 'C' | 'D' | 'E'

export type EbBenchInstance = Readonly<{
  evalSet: EbEvalSet
  episodeIndex: number
  taskSpec: string
}>

export type EbFailureCategory =
  | 'none'
  | 'premature_done'
  | 'mapping_or_syntax'
  | 'execution_planning_fail'
  | 'step_budget_exhausted'
  | 'brain_fail'
  | 'evaluation_timeout'
  | 'timeout_or_error'

export type EbEvaluationStatus = 'ok' | 'timeout' | 'error' | 'skipped'

export type EbBackendKind = 'eb_manipulation' | 'mock' | 'unknown'

export const DEFAULT_EB_EXECUTION_POLICY = 'turn_based_streaming_v1'

export type EbBenchExperimentFingerprint = {
  backendKind: EbBackendKind
  upstreamCommit: '9be4e980'
  protocolVersion: 'eb-man-v1'
  resolution: number
  detectionBox: boolean
  multiview?: boolean
  maxSteps: number
  brainModel: string
  cerebellumModel: string
  brainReasoningEffort?: string
  cerebellumReasoningEffort?: string
  opcodeOnly: boolean
  ebMotionMode?: EbMotionMode
  ebRegisters?: boolean
  timeoutMs?: number
  promptVersion?: string
  executionPolicy?: string
}

export class EbExistingOutputError extends Error {
  readonly outDir: string

  constructor(outDir: string, existingFiles: readonly string[]) {
    super(
      `Output directory '${outDir}' already contains existing run artifacts (${existingFiles.join(', ')}); choose a new --out directory or pass --resume.`,
    )
    this.name = 'EbExistingOutputError'
    this.outDir = outDir
  }
}

export class EbResumeConfigMismatchError extends Error {
  readonly diffs: readonly string[]

  constructor(diffs: readonly string[]) {
    super(`Cannot resume EB benchmark: experiment configuration mismatch (${diffs.join('; ')}).`)
    this.name = 'EbResumeConfigMismatchError'
    this.diffs = Object.freeze([...diffs])
  }
}

export type EbEpisodeRecord = {
  group: EbBenchGroup
  evalSet: EbEvalSet
  episodeIndex: number
  taskSpec: string
  taskVariation: string
  instruction: string
  runId: string
  startedAt: string
  finishedAt: string
  success: boolean
  score: number
  steps: number
  maxSteps: number
  terminated: boolean
  truncated: boolean
  terminationReason: string | null
  validActionCount: number
  invalidActionCount: number
  localRejectedActionCount: number
  agentStatus: 'done' | 'failed' | 'error'
  agentReason: string | null
  falseDone: boolean
  failureCategory: EbFailureCategory
  evaluationStatus?: EbEvaluationStatus
  evaluationError?: string
  wakes: number
  epoch: number
  diagnosis?: string
  wallMs: number
  promptTokens: number
  completionTokens: number
  reasoningTokens: number
  cachedTokens: number
  usd: number
  llmCalls: number
  brainCalls?: number
  cerebellumCalls?: number
  usageCoverage?: number
  costCoverage?: number
  ttfaMs?: number | null
  avgActionsPerTurn?: number | null
  obsAgeP50Ms?: number | null
  obsAgeP95Ms?: number | null
  auditSummary?: {
    executedOk: number
    parseRejected: number
    preTransportRejected: number
    planningFailed: number
    cancelledUnsent: number
    outcomeUnknown: number
  }
  error?: string
  framesDir?: string
  videoPath?: string
}

export type EbBenchMetadata = EbBenchExperimentFingerprint & {
  agentClassification: 'custom_agent'
  groups: EbBenchGroup[]
  instances: EbBenchInstance[]
  differencesFromOfficial: string[]
  generatedAt: string
}

export type EbSubsetStats = {
  evalSet: EbEvalSet
  total: number
  successCount: number
  successRate: number
  avgSteps: number
  avgUsd: number
  falseDoneCount: number
  invalidActionCount: number
}

export type EbGroupSummary = {
  group: EbBenchGroup
  total: number
  successCount: number
  successRate: number
  avgSteps: number
  avgSuccessSteps: number | null
  totalValidActions: number
  totalInvalidActions: number
  validActionRate: number
  localRejectedCount: number
  falseDoneCount: number
  avgWakes: number
  avgWallMs: number
  totalUsd: number
  avgUsd: number
  totalPromptTokens: number
  totalCompletionTokens: number
  totalReasoningTokens: number
  totalCachedTokens: number
  failureBreakdown: Record<EbFailureCategory, number>
  bySubset: Record<string, EbSubsetStats>
}

export type EbPairedFlipSummary = {
  groupA: EbBenchGroup
  groupB: EbBenchGroup
  pairedCount: number
  bothPass: number
  bothFail: number
  gainOnlyB: string[]
  lossOnlyA: string[]
  netDelta: number
  avgStepDeltaOnBothPass: number | null
  avgUsdDelta: number
}

export type EbBenchSummary = {
  metadata: EbBenchMetadata
  groups: Record<string, EbGroupSummary>
  pairedComparisons: EbPairedFlipSummary[]
  episodes: EbEpisodeRecord[]
}

export function groupToCapabilityOptions(group: EbBenchGroup): EbCapabilityOptions {
  if (group === 'C') return { allowDerived: false, allowEstimated: false }
  if (group === 'D') return { allowDerived: true, allowEstimated: false }
  if (group === 'E') return { allowDerived: true, allowEstimated: true }
  throw new Error(`Unsupported EB benchmark group '${String(group)}'. Use C, D, or E.`)
}

export type ResolvedEbRunGroup = Readonly<{
  ebGroup: 'C' | 'D' | 'E' | 'E_est_only'
  allowDerived: boolean
  allowEstimated: boolean
}>

export function resolveEbRunGroup(options: {
  group?: string
  allowDerived?: boolean
  allowEstimated?: boolean
}): ResolvedEbRunGroup {
  let allowDerived = options.allowDerived === true
  let allowEstimated = options.allowEstimated === true
  if (options.group) {
    const [parsed] = parseEbGroups(options.group) as [EbBenchGroup]
    const caps = groupToCapabilityOptions(parsed)
    allowDerived = allowDerived || caps.allowDerived === true
    allowEstimated = allowEstimated || caps.allowEstimated === true
  }
  const ebGroup: ResolvedEbRunGroup['ebGroup'] =
    allowDerived && allowEstimated
      ? 'E'
      : allowDerived
        ? 'D'
        : allowEstimated
          ? 'E_est_only'
          : 'C'
  return Object.freeze({ ebGroup, allowDerived, allowEstimated })
}

export function parseEbGroups(raw?: string): EbBenchGroup[] {
  if (!raw || !raw.trim()) return ['C', 'E']
  const groups = raw
    .split(',')
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean) as EbBenchGroup[]
  const valid = new Set<EbBenchGroup>(['C', 'D', 'E'])
  const deduped: EbBenchGroup[] = []
  for (const g of groups) {
    if (!valid.has(g)) {
      throw new Error(`Invalid EB benchmark group '${g}'. Valid groups: C, D, E.`)
    }
    if (!deduped.includes(g)) deduped.push(g)
  }
  if (!deduped.length) throw new Error('At least one benchmark group (C, D, E) is required.')
  return deduped
}

export function parseEbInstanceList(raw: string): EbBenchInstance[] {
  const tokens = raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
  if (!tokens.length) throw new Error('Provide at least one instance (e.g., base:0,spatial:0).')
  const seen = new Set<string>()
  const out: EbBenchInstance[] = []
  for (const token of tokens) {
    const parsed = parseEbTaskSpec(token)
    const taskSpec = `${parsed.evalSet}:${parsed.episodeIndex}`
    if (seen.has(taskSpec)) continue
    seen.add(taskSpec)
    out.push(Object.freeze({ evalSet: parsed.evalSet, episodeIndex: parsed.episodeIndex, taskSpec }))
  }
  return out
}

export function expandEbSets(
  sets: readonly string[],
  indices: readonly number[],
): EbBenchInstance[] {
  const seen = new Set<string>()
  const out: EbBenchInstance[] = []
  for (const rawSet of sets) {
    const evalSet = rawSet.trim() as EbEvalSet
    if (!EB_VALID_EVAL_SETS.includes(evalSet)) {
      throw new Error(`Invalid EB evalSet '${rawSet}'. Valid: ${EB_VALID_EVAL_SETS.join(', ')}.`)
    }
    for (const idx of indices) {
      if (!Number.isInteger(idx) || idx < 0) {
        throw new Error(`Invalid episode index '${idx}'.`)
      }
      const taskSpec = `${evalSet}:${idx}`
      if (seen.has(taskSpec)) continue
      seen.add(taskSpec)
      out.push(Object.freeze({ evalSet, episodeIndex: idx, taskSpec }))
    }
  }
  if (!out.length) throw new Error('No benchmark instances selected.')
  return out
}

export function classifyEbFailure(params: {
  success: boolean
  agentStatus: 'done' | 'failed' | 'error'
  agentReason: string | null
  falseDone: boolean
  truncated: boolean
  steps: number
  maxSteps: number
  invalidActionCount: number
  localRejectedActionCount: number
  evaluationStatus?: EbEvaluationStatus
  error?: string
}): EbFailureCategory {
  if (params.success) return 'none'
  if (params.evaluationStatus === 'timeout') return 'evaluation_timeout'
  if (params.error || params.agentStatus === 'error' || params.agentReason === 'run_timeout' || params.agentReason === 'run_aborted') {
    return 'timeout_or_error'
  }
  if (params.evaluationStatus === 'error') return 'timeout_or_error'
  if (params.falseDone) return 'premature_done'
  if (params.localRejectedActionCount >= 3 || (params.agentReason?.includes('syntax') ?? false)) {
    return 'mapping_or_syntax'
  }
  if (params.truncated || params.steps >= params.maxSteps || params.agentReason === 'budget_exhausted') {
    return params.invalidActionCount >= Math.ceil(params.maxSteps / 2)
      ? 'execution_planning_fail'
      : 'step_budget_exhausted'
  }
  if (params.invalidActionCount > 0 && params.steps > 0 && params.invalidActionCount === params.steps) {
    return 'execution_planning_fail'
  }
  return 'brain_fail'
}

export function loadExistingEbEpisodes(outDir: string): EbEpisodeRecord[] {
  const jsonlPath = join(outDir, 'episodes.jsonl')
  if (!existsSync(jsonlPath)) return []
  const content = readFileSync(jsonlPath, 'utf8')
  const records: EbEpisodeRecord[] = []
  for (const line of content.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    records.push(JSON.parse(trimmed) as EbEpisodeRecord)
  }
  return records
}

function emptyFailureBreakdown(): Record<EbFailureCategory, number> {
  return {
    none: 0,
    premature_done: 0,
    mapping_or_syntax: 0,
    execution_planning_fail: 0,
    step_budget_exhausted: 0,
    brain_fail: 0,
    evaluation_timeout: 0,
    timeout_or_error: 0,
  }
}

function round(value: number, digits = 4): number {
  return Number(value.toFixed(digits))
}

export function summarizeEbBenchmark(
  episodes: readonly EbEpisodeRecord[],
  metadata: EbBenchMetadata,
): EbBenchSummary {
  const byGroup = new Map<EbBenchGroup, EbEpisodeRecord[]>()
  for (const g of metadata.groups) byGroup.set(g, [])
  for (const ep of episodes) {
    const list = byGroup.get(ep.group) ?? []
    list.push(ep)
    byGroup.set(ep.group, list)
  }

  const groupSummaries: Record<string, EbGroupSummary> = {}
  for (const [group, list] of byGroup.entries()) {
    const total = list.length
    const successes = list.filter((e) => e.success)
    const successCount = successes.length
    const totalSteps = list.reduce((s, e) => s + e.steps, 0)
    const totalSuccessSteps = successes.reduce((s, e) => s + e.steps, 0)
    const totalValidActions = list.reduce((s, e) => s + e.validActionCount, 0)
    const totalInvalidActions = list.reduce((s, e) => s + e.invalidActionCount, 0)
    const totalActions = totalValidActions + totalInvalidActions
    const localRejectedCount = list.reduce((s, e) => s + e.localRejectedActionCount, 0)
    const falseDoneCount = list.reduce((s, e) => s + (e.falseDone ? 1 : 0), 0)
    const totalWakes = list.reduce((s, e) => s + e.wakes, 0)
    const totalWallMs = list.reduce((s, e) => s + e.wallMs, 0)
    const totalUsd = list.reduce((s, e) => s + e.usd, 0)
    const totalPromptTokens = list.reduce((s, e) => s + e.promptTokens, 0)
    const totalCompletionTokens = list.reduce((s, e) => s + e.completionTokens, 0)
    const totalReasoningTokens = list.reduce((s, e) => s + e.reasoningTokens, 0)
    const totalCachedTokens = list.reduce((s, e) => s + e.cachedTokens, 0)

    const failureBreakdown = emptyFailureBreakdown()
    for (const ep of list) {
      failureBreakdown[ep.failureCategory] = (failureBreakdown[ep.failureCategory] ?? 0) + 1
    }

    const bySubset: Record<string, EbSubsetStats> = {}
    for (const evalSet of EB_VALID_EVAL_SETS) {
      const sub = list.filter((e) => e.evalSet === evalSet)
      if (!sub.length) continue
      const subSuccess = sub.filter((e) => e.success).length
      bySubset[evalSet] = {
        evalSet,
        total: sub.length,
        successCount: subSuccess,
        successRate: round(subSuccess / sub.length),
        avgSteps: round(sub.reduce((s, e) => s + e.steps, 0) / sub.length, 2),
        avgUsd: round(sub.reduce((s, e) => s + e.usd, 0) / sub.length, 6),
        falseDoneCount: sub.filter((e) => e.falseDone).length,
        invalidActionCount: sub.reduce((s, e) => s + e.invalidActionCount, 0),
      }
    }

    groupSummaries[group] = {
      group,
      total,
      successCount,
      successRate: total ? round(successCount / total) : 0,
      avgSteps: total ? round(totalSteps / total, 2) : 0,
      avgSuccessSteps: successCount ? round(totalSuccessSteps / successCount, 2) : null,
      totalValidActions,
      totalInvalidActions,
      validActionRate: totalActions ? round(totalValidActions / totalActions) : 0,
      localRejectedCount,
      falseDoneCount,
      avgWakes: total ? round(totalWakes / total, 2) : 0,
      avgWallMs: total ? round(totalWallMs / total, 1) : 0,
      totalUsd: round(totalUsd, 6),
      avgUsd: total ? round(totalUsd / total, 6) : 0,
      totalPromptTokens,
      totalCompletionTokens,
      totalReasoningTokens,
      totalCachedTokens,
      failureBreakdown,
      bySubset,
    }
  }

  // Paired flip matrices across every pair (groupA, groupB)
  const pairedComparisons: EbPairedFlipSummary[] = []
  for (let i = 0; i < metadata.groups.length; i++) {
    for (let j = i + 1; j < metadata.groups.length; j++) {
      const groupA = metadata.groups[i]!
      const groupB = metadata.groups[j]!
      const mapA = new Map((byGroup.get(groupA) ?? []).map((e) => [e.taskSpec, e]))
      const mapB = new Map((byGroup.get(groupB) ?? []).map((e) => [e.taskSpec, e]))

      let pairedCount = 0
      let bothPass = 0
      let bothFail = 0
      const gainOnlyB: string[] = []
      const lossOnlyA: string[] = []
      let stepDeltaSum = 0
      let usdDeltaSum = 0

      for (const inst of metadata.instances) {
        const a = mapA.get(inst.taskSpec)
        const b = mapB.get(inst.taskSpec)
        if (!a || !b) continue
        pairedCount++
        usdDeltaSum += b.usd - a.usd
        if (a.success && b.success) {
          bothPass++
          stepDeltaSum += b.steps - a.steps
        } else if (!a.success && !b.success) {
          bothFail++
        } else if (!a.success && b.success) {
          gainOnlyB.push(inst.taskSpec)
        } else {
          lossOnlyA.push(inst.taskSpec)
        }
      }

      pairedComparisons.push({
        groupA,
        groupB,
        pairedCount,
        bothPass,
        bothFail,
        gainOnlyB,
        lossOnlyA,
        netDelta: gainOnlyB.length - lossOnlyA.length,
        avgStepDeltaOnBothPass: bothPass ? round(stepDeltaSum / bothPass, 2) : null,
        avgUsdDelta: pairedCount ? round(usdDeltaSum / pairedCount, 6) : 0,
      })
    }
  }

  return {
    metadata,
    groups: groupSummaries,
    pairedComparisons,
    episodes: [...episodes],
  }
}

export function formatEbBenchMarkdown(summary: EbBenchSummary): string {
  const { metadata, groups, pairedComparisons, episodes } = summary
  const backendBanner =
    metadata.backendKind !== 'eb_manipulation'
      ? [
          '',
          `> **WARNING (OFFLINE / NON-OFFICIAL BACKEND)**: Backend is \`${metadata.backendKind}\`, NOT the live upstream CoppeliaSim \`eb_manipulation\` simulator. Do NOT report these scores as official EmbodiedBench benchmark results.`,
        ]
      : []

  const lines: string[] = [
    '# EmbodiedBench (EB-Manipulation) Paired Benchmark Report',
    ...backendBanner,
    '',
    '## 1. Comparability & Configuration',
    `- **Classification**: \`${metadata.agentClassification}\` (custom dual-layer RUA agent; uses official EB-Manipulation evaluator & scoring when backend=\`eb_manipulation\`, not directly rank-equivalent to official single-model leaderboard baselines)`,
    `- **Backend**: \`${metadata.backendKind}\` | **Upstream Commit**: \`EmbodiedBench@${metadata.upstreamCommit}\` (\`${metadata.protocolVersion}\`, resolution \`${metadata.resolution}x${metadata.resolution}\`, detectionBox=\`${metadata.detectionBox}\`, maxSteps=\`${metadata.maxSteps}\`)`,
    `- **Models**: Brain=\`${metadata.brainModel}\` (effort=\`${metadata.brainReasoningEffort ?? 'default'}\`), Cerebellum=\`${metadata.cerebellumModel}\` (effort=\`${metadata.cerebellumReasoningEffort ?? 'default'}\`), opcodeOnly=\`${metadata.opcodeOnly}\`, motionMode=\`${metadata.ebMotionMode ?? DEFAULT_EB_MOTION_MODE}\`, ebRegisters=\`${metadata.ebRegisters === true}\``,
    `- **Groups**: ${metadata.groups.join(', ')} | **Paired Instances**: ${metadata.instances.length} (${metadata.instances.map((i) => i.taskSpec).join(', ')})`,
    `- **Generated At**: ${metadata.generatedAt}`,
    '',
    '**Key Differences vs Official Reference**:',
    ...metadata.differencesFromOfficial.map((d) => `- ${d}`),
    '',
    '## 2. Overall Results by Group',
    '| Group | Success | Rate | Avg Steps | Avg Success Steps | Valid Action Rate | False Done | Avg Wakes | Avg Wall (s) | Total USD | Avg USD |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
  ]

  for (const g of metadata.groups) {
    const s = groups[g]
    if (!s) continue
    lines.push(
      `| **${g}** | ${s.successCount}/${s.total} | ${(s.successRate * 100).toFixed(1)}% | ${s.avgSteps} | ${s.avgSuccessSteps ?? '—'} | ${(s.validActionRate * 100).toFixed(1)}% (${s.totalValidActions}/${s.totalValidActions + s.totalInvalidActions}) | ${s.falseDoneCount} | ${s.avgWakes} | ${(s.avgWallMs / 1000).toFixed(1)}s | $${s.totalUsd.toFixed(4)} | $${s.avgUsd.toFixed(4)} |`,
    )
  }

  lines.push('', '## 3. Per-Subset Breakdown')
  lines.push('| Group | Subset | Success | Rate | Avg Steps | False Done | Invalid Actions | Avg USD |')
  lines.push('|---|---|---:|---:|---:|---:|---:|---:|')
  for (const g of metadata.groups) {
    const s = groups[g]
    if (!s) continue
    for (const sub of Object.values(s.bySubset)) {
      lines.push(
        `| ${g} | ${sub.evalSet} | ${sub.successCount}/${sub.total} | ${(sub.successRate * 100).toFixed(1)}% | ${sub.avgSteps} | ${sub.falseDoneCount} | ${sub.invalidActionCount} | $${sub.avgUsd.toFixed(4)} |`,
      )
    }
  }

  if (pairedComparisons.length > 0) {
    lines.push('', '## 4. Paired Flip Matrix')
    lines.push('| Pair (A vs B) | Paired | Both Pass | Both Fail | Gain (B only) | Loss (A only) | Net | Avg Step Δ (both pass) | Avg USD Δ |')
    lines.push('|---|---:|---:|---:|---|---|---:|---:|---:|')
    for (const p of pairedComparisons) {
      const gainStr = p.gainOnlyB.length ? `${p.gainOnlyB.length} (${p.gainOnlyB.join(', ')})` : '0'
      const lossStr = p.lossOnlyA.length ? `${p.lossOnlyA.length} (${p.lossOnlyA.join(', ')})` : '0'
      lines.push(
        `| ${p.groupA} → ${p.groupB} | ${p.pairedCount} | ${p.bothPass} | ${p.bothFail} | ${gainStr} | ${lossStr} | ${p.netDelta >= 0 ? '+' : ''}${p.netDelta} | ${p.avgStepDeltaOnBothPass === null ? '—' : p.avgStepDeltaOnBothPass} | ${p.avgUsdDelta >= 0 ? '+' : '-'}$${Math.abs(p.avgUsdDelta).toFixed(4)} |`,
      )
    }
  }

  lines.push('', '## 5. Failure Taxonomy')
  lines.push('| Group | Success | Premature Done | Mapping/Syntax | Planning Fail | Step Budget | Brain Fail | Eval Timeout | Timeout/Error |')
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
  for (const g of metadata.groups) {
    const f = groups[g]?.failureBreakdown
    if (!f) continue
    lines.push(
      `| ${g} | ${f.none} | ${f.premature_done} | ${f.mapping_or_syntax} | ${f.execution_planning_fail} | ${f.step_budget_exhausted} | ${f.brain_fail} | ${f.evaluation_timeout} | ${f.timeout_or_error} |`,
    )
  }

  lines.push('', '## 6. Episode Details')
  lines.push('| Group | Instance | Variation | Success | Steps | Valid/Inv | FalseDone | Category | Wakes | Wall (s) | USD |')
  lines.push('|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|')
  for (const ep of episodes) {
    lines.push(
      `| ${ep.group} | \`${ep.taskSpec}\` | ${ep.taskVariation || '—'} | ${ep.success ? 'PASS' : 'FAIL'} | ${ep.steps}/${ep.maxSteps} | ${ep.validActionCount}/${ep.invalidActionCount} | ${ep.falseDone ? 'yes' : 'no'} | ${ep.failureCategory} | ${ep.wakes} | ${(ep.wallMs / 1000).toFixed(1)} | $${ep.usd.toFixed(4)} |`,
    )
  }

  return lines.join('\n') + '\n'
}

function encodeEpisodeVideo(framesDir: string, outMp4: string, ext: string): string | undefined {
  const res = spawnSync(
    'ffmpeg',
    [
      '-y',
      '-framerate',
      '1.5',
      '-i',
      join(framesDir, `step_%02d.${ext}`),
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-vf',
      'scale=trunc(iw/2)*2:trunc(ih/2)*2',
      outMp4,
    ],
    { stdio: 'ignore' },
  )
  return res.status === 0 && existsSync(outMp4) ? outMp4 : undefined
}

export type EbEpisodeRunner = (params: {
  group: EbBenchGroup
  instance: EbBenchInstance
  outDir?: string
  saveFrames?: boolean
  saveVideo?: boolean
}) => Promise<EbEpisodeRecord>

export type CreateLiveEbEpisodeRunnerOptions = {
  baseUrl: string
  token?: string
  resolution?: number
  detectionBox?: boolean
  multiview?: boolean
  opcodeOnly?: boolean
  ebMotionMode?: EbMotionMode
  ebRegisters?: boolean
  timeoutMs?: number
  evaluationTimeoutMs?: number
  createBrainModel: () => BrainModel
  createCerebellumModel: () => Pick<Model, 'chatStream'>
}

export function createLiveEbEpisodeRunner(opts: CreateLiveEbEpisodeRunnerOptions): EbEpisodeRunner {
  return async ({ group, instance, outDir, saveFrames, saveVideo }): Promise<EbEpisodeRecord> => {
    const startedAt = new Date().toISOString()
    const startMono = performance.now()
    const env = new EmbodiedBenchRobotEnv({
      baseUrl: opts.baseUrl,
      token: opts.token,
      resolution: opts.resolution,
      detectionBox: opts.detectionBox,
      multiview: opts.multiview === true,
      capabilityOptions: groupToCapabilityOptions(group),
      motionMode: opts.ebMotionMode ?? DEFAULT_EB_MOTION_MODE,
    })

    const savedFrames: Array<{ step: number; b64: string; ext: string }> = []
    const unsub =
      saveFrames || saveVideo
        ? env.subscribeTelemetry((frame) => {
            const eb = frame.sensor.eb as { step?: number; imageFormat?: string } | undefined
            if (!frame.mosaicJpegB64) return
            const step = typeof eb?.step === 'number' ? eb.step : savedFrames.length
            const ext = eb?.imageFormat === 'png' ? 'png' : 'jpg'
            if (savedFrames.at(-1)?.step === step) return
            savedFrames.push({ step, b64: frame.mosaicJpegB64, ext })
          })
        : undefined

    const trace = new Trace(`eb-${group.toLowerCase()}`, instance.taskSpec)
    const agent = createEbRuaAgent({
      env,
      brainModel: opts.createBrainModel(),
      cerebellumModel: opts.createCerebellumModel(),
      trace,
      opcodeOnly: opts.opcodeOnly,
      ebMotionMode: opts.ebMotionMode ?? DEFAULT_EB_MOTION_MODE,
      ebRegisters: opts.ebRegisters === true,
      timeoutMs: opts.timeoutMs ?? 240_000,
      ...(opts.evaluationTimeoutMs !== undefined && { evaluationTimeoutMs: opts.evaluationTimeoutMs }),
    })

    try {
      const result = await agent.run('', instance.taskSpec)
      const tSummary = trace.summary()
      const rSummary = trace.robotSummary()
      const brainCalls = rSummary.brain.calls
      const cerebellumCalls = rSummary.cerebellum.calls
      const llmCalls = brainCalls + cerebellumCalls

      // Defense-in-depth (P1-1): if reset never succeeded (no episodeId established),
      // NEVER accept any evaluation score from a prior or stale episode.
      if (!result.episodeId) {
        return {
          group,
          evalSet: instance.evalSet,
          episodeIndex: instance.episodeIndex,
          taskSpec: instance.taskSpec,
          taskVariation: '',
          instruction: '',
          runId: trace.id ?? `${group}-${instance.evalSet}-${instance.episodeIndex}`,
          startedAt,
          finishedAt: new Date().toISOString(),
          success: false,
          score: 0,
          steps: 0,
          maxSteps: EB_MAX_EPISODE_STEPS,
          terminated: false,
          truncated: false,
          terminationReason: null,
          validActionCount: 0,
          invalidActionCount: 0,
          localRejectedActionCount: env.rejectedActionCount,
          agentStatus: 'error',
          agentReason: result.reason ?? 'reset_failed',
          falseDone: false,
          failureCategory: 'timeout_or_error',
          evaluationStatus: 'skipped',
          wakes: result.wakes,
          epoch: result.epoch,
          wallMs: Math.round(performance.now() - startMono),
          promptTokens: tSummary.promptTokens,
          completionTokens: tSummary.completionTokens,
          reasoningTokens: tSummary.reasoningTokens,
          cachedTokens: tSummary.cachedTokens,
          usd: tSummary.usd,
          llmCalls,
          brainCalls,
          cerebellumCalls,
          usageCoverage: tSummary.usageCoverage,
          costCoverage: tSummary.costCoverage,
          error: result.reason ?? 'Episode reset failed before establishing an episodeId.',
        }
      }

      const evalRaw = (result.evaluation?.raw ?? {}) as Record<string, unknown>
      const obs = env.latestObservation
      const success = result.evaluation?.success === true
      const score = typeof result.evaluation?.score === 'number' ? result.evaluation.score : success ? 1 : 0
      const steps = typeof evalRaw.steps === 'number' ? evalRaw.steps : (obs?.step ?? 0)
      const maxSteps = typeof evalRaw.maxSteps === 'number' ? evalRaw.maxSteps : (obs?.maxSteps ?? EB_MAX_EPISODE_STEPS)
      const validActionCount =
        typeof evalRaw.validActionCount === 'number'
          ? evalRaw.validActionCount
          : env.auditLog.filter((a) => a.decision === 'SENT' && a.actionSuccess === true).length
      const invalidActionCount =
        typeof evalRaw.invalidActionCount === 'number'
          ? evalRaw.invalidActionCount
          : env.auditLog.filter((a) => a.decision === 'SENT' && a.actionSuccess === false).length
      const localRejectedActionCount = env.rejectedActionCount
      const terminated = result.evaluation?.terminated === true
      const truncated = result.evaluation?.truncated === true
      const falseDone = result.status === 'done' && !success

      let framesDir: string | undefined
      let videoPath: string | undefined
      if (outDir && (saveFrames || saveVideo) && savedFrames.length > 0) {
        framesDir = join(outDir, 'frames', group, `${instance.evalSet}_${instance.episodeIndex}`)
        mkdirSync(framesDir, { recursive: true })
        let ext = 'jpg'
        savedFrames.forEach((f, idx) => {
          ext = f.ext
          const clean = f.b64.replace(/^data:image\/[a-z]+;base64,/, '')
          writeFileSync(join(framesDir!, `step_${String(idx).padStart(2, '0')}.${f.ext}`), Buffer.from(clean, 'base64'))
        })
        if (saveVideo) {
          const videosDir = join(outDir, 'videos', group)
          mkdirSync(videosDir, { recursive: true })
          videoPath = encodeEpisodeVideo(framesDir, join(videosDir, `${instance.evalSet}_${instance.episodeIndex}.mp4`), ext)
        }
      }

      const evalDetail = typeof result.evaluation?.detail === 'string' ? result.evaluation.detail : ''
      const evalFailed =
        evalDetail.startsWith('Evaluation failed:') || (result.reason?.startsWith('evaluation_failed:') ?? false)
      const evalTimedOut = evalFailed && /timed out/i.test(evalDetail + ' ' + (result.reason ?? ''))
      const evaluationStatus: EbEvaluationStatus = evalTimedOut ? 'timeout' : evalFailed ? 'error' : 'ok'
      const evaluationError = evalFailed ? evalDetail || result.reason || 'evaluation_failed' : undefined

      const failureCategory = classifyEbFailure({
        success,
        agentStatus: result.status,
        agentReason: result.reason ?? null,
        falseDone,
        truncated,
        steps,
        maxSteps,
        invalidActionCount,
        localRejectedActionCount,
        evaluationStatus,
      })

      const firstSentMonoMs = env.auditLog.find((a) => a.decision === 'SENT' && typeof a.startedMonoMs === 'number')?.startedMonoMs
      const ttfaMs = typeof firstSentMonoMs === 'number' ? Math.max(0, Math.round(firstSentMonoMs - startMono)) : null
      const totalSentSteps = validActionCount + invalidActionCount
      const avgActionsPerTurn = cerebellumCalls > 0 ? round(totalSentSteps / cerebellumCalls, 2) : null
      const auditSummary = agent.lastActionAuditSummary

      return {
        group,
        evalSet: instance.evalSet,
        episodeIndex: instance.episodeIndex,
        taskSpec: instance.taskSpec,
        taskVariation: String(evalRaw.taskVariation ?? obs?.taskVariation ?? ''),
        instruction: String(evalRaw.instruction ?? obs?.instruction ?? ''),
        runId: trace.id ?? `${group}-${instance.evalSet}-${instance.episodeIndex}`,
        startedAt,
        finishedAt: new Date().toISOString(),
        success,
        score,
        steps,
        maxSteps,
        terminated,
        truncated,
        terminationReason: result.evaluation?.terminationReason ?? null,
        validActionCount,
        invalidActionCount,
        localRejectedActionCount,
        agentStatus: result.status,
        agentReason: result.reason ?? null,
        falseDone,
        failureCategory,
        evaluationStatus,
        ...(evaluationError ? { evaluationError } : {}),
        wakes: result.wakes,
        epoch: result.epoch,
        ...(result.diagnosis ? { diagnosis: result.diagnosis } : {}),
        wallMs: Math.round(performance.now() - startMono),
        promptTokens: tSummary.promptTokens,
        completionTokens: tSummary.completionTokens,
        reasoningTokens: tSummary.reasoningTokens,
        cachedTokens: tSummary.cachedTokens,
        usd: tSummary.usd,
        llmCalls,
        brainCalls,
        cerebellumCalls,
        usageCoverage: tSummary.usageCoverage,
        costCoverage: tSummary.costCoverage,
        ttfaMs,
        avgActionsPerTurn,
        obsAgeP50Ms: rSummary.obsAgeP50Ms,
        obsAgeP95Ms: rSummary.obsAgeP95Ms,
        ...(auditSummary ? { auditSummary } : {}),
        ...(framesDir ? { framesDir } : {}),
        ...(videoPath ? { videoPath } : {}),
      }
    } catch (err) {
      const obs = env.latestObservation
      const tSummary = trace.summary()
      const rSummary = trace.robotSummary()
      const brainCalls = rSummary.brain.calls
      const cerebellumCalls = rSummary.cerebellum.calls
      const errMsg = err instanceof Error ? err.message : String(err)
      return {
        group,
        evalSet: instance.evalSet,
        episodeIndex: instance.episodeIndex,
        taskSpec: instance.taskSpec,
        taskVariation: obs?.taskVariation ?? '',
        instruction: obs?.instruction ?? '',
        runId: trace.id ?? `${group}-${instance.evalSet}-${instance.episodeIndex}`,
        startedAt,
        finishedAt: new Date().toISOString(),
        success: false,
        score: 0,
        steps: obs?.step ?? 0,
        maxSteps: obs?.maxSteps ?? EB_MAX_EPISODE_STEPS,
        terminated: false,
        truncated: false,
        terminationReason: null,
        validActionCount: env.auditLog.filter((a) => a.decision === 'SENT' && a.actionSuccess === true).length,
        invalidActionCount: env.auditLog.filter((a) => a.decision === 'SENT' && a.actionSuccess === false).length,
        localRejectedActionCount: env.rejectedActionCount,
        agentStatus: 'error',
        agentReason: 'runtime_exception',
        falseDone: false,
        failureCategory: 'timeout_or_error',
        evaluationStatus: 'skipped',
        wakes: 0,
        epoch: 0,
        wallMs: Math.round(performance.now() - startMono),
        promptTokens: tSummary.promptTokens,
        completionTokens: tSummary.completionTokens,
        reasoningTokens: tSummary.reasoningTokens,
        cachedTokens: tSummary.cachedTokens,
        usd: tSummary.usd,
        llmCalls: brainCalls + cerebellumCalls,
        brainCalls,
        cerebellumCalls,
        usageCoverage: tSummary.usageCoverage,
        costCoverage: tSummary.costCoverage,
        error: errMsg,
      }
    } finally {
      unsub?.()
      await env.close()
    }
  }
}

export type RunEbBenchmarkOptions = {
  groups: EbBenchGroup[]
  instances: EbBenchInstance[]
  outDir?: string
  resume?: boolean
  saveFrames?: boolean
  saveVideo?: boolean
  metadata: Omit<
    EbBenchMetadata,
    'groups' | 'instances' | 'generatedAt' | 'agentClassification' | 'upstreamCommit' | 'protocolVersion' | 'differencesFromOfficial' | 'backendKind'
  > & {
    backendKind?: EbBackendKind
    differencesFromOfficial?: string[]
  }
  onEpisodeDone?: (record: EbEpisodeRecord, progress: { completed: number; total: number }) => void
}

function buildDefaultDifferencesFromOfficial(backendKind: EbBackendKind): string[] {
  const backendStatement =
    backendKind === 'eb_manipulation'
      ? 'Calls the live upstream EmbodiedBench@9be4e980 CoppeliaSim simulator, action space, 15-step cap, and official evaluator scoring without reading hidden fields or reward text.'
      : `Executed against non-official backend '${backendKind}' (offline/mock verification only — NOT official EmbodiedBench simulator scores).`
  return [
    'Dual-layer Brain (JSON goal planning) + Cerebellum (line-based `eb_act` execution) instead of official single-model ManipPlanner.',
    'Uses RUA EB-dedicated system prompts rather than official 4-shot in-context examples; strips reward text from envFeedback for strict score-channel isolation.',
    'Group D adds deterministic pairwise relative vectors & quantization diagnostics (`source=derived`); Group E adds cross-frame object ID tracking & hold-state hypotheses (`source=estimated`).',
    backendStatement,
  ]
}

function buildExperimentFingerprint(
  meta: RunEbBenchmarkOptions['metadata'],
): EbBenchExperimentFingerprint {
  return {
    backendKind: meta.backendKind ?? 'unknown',
    upstreamCommit: '9be4e980',
    protocolVersion: 'eb-man-v1',
    resolution: meta.resolution,
    detectionBox: meta.detectionBox,
    multiview: meta.multiview === true,
    maxSteps: meta.maxSteps,
    brainModel: meta.brainModel,
    cerebellumModel: meta.cerebellumModel,
    ...(meta.brainReasoningEffort !== undefined && { brainReasoningEffort: meta.brainReasoningEffort }),
    ...(meta.cerebellumReasoningEffort !== undefined && {
      cerebellumReasoningEffort: meta.cerebellumReasoningEffort,
    }),
    opcodeOnly: meta.opcodeOnly,
    ebMotionMode: meta.ebMotionMode ?? DEFAULT_EB_MOTION_MODE,
    ebRegisters: meta.ebRegisters === true,
    timeoutMs: meta.timeoutMs ?? 240_000,
    promptVersion: meta.promptVersion ?? getEbPromptVersion(),
    executionPolicy: meta.executionPolicy ?? DEFAULT_EB_EXECUTION_POLICY,
  }
}

function diffExperimentFingerprints(
  saved: EbBenchExperimentFingerprint,
  current: EbBenchExperimentFingerprint,
): string[] {
  const keys: Array<keyof EbBenchExperimentFingerprint> = [
    'backendKind',
    'upstreamCommit',
    'protocolVersion',
    'resolution',
    'detectionBox',
    'multiview',
    'maxSteps',
    'brainModel',
    'cerebellumModel',
    'brainReasoningEffort',
    'cerebellumReasoningEffort',
    'opcodeOnly',
    'ebMotionMode',
    'ebRegisters',
    'timeoutMs',
    'promptVersion',
    'executionPolicy',
  ]
  const diffs: string[] = []
  for (const key of keys) {
    if (saved[key] !== current[key]) {
      diffs.push(`${key}: saved=${JSON.stringify(saved[key])} vs current=${JSON.stringify(current[key])}`)
    }
  }
  return diffs
}

function findExistingRunArtifacts(outDir: string): string[] {
  if (!existsSync(outDir)) return []
  const candidates = ['episodes.jsonl', 'config.json', 'summary.json', 'report.md']
  return candidates.filter((name) => existsSync(join(outDir, name)))
}

export async function runEbBenchmark(
  options: RunEbBenchmarkOptions,
  runner: EbEpisodeRunner,
): Promise<EbBenchSummary> {
  const { groups, instances, outDir, resume, saveFrames, saveVideo } = options
  const fingerprint = buildExperimentFingerprint(options.metadata)
  const configPath = outDir ? join(outDir, 'config.json') : undefined
  const jsonlPath = outDir ? join(outDir, 'episodes.jsonl') : undefined

  // R0: Check for existing artifacts BEFORE creating/writing config, frames, videos, or summaries.
  if (outDir && !resume) {
    const existingArtifacts = findExistingRunArtifacts(outDir)
    if (existingArtifacts.length > 0) {
      throw new EbExistingOutputError(outDir, existingArtifacts)
    }
  }

  if (outDir) mkdirSync(outDir, { recursive: true })

  let existing: EbEpisodeRecord[] = []
  if (outDir && resume) {
    const hasJsonl = existsSync(jsonlPath!)
    const hasConfig = existsSync(configPath!)
    if (hasConfig) {
      const savedConfig = JSON.parse(readFileSync(configPath!, 'utf8')) as EbBenchExperimentFingerprint
      const diffs = diffExperimentFingerprints(savedConfig, fingerprint)
      if (diffs.length > 0) {
        throw new EbResumeConfigMismatchError(diffs)
      }
    } else if (hasJsonl) {
      throw new EbResumeConfigMismatchError([
        'missing config.json alongside existing episodes.jsonl; cannot verify experiment identity for safe resume',
      ])
    } else {
      writeFileSync(configPath!, JSON.stringify(fingerprint, null, 2) + '\n', 'utf8')
    }
    existing = loadExistingEbEpisodes(outDir)
  } else if (outDir) {
    writeFileSync(configPath!, JSON.stringify(fingerprint, null, 2) + '\n', 'utf8')
    writeFileSync(jsonlPath!, '', 'utf8')
  }

  // Strictly scope loaded historical records to the current run's requested groups & instances
  const requestedGroups = new Set<EbBenchGroup>(groups)
  const requestedInstances = new Set<string>(instances.map((i) => i.taskSpec))
  const scopedByKey = new Map<string, EbEpisodeRecord>()
  for (const ep of existing) {
    if (!requestedGroups.has(ep.group) || !requestedInstances.has(ep.taskSpec)) continue
    scopedByKey.set(`${ep.group}::${ep.taskSpec}`, ep)
  }
  const completedKeys = new Set<string>(scopedByKey.keys())
  const records: EbEpisodeRecord[] = [...scopedByKey.values()]
  const totalJobs = instances.length * groups.length
  let completedCount = records.length

  // Paired execution order: iterate instance-first so every instance runs across all groups back-to-back
  for (const instance of instances) {
    for (const group of groups) {
      const key = `${group}::${instance.taskSpec}`
      if (completedKeys.has(key)) continue
      const record = await runner({ group, instance, outDir, saveFrames, saveVideo })
      records.push(record)
      completedKeys.add(key)
      completedCount++
      if (jsonlPath) {
        appendFileSync(jsonlPath, JSON.stringify(record) + '\n', 'utf8')
      }
      options.onEpisodeDone?.(record, { completed: completedCount, total: totalJobs })
    }
  }

  const metadata: EbBenchMetadata = {
    agentClassification: 'custom_agent',
    ...fingerprint,
    groups,
    instances,
    differencesFromOfficial:
      options.metadata.differencesFromOfficial ?? buildDefaultDifferencesFromOfficial(fingerprint.backendKind),
    generatedAt: new Date().toISOString(),
  }

  const summary = summarizeEbBenchmark(records, metadata)
  if (outDir) {
    writeFileSync(join(outDir, 'summary.json'), JSON.stringify(summary, null, 2) + '\n', 'utf8')
    writeFileSync(join(outDir, 'report.md'), formatEbBenchMarkdown(summary), 'utf8')
  }
  return summary
}
