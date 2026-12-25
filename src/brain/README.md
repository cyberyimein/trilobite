# L2 Brain (`src/brain/`)

## 1. Responsibilities & Entry Points
- **High-level planner and causal diagnostician** for RUA episodes (`Brain` in [agent.ts](agent.ts)).
- **Context & history management** (`BrainContext`, `selectBrainSensorMemory`, YAML loaders, and prompt formatters in [context.ts](context.ts)).
- **One decision turn**:
  1. `RuaAgent` invokes `brain.plan(wakeBundle, signal)` on task start, plan completion, or escalated anomalies (`P0`/`P1`/`P2`).
  2. `BrainContext.preparePlanCall()` applies pure memory narrowing (`selectBrainSensorMemory`), formats `WakeBundle`, attaches high-res views and compact `causalKeyframes`, and triggers pre-call compaction when `wakesSinceCompaction > context.compactAfterWakes` or `candidateImages > context.compactAboveImages`.
  3. `Brain.plan()` calls `model.chat` (or `chatStream` fallback), validates JSON against the Goal plan schema, runs up to 3 repair attempts (keeping repair turns ephemeral), and stages the turn as pending.
  4. `RuaAgent` calls `brain.commitTurn()` (applying compacted history/epoch bump, merging `facts_patch`, recording committed `goalId`s) or `brain.discardTurn()` (leaving committed state untouched).
  5. `exploreStep()` and `reviewExplore()` share Brain history directly without pending/commit staging.
- Compare an exact frozen planning request in [../../fixtures/rua/context/brain.md](../../fixtures/rua/context/brain.md).

## 2. Inputs, Outputs & Units
- **Inputs**: `WakeBundle` (already permission-filtered by `PerceptionRouter`), `HighResSnapshot`, `TelemetryFrame[]` causal keyframes. Coordinates in `cm` (base frame), angles in `deg`, forces in `N`, timeouts in `ms`.
- **Outputs**: `BrainTurn` (`GoalPlan`, `factsPatch`, optional `spatialMemoryPatch`, `rawText`, usage/latency stats, `images`, `wakeContext`), `ExploreStepDecision`, `ExploreReviewDecision`.

## 3. State & Lifecycle
- **Exclusive owner**: `BrainContext` owns `messages`, `factsLedger`, `committedGoalIds`, `wakesSinceCompaction`, `brainEpoch`, `generation`, and `pendingTurns`.
- **Lifecycle**: `reset(task, environment)` initializes `[system, task+env]` per episode; history spans multiple Goals within an episode until `reset()`. No mutable arrays are shared with `Cerebellum`.

## 4. Dependencies & Consumers
- **Depends on**: [config.yaml](config.yaml), [prompts.yaml](prompts.yaml), [../config/prompts.yaml](../config/prompts.yaml), [../config/yaml.ts](../config/yaml.ts), [../config/prompt-loader.ts](../config/prompt-loader.ts), [../config/role-config.ts](../config/role-config.ts), [../models/llm.ts](../models/llm.ts), [../runtime/goal-queue.ts](../runtime/goal-queue.ts).
- **Consumed by**: [../runtime/rua-agent.ts](../runtime/rua-agent.ts).

## 5. Configuration Sources
- Role defaults live exclusively in [config.yaml](config.yaml) (`model`, `memory`, `context`) and [prompts.yaml](prompts.yaml).
- Environment overrides (`BRAIN_MODEL` -> `LLM_MODEL`, `BRAIN_REASONING_EFFORT`, `BRAIN_MAX_TOKENS`, `IMAGE_HISTORY_LIMIT`) are resolved lazily in [../config/config.ts](../config/config.ts).
- YAML files are resolved relative to `import.meta.url`, strictly validated, and deeply frozen once on first access.

## 6. Error Handling
- Invalid YAML (duplicate keys, tabs, unknown fields, invalid types, missing fragments/placeholders) throws immediately on load before connecting to the robot.
- Invalid model JSON triggers up to 2 repair prompts (3 total attempts); temporary repair exchanges never enter committed history. Exhaustion throws an `Invalid Brain response` error without mutating committed state.
- Aborts/stale wakes are discarded via `discardTurn()`.

## 7. Disabling & Scope
- **Required module** for RUA episodes (cannot be disabled while running `RuaAgent`).
- Individual memory sections can be hidden from Brain via `memory.includeBodyMemory` / `memory.includeSpatialMemory` in [config.yaml](config.yaml) without affecting Cerebellum or PC computation.

## 8. Minimal Verification
```sh
npx tsc --noEmit
node --experimental-transform-types --test tests/rua-context-fixture.test.ts tests/rua-context-branches.test.ts tests/rua-role-config.test.ts
```
