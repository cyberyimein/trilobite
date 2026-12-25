# L1 Cerebellum (`src/cerebellum/`)

## 1. Responsibilities & Entry Points
- **Fast visuomotor servo controller** for the active Goal (`Cerebellum` in [agent.ts](agent.ts)).
- **Context & micro-epoch history management** (`CerebellumContext`, `selectCerebellumFrameMemory`, YAML loaders in [context.ts](context.ts)).
- **One decision turn**:
  1. `DecisionScheduler` invokes `cerebellum.run(goal, frame, signal, { onAction })` on each eligible telemetry frame.
  2. `CerebellumContext.ensureGoal(goal)` rebuilds `[system, Active Goal]` whenever `epoch:goalId` changes, keeping up to `memory.relevantFactsLimit` facts.
  3. `CerebellumContext.pushFrame(frame)` applies pure memory narrowing (`selectCerebellumFrameMemory`), formats `SENSOR_PACKET`, and appends the mosaic image.
  4. `Cerebellum.run()` streams tokens via `model.chatStream`, incrementally parsing opcodes with `StreamingRobotOpcodeParser` and dispatching valid actions via `onAction` before stream completion.
  5. On stream error/abort, the pending user frame message is rolled back (`rollbackLastUserMessage`) while already-dispatched actions remain tracked by the scheduler.
  6. On success, `commitAssistantAndCompact()` appends the assistant reply, increments `frameCount`, and compacts post-return once `frameCount > context.compactAfterFrames` (retaining prefix + `keepRecentTurns` complete `(user, assistant)` turns and pruning to `imageLimit` images; `frameCount` is not reset).
- Compare an exact frozen streaming request in [../../fixtures/rua/context/cerebellum.md](../../fixtures/rua/context/cerebellum.md).

## 2. Inputs, Outputs & Units
- **Inputs**: Active `Goal`, permission-filtered `TelemetryFrame` (with `SENSOR_PACKET` fields and optional `mosaicJpegB64`/`mosaicJpeg`). Coordinates in `cm` (base frame), angles in `deg`, forces in `N`, timestamps in `ms`.
- **Outputs**: `CerebellumTurn` (parsed `actions`, `observation`, `control`, `errors`, `ambiguityError`, `cacheHitRatio`, usage/latency stats).

## 3. State & Lifecycle
- **Exclusive owner**: `CerebellumContext` owns `messages`, `goalKey`, and `frameCount`.
- **Lifecycle**: Rebuilt automatically on every `epoch:goalId` change or explicit `reset()`. No mutable arrays are shared with `Brain`.

## 4. Dependencies & Consumers
- **Depends on**: [config.yaml](config.yaml), [prompts.yaml](prompts.yaml), [../config/prompts.yaml](../config/prompts.yaml), [../config/yaml.ts](../config/yaml.ts), [../config/prompt-loader.ts](../config/prompt-loader.ts), [../config/role-config.ts](../config/role-config.ts), [../perception/format.ts](../perception/format.ts), [../contracts/robot-opcode.ts](../contracts/robot-opcode.ts), [../models/llm.ts](../models/llm.ts).
- **Consumed by**: [../runtime/decision-scheduler.ts](../runtime/decision-scheduler.ts), [../runtime/rua-agent.ts](../runtime/rua-agent.ts).

## 5. Configuration Sources
- Role defaults live exclusively in [config.yaml](config.yaml) (`model`, `memory`, `context`) and [prompts.yaml](prompts.yaml) (default and `opcodeOnly` system prompts, with control rules placed after the role body).
- Environment overrides (`CEREBELLUM_MODEL` -> `LLM_MODEL`, `CEREBELLUM_REASONING_EFFORT`, `CEREBELLUM_MAX_TOKENS`) are resolved lazily in [../config/config.ts](../config/config.ts).
- YAML files are resolved relative to `import.meta.url`, strictly validated, and deeply frozen once on first access.

## 6. Error Handling
- Invalid YAML (duplicate keys, tabs, unknown fields, invalid types, missing fragments) throws immediately on load before connecting to the robot.
- Stream errors/aborts abort the streaming parser, roll back the uncommitted user message, and rethrow to `DecisionScheduler`.
- Parse/ambiguity errors are returned in `CerebellumTurn` for streak escalation.

## 7. Disabling & Scope
- **Required module** for RUA episodes (cannot be disabled while running `RuaAgent`).
- Individual memory sections can be hidden from Cerebellum via `memory.includeBodyMemory`, `memory.includeSpatialMemory`, or `memory.relevantFactsLimit` in [config.yaml](config.yaml) without affecting Brain or PC computation.

## 8. Minimal Verification
```sh
npx tsc --noEmit
node --experimental-transform-types --test tests/rua-context-fixture.test.ts tests/rua-context-branches.test.ts tests/rua-role-config.test.ts
```
