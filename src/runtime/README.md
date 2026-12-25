# Mac Runtime (`src/runtime/`)

## 1. Responsibilities & Entry Points
- **Episode orchestration & lifecycle** (`RuaAgent` in [rua-agent.ts](rua-agent.ts)): reset, Brain/Cerebellum coordination, EXPLORE sessions, `VIEW_BASE_DEPTH`, `PREVIEW_MOTION`, recovery, and terminal evaluation.
- **Goal queue & deterministic checks** (`GoalQueue`, `evaluateSuccessChecks` in [goal-queue.ts](goal-queue.ts)).
- **Wake coalescing, preemption & stall detection** (`WakeManager`, `DeterministicDetector`, `priorityForWake` in [wake-manager.ts](wake-manager.ts)).
- **Streaming action dispatch & feedback routing** (`DecisionScheduler` in [decision-scheduler.ts](decision-scheduler.ts)).
- Thin compatibility re-exports remain at `src/rua-agent.ts`, `src/goal-queue.ts`, `src/wake-manager.ts`, and `src/decision-scheduler.ts`.

## 2. Inputs, Outputs & Units
- **Inputs**: Task string, `RobotEnv` transport, `BrainModel`, `Cerebellum` streaming model, `TelemetryFrame` / `ReflexEvent` streams, optional `BodyConfig` and `Trace`. Timeouts and coalesce windows in `ms`, positions in `cm`.
- **Outputs**: `RuaResult` (`status`, `evaluation`, `facts`, `wakes`, `epoch`, `brainEpoch`, `episodeId`, `diagnosis`) and dispatched `RobotAction` batches.

## 3. State & Lifecycle
- `GoalQueue` exclusively owns `epoch`, `goalSeq`, active/pending goals, and ack/lock flags.
- `WakeManager` exclusively owns wake generations, priority preemption (`P0` > `P1` > `P2`), and recovery lock tokens.
- `DecisionScheduler` exclusively owns in-flight Cerebellum abort controllers, action batch sequencing, and per-goal feedback (`lastAction`, `lastReceipt`, `lastMeasurement`, `recentGoalRegions`), clearing stale state on every goal switch.
- `RuaAgent` coordinates episode start/stop, timers, and terminal evaluation idempotently.

## 4. Dependencies & Consumers
- **Depends on**: [../brain/agent.ts](../brain/agent.ts), [../cerebellum/agent.ts](../cerebellum/agent.ts), [../perception/router.ts](../perception/router.ts), [../transport/robot-env.ts](../transport/robot-env.ts), [../body-config.ts](../body-config.ts), [../config.ts](../config.ts).
- **Consumed by**: [../cli.ts](../cli.ts), [../rua-bench.ts](../rua-bench.ts), compatibility re-exports, and tests.

## 5. Configuration Sources
- Runtime timeouts, coalesce windows, and observation mode default from [../config.ts](../config.ts); optional body switches from [../../contracts/body.json](../../contracts/body.json).

## 6. Error Handling
- `P0` critical events immediately freeze dispatch, abort in-flight Cerebellum/lower-priority Brain turns, and require explicit PC recovery approval before resuming.
- Stale wakes/goal acks are discarded without mutating committed Brain history or active goals.

## 7. Disabling & Scope
- **Required module** for RUA execution (cannot be disabled).

## 8. Minimal Verification
```sh
npx tsc --noEmit
node --experimental-transform-types --test tests/rua-smoke.test.ts tests/cerebellum-phase2.test.ts tests/wake-manager.test.ts tests/goal-queue.test.ts
```
