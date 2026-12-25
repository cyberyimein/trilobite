# Mac Robot Transport (`src/transport/`)

## 1. Responsibilities & Entry Points
- **Robot environment transport & wire correlation** (`RobotEnv`, `ManiSkillRobotEnv`, `MockRobotEnv`, `websocketControlUrl`, `normalizeResetResponse`, `normalizeEvaluateResult`, `normalizeHighResSnapshot`, `matchesTerminalReceipt`, `matchesRecoveryAck`, `matchesPreemptAck` in [robot-env.ts](robot-env.ts)).
- Unified barrel exports live in [index.ts](index.ts).

## 2. Inputs, Outputs & Units
- **Inputs**: HTTP/WebSocket base URL, optional bearer token, `RobotAction`, `Goal`, `PreemptRequest`, `SpatialMemoryPatch`, explore & preview payloads.
- **Outputs**: Normalized `ResetResponse`, `TelemetryFrame` stream, `SubmitResult` (`ActionReceipt` + `TelemetryFrame`), `HighResSnapshot`, `EvaluateResult`, `GoalAck`, `RecoveryAck`, `PreemptAck`, `ReflexEvent` stream.

## 3. State & Lifecycle
- `ManiSkillRobotEnv` owns the WebSocket connection, heartbeat timer, request sequence counter, pending wire waiters, telemetry/reflex listeners, and `latestTelemetry`. `close()` tears down all timers, listeners, and sockets cleanly.

## 4. Dependencies & Consumers
- **Depends on**: [../config/config.ts](../config/config.ts), [../contracts/robot-types.ts](../contracts/robot-types.ts).
- **Consumed by**: [../runtime/rua-agent.ts](../runtime/rua-agent.ts), [../runtime/decision-scheduler.ts](../runtime/decision-scheduler.ts), [../cli.ts](../cli.ts), [../benchmark/rua-bench.ts](../benchmark/rua-bench.ts).

## 5. Configuration Sources
- Default URL (`MANISKILL_URL`), task (`MANISKILL_TASK`), and auth token (`RUA_SERVER_TOKEN`) come from [../config/config.ts](../config/config.ts).

## 6. Error Handling
- All wire acknowledgements and terminal receipts are strictly correlated by `episodeId`, `epoch`, `goalId`, `id`/`requestId`, and `lockId` so stale or out-of-order messages cannot resolve active waiters.

## 7. Disabling & Scope
- **Required module** for Mac ↔ WinPC communication (cannot be disabled; `MockRobotEnv` provides offline simulation for tests).

## 8. Minimal Verification
```sh
npx tsc --noEmit
node --experimental-transform-types --test tests/phase2-wire-contract.test.ts tests/p2-contracts.test.ts
```
