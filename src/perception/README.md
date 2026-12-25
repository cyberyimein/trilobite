# Mac Perception (`src/perception/`)

## 1. Responsibilities & Entry Points
- **Permission filtering & telemetry routing** (`PerceptionRouter`, `filterTelemetryByMode` in [router.ts](router.ts)).
- **Compact `SENSOR_PACKET` text formatting** (`formatSensorPacket` in [format.ts](format.ts)).
- Image grayscale normalization and local change diffing in [image-diff.ts](image-diff.ts).

## 2. Inputs, Outputs & Units
- **Inputs**: Raw `TelemetryFrame` (`observationId`, `captureMonoMs` in `ms`, `sensor` in `cm`/`deg`/`N`, optional `mosaicJpegB64`/`mosaicJpeg`, `rawSummary`, `oracle`).
- **Outputs**: Mode-filtered `TelemetryFrame` (rejecting duplicate/older `observationId`), sampled keyframe & causal keyframe buffers, and formatted `SENSOR_PACKET` string (display-rounded to 2 decimal places; rounding never affects L0 safety).

## 3. State & Lifecycle
- `PerceptionRouter` exclusively owns `latestByEpisode`, `frames`, `causalFrames`, and `anomalies`.
- Switching `episodeId` resets `frames` and `causalFrames`.
- `filterTelemetryByMode` and `formatSensorPacket` are pure stateless functions.

## 4. Dependencies & Consumers
- **Depends on**: [../config/config.ts](../config/config.ts), [../config/body-config.ts](../config/body-config.ts), [../contracts/robot-types.ts](../contracts/robot-types.ts).
- **Consumed by**: [../runtime/rua-agent.ts](../runtime/rua-agent.ts), [../runtime/decision-scheduler.ts](../runtime/decision-scheduler.ts), [../cerebellum/context.ts](../cerebellum/context.ts).

## 5. Configuration Sources
- Default `mode` comes from `config.observationMode` (`vision` | `sensors` | `oracle`).

## 6. Error Handling
- Missing/non-finite numeric sensor values render as `unknown` (never coerced to `0`).
- Privileged oracle/ground-truth keys are stripped in `vision` and `sensors` modes before reaching Brain or Cerebellum.

## 7. Disabling & Scope
- **Required module** for RUA permission boundaries and telemetry formatting (cannot be disabled).

## 8. Minimal Verification
```sh
npx tsc --noEmit
node --experimental-transform-types --test tests/rua-context-fixture.test.ts tests/rua-context-branches.test.ts tests/p3-perception.test.ts
```
