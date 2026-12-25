# RUA Contracts — Parameters, Units, Coordinates & Wire Protocol

This directory defines the cross-end (Mac TypeScript Agent ↔ WinPC Python Executor) parameter ownership, coordinate/unit conventions, and wire contracts per [docs/RUA_REFACTOR_PLAN.md](../docs/RUA_REFACTOR_PLAN.md) Section 6.

## 1. Parameter Ownership Registry

| Category | Owner | Canonical Files | Override Precedence |
|---|---|---|---|
| **Physical & calibration** | Device / simulation backend | `pc_server/maniskill_env.py`, `pc_server/config/perception.py` | Backend calibration > static fallback |
| **Safety & local control** | WinPC execution & reflex layer | `pc_server/config/safety.py`, `pc_server/config/motion.py`, `pc_server/config/timing.py` | PC hard floor/ceiling; Brain Goal constraints may only **tighten** (`min`) |
| **Role model, memory & context** | Mac Brain / Cerebellum roles | `src/brain/config.yaml`, `src/cerebellum/config.yaml`, `src/config.ts` | CLI / experiment > role env (`BRAIN_*`/`CEREBELLUM_*`) > shared env (`LLM_*`) > role YAML |
| **Explore & perception policies** | Consumer module | `src/brain/context.ts` (`EXPLORE_MAX_MODEL_TURNS`), `pc_server/config/explore.py` (`EXPLORE_MAX_ACTIONS`), `pc_server/config/perception.py` | Static module constants |

### Key Parameter Table (Batch 1)

| Parameter | Owner | Default | Units / Range | Boundary Semantics |
|---|---|---|---|---|
| `EXPLORE_MAX_MODEL_TURNS` | Mac (`src/brain/context.ts`) | `12` | model turns (`>= 1`) | Loop cap for Brain turns in `runExploreSession`; independent of PC action budget when batching read-only ops |
| `EXPLORE_MAX_ACTIONS` | PC (`pc_server/config/explore.py`) | `12` | actions (`>= 1`) | Total PC action count cap across an EXPLORE session |
| `NORMAL_TILE_SIZE_PX` / `NORMAL_IMAGE_SIZE` | Shared (`src/robot-opcode.ts`, `pc_server/config/explore.py`) | `256` | px | Valid pixel coords `0 .. width - 1` (`0..255`) |
| `EXPLORE_TILE_SIZE_PX` / `EXPLORE_IMAGE_SIZE` | Shared (`src/robot-opcode.ts`, `pc_server/config/explore.py`) | `512` | px | Valid pixel coords `0 .. width - 1` (`0..511`) |
| `BODY_RGBD_MIN_HALF_WINDOW_PX` | PC (`pc_server/config/perception.py`) | `24` | px | Minimum search half-window around projected TCP |
| `BODY_RGBD_ELONGATED_BONUS` | PC (`pc_server/config/perception.py`) | `8.0` | score points | Ranking bonus for elongated PCA component |
| `BODY_RGBD_SAMPLE_SCORE_CAP` | PC (`pc_server/config/perception.py`) | `5.0` | score points | Upper cap on `n / BODY_RGBD_SAMPLE_SCORE_DIVISOR` |
| `BODY_RGBD_SAMPLE_SCORE_DIVISOR` | PC (`pc_server/config/perception.py`) | `40.0` | points / unit | Divisor for component sample count score |
| `TOUCH_GUARD_LOW_SPEED_SCALE` | PC (`pc_server/config/motion.py`) | `0.2` | dimensionless `[0.05, 1.0]` | Non-strict `<= 0.2` enables fine-step tactile-probe mode |
| `SETTLE_STATIC_PROGRESS_TOL_CM` | PC (`pc_server/config/motion.py`) | `0.02` | cm (`> 0`) | Strict `< 0.02` per-step displacement floor for static-equilibrium settling |
| `TOUCH_GUARD_HOLD_SPEED_SCALE` | PC (`pc_server/config/motion.py`) | `0.5` | dimensionless `[0.05, 1.0]` | Non-strict `<= 0.5` enables fine-step compliant touch protection when `HOLDING` or on real ManiSkill3 PD backend |
| `DEFAULT_TOUCH_STOP_N` | PC (`pc_server/config/safety.py`) | `2.5` | N (`> 0`) | Opposing contact force `>= threshold` triggers compliant `CONTACT_STOP` (no lock) |
| `DEFAULT_FORCE_STOP_N` | PC (`pc_server/config/safety.py`) | `15.0` | N (`> 0`) | Contact force `>= threshold` triggers `COLLISION_ESTOP` (locked) |
| `MIN_JOINT_MARGIN_DEG` | PC (`pc_server/config/safety.py`) | `3.0` | deg (`> 0`) | Joint margin `< 3.0` triggers joint-limit guard / refusal |

## 2. Coordinate Frames, Units & Clock Domains

| Quantity | Convention |
|---|---|
| **Position & displacement** | External action distances in **cm**. `move_to` is `BASE` absolute; `move_delta` is `BASE` incremental; `move_ee` is `TOOL`-frame incremental. Points transform as `R p + t`; directions and displacements transform as `R v`. |
| **Orientation (RPY)** | Order `[roll, pitch, yaw]` in **deg**. `pc_server/rotation_utils.py` uses `Rz(yaw) * Ry(pitch) * Rx(roll)`. `rotate` is incremental yaw (`deg`); `orient` is target `[roll, pitch, yaw]` (`deg`). |
| **Images & depth** | Annotated with camera (`wrist` / `base`), raw dimensions `(width, height)`, calibration version, and `observationId`. Pixel indices are `px` in `[0, width - 1]` and `[0, height - 1]`. Camera depth (`cm`), `BASE` surface height `surfaceZCm` (`cm`), and fingertip clearance (`cm`) are distinct quantities. |
| **Force** | Units in **N**. Specify frame (`BASE` force vector vs scalar magnitude vs projection opposing commanded motion direction). |
| **Time & speed** | Never subtract across clock domains: wall clock (`ms` / ISO), monotonic clock (`captureMonoMs`, `startedMonoMs`, `completedMonoMs` in `ms`), simulation time (`simTimeSec` in `s`), and physics steps (`physicsStep` integer). `speedScale` is dimensionless `[0.05, 1.0]`, distinct from physical velocity (`cm/s`). |

Display rounding (e.g., `toFixed(2)` in `SENSOR_PACKET`) never participates in L0 safety or convergence decisions.

## 3. Wire Protocol Contracts

- Cross-end envelopes (`reset`, `goal_ack`, `opcode_ack`, `telemetry`, `receipt`, `reflex_event`, `preempt_ack`, `recovery_ack`, `snapshot`, `evaluate`, `pong`) are correlated by `episodeId`, `epoch`, `goalId`, `id`, and `observationId`.
- Verification suites:
  - TypeScript: [tests/phase2-wire-contract.test.ts](../tests/phase2-wire-contract.test.ts), [tests/p2-contracts.test.ts](../tests/p2-contracts.test.ts)
  - Python: [pc_server/tests/test_wire_contract.py](../pc_server/tests/test_wire_contract.py), [pc_server/tests/test_p2_contracts_and_boundaries.py](../pc_server/tests/test_p2_contracts_and_boundaries.py)
