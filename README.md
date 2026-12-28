# Trilobite

**Tri-tier Limb Orchestration & Bodied Interaction Engine**

> Named after the three-lobed Paleozoic arthropod, **Trilobite** is a three-tier embodied control and orchestration architecture for Physical AI: **Brain** (strategic planning & general Agent layer) → **Cerebellum** (fast visuomotor limb driver) → **Hardware & Reflex Layer** (L0 spinal safety & force control).

## Core Premise

Trilobite is built around three assumptions about embodied AI systems:

1. **Hardware provides native low-level primitives**: robotic bodies natively handle grasping, tactile sensing, force control, and hard safety limits, so high-level models should not hand-compute joint torques.
2. **Direct body-driving models will keep getting faster and cheaper**: whether real-time actuation converges on JEPA, fast lightweight LLMs, or VLAs, models directly driving hardware will continue to drop in latency and cost.
3. **Strong general models naturally delegate motion downward and handle broader work upward**: once a capable model can direct physical control, it should abstract motion into structured goals for lower-tier models while freeing itself to handle general-purpose AI workflows through an Agent Harness and Skills.

**Target Vision**: A remote cloud-hosted Brain temporarily inhabits an inspection robot inside a mechanical station to reach a fault zone. The local Cerebellum and low-level controllers drive the body there; upon arrival, the same Brain attaches domain Skills and external context and shifts into a general-purpose maintenance Agent.

## Architecture

```mermaid
flowchart TD
    B[Brain — Event-Driven Planner & General Agent] --> CL[Left / Primary Cerebellum]
    B --> CR[Right Cerebellum — Dual-Arm]

    CL --> AL[ArmRuntime: Reflex / Motion / BodyMemory]
    CR --> AR[ArmRuntime: Reflex / Motion / BodyMemory]

    AL --> W[WorldRuntime: SpatialMemory / Safety Lock / Physical Clock]
    AR --> W
    W --> E[Hardware / ManiSkill3 Backend]
```

- **L0 Hardware & Reflex Layer (`pc_server/`)**: grasp force holding, omnidirectional compliant touch-stop (`CONTACT_STOP`), collision emergency-stop locks (`COLLISION_ESTOP`) with verifiable recovery, base-centered workspace geofencing, and dual-arm clearance guards. Per-limb state is isolated in `ArmRuntime` while `WorldRuntime` shares spatial memory, object ownership, and the unified physical clock.
- **L1 Cerebellum (`src/cerebellum/`)**: interfaces with each limb using independent contexts, converting Brain stage goals + live wrist/base RGB-D views and depth probes into atomic opcodes (`move_to`, `descend`, `grip`, `align_pixel`, etc.).
- **L2 Brain (`src/brain/`, `src/runtime/`)**: low-frequency, event-driven planner woken on task start, stage completion, timeouts, safety locks, or lookahead requests. Handles task decomposition, read-only kinematic motion preview (`PREVIEW_MOTION`), midline dual-arm handover planning, and lock recovery.

## ManiSkill3 Official Tabletop Results (Zero-Shot)

Evaluated with lightweight models (`deepseek/deepseek-v4.1-flash-1214`) for both Brain and Cerebellum using RGB-D vision + proprioceptive telemetry, with no task-specific fine-tuning (**11 / 15 passed**):

| Task | Mode | Seed | Result | Control Steps | Cost (USD) |
|---|---|---:|---|---:|---:|
| `TwoRobotPickCube-v1` | Dual-arm | 0 | **PASS** | 875 | $0.035 |
| `TwoRobotStackCube-v1` | Dual-arm | 0 | **PASS** | 1660 | $0.142 |
| `PickCube-v1` | Single-arm | 3407 | **PASS** | 281 | $0.010 |
| `PickSingleYCB-v1` | Single-arm | 3407 | **PASS** | 527 | $0.021 |
| `StackCube-v1` | Single-arm | 3407 | **PASS** | 248 | $0.028 |
| `PushCube-v1` | Single-arm | 3407 | **PASS** | 326 | $0.034 |
| `PullCube-v1` | Single-arm | 3407 | **PASS** | 360 | $0.016 |
| `PlaceSphere-v1` | Single-arm | 3407 | **PASS** | 226 | $0.026 |
| `LiftPegUpright-v1` | Single-arm | 3407 | **PASS** | 387 | $0.029 |
| `PokeCube-v1` | Single-arm | 3407 | **PASS** | 386 | $0.045 |
| `StackPyramid-v1` | Single-arm | 3407 | **PASS** | 623 | $0.032 |
| `RollBall-v1` | Single-arm | 3407 | FAIL | 292 | $0.107 |
| `PullCubeTool-v1` | Single-arm | 3407 | FAIL | 606 | $0.110 |
| `PegInsertionSide-v1` | Single-arm | 3407 | FAIL | 800 | $0.075 |
| `PlugCharger-v1` | Single-arm | 3407 | FAIL | 1200 | $0.141 |

*(Note: For tasks whose ManiSkill3 `goal_site` is hidden from sensor RGB-D cameras—`PickCube-v1`, `PickSingleYCB-v1`, `TwoRobotPickCube-v1`—the episode's 3D goal coordinates are provided in the user prompt, equivalent to ManiSkill3's native `obs['extra']['goal_pos']`.)*

## Quick Start (Offline Mock)

Requires Node.js 22+ and Python 3.10+. Offline `--mock` mode needs no API key or ManiSkill3 server.

```sh
npm install
npx tsc --noEmit
npm test
python3 -m unittest discover -s pc_server/tests -p 'test_*.py'
```

### CLI Commands

```sh
# Run an offline mock robot episode
npm start -- rua --mock --task PickCube-v1 "Pick up the cube and place it on the target."

# Run offline ablation benchmark
npm start -- rua-bench --mock --tasks PickCube-v1,StackCube-v1 --seeds 1,2,3

# Launch the read-only telemetry dashboard (http://127.0.0.1:3456)
npm start -- dashboard --port 3456
```

## Connecting to ManiSkill3

Copy `.env.example` to `.env`, set `LLM_API_KEY`, `MANISKILL_URL`, and optional `BRAIN_MODEL` / `CEREBELLUM_MODEL`.

Start `pc_server` on your ManiSkill3 machine:

```sh
# Single-arm tabletop
python -m pc_server.server --task StackCube-v1 --robot-uids panda_wristcam --host 127.0.0.1 --port 8000

# Dual-arm tabletop
python -m pc_server.server --task TwoRobotStackCube-v1 --robot-uids "" --max-control-steps 2000 --host 127.0.0.1 --port 8000
```

Then run Trilobite:

```sh
npm start -- rua --ui --task StackCube-v1 --seed 3407 "Pick up the red cube and stack it stably on top of the green cube, then release the gripper."
```

For resumable multi-task evaluation over SSH, see [scripts/run-maniskill3-bench.mjs](scripts/run-maniskill3-bench.mjs) (`npm run bench:ms3 -- --help`).

## Repository Map & Docs

- `src/brain/`, `src/cerebellum/`, `src/runtime/` — Brain planner, Cerebellum visuomotor controller, and scheduler
- `pc_server/` — Python L0 reflex engine, motion controller, `ArmRuntime`, spatial memory, and ManiSkill3 / Mock backends
- `dashboard/` — Standalone read-only Web UI for replaying RGB-D frames, heightmaps, and event traces
- `docs/RUA_DESIGN.md` — System design & safety contract
- `docs/RUA_UNIFIED_RUNTIME_REMEDIATION.md` — Unified single-arm / dual-arm runtime architecture notes
- `contracts/README.md` — Cross-end parameters, units, coordinates, and wire protocol

## License

MITNC-1.1 (`LicenseRef-MITNC-1.1`, MIT + No Claude / No Capture) — see [LICENSE](LICENSE).
