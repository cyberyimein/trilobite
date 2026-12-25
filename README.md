# robotuse (RUA)

Dual-layer robot manipulation agent (L2 Brain high-level planner + L1 Cerebellum streaming visuomotor controller + L0 local reflex & safety layer on WinPC / ManiSkill3).

## Quick Start (Offline Mock)

Requires Node.js 22+ (and Python 3 for `pc_server/`). Offline `--mock` mode needs no API key or Windows PC.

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

# Launch the RUA telemetry console (http://127.0.0.1:3456)
npm start -- dashboard --port 3456
```

## Connecting to WinPC (ManiSkill3)

Copy `.env.example` to `.env`, set `LLM_API_KEY`, `MANISKILL_URL`, and optional `RUA_SERVER_TOKEN` / `BRAIN_MODEL` / `CEREBELLUM_MODEL`.

```sh
npm start -- rua --ui --task PickCube-v1 "Pick up the red cube."
```

## Architecture & Documentation

- [docs/RUA_DESIGN.md](docs/RUA_DESIGN.md) — System design & safety contract
- [docs/RUA_REFACTOR_PLAN.md](docs/RUA_REFACTOR_PLAN.md) — Role split, body switches, and verification plan
- [contracts/README.md](contracts/README.md) — Cross-end parameters, units, coordinates, and wire protocol
- [contracts/body.json](contracts/body.json) — Static shared optional body capability switches
- [fixtures/rua/context/](fixtures/rua/context/) — Frozen Brain & Cerebellum model input fixtures
