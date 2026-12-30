# RUA Dashboard (`dashboard/`)

Read-only observability console for RUA robot experiments (`runs/`).

## Responsibilities
- **Process isolation**: Runs as a standalone server (`npm start -- dashboard`) or as an isolated child process spawned by `npm start -- rua --ui`. Never runs inside the robot Agent's event loop, and never blocks or crashes robot execution if the port is busy or the console exits.
- **Read-only boundary**: `dashboard/server/` imports no runtime, transport, brain, or cerebellum executors. It exposes only `GET` routes and has no write, control, or delete endpoints.
- **Incremental indexing (`server/run-index.ts`)**:
  - Async, bounded-concurrency (`concurrency=8`) summary index over `runs/`.
  - Stat-based caching (`ino`, `size`, `mtimeMs`): unchanged historical traces are never re-parsed on repeated `/api/runs` requests.
  - Byte-offset incremental reader for active traces, holding back incomplete trailing lines and splitting strictly on `0x0a` (`\n`) boundaries so multi-byte UTF-8 characters split across chunks are preserved losslessly.
  - Rebuilds cleanly on truncation (`size < offset`) or file replacement (`ino` change) and evicts deleted runs.
  - Bounded LRU cache (`maxDetailCache=12`) for full `RunDetail` payloads; frame JPEGs are loaded on demand.
- **Live notifications (`server/server.ts`)**: Watches `runs/` with debounced coalescing and fallback resync, pushing lightweight `runs_changed` SSE notifications on `/api/events` (and `/api/live`) with slow-client backpressure protection.

## Endpoints
- `GET /` — RUA dashboard web UI (`dashboard/web/index.html`)
- `GET /favicon.svg` — RUA icon
- `GET /api/runs` — Robot-only `RunSummary[]`
- `GET /api/runs/:id` — Full `RunDetail` for a robot run
- `GET /api/runs/:id/frames/:n` — On-demand JPEG frame for a robot run
- `GET /api/events` (alias `/api/live`) — Coalesced SSE `runs_changed` notifications

## Commands & Verification
```sh
npm start -- dashboard --port 3456
npm start -- rua --mock --ui --task PickCube-v1 "Pick up the cube"
node --import tsx --test tests/dashboard.test.ts tests/dashboard-isolation.test.ts
```

## EmbodiedBench

Start the console in the repository root and leave it running during a single episode or a batch.

```sh
npm start -- dashboard --port 3456
```

In another terminal, use the existing EB commands, for example `npm start -- eb --task base:0 --group E`. A single run can also launch its own temporary console with `--ui`.

Select **EmbodiedBench** to see `eb`, `eb-c`, `eb-d` and `eb-e` traces. Click a camera frame, action marker or event to inspect the corresponding point in the run. **Follow live** advances to the newest frame and picks up newer running EB episodes. Seeking back or starting playback suspends following.

The action lane uses recorded receipts. A completed action can belong to a failed episode. Model outputs may include multiple proposed commands. Only a matching sent-action audit entry supplies exact parameters in a receipt. Frame numbers count saved images, which can skip identical observations. Batch traces close on `robot_outcome` even when there is no CLI summary.
