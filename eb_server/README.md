# EmbodiedBench Adapter Server (`eb_server/`)

Standalone, turn-based HTTP service wrapping upstream `EmbodiedBench` (`EBManEnv`, commit `9be4e980`) for RUA's second-embodiment study (`research/rua-embodiment`).

Completely isolated from `pc_server/` (ManiSkill3).

## 1. Endpoints

| Method & Path | Purpose | Privacy Boundary |
|---|---|---|
| `GET /health` | Server health, backend kind, active episode metadata, loaded eval sets | No ground-truth scores or hidden state |
| `POST /reset` | Load `(evalSet, episodeIndex, resolution, detectionBox)` and return initial public observation | Allowlist only (`frontRgbB64`, `avgObjCoord`, `instruction`, metadata) |
| `POST /step` | Validate & execute 1 official 7-DoF discrete action `[X, Y, Z, Roll, Pitch, Yaw, Gripper]` | Allowlist only + `actionSuccess`, `envFeedback`, `terminated`, `truncated` (NO `task_success`, NO `reward`, NO depth/mask/misc) |
| `POST /evaluate` | Evaluator-only endpoint returning `success`, `score`, `steps`, `terminationReason`, valid/invalid counts | Evaluator driver only — never fed to Brain/Cerebellum |
| `POST /close` | Clears current episode (`shutdown: false`, default) or shuts down the server (`shutdown: true`) | Reuses live `EBManEnv` across episodes by default |

## 2. Launching on WinPC WSL2

```bash
source ~/EmbodiedBench/activate_eb_man.sh
PYTHONPATH=/path/to/robotuse-eb python -m eb_server.server \
  --host 0.0.0.0 --port 8100 --backend real --eval-set base --resolution 500
```

Offline mock mode (runs on macOS or Linux with stdlib only):

```bash
python3 -m eb_server.server --host 127.0.0.1 --port 8100 --backend mock
```

## 3. Running Offline Contract Tests

```bash
python3 -m unittest discover -s eb_server/tests -v
```
