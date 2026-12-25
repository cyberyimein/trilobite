"""Dedicated FastAPI HTTP server for Dual-Arm ManiSkill3 (TwoRobotStackCube-v1 / TwoRobotPickCube-v1).

Keeps single-arm pc_server/server.py 100% untouched while exposing:
  GET  /health
  POST /reset
  POST /sync_goal
  POST /opcode
  GET  /snapshot
  POST /evaluate
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from .backend.dual_arm import DualArmManiSkillBackend, DualArmMockBackend
from .dual_arm_executor import DualArmWorldExecutor


def create_dual_arm_app(executor: DualArmWorldExecutor) -> Any:
    from fastapi import FastAPI

    app = FastAPI(title="RUA Dual-Arm ManiSkill3 Server")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "healthy": True,
            "mode": "dual_arm",
            "backend": executor.backend.backend_name,
            "task": executor.backend.task,
            "arms": list(executor.backend.arm_ids),
            "worldRevision": executor.world_revision,
            "worldLocked": executor.world_locked,
            "clock": executor.backend.clock.snapshot(),
        }

    @app.post("/reset")
    async def reset(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        seed = body.get("seed")
        episode_id = body.get("episodeId")
        res = await asyncio.to_thread(executor.reset, episode_id, seed)
        res["snapshot"] = await asyncio.to_thread(lambda: executor.capture_world_snapshot(include_images=True))
        return res

    @app.post("/sync_goal")
    async def sync_goal(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(
            executor.sync_goal,
            arm_id=str(payload.get("armId") or ""),
            request_id=str(payload.get("requestId") or "req"),
            episode_id=str(payload.get("episodeId") or ""),
            epoch=int(payload.get("epoch", 0)),
            goal_seq=int(payload.get("goalSeq", 0)),
            goal_id=str(payload.get("goalId") or ""),
            constraints=payload.get("constraints"),
        )

    @app.post("/opcode")
    async def opcode(payload: dict[str, Any]) -> dict[str, Any]:
        body = dict(payload)
        body.setdefault("includeImages", True)
        return await asyncio.to_thread(executor.submit_opcode, body)

    @app.get("/snapshot")
    async def snapshot(include_images: bool = True) -> dict[str, Any]:
        return await asyncio.to_thread(lambda: executor.capture_world_snapshot(include_images=include_images))

    @app.post("/evaluate")
    async def evaluate() -> dict[str, Any]:
        return await asyncio.to_thread(executor.evaluate)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA Dual-Arm ManiSkill3 HTTP server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--task", default="TwoRobotStackCube-v1")
    parser.add_argument("--max-control-steps", type=int, default=400)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument("--render-backend", default="cpu")
    args = parser.parse_args()

    if args.mock:
        backend: DualArmMockBackend | DualArmManiSkillBackend = DualArmMockBackend(task=args.task)
    else:
        backend = DualArmManiSkillBackend(
            task=args.task,
            sim_backend=args.sim_backend,
            render_backend=args.render_backend,
            max_episode_steps=args.max_control_steps,
        )
    executor = DualArmWorldExecutor(backend)
    app = create_dual_arm_app(executor)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
