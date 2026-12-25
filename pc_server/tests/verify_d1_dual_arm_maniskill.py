"""WinPC ManiSkill3 D1 verification: TwoRobotStackCube-v1 single-clock joint stepping and arm isolation."""

from __future__ import annotations

import math

from pc_server.backend.dual_arm import DualArmManiSkillBackend
from pc_server.dual_arm_executor import DualArmWorldExecutor


def main() -> int:
    backend = DualArmManiSkillBackend(
        task="TwoRobotStackCube-v1",
        sim_backend="cpu",
        render_backend="cpu",
        max_episode_steps=200,
    )
    try:
        ex = DualArmWorldExecutor(backend)
        reset_info = ex.reset(seed=0)
        ep = reset_info["episodeId"]
        print("D1_ARMS:", reset_info["arms"], flush=True)
        ex.sync_goal(arm_id="left", request_id="gl1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_L1")
        ex.sync_goal(arm_id="right", request_id="gr1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_R1")

        # 1) Move left arm only (+6cm in base X -> +Y world); right arm must remain stationary (< 0.1 cm drift)
        l0 = backend.get_arm_telemetry("left").tcp_world_cm
        r0 = backend.get_arm_telemetry("right").tcp_world_cm
        rec_l = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [6.0, 0.0, 0.0]})
        assert rec_l["status"] == "COMPLETED", f"left move failed: {rec_l}"
        l1 = backend.get_arm_telemetry("left").tcp_world_cm
        r1 = backend.get_arm_telemetry("right").tcp_world_cm
        left_moved = math.dist(l0, l1)
        right_drift = math.dist(r0, r1)
        print(f"D1_LEFT_MOVE: left_moved={left_moved:.2f}cm right_drift={right_drift:.4f}cm steps={backend.env_step_count}", flush=True)
        assert left_moved > 2.0, f"left arm barely moved: {left_moved}"
        assert right_drift < 0.1, f"right arm drifted while left moved: {right_drift}"
        assert backend.env_step_count == backend.clock.control_steps

        # 2) Move right arm only (+6cm in base X -> -Y world); left arm must remain stationary (< 0.1 cm drift)
        rec_r = ex.submit_opcode({"episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "id": 1, "op": "move_delta", "args": [6.0, 0.0, 0.0]})
        assert rec_r["status"] == "COMPLETED", f"right move failed: {rec_r}"
        l2 = backend.get_arm_telemetry("left").tcp_world_cm
        r2 = backend.get_arm_telemetry("right").tcp_world_cm
        right_moved = math.dist(r1, r2)
        left_drift = math.dist(l1, l2)
        print(f"D1_RIGHT_MOVE: right_moved={right_moved:.2f}cm left_drift={left_drift:.4f}cm steps={backend.env_step_count}", flush=True)
        assert right_moved > 2.0, f"right arm barely moved: {right_moved}"
        assert left_drift < 0.1, f"left arm drifted while right moved: {left_drift}"
        assert backend.env_step_count == backend.clock.control_steps

        # 3) Verify per-arm 2-tile (512x256) vs Brain-delegated 3-tile (768x256 with BASE DEPTH Z) mosaic JPEGs
        import base64
        from io import BytesIO
        from PIL import Image

        ex.sync_goal(arm_id="left", request_id="gl2", episode_id=ep, epoch=2, goal_seq=2, goal_id="G_L2", constraints={"includeBaseDepth": True})
        ex.sync_goal(arm_id="right", request_id="gr2", episode_id=ep, epoch=2, goal_seq=2, goal_id="G_R2", constraints={"includeBaseDepth": False})
        snap = ex.capture_world_snapshot(include_images=True)
        left_img = Image.open(BytesIO(base64.b64decode(snap["arms"]["left"]["mosaicJpegB64"])))
        right_img = Image.open(BytesIO(base64.b64decode(snap["arms"]["right"]["mosaicJpegB64"])))
        brain_img = Image.open(BytesIO(base64.b64decode(snap["brainTriViewJpegB64"])))
        print(f"D1_MOSAICS: left(depth=True)={left_img.size} right(depth=False)={right_img.size} brain={brain_img.size}", flush=True)
        assert left_img.size == (768, 304), f"Expected 3-tile+HUD (768, 304) for left with depth, got {left_img.size}"
        assert right_img.size == (512, 304), f"Expected 2-tile+HUD (512, 304) for right without depth, got {right_img.size}"
        assert brain_img.size == (1024, 256), f"Expected 4-tile (1024, 256) for brain triview+depth, got {brain_img.size}"

        print("D1_MANISKILL_PASS", flush=True)
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
