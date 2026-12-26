"""WinPC ManiSkill3 D1 verification on the real ManiSkillBackend + ActionExecutor + server mosaic HUD."""

from __future__ import annotations

import base64
from io import BytesIO
import math

from PIL import Image

from pc_server.action_executor import ActionExecutor
from pc_server.backend.maniskill import ManiSkillBackend
from pc_server.server import build_telemetry_message


def main() -> int:
    backend = ManiSkillBackend(
        task="TwoRobotStackCube-v1",
        sim_backend="cpu",
        render_backend="cpu",
        max_episode_steps=200,
    )
    try:
        ex = ActionExecutor(backend)
        reset_info = ex.reset(seed=0)
        ep = reset_info["episodeId"]
        ex.heartbeat()
        assert backend.is_dual_arm, "Expected TwoRobotStackCube-v1 to be detected as dual-arm"
        print("D1_ARMS:", {aid: d.agent_uid for aid, d in backend.arm_descriptors.items()}, flush=True)

        # 1) Move left arm via real MotionController + ReflexEngine; right arm must remain stationary
        ack_l = ex.sync_goal("gl1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "includeBaseDepth": True}, arm_id="left")
        assert ack_l.get("armId") == "left"
        obs_l = ex.capture_observation()
        tel_l = build_telemetry_message(ex, obs_l)
        left_img = Image.open(BytesIO(base64.b64decode(tel_l["mosaicJpegB64"])))
        l0 = tuple(obs_l["_snapshotArms"]["left"]["tcpWorldCm"])
        r0 = tuple(obs_l["_snapshotArms"]["right"]["tcpWorldCm"])
        rec_l = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, 5.0, 0.0],
        })
        assert rec_l["status"] == "COMPLETED", f"left move failed: {rec_l}"
        arms1 = backend.get_arms_summary()
        l1 = tuple(arms1["left"]["tcpWorldCm"])
        r1 = tuple(arms1["right"]["tcpWorldCm"])
        left_moved = math.dist(l0, l1)
        right_drift = math.dist(r0, r1)
        print(f"D1_LEFT_MOVE: left_moved={left_moved:.2f}cm right_drift={right_drift:.4f}cm steps={backend.env_step_count}", flush=True)
        assert left_moved > 3.5, f"left arm barely moved: {left_moved}"
        assert right_drift < 0.15, f"right arm drifted while left moved: {right_drift}"
        assert backend.env_step_count == backend.clock.control_steps

        # 2) Switch to right arm (includeBaseDepth=False -> 2-tile + HUD 512x304) and move; left must stay steady
        ack_r = ex.sync_goal("gr1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0, "includeBaseDepth": False}, arm_id="right")
        assert ack_r.get("armId") == "right"
        obs_r = ex.capture_observation()
        tel_r = build_telemetry_message(ex, obs_r)
        right_img = Image.open(BytesIO(base64.b64decode(tel_r["mosaicJpegB64"])))
        rec_r = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b2", "id": 2,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, -5.0, 0.0],
        })
        assert rec_r["status"] == "COMPLETED", f"right move failed: {rec_r}"
        arms2 = backend.get_arms_summary()
        l2 = tuple(arms2["left"]["tcpWorldCm"])
        r2 = tuple(arms2["right"]["tcpWorldCm"])
        right_moved = math.dist(r1, r2)
        left_drift = math.dist(l1, l2)
        print(f"D1_RIGHT_MOVE: right_moved={right_moved:.2f}cm left_drift={left_drift:.4f}cm steps={backend.env_step_count}", flush=True)
        print(f"D1_HUD_MOSAICS: left(depth=True)={left_img.size} right(depth=False)={right_img.size}", flush=True)
        assert right_moved > 3.5, f"right arm barely moved: {right_moved}"
        assert left_drift < 0.15, f"left arm drifted while right moved: {left_drift}"
        assert left_img.size == (768, 304), f"Expected 3-tile+HUD (768, 304), got {left_img.size}"
        assert right_img.size == (512, 304), f"Expected 2-tile+HUD (512, 304), got {right_img.size}"
        assert backend.env_step_count == backend.clock.control_steps

        print("D1_BACKBONE_MANISKILL_PASS", flush=True)
        return 0
    finally:
        backend.env.close()


if __name__ == "__main__":
    raise SystemExit(main())
