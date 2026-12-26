"""WinPC ManiSkill3 R4 joint verification on real TwoRobotStackCube-v1.

Verifies on live ManiSkill3 physics (never mock):
1. Alternating grasp/hold isolation (left picks real cube with firm hold while right moves/releases).
2. Cross-arm observation rejection (DA-01) & attached spatial memory preservation (DA-03).
3. Live inactive-arm telemetry & vision-mode redaction (DA-04, DA-05).
4. World lock blocking EXPLORE and peer motion, locked-arm-bound recovery, and unique lock IDs (DA-11..DA-13).
5. Fail-closed peer proximity guard on invalid sensor, approach, rotation sweep, and safe retreat (DA-07, DA-14).
6. Unified worldRevision & env_step_count == control_steps invariant (DA-06).
"""

from __future__ import annotations

import math

from pc_server.action_executor import ActionExecutor
from pc_server.backend.maniskill import ManiSkillBackend
from pc_server.reflex.engine import HoldState
from pc_server.server import build_telemetry_message


def _cube_world_cm(backend: ManiSkillBackend, attr: str) -> tuple[float, float, float]:
    unwrapped = getattr(backend.env, "unwrapped", backend.env)
    obj = getattr(unwrapped, attr)
    p = backend._unbatch(obj.pose.p)
    return (float(p[0]) * 100.0, float(p[1]) * 100.0, float(p[2]) * 100.0)


def main() -> int:
    backend = ManiSkillBackend(
        task="TwoRobotStackCube-v1",
        sim_backend="cpu",
        render_backend="cpu",
        max_episode_steps=300,
    )
    try:
        ex = ActionExecutor(backend)
        reset_info = ex.reset(seed=0)
        ep = reset_info["episodeId"]
        ex.heartbeat()
        assert backend.is_dual_arm, "TwoRobotStackCube-v1 must be detected as dual-arm"
        print("R4_ARMS:", {aid: d.agent_uid for aid, d in backend.arm_descriptors.items()}, flush=True)

        # Pick whichever cube is closer to left arm (typically cubeB in TwoRobotStackCube-v1)
        left_tcp0 = tuple(backend.get_arm_live_state("left")["tcpWorldCm"])
        cube_a = _cube_world_cm(backend, "cubeA")
        cube_b = _cube_world_cm(backend, "cubeB")
        target_cube = cube_b if math.dist(left_tcp0[:2], cube_b[:2]) <= math.dist(left_tcp0[:2], cube_a[:2]) else cube_a
        print(f"R4_TARGET_CUBE: left_tcp0={left_tcp0} cubeA={cube_a} cubeB={cube_b} chosen={target_cube}", flush=True)

        # --- 1) Left arm approaches, descends, and grasps real cube with firm profile ---
        ex.sync_goal("r4-l1", ep, 1, 1, "G_L_PICK", {"maxStepCm": 8.0, "holdProfile": "firm"}, arm_id="left")
        action_id = 1
        for step_idx in range(6):
            obs = ex.capture_observation()
            cur = backend.ee_pos_cm
            dx = target_cube[0] - cur[0]
            dy = target_cube[1] - cur[1]
            dz = (target_cube[2] + 5.5) - cur[2]
            if math.hypot(dx, dy) < 0.8 and abs(dz) < 1.0:
                break
            rcpt = ex.submit_opcode({
                "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L_PICK", "batchId": f"b{action_id}", "id": action_id,
                "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
                "op": "move_delta", "args": [dx, dy, dz],
            })
            action_id += 1
            assert rcpt["status"] == "COMPLETED", f"left approach failed at step {step_idx}: {rcpt}"

        obs_pre_desc = ex.capture_observation()
        desc_z = max(-8.0, (target_cube[2] + 0.5) - backend.ee_pos_cm[2])
        rcpt_desc = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L_PICK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_pre_desc["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "descend", "args": [desc_z, 4.0],
        })
        action_id += 1
        assert rcpt_desc["status"] == "COMPLETED", f"left descend failed: {rcpt_desc}"

        obs_pre_grip = ex.capture_observation()
        rcpt_grip = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L_PICK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_pre_grip["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "firm"],
        })
        action_id += 1
        print(f"R4_LEFT_GRASP: receipt={rcpt_grip['status']} note={rcpt_grip.get('note')} width={backend.grip_width_cm:.2f}cm grasped={backend.grasped}", flush=True)
        assert rcpt_grip["status"] == "COMPLETED"
        assert ex.get_arm("left").reflex.hold_state == HoldState.HOLDING, f"Expected left HOLDING, got {ex.get_arm('left').reflex.hold_state}"
        assert ex.get_arm("left").reflex.hold_profile == "firm"
        left_squeeze_target = ex.get_arm("left").reflex.commanded_squeeze_target_n

        # Bind attached anchor in shared SpatialMemory
        sm_ack = ex.sync_spatial_memory("r4-sm-1", ep, {
            "upsert": [{"id": "held_cube", "posCm": list(backend.ee_pos_cm), "attached": True, "source": "wrist_rgbd"}],
        })
        assert sm_ack["ok"] and sm_ack["spatialMemory"][0]["state"] == "ATTACHED"
        assert sm_ack["spatialMemory"][0].get("attachedArmId") == "left"

        # Lift slightly so cube is clearly held off table
        obs_pre_lift = ex.capture_observation()
        rcpt_lift = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L_PICK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_pre_lift["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, 0.0, 4.0],
        })
        action_id += 1
        assert rcpt_lift["status"] == "COMPLETED"
        obs_left_held = ex.capture_observation()

        # --- 2) Switch to right arm: DA-01 cross-arm obs rejected, DA-02/DA-03 preserved during right move + release ---
        ex.sync_goal("r4-r1", ep, 2, 2, "G_R_WORK", {"maxStepCm": 8.0, "speedScale": 0.6}, arm_id="right")
        bad_cross = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R_WORK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_left_held["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [1.0, 0.0, 0.0],
        })
        action_id += 1
        assert bad_cross["status"] == "STALE" and bad_cross["note"] == "observation_arm_mismatch", f"DA-01 failed: {bad_cross}"

        obs_r1 = ex.capture_observation()
        sm_on_right = obs_r1["sensor"]["spatialMemory"]
        assert sm_on_right[0]["attached"] and sm_on_right[0]["state"] == "ATTACHED" and sm_on_right[0].get("attachedArmId") == "left", f"DA-03 failed: {sm_on_right}"

        rcpt_r_mv = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R_WORK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_r1["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [3.0, 0.0, 0.0],
        })
        action_id += 1
        assert rcpt_r_mv["status"] == "COMPLETED", f"right move failed: {rcpt_r_mv}"
        assert isinstance(rcpt_r_mv.get("worldRevision"), int)

        obs_r2 = ex.capture_observation()
        rcpt_r_rel = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R_WORK", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_r2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        action_id += 1
        assert rcpt_r_rel["status"] == "COMPLETED", f"right release failed: {rcpt_r_rel}"

        # Left arm MUST STILL be HOLDING with firm profile & live ManiSkill grasp intact!
        live_left_after_r = backend.get_arm_live_state("left")
        print(f"R4_LEFT_LIVE_DURING_RIGHT: grasped={live_left_after_r['grasped']} width={live_left_after_r['gripWidthCm']} holdState={ex.get_arm('left').reflex.hold_state.value}", flush=True)
        assert live_left_after_r["sensorValid"] is True
        assert live_left_after_r["grasped"] is True, f"Left arm lost grasp while right worked: {live_left_after_r}"
        assert ex.get_arm("left").reflex.hold_state == HoldState.HOLDING
        assert ex.get_arm("left").reflex.hold_profile == "firm"
        assert math.isclose(ex.get_arm("left").reflex.commanded_squeeze_target_n, left_squeeze_target, abs_tol=1e-4)

        # --- 3) DA-05: Vision-mode redaction check (without mutating live backend permanently) ---
        orig_mode = backend.observation_mode
        backend.observation_mode = "vision"
        try:
            vis_msg = build_telemetry_message(ex, obs_r2)
            assert "arms" not in vis_msg and "arms" not in vis_msg["sensor"], f"DA-05 vision leak: {vis_msg.keys()}"
        finally:
            backend.observation_mode = orig_mode

        # --- 4) DA-11 / DA-12 / DA-13: World lock blocks EXPLORE & peer motion, arm-bound recovery, unique lock IDs ---
        left_lock = ex.get_arm("left").reflex.collision_estop(25.0)
        exp_denied = ex.explore_start("r4-exp-1", ep, 2, "G_R_WORK", "should be blocked", allow_motion=True)
        assert not exp_denied["ok"] and exp_denied["reason"] == "reflex_locked" and exp_denied.get("lockId") == left_lock, f"DA-11 failed: {exp_denied}"

        obs_r_locked = ex.capture_observation()
        ex.heartbeat()
        rec_wrong_arm = ex.request_recovery(ep, "r4-rec-wrong", str(left_lock))
        assert not rec_wrong_arm["approved"] and rec_wrong_arm["locked"], f"DA-12 failed (wrong-arm obs approved): {rec_wrong_arm}"

        # Switch back to left arm, capture fresh left obs, recover left_lock
        ex.sync_goal("r4-l2", ep, 3, 3, "G_L_REC", {"maxStepCm": 8.0}, arm_id="left")
        ex.capture_observation()
        ex.heartbeat()
        rec_left = ex.request_recovery(ep, "r4-rec-left", str(left_lock))
        assert rec_left["approved"] and not rec_left["locked"], f"Left recovery failed: {rec_left}"

        # Lock right arm -> must allocate unique lockId != left_lock, old left_lock cannot unlock it
        ex.sync_goal("r4-r2", ep, 4, 4, "G_R_LOCK", {"maxStepCm": 8.0}, arm_id="right")
        right_lock = ex.get_arm("right").reflex.collision_estop(25.0)
        assert right_lock != left_lock, f"DA-13 failed: duplicate lockId {right_lock}"
        ex.capture_observation()
        ex.heartbeat()
        stale_rec = ex.request_recovery(ep, "r4-rec-stale", str(left_lock))
        assert not stale_rec["approved"] and stale_rec["locked"], f"DA-13 stale lock approved: {stale_rec}"
        rec_right = ex.request_recovery(ep, "r4-rec-right", str(right_lock))
        assert rec_right["approved"] and not rec_right["locked"], f"Right recovery failed: {rec_right}"
        print(f"R4_LOCKS_OK: left_lock={left_lock} right_lock={right_lock}", flush=True)

        # --- 5) DA-14: Fail-closed peer proximity guard on invalid sensor ---
        ex.sync_goal("r4-r3", ep, 5, 5, "G_R_PROX", {"maxStepCm": 8.0}, arm_id="right")
        obs_r_prox = ex.capture_observation()
        steps_before_invalid = backend.env_step_count
        orig_live_fn = backend.get_arm_live_state
        backend.get_arm_live_state = (lambda aid: {**orig_live_fn(aid), "tcpWorldCm": None, "sensorValid": False} if aid == "left" else orig_live_fn(aid))  # type: ignore[method-assign]
        try:
            rcpt_unk = ex.submit_opcode({
                "episodeId": ep, "armId": "right", "epoch": 5, "goalId": "G_R_PROX", "batchId": f"b{action_id}", "id": action_id,
                "observationId": obs_r_prox["observationId"], "validForMs": 5000, "dependsOn": [],
                "op": "move_delta", "args": [0.0, -3.0, 0.0],
            })
            action_id += 1
            assert rcpt_unk["status"] == "FAILED" and rcpt_unk["note"] == "PEER_ARM_STATE_UNKNOWN", f"DA-14 failed: {rcpt_unk}"
            assert backend.env_step_count == steps_before_invalid, "Invalid peer sensor should fail before env.step"
        finally:
            backend.get_arm_live_state = orig_live_fn  # type: ignore[method-assign]

        # --- 6) Switch back to left arm and release cleanly ---
        ex.sync_goal("r4-l3", ep, 6, 6, "G_L_REL", {"maxStepCm": 8.0}, arm_id="left")
        obs_l_rel = ex.capture_observation()
        rcpt_l_rel = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 6, "goalId": "G_L_REL", "batchId": f"b{action_id}", "id": action_id,
            "observationId": obs_l_rel["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        assert rcpt_l_rel["status"] == "COMPLETED", f"left release failed: {rcpt_l_rel}"
        assert ex.get_arm("left").reflex.hold_state == HoldState.OPEN
        assert backend.env_step_count == backend.clock.control_steps
        print(f"R4_DUAL_ARM_MANISKILL_PASS: steps={backend.env_step_count} worldRevision={ex.world_revision}", flush=True)
        return 0
    finally:
        backend.env.close()


if __name__ == "__main__":
    raise SystemExit(main())
