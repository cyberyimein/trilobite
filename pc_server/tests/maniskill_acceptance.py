"""LLM-free live ManiSkill3 physics acceptance suite for Rua PC server.

Run on a host with ManiSkill3 installed:
    python -m pc_server.tests.maniskill_acceptance
"""

from __future__ import annotations

import math
import sys
import traceback
from typing import Any, Callable

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import ManiSkillBackend


def _wrap_deg(angle: float) -> float:
    return ((float(angle) + 180.0) % 360.0) - 180.0


class AcceptanceHarness:
    def __init__(self, task: str = "StackCube-v1", max_episode_steps: int = 600) -> None:
        self.backend = ManiSkillBackend(
            task=task,
            sim_backend="cpu",
            render_backend="cpu",
            robot_uids="panda_wristcam",
            max_episode_steps=max_episode_steps,
        )
        self.executor = ActionExecutor(self.backend)
        self.episode_id = ""
        self.epoch = 0
        self.goal_seq = 0
        self.goal_id = ""
        self.action_id = 0

    def reset(self, seed: int = 0) -> dict[str, Any]:
        res = self.executor.reset(seed=seed)
        self.episode_id = str(res["episodeId"])
        self.epoch = 0
        self.goal_seq = 0
        self.goal_id = ""
        self.action_id = 0
        self.executor.heartbeat()
        return res

    def sync_goal(self, goal_id: str, constraints: dict[str, Any] | None = None) -> dict[str, Any]:
        self.epoch += 1
        self.goal_seq += 1
        self.goal_id = goal_id
        self.executor.heartbeat()
        ack = self.executor.sync_goal(
            f"req-{self.epoch}-{self.goal_seq}",
            self.episode_id,
            self.epoch,
            self.goal_seq,
            goal_id,
            constraints or {"maxStepCm": 8.0, "speedScale": 0.6, "holdProfile": "normal", "keepLevel": True},
        )
        assert ack.get("goalId") == goal_id and not ack.get("reason"), f"sync_goal rejected: {ack}"
        return ack

    def op(self, name: str, args: list[Any], *, expect_completed: bool = True) -> dict[str, Any]:
        self.action_id += 1
        self.executor.heartbeat()
        obs = self.executor.last_observation or self.executor.capture_observation()
        cmd = {
            "episodeId": self.episode_id,
            "epoch": self.epoch,
            "goalId": self.goal_id,
            "batchId": f"b-{self.action_id}",
            "id": self.action_id,
            "observationId": obs["observationId"],
            "validForMs": 5000,
            "dependsOn": [],
            "op": name,
            "args": args,
        }
        receipt = self.executor.submit_opcode(cmd)
        if expect_completed and receipt.get("status") != "COMPLETED":
            raise AssertionError(f"op {name} {args} failed: {receipt}")
        return receipt

    def close(self) -> None:
        self.backend.env.close()


def scenario_1_xyz_and_home() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s1", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": True})
        init_rpy = h.backend.ee_rpy_deg
        max_axis_err = 0.0
        for d in ([5, 0, 0], [-5, 0, 0], [0, 5, 0], [0, -5, 0], [0, 0, -5], [0, 0, 5]):
            p0 = h.backend.ee_pos_cm
            rcpt = h.op("move_delta", d)
            p1 = h.backend.ee_pos_cm
            err = math.dist([p1[i] - p0[i] for i in range(3)], d)
            max_axis_err = max(max_axis_err, err)
            assert err <= 1.0, f"move_delta {d} err={err:.2f}cm actual={[round(p1[i]-p0[i],2) for i in range(3)]} rcpt={rcpt}"
        h.op("home", [])
        home_err = math.dist(h.backend.ee_pos_cm, (0.0, 0.0, 20.0))
        rpy_err = max(abs(_wrap_deg(h.backend.ee_rpy_deg[i] - init_rpy[i])) for i in range(3))
        assert home_err <= 1.0, f"home pos err={home_err:.2f}cm pos={h.backend.ee_pos_cm}"
        assert rpy_err <= 3.5, f"home rpy err={rpy_err:.2f}deg rpy={h.backend.ee_rpy_deg} init={init_rpy}"
        return f"max_axis_err={max_axis_err:.2f}cm home_err={home_err:.2f}cm home_rpy_err={rpy_err:.2f}deg"
    finally:
        h.close()


def scenario_2_rotate_and_realign() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s2", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": True})
        init_rpy = h.backend.ee_rpy_deg
        max_rp_drift = 0.0
        for dyaw in (90.0, -90.0, -180.0):
            before_yaw = h.backend.ee_rpy_deg[2]
            h.op("rotate", [dyaw])
            after = h.backend.ee_rpy_deg
            yaw_err = abs(_wrap_deg(after[2] - (before_yaw + dyaw)))
            rp_drift = max(abs(_wrap_deg(after[0] - init_rpy[0])), abs(_wrap_deg(after[1] - init_rpy[1])))
            max_rp_drift = max(max_rp_drift, rp_drift)
            assert yaw_err <= 3.0, f"rotate {dyaw} yaw_err={yaw_err:.2f}deg"
            assert rp_drift <= 2.0, f"rotate {dyaw} Z-axis roll/pitch drift={rp_drift:.2f}deg"
        h.op("home", [])
        # Now align_pixel onto cubeB after rotation/home
        cB = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeB.pose.p[0]]
        for _ in range(2):
            obs = h.executor.last_observation
            uB, vB = obs["calibration"].project_base_point((cB[0], cB[1], cB[2] + 2.0))
            h.op("align_pixel", [uB, vB])
        align_err = math.hypot(h.backend.ee_pos_cm[0] - cB[0], h.backend.ee_pos_cm[1] - cB[1])
        assert align_err <= 0.8, f"post-rotate align_pixel err={align_err:.2f}cm"
        return f"90/-90/180 OK max_rp_drift={max_rp_drift:.2f}deg align_err={align_err:.2f}cm"
    finally:
        h.close()


def scenario_3_multi_height_depth_and_heightmap() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s3", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": True})
        cB = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeB.pose.p[0]]
        errs = []
        for target_z in (18.0, 11.0):
            dz = target_z - h.backend.ee_pos_cm[2]
            if abs(dz) > 0.5:
                h.op("move_delta", [0.0, 0.0, dz])
            obs = h.executor.last_observation
            uB, vB = obs["calibration"].project_base_point((cB[0], cB[1], cB[2] + 2.0))
            rcpt = h.op("measure_pixel", [uB, vB])
            m = rcpt["measurement"]
            pos_err = math.dist((m["xCm"], m["yCm"], m["surfaceZCm"]), (cB[0], cB[1], cB[2] + 2.0))
            errs.append(pos_err)
            assert pos_err <= 0.6, f"measure_pixel at z={target_z} err={pos_err:.2f}cm m={m}"
        # Align over cubeB, close empty, verify no self-occlusion in clearance or heightmap
        obs = h.executor.last_observation
        uB, vB = obs["calibration"].project_base_point((cB[0], cB[1], cB[2] + 2.0))
        h.op("align_pixel", [uB, vB])
        h.op("grip", ["hold", "normal"])
        obs_closed = h.executor.last_observation
        assert obs_closed["sensor"]["tcpClearanceCm"] is None, f"closed gripper leaked clr={obs_closed['sensor']['tcpClearanceCm']}"
        hm = obs_closed["sensor"]["localHeightmap"]
        assert hm is not None, "heightmap missing"
        center_z = hm["gridCm"][3][3]
        assert center_z is not None and 3.0 <= center_z <= 5.0, f"heightmap center polluted: {hm['gridCm'][3]}"
        return f"measure_errs={[round(e,2) for e in errs]}cm closed_clr=None hm_center={center_z}cm"
    finally:
        h.close()


def scenario_4_full_stack_cube_no_llm() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s4-grasp", {"maxStepCm": 8.0, "speedScale": 0.6, "holdProfile": "normal", "keepLevel": True})
        u = h.backend.env.unwrapped
        cA = [float(x) * 100.0 for x in u.cubeA.pose.p[0]]
        cB = [float(x) * 100.0 for x in u.cubeB.pose.p[0]]
        # Move directly above cubeA
        for _ in range(4):
            dx, dy = cA[0] - h.backend.ee_pos_cm[0], cA[1] - h.backend.ee_pos_cm[1]
            if math.hypot(dx, dy) < 0.35:
                break
            h.op("move_delta", [max(-7.0, min(7.0, dx)), max(-7.0, min(7.0, dy)), 0.0])
        # Descend to cubeA side-wall midpoint (z=2.0)
        for _ in range(5):
            dz = 2.0 - h.backend.ee_pos_cm[2]
            if abs(dz) < 0.4:
                break
            h.op("descend", [max(-6.0, dz)])
        # Grasp and lift
        grip_rcpt = h.op("grip", ["hold", "normal"])
        assert grip_rcpt.get("note") == "HOLDING", f"grasp failed: {grip_rcpt}"
        h.sync_goal("s4-transport", {"maxStepCm": 8.0, "speedScale": 0.5, "holdProfile": "normal", "keepLevel": True})
        h.op("move_delta", [0.0, 0.0, 8.0])
        assert h.backend.grasped, "lost cubeA during lift"
        obs_air = h.executor.last_observation
        assert obs_air["sensor"]["contactState"] == "FREE", f"false contact in air: {obs_air['sensor']['contactState']} force={h.backend.contact_force_n}"
        # Transport above cubeB
        for _ in range(5):
            dx, dy = cB[0] - h.backend.ee_pos_cm[0], cB[1] - h.backend.ee_pos_cm[1]
            if math.hypot(dx, dy) < 0.35:
                break
            h.op("move_delta", [max(-6.0, min(6.0, dx)), max(-6.0, min(6.0, dy)), 0.0])
        # Descend gently to stack height (cubeB top=4.0 + cubeA half=2.0 -> TCP z=6.1cm)
        for _ in range(4):
            dz = 6.1 - h.backend.ee_pos_cm[2]
            if abs(dz) < 0.4:
                break
            rcpt = h.op("descend", [max(-4.0, dz)], expect_completed=False)
            assert rcpt["status"] == "COMPLETED", f"place descend failed: {rcpt}"
            if rcpt.get("note") == "CONTACT_STOP":
                break
        h.op("grip", ["release"])
        if not h.backend.clock.sealed:
            h.op("move_delta", [0.0, 0.0, 6.0])
        ev = h.executor.evaluate()["result"]
        assert ev.get("success") is True, f"StackCube evaluate failed: {ev}"
        return f"StackCube PASSED! eval={ev} steps={h.backend.clock.control_steps}"
    finally:
        h.close()


def scenario_5_holding_rotate_and_move() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s5-grasp", {"maxStepCm": 8.0, "speedScale": 0.6, "holdProfile": "normal", "keepLevel": True})
        cA = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeA.pose.p[0]]
        for _ in range(4):
            dx, dy = cA[0] - h.backend.ee_pos_cm[0], cA[1] - h.backend.ee_pos_cm[1]
            if math.hypot(dx, dy) < 0.35:
                break
            h.op("move_delta", [max(-7.0, min(7.0, dx)), max(-7.0, min(7.0, dy)), 0.0])
        for _ in range(5):
            dz = 2.0 - h.backend.ee_pos_cm[2]
            if abs(dz) < 0.4:
                break
            h.op("descend", [max(-6.0, dz)])
        h.op("grip", ["hold", "normal"])
        h.op("move_delta", [0.0, 0.0, 8.0])
        # Rotate +45, move, rotate -45, move back while holding
        h.op("rotate", [45.0])
        assert h.backend.grasped, "dropped cube during rotate +45"
        h.op("move_delta", [4.0, 0.0, 0.0])
        h.op("rotate", [-45.0])
        assert h.backend.grasped, "dropped cube during rotate -45"
        h.op("move_delta", [-4.0, 0.0, 0.0])
        obs = h.executor.last_observation
        assert h.backend.grasped, "dropped cube during holding move"
        assert obs["sensor"]["contactState"] == "FREE", f"false contact after holding rotate: {obs['sensor']['contactState']} force={h.backend.contact_force_n}"
        return f"holding rotate/move OK force={h.backend.contact_force_n:.2f}N contact=FREE"
    finally:
        h.close()


def scenario_6_repeated_shuttle_drift() -> str:
    h = AcceptanceHarness("StackCube-v1", max_episode_steps=1200)
    try:
        h.reset(seed=0)
        h.sync_goal("s6", {"maxStepCm": 8.0, "speedScale": 0.7, "keepLevel": True})
        start_pos = h.backend.ee_pos_cm
        start_rpy = h.backend.ee_rpy_deg
        cycles = 15
        for _ in range(cycles):
            h.op("move_delta", [5.0, 0.0, 0.0])
            h.op("move_delta", [-5.0, 0.0, 0.0])
        drift = math.dist(h.backend.ee_pos_cm, start_pos)
        rpy_drift = max(abs(_wrap_deg(h.backend.ee_rpy_deg[i] - start_rpy[i])) for i in range(3))
        assert drift <= 1.2, f"shuttle cumulative drift={drift:.2f}cm"
        assert rpy_drift <= 2.5, f"shuttle rpy drift={rpy_drift:.2f}deg"
        return f"{cycles}x2 moves OK drift={drift:.2f}cm rpy_drift={rpy_drift:.2f}deg steps={h.backend.clock.control_steps}"
    finally:
        h.close()


def scenario_7_collision_backoff_and_recovery() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s7", {"maxStepCm": 8.0, "speedScale": 0.6, "forceStopN": 8.0, "keepLevel": True})
        # Drive straight down into tabletop via move_delta (bypasses descend touch-stop) to force COLLISION_ESTOP
        hit_estop = False
        for _ in range(6):
            rcpt = h.op("move_delta", [0.0, 0.0, -5.0], expect_completed=False)
            if rcpt.get("note") == "COLLISION_ESTOP":
                hit_estop = True
                break
        assert hit_estop and h.executor.reflex.locked, "failed to trigger COLLISION_ESTOP"
        lock_id = h.executor.reflex.lock_id
        # Verify motion is blocked while locked
        blocked = h.op("move_delta", [0.0, 0.0, 2.0], expect_completed=False)
        assert blocked["status"] == "FAILED" and blocked.get("note") == "reflex_locked", f"expected reflex_locked, got {blocked}"
        # Request recovery -> L0 backoff should relieve force and approve on first try
        h.executor.heartbeat()
        ack = h.executor.request_recovery(h.episode_id, "rec-s7", lock_id)
        assert ack.get("approved") is True, f"recovery denied: {ack} force={h.backend.contact_force_n}"
        h.sync_goal("s7-after", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": True})
        h.op("move_delta", [0.0, 0.0, 4.0])
        return f"COLLISION_ESTOP -> L0 backoff -> 1st-try recovery approved, lifted to z={h.backend.ee_pos_cm[2]:.2f}cm"
    finally:
        h.close()


def scenario_8_base_camera_measure_and_align() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s8-base", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": True})
        obs = h.executor.capture_observation()
        base_cal = obs.get("calibrations", {}).get("base")
        assert base_cal is not None, "base camera calibration missing in ManiSkill observation"
        cB = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeB.pose.p[0]]
        top_pt = (cB[0], cB[1], cB[2] + 2.0)
        u, v = base_cal.project_base_point(top_pt)
        rcpt_m = h.op("measure_pixel", ["base", u, v])
        meas = rcpt_m.get("measurement") or {}
        assert meas.get("camera") == "base", f"expected camera=base, got {meas}"
        meas_err = math.dist((meas["xCm"], meas["yCm"], meas["surfaceZCm"]), top_pt)
        assert meas_err <= 0.8, f"base camera measure_pixel err={meas_err:.2f}cm meas={meas} truth={top_pt}"
        # Align horizontally to cubeB using base camera (may need 2 clamped steps if > 8cm)
        for _ in range(3):
            obs = h.executor.capture_observation()
            u, v = obs["calibrations"]["base"].project_base_point(top_pt)
            h.op("align_pixel", ["base", u, v])
            if math.hypot(h.backend.ee_pos_cm[0] - cB[0], h.backend.ee_pos_cm[1] - cB[1]) <= 0.6:
                break
        xy_err = math.hypot(h.backend.ee_pos_cm[0] - cB[0], h.backend.ee_pos_cm[1] - cB[1])
        assert xy_err <= 0.8, f"base camera align_pixel xy_err={xy_err:.2f}cm"
        return f"base measure_err={meas_err:.2f}cm align_xy_err={xy_err:.2f}cm"
    finally:
        h.close()


def scenario_9_dynamic_spatial_memory_and_attached_fk() -> str:
    h = AcceptanceHarness("StackCube-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s9-smem", {"maxStepCm": 8.0, "speedScale": 0.6, "holdProfile": "normal", "keepLevel": True})
        # 1) Measure cubeB from base camera and commit it to shared spatial memory
        obs = h.executor.capture_observation()
        cB = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeB.pose.p[0]]
        u, v = obs["calibrations"]["base"].project_base_point((cB[0], cB[1], cB[2] + 2.0))
        meas = h.op("measure_pixel", ["base", u, v])["measurement"]
        ack = h.executor.sync_spatial_memory("s9-r1", h.episode_id, {
            "upsert": [{"id": "green_cube", "posCm": [meas["xCm"], meas["yCm"], meas["surfaceZCm"]], "source": "base_rgbd"}],
        })
        assert ack["ok"], f"sync_spatial_memory failed: {ack}"
        obs_check = h.executor.capture_observation()
        green_entry = next(e for e in obs_check["sensor"]["spatialMemory"] if e["id"] == "green_cube")
        assert green_entry["state"] == "VISIBLE", f"expected VISIBLE for real cubeB, got {green_entry}"

        # 2) Grasp cubeA, bind an attached tool keypoint (+6cm X in base frame at grasp), move & rotate +90 deg
        cA = [float(x) * 100.0 for x in h.backend.env.unwrapped.cubeA.pose.p[0]]
        for _ in range(4):
            dx, dy = cA[0] - h.backend.ee_pos_cm[0], cA[1] - h.backend.ee_pos_cm[1]
            if math.hypot(dx, dy) < 0.35:
                break
            h.op("move_delta", [max(-7.0, min(7.0, dx)), max(-7.0, min(7.0, dy)), 0.0])
        for _ in range(5):
            dz = 2.0 - h.backend.ee_pos_cm[2]
            if abs(dz) < 0.4:
                break
            h.op("descend", [max(-6.0, dz)])
        h.op("grip", ["hold", "normal"])
        h.op("move_delta", [0.0, 0.0, 8.0])
        tcp0 = h.backend.ee_pos_cm
        rpy0 = h.backend.ee_rpy_deg
        tip0 = [tcp0[0] + 6.0, tcp0[1], tcp0[2]]
        ack2 = h.executor.sync_spatial_memory("s9-r2", h.episode_id, {
            "upsert": [{"id": "tool_tip", "posCm": tip0, "attached": True, "source": "tracked_from_grasp"}],
        })
        assert ack2["ok"] and any(e["id"] == "tool_tip" and e["state"] == "ATTACHED" for e in ack2["spatialMemory"])
        h.op("rotate", [90.0])
        obs_rot = h.executor.last_observation
        tip_entry = next(e for e in obs_rot["sensor"]["spatialMemory"] if e["id"] == "tool_tip")
        assert tip_entry["state"] == "ATTACHED", f"expected ATTACHED after rotate, got {tip_entry}"
        # +90 deg yaw rotates base (+6, 0, 0) to approximately (0, +6, 0) relative to new TCP
        expected_rot = (h.backend.ee_pos_cm[0], h.backend.ee_pos_cm[1] + 6.0, h.backend.ee_pos_cm[2])
        fk_err = math.dist(tuple(tip_entry["posCm"]), expected_rot)
        assert fk_err <= 0.6, f"live FK err={fk_err:.2f}cm got={tip_entry['posCm']} expected={expected_rot} rpy0={rpy0} rpy1={h.backend.ee_rpy_deg}"

        # 3) Release -> attached keypoint automatically invalidates to DISTURBED
        h.op("grip", ["release"])
        obs_rel = h.executor.last_observation
        tip_rel = next(e for e in obs_rel["sensor"]["spatialMemory"] if e["id"] == "tool_tip")
        assert tip_rel["state"] == "DISTURBED" and not tip_rel["attached"], f"expected DISTURBED after release, got {tip_rel}"
        return f"green=VISIBLE fk_rot90_err={fk_err:.2f}cm release->DISTURBED"
    finally:
        h.close()


def scenario_10_explore_hd_dual_res_and_exclusive() -> str:
    h = AcceptanceHarness("PegInsertionSide-v1")
    try:
        h.reset(seed=0)
        h.sync_goal("s10-explore", {"maxStepCm": 8.0, "speedScale": 0.6})
        obs256 = h.executor.capture_observation()
        u256, v256 = obs256["calibrations"]["base"].project_base_point((0.0, 0.0, 0.0))
        m256 = h.executor.motion.deproject_pixel(u256, v256, obs256, current_tcp_cm=h.backend.ee_pos_cm, camera="base")

        start = h.executor.explore_start("s10-req", h.episode_id, 1, "s10-explore", "HD stationary check", allow_motion=False)
        assert start["ok"] and start["imageSize"] == 512, f"explore_start failed: {start}"
        # Normal opcode must be blocked during explore
        blocked = h.op("move_delta", [1.0, 0.0, 0.0], expect_completed=False)
        assert blocked["status"] == "FAILED" and blocked["note"] == "explore_session_active", f"expected explore_session_active, got {blocked}"
        obs512 = start["observation"]
        u512, v512 = obs512["calibrations"]["base"].project_base_point((0.0, 0.0, 0.0))
        act = h.executor.explore_action(start["sessionId"], h.episode_id, 1, 1, obs512["observationId"], "measure_pixel", ["base", u512, v512])
        assert act["status"] == "COMPLETED", f"HD measure failed: {act}"
        m512 = act["measurement"]
        res_err = math.dist((m256["xCm"], m256["yCm"], m256["surfaceZCm"]), (m512["xCm"], m512["yCm"], m512["surfaceZCm"]))
        assert res_err <= 0.5, f"256 vs 512 deproject err={res_err:.2f}cm"
        end = h.executor.explore_end(start["sessionId"], "s10-end", "done")
        assert end["ok"] and end["returnResult"] == "VERIFIED", f"explore_end failed: {end}"
        sum_ack = h.executor.explore_summary({"sessionId": start["sessionId"], "observations": [{"object": "table_origin", "measurementId": act["measurementId"]}]})
        assert sum_ack["ok"] and sum_ack["state"] == "NORMAL"
        return f"512x512 parity_err={res_err:.2f}cm exclusive_lock=OK"
    finally:
        h.close()


def scenario_11_explore_6dof_move_and_reverse_return() -> str:
    h = AcceptanceHarness("PegInsertionSide-v1", max_episode_steps=600)
    try:
        h.reset(seed=0)
        h.sync_goal("s11-explore", {"maxStepCm": 8.0, "speedScale": 0.6})
        start = h.executor.explore_start("s11-req", h.episode_id, 1, "s11-explore", "6DoF explore & reverse return", allow_motion=True)
        assert start["ok"], f"explore_start failed: {start}"
        sid = start["sessionId"]
        obs_id = start["startObservationId"]
        for aid, (op, args) in enumerate([
            ("move_delta", [5.0, -4.0, -3.0]),
            ("rotate", [50.0]),
            ("orient", [178.0, 20.0, 140.0]),
            ("move_delta", [-3.0, 5.0, 2.0]),
        ], 1):
            a = h.executor.explore_action(sid, h.episode_id, 1, aid, obs_id, op, args)
            assert a["status"] == "COMPLETED", f"explore_action {op} failed: {a}"
            obs_id = a["observationId"]
        end = h.executor.explore_end(sid, "s11-end", "evidence_collected")
        assert end["ok"] and end["returnResult"] == "VERIFIED", f"reverse return failed: {end}"
        m = end["returnMetrics"]
        sum_ack = h.executor.explore_summary({"sessionId": sid, "inferences": ["6DoF reverse return verified."]})
        assert sum_ack["ok"] and sum_ack["state"] == "NORMAL"
        return f"final_q_err={m['finalJointErrDeg']:.2f}deg pos_err={m['finalPosErrCm']:.2f}cm rot_err={m['finalRotErrDeg']:.2f}deg path_q_err={m['maxPathJointErrDeg']:.2f}deg"
    finally:
        h.close()


def main() -> int:
    scenarios: list[tuple[str, Callable[[], str]]] = [
        ("S1_xyz_and_home", scenario_1_xyz_and_home),
        ("S2_rotate_and_realign", scenario_2_rotate_and_realign),
        ("S3_multi_height_depth_and_heightmap", scenario_3_multi_height_depth_and_heightmap),
        ("S4_full_stack_cube_no_llm", scenario_4_full_stack_cube_no_llm),
        ("S5_holding_rotate_and_move", scenario_5_holding_rotate_and_move),
        ("S6_repeated_shuttle_drift", scenario_6_repeated_shuttle_drift),
        ("S7_collision_backoff_and_recovery", scenario_7_collision_backoff_and_recovery),
        ("S8_base_camera_measure_and_align", scenario_8_base_camera_measure_and_align),
        ("S9_dynamic_spatial_memory_and_attached_fk", scenario_9_dynamic_spatial_memory_and_attached_fk),
        ("S10_explore_hd_dual_res_and_exclusive", scenario_10_explore_hd_dual_res_and_exclusive),
        ("S11_explore_6dof_move_and_reverse_return", scenario_11_explore_6dof_move_and_reverse_return),
    ]
    passed = 0
    for name, fn in scenarios:
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc(limit=4)
    print(f"\nAcceptance Summary: {passed}/{len(scenarios)} passed")
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    sys.exit(main())
