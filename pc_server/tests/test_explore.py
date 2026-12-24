"""Unit tests for EXPLORE Stage A/B/C: HD dual-res, exclusive lease, reverse return, budgets, and verified summary."""

from __future__ import annotations

import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.simulation_clock import SimulationClock


class ExploreSessionTests(unittest.TestCase):
    def test_stage_a_dual_resolution_parity_exclusive_control_and_idempotency(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("exp-a", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        backend.cube_b_pose_cm = (6.0, -4.0, 2.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        # Measure cubeB top at 256x256 (NORMAL)
        obs256 = executor.capture_observation()
        u256, v256 = obs256["calibrations"]["base"].project_base_point((6.0, -4.0, 4.0))
        m256 = executor.motion.deproject_pixel(u256, v256, obs256, current_tcp_cm=backend.ee_pos_cm, camera="base")

        # Start EXPLORE (512x512)
        start = executor.explore_start("req-1", ep, 1, "g1", "Inspect cubeB in HD", allow_motion=False)
        self.assertTrue(start["ok"])
        self.assertEqual(start["state"], "EXPLORING")
        self.assertEqual(start["imageSize"], 512)
        # Idempotent start returns same sessionId
        start_dup = executor.explore_start("req-1", ep, 1, "g1", "Inspect cubeB in HD", allow_motion=False)
        self.assertEqual(start_dup["sessionId"], start["sessionId"])

        # Exclusive control: Cerebellum normal opcode is rejected while EXPLORING
        blocked = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs256["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [1.0, 0.0, 0.0],
        })
        self.assertEqual(blocked["status"], "FAILED")
        self.assertEqual(blocked["note"], "explore_session_active")

        # Pre-explore observationId is rejected
        stale = executor.explore_action(start["sessionId"], ep, 1, 1, obs256["observationId"], "measure_pixel", ["base", 256, 256])
        self.assertEqual(stale["status"], "STALE")
        self.assertEqual(stale["note"], "pre_explore_observation_rejected")

        # Measure same 3D point at 512x512 (EXPLORE) -> agrees with 256x256 within 0.2 cm
        obs512 = start["observation"]
        u512, v512 = obs512["calibrations"]["base"].project_base_point((6.0, -4.0, 4.0))
        self.assertGreater(u512, 200.0)
        act = executor.explore_action(start["sessionId"], ep, 1, 2, obs512["observationId"], "measure_pixel", ["base", u512, v512])
        self.assertEqual(act["status"], "COMPLETED")
        m512 = act["measurement"]
        err = math.dist((m256["xCm"], m256["yCm"], m256["surfaceZCm"]), (m512["xCm"], m512["yCm"], m512["surfaceZCm"]))
        self.assertLess(err, 0.25)

        # Forbidden opcodes (grip, descend, home) and motion when allow_motion=False are rejected
        for bad_op, bad_args in (("grip", ["hold"]), ("descend", [-2.0]), ("home", []), ("move_delta", [1.0, 0.0, 0.0])):
            r = executor.explore_action(start["sessionId"], ep, 1, 10 + len(bad_op), act["observationId"], bad_op, bad_args)
            self.assertEqual(r["status"], "FAILED")

        # End stationary explore -> VERIFIED -> REVIEWING -> submit_summary -> NORMAL
        res = executor.explore_end(start["sessionId"], "req-end-1", "evidence_collected")
        self.assertTrue(res["ok"])
        self.assertEqual(res["returnResult"], "VERIFIED")
        self.assertEqual(res["state"], "REVIEWING")
        self.assertEqual(res["measurementIds"], [act["measurementId"]])

        # Summary cross-checks measurementId and rejects fabricated measurement IDs
        s_ack = executor.explore_summary({
            "sessionId": start["sessionId"],
            "observations": [
                {"object": "green_cube", "measurementId": act["measurementId"], "posCm": [99, 99, 99]},
                {"object": "fake", "measurementId": 999},
            ],
            "inferences": ["HD measurement confirmed cubeB top."],
        })
        self.assertTrue(s_ack["ok"])
        self.assertEqual(s_ack["state"], "NORMAL")
        # PC overwrote fabricated [99,99,99] with actual measured coordinates!
        self.assertAlmostEqual(s_ack["summary"]["observations"][0]["posCm"][0], 6.0, delta=0.25)
        self.assertEqual(s_ack["summary"]["rejectedObservations"], ["missing_measurement:999"])

    def test_stage_b_and_c_motion_reverse_return_budget_and_obstacle_recovery(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=200))
        executor = ActionExecutor(backend)
        ep = executor.reset("exp-bc", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        backend.ee_rpy_deg = (180.0, 0.0, 90.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0, "speedScale": 1.0})
        executor.heartbeat()

        start = executor.explore_start("req-b", ep, 1, "g1", "Move around and return", allow_motion=True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]

        a1 = executor.explore_action(sid, ep, 1, 1, start["startObservationId"], "move_delta", [5.0, -3.0, -2.0])
        self.assertEqual(a1["status"], "COMPLETED")
        a2 = executor.explore_action(sid, ep, 1, 2, a1["observationId"], "rotate", [35.0])
        self.assertEqual(a2["status"], "COMPLETED")
        self.assertAlmostEqual(a2["actualYawDeltaDeg"], 35.0, delta=0.5)

        res = executor.explore_end(sid, "req-end-b", "done")
        self.assertTrue(res["ok"])
        self.assertEqual(res["returnResult"], "VERIFIED")
        self.assertLessEqual(res["returnMetrics"]["finalPosErrCm"], 0.1)
        self.assertLessEqual(res["returnMetrics"]["finalRotErrDeg"], 0.5)
        # Trajectory buffer released after verified return
        self.assertEqual(len(executor.explore.session.trajectory), 1)

        # Submit summary -> persists across Goal switch, clears on episode reset
        executor.explore_summary({"sessionId": sid, "viewpoints": [{"actionId": 2, "observationId": a2["observationId"], "purpose": "side look"}]})
        self.assertEqual(len(executor.explore.summaries), 1)
        executor.sync_goal("g2", ep, 2, 2, "g2", {"maxStepCm": 8.0})
        self.assertEqual(len(executor.explore.summaries), 1)

        # Obstacle on return -> transitions to RECOVERY_REQUIRED (no manual ee_vel_cm_s reset needed!)
        s2 = executor.explore_start("req-c", ep, 2, "g2", "Blocked return test", allow_motion=True)
        self.assertTrue(s2["ok"], f"s2 failed: {s2}")
        a3 = executor.explore_action(s2["sessionId"], ep, 2, 1, s2["startObservationId"], "move_delta", [4.0, 0.0, 0.0])
        self.assertEqual(a3["status"], "COMPLETED")
        orig_cf = backend.contact_force_at
        backend.contact_force_at = lambda _z: 5.0  # obstacle suddenly appears on return path
        res_blocked = executor.explore_end(s2["sessionId"], "req-end-c", "done")
        backend.contact_force_at = orig_cf
        self.assertFalse(res_blocked["ok"])
        self.assertEqual(res_blocked["returnResult"], "BLOCKED")
        self.assertEqual(res_blocked["state"], "RECOVERY_REQUIRED")

        # Empty-hand precondition rejects explore while holding
        executor.reset("exp-hold")
        backend.ee_pos_cm = backend.cube_pose_cm
        executor.sync_goal("g1", executor.episode_id, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()
        obs = executor.capture_observation()
        executor.submit_opcode({
            "episodeId": executor.episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "normal"],
        })
        rej = executor.explore_start("req-hold", executor.episode_id, 1, "g1", "Should reject while holding")
        self.assertFalse(rej["ok"])
        self.assertEqual(rej["reason"], "gripper_not_empty")

    def test_pinned_hd_observation_survives_telemetry_eviction_and_stale_refreshes_hd(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("exp-pin", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        start = executor.explore_start("req-pin", ep, 1, "g1", "Pinned HD test", allow_motion=True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        pinned_id = start["startObservationId"]

        # Simulate background 3Hz telemetry captures evicting backend._observations (> MAX_CACHED_OBSERVATIONS)
        for _ in range(100):
            executor.capture_observation()
        self.assertIsNone(backend.get_observation(pinned_id))

        # Pinned HD observation still succeeds because physicsStep did not change
        act = executor.explore_action(sid, ep, 1, 1, pinned_id, "measure_pixel", ["base", 256, 256])
        self.assertEqual(act["status"], "COMPLETED")

        # Passing an unknown/stale observationId returns STALE along with a fresh 512x512 HD observation
        stale = executor.explore_action(sid, ep, 1, 2, 99999, "measure_pixel", ["base", 256, 256])
        self.assertEqual(stale["status"], "STALE")
        self.assertIn("observation", stale)
        self.assertEqual(stale["observation"]["imageSize"], 512)
        self.assertGreater(stale["observationId"], pinned_id)

    def test_explore_start_settles_frozen_paused_velocity_and_rejects_live_motion(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor = ActionExecutor(backend)
        ep = executor.reset("exp-settle", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        # Simulate frozen residual velocity after a paused-mode motion (e.g. descend / JOINT_LIMIT)
        backend.ee_vel_cm_s = (8.0, 0.0, 0.0)
        start = executor.explore_start("req-settle-ok", ep, 1, "g1", "Settle frozen velocity", allow_motion=True)
        self.assertTrue(start["ok"], f"Expected paused-mode settle to succeed, got: {start}")
        self.assertEqual(backend.ee_vel_cm_s, (0.0, 0.0, 0.0))

        # Verify failed explore motion does not leak previous motionFeedback
        a1 = executor.explore_action(start["sessionId"], ep, 1, 1, start["startObservationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(a1["status"], "COMPLETED")
        self.assertTrue(a1.get("motionFeedback"))
        a2 = executor.explore_action(start["sessionId"], ep, 1, 2, a1["observationId"], "move_delta", ["bad", 0.0, 0.0])
        self.assertEqual(a2["status"], "FAILED")
        self.assertFalse(a2.get("motionFeedback"))

        end_res = executor.explore_end(start["sessionId"], "req-end-settle", "done")
        self.assertTrue(end_res["ok"])
        executor.explore_summary({"sessionId": start["sessionId"]})

        # If the arm genuinely keeps moving even during idle steps, reject with arm_not_stationary
        orig_idle = backend.idle_control_step
        def _moving_idle(control):
            ok = orig_idle(control)
            backend.ee_vel_cm_s = (6.0, 0.0, 0.0)
            return ok
        backend.idle_control_step = _moving_idle  # type: ignore[method-assign]
        backend.ee_vel_cm_s = (6.0, 0.0, 0.0)
        rej = executor.explore_start("req-still-moving", ep, 1, "g1", "Still moving", allow_motion=True)
        self.assertFalse(rej["ok"])
        self.assertEqual(rej["reason"], "arm_not_stationary")

        # Duplicate STEP_CLAMPED should not fire on floating-point cap epsilon
        executor.reflex.max_step_cm = 8.0
        before_events = len(executor.reflex.events)
        _, note = executor.reflex.limit_step((8.0 + 1e-12, 0.0, 0.0))
        self.assertIsNone(note)
        self.assertEqual(len(executor.reflex.events), before_events)


if __name__ == "__main__":
    unittest.main()
