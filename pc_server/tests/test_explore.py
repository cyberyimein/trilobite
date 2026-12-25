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

    def test_rua01_stale_goal_cannot_start_or_move_explore_session(self) -> None:
        # Sequence 1: install G1 (epoch 1), install G2 (epoch 2), then try to start explore with G1/epoch 1
        backend1 = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor1 = ActionExecutor(backend1)
        ep1 = executor1.reset("rua01-seq1", task="StackCube-v1")["episodeId"]
        backend1.ee_pos_cm = (0.0, 0.0, 18.0)
        executor1.sync_goal("g1", ep1, 1, 1, "g1", {"maxStepCm": 8.0})
        executor1.sync_goal("g2", ep1, 2, 2, "g2", {"maxStepCm": 8.0})
        executor1.heartbeat()
        steps_before = backend1.clock.physics_steps

        stale_start = executor1.explore_start("req-stale-1", ep1, 1, "g1", "Stale goal explore", allow_motion=True)
        self.assertFalse(stale_start["ok"], f"Expected stale goal explore_start to be rejected, got: {stale_start}")
        self.assertEqual(executor1.explore.state, "NORMAL")
        self.assertEqual(backend1.ee_pos_cm, (0.0, 0.0, 18.0))
        self.assertEqual(backend1.clock.physics_steps, steps_before)

        # Same epoch, different goalId must also be rejected
        wrong_goal = executor1.explore_start("req-wrong-goal", ep1, 2, "g1", "Wrong goal id", allow_motion=True)
        self.assertFalse(wrong_goal["ok"], f"Expected mismatched goalId to be rejected, got: {wrong_goal}")
        self.assertEqual(executor1.explore.state, "NORMAL")

        # Future epoch must also be rejected
        future_epoch = executor1.explore_start("req-future", ep1, 3, "g3", "Future epoch", allow_motion=True)
        self.assertFalse(future_epoch["ok"], f"Expected future epoch to be rejected, got: {future_epoch}")
        self.assertEqual(executor1.explore.state, "NORMAL")

        # Sequence 2: install G1 and start explore; syncing G2 while exploring must be rejected
        # so new goal cannot be approved while old explore session holds motion authority.
        backend2 = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor2 = ActionExecutor(backend2)
        ep2 = executor2.reset("rua01-seq2", task="StackCube-v1")["episodeId"]
        backend2.ee_pos_cm = (0.0, 0.0, 18.0)
        executor2.sync_goal("g1", ep2, 1, 1, "g1", {"maxStepCm": 8.0})
        executor2.heartbeat()

        s1 = executor2.explore_start("req-s1", ep2, 1, "g1", "Active explore", allow_motion=True)
        self.assertTrue(s1["ok"])
        g2_ack = executor2.sync_goal("g2", ep2, 2, 2, "g2", {"maxStepCm": 8.0})
        self.assertEqual(g2_ack.get("status"), "FAILED", f"sync_goal should fail while explore active, got: {g2_ack}")
        self.assertEqual(g2_ack.get("note"), "explore_session_active")
        self.assertEqual(executor2.active_epoch, 1)
        self.assertEqual(executor2.active_goal_id, "g1")

        # Same actionId with different content must be rejected (no duplicate or silent reuse)
        a1 = executor2.explore_action(s1["sessionId"], ep2, 1, 1, s1["startObservationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(a1["status"], "COMPLETED")
        steps_after_a1 = backend2.clock.physics_steps
        a1_dup = executor2.explore_action(s1["sessionId"], ep2, 1, 1, s1["startObservationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(a1_dup["status"], "COMPLETED")
        self.assertEqual(backend2.clock.physics_steps, steps_after_a1)
        a1_conflict = executor2.explore_action(s1["sessionId"], ep2, 1, 1, s1["startObservationId"], "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(a1_conflict["status"], "FAILED")
        self.assertEqual(a1_conflict["note"], "action_id_conflict")
        self.assertEqual(backend2.clock.physics_steps, steps_after_a1)

        # Sequence 3: initial no-goal explore (before any sync_goal) works with epoch=0, goalId="",
        # but rejects fabricated goalId or non-initial epoch.
        backend3 = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor3 = ActionExecutor(backend3)
        ep3 = executor3.reset("rua01-seq3", task="StackCube-v1")["episodeId"]
        backend3.ee_pos_cm = (0.0, 0.0, 18.0)
        executor3.heartbeat()

        bad_init = executor3.explore_start("req-bad-init", ep3, 1, "g1", "No goal synced yet", allow_motion=True)
        self.assertFalse(bad_init["ok"])
        good_init = executor3.explore_start("req-good-init", ep3, 0, "", "Initial pre-goal explore", allow_motion=True)
        self.assertTrue(good_init["ok"], f"Initial no-goal explore should succeed, got: {good_init}")
        end_init = executor3.explore_end(good_init["sessionId"], "req-end-init", "done")
        self.assertTrue(end_init["ok"])
        executor3.explore_summary({"sessionId": good_init["sessionId"]})

        # Reset invalidates old session completely
        ep4 = executor3.reset("rua01-seq4", task="StackCube-v1")["episodeId"]
        old_act = executor3.explore_action(good_init["sessionId"], ep3, 0, 1, good_init["startObservationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(old_act["status"], "FAILED")
        self.assertEqual(old_act["note"], "session_mismatch")
        self.assertNotEqual(ep4, ep3)

    def test_rua04_explore_end_retry_correlates_request_id_without_reexecuting_return(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor = ActionExecutor(backend)
        ep = executor.reset("rua04", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        start = executor.explore_start("req-start", ep, 1, "g1", "End retry test", allow_motion=True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        a1 = executor.explore_action(sid, ep, 1, 1, start["startObservationId"], "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(a1["status"], "COMPLETED")

        # First end executes reverse return
        res1 = executor.explore_end(sid, "first", "done")
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["requestId"], "first")
        self.assertEqual(res1["state"], "REVIEWING")
        steps_after_return = backend.clock.physics_steps
        traj_len_after_return = len(executor.explore.session.trajectory)

        # Same requestId retry returns cached result with "first", no extra physics steps
        res_same = executor.explore_end(sid, "first", "done")
        self.assertTrue(res_same["ok"])
        self.assertEqual(res_same["requestId"], "first")
        self.assertEqual(backend.clock.physics_steps, steps_after_return)
        self.assertEqual(len(executor.explore.session.trajectory), traj_len_after_return)

        # Different requestId retry must correlate with "retry" and NOT mutate original cached "first"
        res_retry = executor.explore_end(sid, "retry", "done")
        self.assertTrue(res_retry["ok"])
        self.assertEqual(res_retry["requestId"], "retry")
        self.assertEqual(res_retry["sessionId"], sid)
        self.assertEqual(res_retry["state"], "REVIEWING")
        self.assertEqual(backend.clock.physics_steps, steps_after_return)
        self.assertEqual(len(executor.explore.session.trajectory), traj_len_after_return)
        # Re-checking "first" still has "first" (not mutated in place)
        res_first_again = executor.explore_end(sid, "first", "done")
        self.assertEqual(res_first_again["requestId"], "first")

        # Wrong session reusing old requestId "first" must be rejected as session_mismatch!
        res_wrong_session = executor.explore_end("wrong-session", "first", "done")
        self.assertFalse(res_wrong_session["ok"])
        self.assertEqual(res_wrong_session["requestId"], "first")
        self.assertEqual(res_wrong_session["reason"], "session_mismatch")

        # After summary is submitted, querying explore_end again does not move arm and reports closed/mismatch with retry ID
        sum_ack = executor.explore_summary({"sessionId": sid})
        self.assertTrue(sum_ack["ok"])
        self.assertEqual(sum_ack["state"], "NORMAL")
        steps_after_summary = backend.clock.physics_steps
        res_after_summary = executor.explore_end(sid, "after-summary", "done")
        self.assertEqual(res_after_summary["requestId"], "after-summary")
        self.assertEqual(res_after_summary["state"], "NORMAL")
        self.assertEqual(backend.clock.physics_steps, steps_after_summary)

    def test_rua03_verified_return_reports_unverified_scene_check_when_object_moves(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor = ActionExecutor(backend)
        ep = executor.reset("rua03", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        backend.cube_b_pose_cm = (8.0, 0.0, 2.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        start = executor.explore_start("req-rua03", ep, 1, "g1", "Inspect scene", allow_motion=True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        a1 = executor.explore_action(sid, ep, 1, 1, start["startObservationId"], "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(a1["status"], "COMPLETED")

        # Fault injection: external world changes cube B position while arm is exploring
        backend.cube_b_pose_cm = (6.0, -4.0, 2.0)
        res = executor.explore_end(sid, "req-end-rua03", "done")
        self.assertTrue(res["ok"])
        self.assertEqual(res["returnResult"], "VERIFIED")
        self.assertEqual(res["sceneCheck"], "UNVERIFIED", "Return pose verification must NOT claim scene is unchanged")

        # Stationary explore (no motion) must also report sceneCheck=UNVERIFIED
        executor.explore_summary({"sessionId": sid})
        s2 = executor.explore_start("req-rua03-stat", ep, 1, "g1", "Stationary inspect", allow_motion=False)
        self.assertTrue(s2["ok"])
        res_stat = executor.explore_end(s2["sessionId"], "req-end-rua03-stat", "done")
        self.assertTrue(res_stat["ok"])
        self.assertEqual(res_stat["returnResult"], "VERIFIED")
        self.assertEqual(res_stat["sceneCheck"], "UNVERIFIED")

    def test_rua06_return_budget_and_trajectory_capacity_enforced_per_step(self) -> None:
        # Case 1: Low-speed long move near budget boundary must NOT consume return budget and break return
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=65))
        executor = ActionExecutor(backend)
        ep = executor.reset("rua06-budget", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0, "speedScale": 0.25})
        executor.heartbeat()

        start = executor.explore_start("req-rua06-1", ep, 1, "g1", "Low-speed budget test", allow_motion=True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        # At speedScale=0.25, an 8cm move needs many steps; either admission rejects it or per-step guard stops early
        # so that reverse return STILL succeeds with VERIFIED!
        act = executor.explore_action(sid, ep, 1, 1, start["startObservationId"], "move_delta", [8.0, 0.0, 0.0])
        self.assertIn(act["status"], {"FAILED", "COMPLETED"})
        res = executor.explore_end(sid, "req-end-rua06-1", "done")
        self.assertTrue(res["ok"], f"Return must remain affordable after low-speed explore move, got: {res}")
        self.assertEqual(res["returnResult"], "VERIFIED")

        # Case 2: Joint feedback disappearing mid-motion must stop immediately and NOT silently drop trajectory points
        backend2 = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        executor2 = ActionExecutor(backend2)
        ep2 = executor2.reset("rua06-joint", task="StackCube-v1")["episodeId"]
        backend2.ee_pos_cm = (0.0, 0.0, 18.0)
        executor2.sync_goal("g1", ep2, 1, 1, "g1", {"maxStepCm": 8.0, "speedScale": 0.5})
        executor2.heartbeat()

        s2 = executor2.explore_start("req-rua06-2", ep2, 1, "g1", "Missing joint feedback test", allow_motion=True)
        self.assertTrue(s2["ok"])
        orig_read_js = backend2.read_joint_state
        calls = {"n": 0}
        def _flaky_joint_state():
            calls["n"] += 1
            if calls["n"] >= 2:
                return None
            return orig_read_js()
        backend2.read_joint_state = _flaky_joint_state  # type: ignore[method-assign]
        a2 = executor2.explore_action(s2["sessionId"], ep2, 1, 1, s2["startObservationId"], "move_delta", [6.0, 0.0, 0.0])
        backend2.read_joint_state = orig_read_js  # type: ignore[method-assign]
        self.assertEqual(a2["status"], "FAILED", f"Missing joint feedback mid-motion must abort explore action, got: {a2}")
        self.assertEqual(a2["note"], "explore_trajectory_incomplete")
        self.assertEqual(executor2.explore.state, "RECOVERY_REQUIRED")

        # Case 3: Trajectory capacity boundary must stop before dropping points
        backend3 = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=1000))
        executor3 = ActionExecutor(backend3)
        ep3 = executor3.reset("rua06-cap", task="StackCube-v1")["episodeId"]
        backend3.ee_pos_cm = (0.0, 0.0, 18.0)
        executor3.sync_goal("g1", ep3, 1, 1, "g1", {"maxStepCm": 8.0, "speedScale": 0.5})
        executor3.heartbeat()

        s3 = executor3.explore_start("req-rua06-3", ep3, 1, "g1", "Trajectory cap test", allow_motion=True)
        self.assertTrue(s3["ok"])
        # Fill trajectory close to EXPLORE_MAX_TRAJECTORY_POINTS (400)
        start_pt = executor3.explore.session.trajectory[0]
        while len(executor3.explore.session.trajectory) < 398:
            executor3.explore.session.trajectory.append(start_pt)
        a3 = executor3.explore_action(s3["sessionId"], ep3, 1, 1, s3["startObservationId"], "move_delta", [4.0, 0.0, 0.0])
        self.assertEqual(a3["status"], "FAILED")
        self.assertEqual(a3["note"], "explore_trajectory_capacity_exhausted")


if __name__ == "__main__":
    unittest.main()
