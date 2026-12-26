"""D0/D1/D2 unit tests for dual-arm extension on the real ActionExecutor + MockSimBackend."""

from __future__ import annotations

import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.backend.arm_frame import ArmDescriptor
from pc_server.backend.mock import MockSimBackend
from pc_server.reflex.engine import HoldState
from pc_server.server import build_telemetry_message
from pc_server.simulation_clock import SimulationClock


class DualArmBackboneTests(unittest.TestCase):
    def test_world_base_coordinate_transforms_round_trip(self) -> None:
        left = ArmDescriptor("left", "panda_wristcam-0", "panda_wristcam-0-hand_camera", (0.0, -75.0, 0.0), (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)))
        right = ArmDescriptor("right", "panda_wristcam-1", "panda_wristcam-1-hand_camera", (0.0, 75.0, 0.0), (math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5)))

        d_left_world = left.delta_base_to_world_cm((10.0, 0.0, 0.0))
        self.assertAlmostEqual(d_left_world[0], 0.0, places=4)
        self.assertAlmostEqual(d_left_world[1], 10.0, places=4)

        d_right_world = right.delta_base_to_world_cm((10.0, 0.0, 0.0))
        self.assertAlmostEqual(d_right_world[0], 0.0, places=4)
        self.assertAlmostEqual(d_right_world[1], -10.0, places=4)

        pt_world = (5.5, -12.25, 14.0)
        for desc in (left, right):
            self.assertLess(math.dist(pt_world, desc.point_base_to_world_cm(desc.point_world_to_base_cm(pt_world))), 1e-6)

    def test_dual_arm_action_executor_arm_validation_switching_and_lock(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        reset = ex.reset("dual-backbone")
        self.assertEqual(reset.get("arms"), ["left", "right"])
        ep = reset["episodeId"]
        ex.heartbeat()

        # Missing armId on dual-arm sync_goal must be rejected
        bad_sync = ex.sync_goal("req-bad", ep, 1, 1, "G1", {"maxStepCm": 8.0})
        self.assertEqual(bad_sync.get("status"), "FAILED")
        self.assertEqual(bad_sync.get("note"), "missing_or_invalid_arm_id")

        # Sync right arm goal -> moves right arm while left stays steady
        ok_r = ex.sync_goal("req-r1", ep, 1, 1, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        self.assertEqual(ok_r.get("armId"), "right")
        old_speed = ex.reflex.speed_scale
        rejected = ex.sync_goal("req-bad-replace", ep, 2, 2, "G_BAD", {"speedScale": 0.2})
        self.assertEqual(rejected.get("note"), "missing_or_invalid_arm_id")
        self.assertEqual(ex.reflex.speed_scale, old_speed)
        self.assertEqual(ex.active_goal_id, "G_R1")
        obs_r = ex.capture_observation()
        self.assertEqual(obs_r.get("_snapshotArmId"), "right")
        left_before = obs_r["_snapshotArms"]["left"]["tcpWorldCm"]
        right_before = obs_r["_snapshotArms"]["right"]["tcpWorldCm"]

        # Opcode missing armId or with wrong armId must be rejected
        missing_arm = ex.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(missing_arm["status"], "FAILED")
        self.assertEqual(missing_arm["note"], "missing_or_invalid_arm_id")

        wrong_arm = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_R1", "batchId": "b1", "id": 2,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(wrong_arm["status"], "STALE")
        self.assertEqual(wrong_arm["note"], "arm_mismatch")

        # Valid right-arm move succeeds and leaves left arm unchanged
        good_r = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "batchId": "b1", "id": 3,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(good_r["status"], "COMPLETED")
        self.assertEqual(good_r.get("armId"), "right")
        arms_after_r = backend.get_arms_summary()
        self.assertEqual(arms_after_r["left"]["tcpWorldCm"], left_before)
        self.assertAlmostEqual(arms_after_r["right"]["tcpWorldCm"][0] - right_before[0], 2.0, places=2)

        # Switch to left arm via sync_goal -> moves left arm while right stays steady
        ok_l = ex.sync_goal("req-l1", ep, 2, 2, "G_L1", {"maxStepCm": 8.0, "includeBaseDepth": True}, arm_id="left")
        self.assertEqual(ok_l.get("armId"), "left")
        obs_l = ex.capture_observation()
        self.assertEqual(obs_l.get("_snapshotArmId"), "left")
        good_l = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 2, "goalId": "G_L1", "batchId": "b2", "id": 4,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, 3.0, 0.0],
        })
        self.assertEqual(good_l["status"], "COMPLETED")
        arms_after_l = backend.get_arms_summary()
        self.assertEqual(arms_after_l["right"]["tcpWorldCm"], arms_after_r["right"]["tcpWorldCm"])
        self.assertAlmostEqual(arms_after_l["left"]["tcpWorldCm"][1] - left_before[1], 3.0, places=2)

    def test_da01_cross_arm_observation_rejected(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da01")["episodeId"]
        ex.heartbeat()

        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        obs_l = ex.capture_observation()
        self.assertEqual(obs_l.get("_snapshotArmId"), "left")

        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        right_before = backend.get_arms_summary()["right"]["tcpWorldCm"]

        bad_align = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "align_pixel", "args": ["wrist", 128, 128],
        })
        self.assertEqual(bad_align["status"], "STALE")
        self.assertEqual(bad_align["note"], "observation_arm_mismatch")
        self.assertEqual(backend.get_arms_summary()["right"]["tcpWorldCm"], right_before)

    def test_da02_reflex_hold_force_isolated_across_arm_switch(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da02")["episodeId"]
        ex.heartbeat()

        # Position cube right at left TCP and grasp with firm profile
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "holdProfile": "firm", "speedScale": 0.4}, arm_id="left")
        backend.cube_pose_cm = tuple(backend.ee_pos_cm)
        obs_l = ex.capture_observation()
        grasp = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "firm"],
        })
        self.assertEqual(grasp["status"], "COMPLETED")
        self.assertEqual(ex.reflex.hold_state, HoldState.HOLDING)
        self.assertEqual(ex.reflex.hold_profile, "firm")
        self.assertGreater(ex.reflex.commanded_squeeze_target_n, 0.0)
        left_target_n = ex.reflex.commanded_squeeze_target_n

        # Switch to right arm and release right gripper
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 6.0, "speedScale": 0.9}, arm_id="right")
        self.assertEqual(ex.reflex.hold_state, HoldState.OPEN)
        self.assertEqual(ex.reflex.hold_profile, "off")
        self.assertEqual(ex.reflex.commanded_squeeze_target_n, 0.0)
        obs_r = ex.capture_observation()
        rel_r = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b2", "id": 2,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        self.assertEqual(rel_r["status"], "COMPLETED")

        # Switch back to left arm: hold profile, force target, and hold state must remain intact
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        self.assertEqual(ex.reflex.hold_state, HoldState.HOLDING)
        self.assertEqual(ex.reflex.hold_profile, "firm")
        self.assertAlmostEqual(ex.reflex.commanded_squeeze_target_n, left_target_n, places=3)

    def test_da03_shared_spatial_memory_preserves_other_arm_attachment(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da03")["episodeId"]
        ex.heartbeat()

        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "holdProfile": "normal"}, arm_id="left")
        backend.cube_pose_cm = tuple(backend.ee_pos_cm)
        obs_l = ex.capture_observation()
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "normal"],
        })
        ack = ex.sync_spatial_memory("sm-1", ep, {
            "upsert": [{"id": "blue_cube", "posCm": list(backend.ee_pos_cm), "attached": True, "source": "wrist_rgbd"}],
        })
        self.assertTrue(ack["ok"])
        self.assertEqual(ack["spatialMemory"][0]["state"], "ATTACHED")
        self.assertTrue(ack["spatialMemory"][0]["attached"])
        self.assertEqual(ack["spatialMemory"][0].get("attachedArmId"), "left")

        # Switch to idle right arm and capture observation: left arm's attached object must stay ATTACHED
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        obs_r = ex.capture_observation()
        sm_r = obs_r["sensor"]["spatialMemory"]
        self.assertEqual(len(sm_r), 1)
        self.assertTrue(sm_r[0]["attached"])
        self.assertEqual(sm_r[0]["state"], "ATTACHED")
        self.assertEqual(sm_r[0].get("attachedArmId"), "left")

        # Switch back to left arm and release -> now blue_cube turns DISTURBED & detached
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        obs_l2 = ex.capture_observation()
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 3, "goalId": "G_L2", "batchId": "b2", "id": 2,
            "observationId": obs_l2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        sm_after = ex.last_observation["sensor"]["spatialMemory"]
        self.assertFalse(sm_after[0]["attached"])
        self.assertEqual(sm_after[0]["state"], "DISTURBED")

    def test_da04_inactive_arm_drop_reflected_in_live_state_and_summary(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da04")["episodeId"]
        ex.heartbeat()

        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "holdProfile": "firm"}, arm_id="left")
        backend.cube_pose_cm = tuple(backend.ee_pos_cm)
        obs_l = ex.capture_observation()
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "firm"],
        })
        self.assertEqual(ex.reflex.hold_state, HoldState.HOLDING)

        # Switch to right arm; while right arm works, left arm drops the object
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        backend.simulate_arm_drop("left")
        obs_r = ex.capture_observation()
        arms_snap = obs_r["_snapshotArms"]
        self.assertFalse(arms_snap["left"]["grasped"])
        self.assertIn(arms_snap["left"]["holdState"], {"LOST", "EMPTY", "OPEN"})
        self.assertIn(ex.get_arm("left").reflex.hold_state, {HoldState.LOST, HoldState.EMPTY, HoldState.OPEN})

    def test_da05_vision_mode_does_not_leak_arms_telemetry(self) -> None:
        backend = MockSimBackend(
            clock=SimulationClock(mode="paused", max_control_steps=400),
            observation_mode="vision",
        )
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da05")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        obs = ex.capture_observation()
        msg = build_telemetry_message(ex, obs)
        self.assertNotIn("arms", msg)
        self.assertNotIn("arms", msg["sensor"])
        self.assertNotIn("activeArmId", msg["sensor"])

    def test_da06_world_revision_tracks_physical_mutation_only(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da06")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        obs0 = ex.capture_observation()
        rev0 = ex.world_revision

        # Read-only measure_pixel must NOT bump worldRevision
        meas = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs0["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "measure_pixel", "args": ["wrist", 128, 128],
        })
        self.assertEqual(meas["status"], "COMPLETED")
        self.assertEqual(ex.world_revision, rev0)

        # Physical move_delta DOES bump worldRevision and reports it in receipt
        obs1 = ex.capture_observation()
        mv = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b2", "id": 2,
            "observationId": obs1["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(mv["status"], "COMPLETED")
        self.assertEqual(ex.world_revision, rev0 + 1)
        self.assertEqual(mv.get("worldRevision"), rev0 + 1)

    def test_da07_peer_arm_proximity_guard_blocks_approach_and_allows_retreat(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da07")["episodeId"]
        ex.heartbeat()

        # Place left arm at (0, 0, 18) and right arm at (0, 10, 18)
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        backend.set_tcp_pose((0.0, 0.0, 18.0))
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        backend.set_tcp_pose((0.0, 10.0, 18.0))
        obs_r = ex.capture_observation()

        # Moving right arm straight into left arm must be stopped by peer proximity guard
        approach = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, -8.0, 0.0],
        })
        self.assertEqual(approach["status"], "FAILED")
        self.assertEqual(approach["note"], "PEER_ARM_PROXIMITY")
        arms = backend.get_arms_summary()
        self.assertGreaterEqual(math.dist(arms["left"]["tcpWorldCm"], arms["right"]["tcpWorldCm"]), 6.0)

        # If right arm starts inside clearance radius, retreating away must be allowed
        backend.set_tcp_pose((0.0, 4.0, 18.0))
        obs_close = ex.capture_observation()
        retreat = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b2", "id": 2,
            "observationId": obs_close["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, 6.0, 0.0],
        })
        self.assertEqual(retreat["status"], "COMPLETED")
        self.assertGreater(backend.ee_pos_cm[1], 9.0)

    def test_da08_mock_dual_arm_reset_restores_independent_home_poses(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep1 = ex.reset("da08-1")["episodeId"]
        arms1 = backend.get_arms_summary()
        self.assertNotEqual(arms1["left"]["tcpWorldCm"], arms1["right"]["tcpWorldCm"])
        self.assertNotEqual(arms1["left"]["tcpWorldCm"], [0.0, 0.0, 15.0])
        home_left = list(arms1["left"]["tcpWorldCm"])
        home_right = list(arms1["right"]["tcpWorldCm"])

        ex.heartbeat()
        ex.sync_goal("req-r1", ep1, 1, 1, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        backend.set_tcp_pose((12.0, 15.0, 20.0))
        ex.reset("da08-2")
        arms2 = backend.get_arms_summary()
        self.assertEqual(arms2["left"]["tcpWorldCm"], home_left)
        self.assertEqual(arms2["right"]["tcpWorldCm"], home_right)
        self.assertFalse(arms2["left"]["grasped"])
        self.assertFalse(arms2["right"]["grasped"])
        self.assertEqual(ex.active_arm_id, "left")

    def test_da01_reset_observation_cross_arm_rejected(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        reset = ex.reset("da01-reset")
        ep = reset["episodeId"]
        reset_obs = reset["observation"]
        self.assertEqual(reset_obs.get("_snapshotArmId"), "left")
        ex.heartbeat()
        ex.sync_goal("req-r1", ep, 1, 1, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        bad = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": reset_obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [1.0, 0.0, 0.0],
        })
        self.assertEqual(bad["status"], "STALE")
        self.assertEqual(bad["note"], "observation_arm_mismatch")

    def test_da02_global_lock_blocks_peer_arm_and_tags_reflex_events(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da02-lock")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        ex.get_arm("left").reflex.collision_estop(20.0)
        lock_id = ex.get_arm("left").reflex.lock_id
        self.assertIsNotNone(lock_id)
        events = ex.drain_reflex_events()
        self.assertTrue(any(ev.get("code") == "COLLISION_ESTOP" and ev.get("armId") == "left" for ev in events))

        # Switching to right arm must still see global lock and reject motion until recovery
        ack_r = ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        self.assertTrue(ack_r.get("locked"))
        obs_r = ex.capture_observation()
        blocked = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [1.0, 0.0, 0.0],
        })
        self.assertEqual(blocked["status"], "FAILED")
        self.assertEqual(blocked["note"], "reflex_locked")
        self.assertEqual(blocked.get("lockId"), lock_id)

        # Recovery requires a fresh observation on the locked arm (left), not right arm
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        ex.capture_observation()
        ex.heartbeat()
        rec = ex.request_recovery(ep, "rec-1", str(lock_id))
        self.assertTrue(rec["approved"])
        self.assertFalse(rec["locked"])

    def test_da06_failed_motion_after_physics_step_bumps_world_revision(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da06-fail")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "forceStopN": 10.0}, arm_id="left")
        obs = ex.capture_observation()
        rev_before = ex.world_revision
        orig_move = backend.move_tcp

        def collide_after_step(target_cm, control=None):
            ok = orig_move(target_cm, control)
            backend.contact_force_n = 25.0
            return ok

        backend.move_tcp = collide_after_step  # type: ignore[method-assign]
        res = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["note"], "COLLISION_ESTOP")
        self.assertEqual(ex.world_revision, rev_before + 1)

    def test_da04_maniskill_missing_sensor_does_not_fabricate_magic_defaults(self) -> None:
        from pc_server.backend.maniskill import ManiSkillBackend

        backend = object.__new__(ManiSkillBackend)
        backend.arm_descriptors = {
            "left": ArmDescriptor("left", "panda-0", "cam-0", (0.0, -75.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        }

        class BrokenAgent:
            tcp = None
            robot = None

        live = backend._read_agent_live_telemetry("left", BrokenAgent())
        self.assertIsNone(live["tcpWorldCm"])
        self.assertIsNone(live["gripWidthCm"])
        self.assertFalse(live["sensorValid"])
        self.assertFalse(live["grasped"])

    def test_d15_alternating_dual_arm_pick_and_place_preserves_isolation(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("d15-e2e")["episodeId"]
        ex.heartbeat()

        # 1) Left arm picks object with firm hold & binds spatial anchor
        ex.sync_goal("req-l1", ep, 1, 1, "G_L_PICK", {"maxStepCm": 8.0, "holdProfile": "firm"}, arm_id="left")
        backend.cube_pose_cm = tuple(backend.ee_pos_cm)
        obs = ex.capture_observation()
        g_l = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L_PICK", "batchId": "b1", "id": 1,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "firm"],
        })
        self.assertEqual(g_l["status"], "COMPLETED")
        ex.sync_spatial_memory("sm-l", ep, {
            "upsert": [{"id": "blue_cube", "posCm": list(backend.ee_pos_cm), "attached": True, "source": "wrist_rgbd"}],
        })
        left_target_n = ex.get_arm("left").reflex.commanded_squeeze_target_n

        # 2) Right arm moves, opens/releases independently (well clear of left arm)
        ex.sync_goal("req-r1", ep, 2, 2, "G_R_MOVE", {"maxStepCm": 8.0, "speedScale": 0.5}, arm_id="right")
        obs_r = ex.capture_observation()
        mv_r = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R_MOVE", "batchId": "b2", "id": 2,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [2.0, 0.0, 0.0],
        })
        self.assertEqual(mv_r["status"], "COMPLETED")
        obs_r2 = ex.capture_observation()
        rel_r = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R_MOVE", "batchId": "b3", "id": 3,
            "observationId": obs_r2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        self.assertEqual(rel_r["status"], "COMPLETED")

        # Left arm must remain untouched: HOLDING, firm, intact force target, blue_cube still ATTACHED
        self.assertEqual(ex.get_arm("left").reflex.hold_state, HoldState.HOLDING)
        self.assertEqual(ex.get_arm("left").reflex.hold_profile, "firm")
        self.assertAlmostEqual(ex.get_arm("left").reflex.commanded_squeeze_target_n, left_target_n, places=3)
        sm = ex.last_observation["sensor"]["spatialMemory"]
        self.assertEqual(sm[0]["state"], "ATTACHED")
        self.assertEqual(sm[0].get("attachedArmId"), "left")

        # 3) Switch back to left arm, transport +2 cm in Z, verify attached anchor follows left TCP, then release
        ex.sync_goal("req-l2", ep, 3, 3, "G_L_PLACE", {"maxStepCm": 8.0, "holdProfile": "firm"}, arm_id="left")
        obs_l2 = ex.capture_observation()
        left_z_before = backend.ee_pos_cm[2]
        lift_l = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 3, "goalId": "G_L_PLACE", "batchId": "b4", "id": 4,
            "observationId": obs_l2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, 0.0, 2.0],
        })
        self.assertEqual(lift_l["status"], "COMPLETED")
        self.assertAlmostEqual(backend.ee_pos_cm[2] - left_z_before, 2.0, places=2)
        sm_lifted = ex.last_observation["sensor"]["spatialMemory"]
        self.assertEqual(sm_lifted[0]["state"], "ATTACHED")
        self.assertAlmostEqual(sm_lifted[0]["posCm"][2] - left_z_before, 2.0, places=1)

        obs_l3 = ex.capture_observation()
        rel_l = ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 3, "goalId": "G_L_PLACE", "batchId": "b5", "id": 5,
            "observationId": obs_l3["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        self.assertEqual(rel_l["status"], "COMPLETED")
        self.assertEqual(ex.get_arm("left").reflex.hold_state, HoldState.OPEN)
        self.assertEqual(ex.last_observation["sensor"]["spatialMemory"][0]["state"], "DISTURBED")

    def test_da11_explore_blocked_by_peer_arm_lock_at_start_mid_session_and_return(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da11")["episodeId"]
        ex.heartbeat()

        # 1) Before EXPLORE start: left arm locked -> right arm explore_start must be rejected
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        left_lock = ex.get_arm("left").reflex.collision_estop(20.0)
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        denied_start = ex.explore_start("exp-s1", ep, 2, "G_R1", "inspect right", allow_motion=True)
        self.assertFalse(denied_start["ok"])
        self.assertEqual(denied_start["reason"], "reflex_locked")
        self.assertEqual(denied_start.get("lockId"), left_lock)

        # Recover left arm cleanly so right arm can start EXPLORE
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        ex.capture_observation()
        ex.heartbeat()
        rec = ex.request_recovery(ep, "rec-da11-1", str(left_lock))
        self.assertTrue(rec["approved"])

        ex.sync_goal("req-r2", ep, 4, 4, "G_R2", {"maxStepCm": 8.0}, arm_id="right")
        started = ex.explore_start("exp-s2", ep, 4, "G_R2", "inspect right", allow_motion=True)
        self.assertTrue(started["ok"])
        sid = started["sessionId"]
        rev_before_exp_move = ex.world_revision
        mv1 = ex.explore_action(sid, ep, 4, 1, started["startObservationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(mv1["status"], "COMPLETED")
        self.assertEqual(ex.world_revision, rev_before_exp_move + 1)
        right_pos_after_mv1 = tuple(backend.ee_pos_cm)
        traj_len_before_lock = len(ex.explore.session.trajectory)

        # 2) Mid-session: peer arm locks -> explore_action motion must be refused without moving right arm
        peer_lock = ex.get_arm("left").reflex.collision_estop(22.0)
        mv2 = ex.explore_action(sid, ep, 4, 2, mv1["observationId"], "move_delta", [1.0, 0.0, 0.0])
        self.assertEqual(mv2["status"], "FAILED")
        self.assertEqual(mv2["note"], "reflex_locked")
        self.assertEqual(mv2.get("lockId"), peer_lock)
        self.assertEqual(tuple(backend.ee_pos_cm), right_pos_after_mv1)
        self.assertEqual(len(ex.explore.session.trajectory), traj_len_before_lock)

        # 3) Before return: peer arm still locked -> explore_end must NOT move right arm and must preserve lock/trajectory
        ended = ex.explore_end(sid, "exp-end-1", "done")
        self.assertFalse(ended["ok"])
        self.assertEqual(ended.get("returnResult"), "BLOCKED")
        self.assertEqual(ended.get("reason"), "reflex_locked")
        self.assertEqual(tuple(backend.ee_pos_cm), right_pos_after_mv1)
        self.assertEqual(len(ex.explore.session.trajectory), traj_len_before_lock)
        self.assertTrue(ex.get_arm("left").reflex.locked)

    def test_da12_recovery_binds_locked_arm_force_observation_and_backoff(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da12")["episodeId"]
        ex.heartbeat()

        # Left arm pinned with persistent 20N contact force; right arm is free (0N)
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        backend.contact_force_n = 20.0
        backend.contact_force_vector_n = (0.0, 0.0, 20.0)
        left_lock = ex.get_arm("left").reflex.collision_estop(20.0)
        left_pos_before = tuple(backend.ee_pos_cm)

        # Switch to right arm (0N) and capture right-arm observation
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        right_pos_before = tuple(backend.ee_pos_cm)
        self.assertEqual(backend.contact_force_n, 0.0)
        ex.capture_observation()
        ex.heartbeat()

        # Recovery must NOT be approved using right arm's 0N reading or right arm's observation
        denied_wrong_arm = ex.request_recovery(ep, "rec-wrong-arm", str(left_lock))
        self.assertFalse(denied_wrong_arm["approved"])
        self.assertTrue(denied_wrong_arm["locked"])
        self.assertEqual(backend.get_arm_live_state("right")["tcpWorldCm"], right_pos_before)

        # Even if active arm is switched back to left with persistent 20N hazard (contact_force_at stays high),
        # recovery must stay denied and only attempt backoff on left arm, never right arm
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        backend.contact_force_at = lambda _z: 20.0  # type: ignore[method-assign]
        backend.contact_force_n = 20.0
        ex.capture_observation()
        ex.heartbeat()
        denied_high_force = ex.request_recovery(ep, "rec-still-pinned", str(left_lock))
        self.assertFalse(denied_high_force["approved"])
        self.assertTrue(denied_high_force["locked"])
        self.assertEqual(backend.get_arm_live_state("right")["tcpWorldCm"], right_pos_before)
        # Backoff moved left arm (not right arm)
        self.assertNotEqual(backend.get_arm_live_state("left")["tcpWorldCm"], left_pos_before)

        # Once left arm hazard clears and fresh left observation is captured, recovery succeeds
        backend.contact_force_at = lambda _z: 0.0  # type: ignore[method-assign]
        backend.contact_force_n = 0.0
        ex.capture_observation()
        ex.heartbeat()
        approved = ex.request_recovery(ep, "rec-cleared", str(left_lock))
        self.assertTrue(approved["approved"])
        self.assertFalse(approved["locked"])

    def test_da13_world_unique_lock_ids_and_simultaneous_dual_locks(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da13")["episodeId"]
        ex.heartbeat()

        # Left arm locks -> lock_l1, then recovers
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        lock_l1 = ex.get_arm("left").reflex.collision_estop(20.0)
        ex.capture_observation()
        ex.heartbeat()
        self.assertTrue(ex.request_recovery(ep, "rec-l1", str(lock_l1))["approved"])

        # Right arm locks -> must get a NEW globally unique lockId != lock_l1
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        lock_r1 = ex.get_arm("right").reflex.collision_estop(20.0)
        self.assertNotEqual(lock_r1, lock_l1)
        ex.capture_observation()
        ex.heartbeat()

        # Stale recovery request with old left lock_l1 must NOT unlock right arm
        stale_rec = ex.request_recovery(ep, "rec-stale-l1", str(lock_l1))
        self.assertFalse(stale_rec["approved"])
        self.assertTrue(stale_rec["locked"])
        self.assertTrue(ex.get_arm("right").reflex.locked)

        # Both arms locked simultaneously: unlocking right must keep world locked for left
        lock_l2 = ex.get_arm("left").reflex.collision_estop(20.0)
        self.assertNotIn(lock_l2, {lock_l1, lock_r1})
        ex.capture_observation()
        ex.heartbeat()
        rec_r = ex.request_recovery(ep, "rec-r1", str(lock_r1))
        self.assertTrue(rec_r["approved"])
        self.assertTrue(rec_r["locked"])
        self.assertFalse(ex.get_arm("right").reflex.locked)
        self.assertTrue(ex.get_arm("left").reflex.locked)

        # Recovering left arm clears the final lock
        ex.sync_goal("req-l2", ep, 3, 3, "G_L2", {"maxStepCm": 8.0}, arm_id="left")
        ex.capture_observation()
        ex.heartbeat()
        rec_l2 = ex.request_recovery(ep, "rec-l2", str(lock_l2))
        self.assertTrue(rec_l2["approved"])
        self.assertFalse(rec_l2["locked"])

    def test_da14_peer_proximity_fails_closed_on_invalid_or_missing_peer_state(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("da14")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-r1", ep, 1, 1, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        right_before = tuple(backend.ee_pos_cm)
        orig_live = backend.get_arm_live_state

        # Case A: Missing / invalid peer sensor -> must fail closed, never silently skip
        def invalid_peer(aid: str):
            st = orig_live(aid)
            if aid == "left":
                return {**st, "tcpWorldCm": None, "sensorValid": False}
            return st

        backend.get_arm_live_state = invalid_peer  # type: ignore[method-assign]
        obs1 = ex.capture_observation()
        res1 = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "batchId": "b1", "id": 1,
            "observationId": obs1["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, -4.0, 0.0],
        })
        self.assertEqual(res1["status"], "FAILED")
        self.assertEqual(res1["note"], "PEER_ARM_STATE_UNKNOWN")
        self.assertEqual(tuple(backend.ee_pos_cm), right_before)

        # Case B: Non-finite NaN peer TCP -> must fail closed
        def nan_peer(aid: str):
            st = orig_live(aid)
            if aid == "left":
                return {**st, "tcpWorldCm": (float("nan"), 0.0, 18.0), "sensorValid": True}
            return st

        backend.get_arm_live_state = nan_peer  # type: ignore[method-assign]
        obs2 = ex.capture_observation()
        res2 = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "batchId": "b2", "id": 2,
            "observationId": obs2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, -4.0, 0.0],
        })
        self.assertEqual(res2["status"], "FAILED")
        self.assertEqual(res2["note"], "PEER_ARM_STATE_UNKNOWN")
        self.assertEqual(tuple(backend.ee_pos_cm), right_before)

        # Case C: Held-object clearance expansion (left holding -> larger clearance margin)
        backend.get_arm_live_state = orig_live  # type: ignore[method-assign]
        ex.sync_goal("req-l1", ep, 2, 2, "G_L1", {"maxStepCm": 8.0, "holdProfile": "normal"}, arm_id="left")
        backend.set_tcp_pose((0.0, 0.0, 18.0))
        backend.cube_pose_cm = (0.0, 0.0, 18.0)
        obs_l = ex.capture_observation()
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 2, "goalId": "G_L1", "batchId": "b3", "id": 3,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "normal"],
        })
        ex.sync_goal("req-r2", ep, 3, 3, "G_R2", {"maxStepCm": 8.0}, arm_id="right")
        backend.set_tcp_pose((0.0, 12.0, 18.0))
        obs_r = ex.capture_observation()
        # 7.5 cm is > 6.0 cm base TCP clearance, but < 9.0 cm when left arm is holding an object
        too_close_held = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 3, "goalId": "G_R2", "batchId": "b4", "id": 4,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0.0, -4.5, 0.0],
        })
        self.assertEqual(too_close_held["status"], "FAILED")
        self.assertEqual(too_close_held["note"], "PEER_ARM_PROXIMITY")

        # Case D: In-place rotation too close to peer arm is blocked by rotation clearance
        ex.sync_goal("req-r3", ep, 4, 4, "G_R3", {"maxStepCm": 8.0}, arm_id="right")
        backend.set_tcp_pose((0.0, 7.0, 18.0))
        obs_rot = ex.capture_observation()
        rot_blocked = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 4, "goalId": "G_R3", "batchId": "b5", "id": 5,
            "observationId": obs_rot["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "rotate", "args": [45.0],
        })
        self.assertEqual(rot_blocked["status"], "FAILED")
        self.assertEqual(rot_blocked["note"], "PEER_ARM_PROXIMITY")

    def test_r2_world_revision_noop_patch_and_idle_steps(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="real_time", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("r2-rev-noop")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        rev0 = ex.world_revision
        # Empty / deleting nonexistent anchor must NOT bump worldRevision
        ex.sync_spatial_memory("sm-noop-1", ep, {})
        ex.sync_spatial_memory("sm-noop-2", ep, {"delete": ["nonexistent"]})
        self.assertEqual(ex.world_revision, rev0)
        # Real upsert DOES bump worldRevision
        ex.sync_spatial_memory("sm-add", ep, {"upsert": [{"id": "a1", "posCm": [0.0, 0.0, 2.0]}]})
        self.assertEqual(ex.world_revision, rev0 + 1)
        # Idle wall-time control step that advances physics DOES bump worldRevision
        rev_before_idle = ex.world_revision
        steps = ex.advance_idle_wall_time(100.0)
        self.assertGreater(steps, 0)
        self.assertEqual(ex.world_revision, rev_before_idle + 1)

    def test_r2_inactive_arm_drop_stops_active_arm_mid_multi_step_motion(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("r2-midstep")["episodeId"]
        ex.heartbeat()

        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0, "holdProfile": "firm"}, arm_id="left")
        backend.cube_pose_cm = tuple(backend.ee_pos_cm)
        obs_l = ex.capture_observation()
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs_l["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "firm"],
        })

        # Switch to right arm; run a 5-step move (speedScale=0.2) and drop left object on step 1
        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0, "speedScale": 0.2}, arm_id="right")
        obs_r = ex.capture_observation()
        right_x0 = backend.ee_pos_cm[0]
        orig_move = backend.move_tcp
        step_counter = {"n": 0}

        def drop_left_on_step_1(target_cm, control=None):
            ok = orig_move(target_cm, control)
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                backend.simulate_arm_drop("left")
            return ok

        backend.move_tcp = drop_left_on_step_1  # type: ignore[method-assign]
        res = ex.submit_opcode({
            "episodeId": ep, "armId": "right", "epoch": 2, "goalId": "G_R1", "batchId": "b2", "id": 2,
            "observationId": obs_r["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [5.0, 0.0, 0.0],
        })
        self.assertEqual(res["status"], "FAILED")
        self.assertIn(res["note"], {"GRIP_LOST", "reflex_locked"})
        # Must abort immediately after step 1 rather than finishing all 5 cm
        self.assertLess(step_counter["n"], 5)
        self.assertLess(backend.ee_pos_cm[0] - right_x0, 3.0)

    def test_r2_historical_snapshot_serialization_has_zero_side_effects(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("r2-readonly")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        obs1 = ex.capture_observation()

        # Mutate live state afterwards
        ex.submit_opcode({
            "episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "batchId": "b1", "id": 1,
            "observationId": obs1["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [3.0, 0.0, 0.0],
        })
        rev_before = ex.world_revision
        orig_summary = backend.get_arms_summary
        orig_live = backend.get_arm_live_state
        calls = {"summary": 0, "live": 0}

        def count_summary():
            calls["summary"] += 1
            return orig_summary()

        def count_live(aid: str):
            calls["live"] += 1
            return orig_live(aid)

        backend.get_arms_summary = count_summary  # type: ignore[method-assign]
        backend.get_arm_live_state = count_live  # type: ignore[method-assign]
        msg_a = build_telemetry_message(ex, obs1)
        msg_b = build_telemetry_message(ex, obs1)
        self.assertEqual(calls["summary"], 0)
        self.assertEqual(calls["live"], 0)
        self.assertEqual(ex.world_revision, rev_before)
        self.assertEqual(msg_a["arms"], msg_b["arms"])
        self.assertEqual(msg_a["arms"]["left"]["tcpWorldCm"], obs1["_snapshotArms"]["left"]["tcpWorldCm"])

    def test_r2_reflex_event_preserves_emission_arm_epoch_and_goal(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("r2-events")["episodeId"]
        ex.heartbeat()

        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        ex.get_arm("left").reflex.mark_step_clamped()
        # Switch to epoch 2 / G_R2 on right BEFORE draining events
        ex.sync_goal("req-r2", ep, 2, 2, "G_R2", {"maxStepCm": 8.0}, arm_id="right")
        events = ex.drain_reflex_events()
        clamped = [e for e in events if e.get("code") == "STEP_CLAMPED"]
        self.assertEqual(len(clamped), 1)
        self.assertEqual(clamped[0].get("armId"), "left")
        self.assertEqual(clamped[0].get("epoch"), 1)
        self.assertEqual(clamped[0].get("goalId"), "G_L1")

    def test_r3_round_trip_dual_to_single_reset_clears_stale_arms(self) -> None:
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep1 = ex.reset("r3-dual")["episodeId"]
        ex.heartbeat()
        ex.sync_goal("req-l1", ep1, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        ex.get_arm("left").reflex.collision_estop(20.0)
        self.assertTrue(ex._is_world_locked())

        # Switch backend back to single-arm and reset -> stale dual-arm runtimes & locks must be purged
        backend.is_dual_arm = False
        backend.arm_ids = ("arm",)
        backend.active_arm_id = "arm"
        reset_single = ex.reset("r3-single")
        self.assertNotIn("arms", reset_single)
        self.assertEqual(list(ex._arms.keys()), ["arm"])
        self.assertFalse(ex._is_world_locked())

    def test_dual_arm_hud_renders_arm_specific_headers_and_lr_markers(self) -> None:
        from pc_server.body.display import mosaic_jpeg_b64
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")

        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=400))
        backend.enable_dual_arm()
        ex = ActionExecutor(backend)
        ep = ex.reset("hud-dual")["episodeId"]
        ex.heartbeat()

        rgb_blank = np.zeros((64, 64, 3), dtype=np.uint8)
        ex.sync_goal("req-l1", ep, 1, 1, "G_L1", {"maxStepCm": 8.0}, arm_id="left")
        obs_l = ex.capture_observation()
        obs_l["cameraViews"] = {"hand_camera": {"rgb": rgb_blank}, "base_camera": {"rgb": rgb_blank}}
        b64_l = mosaic_jpeg_b64(obs_l, sensor=obs_l["sensor"], raw_observation=obs_l, show_hud=True)

        ex.sync_goal("req-r1", ep, 2, 2, "G_R1", {"maxStepCm": 8.0}, arm_id="right")
        obs_r = ex.capture_observation()
        obs_r["cameraViews"] = {"hand_camera": {"rgb": rgb_blank}, "base_camera": {"rgb": rgb_blank}}
        b64_r = mosaic_jpeg_b64(obs_r, sensor=obs_r["sensor"], raw_observation=obs_r, show_hud=True)

        # Left and right dual-arm HUD mosaics must differ (LEFT WRIST cyan vs RIGHT WRIST amber + active L/R ring)
        self.assertNotEqual(b64_l, b64_r)


if __name__ == "__main__":
    unittest.main()
