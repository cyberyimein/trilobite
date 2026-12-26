"""D0/D1/D2 unit tests for dual-arm extension on the real ActionExecutor + MockSimBackend."""

from __future__ import annotations

import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.backend.arm_frame import ArmDescriptor
from pc_server.backend.mock import MockSimBackend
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


if __name__ == "__main__":
    unittest.main()
