"""D0/D1/D2 unit tests for dual-arm coordinate transforms, single-clock joint stepping, lock isolation, and scripted stacking."""

from __future__ import annotations

import math
import unittest

from pc_server.backend.dual_arm import DualArmMockBackend
from pc_server.dual_arm_executor import DualArmWorldExecutor


class DualArmExecutorTests(unittest.TestCase):
    def test_world_base_coordinate_transforms_round_trip(self) -> None:
        backend = DualArmMockBackend()
        left = backend.arm_descriptors["left"]
        right = backend.arm_descriptors["right"]

        # Left arm base is at (0, -75, 0) rotated +90 deg around Z -> +X_base maps to +Y_world
        d_left_world = left.delta_base_to_world_cm((10.0, 0.0, 0.0))
        self.assertAlmostEqual(d_left_world[0], 0.0, places=4)
        self.assertAlmostEqual(d_left_world[1], 10.0, places=4)
        self.assertAlmostEqual(d_left_world[2], 0.0, places=4)

        # Right arm base is at (0, +75, 0) rotated -90 deg around Z -> +X_base maps to -Y_world
        d_right_world = right.delta_base_to_world_cm((10.0, 0.0, 0.0))
        self.assertAlmostEqual(d_right_world[0], 0.0, places=4)
        self.assertAlmostEqual(d_right_world[1], -10.0, places=4)

        # Round-trip point conversion for both arms
        pt_world = (5.5, -12.25, 14.0)
        for desc in (left, right):
            pt_base = desc.point_world_to_base_cm(pt_world)
            pt_back = desc.point_base_to_world_cm(pt_base)
            self.assertLess(math.dist(pt_world, pt_back), 1e-6)

    def test_d1_left_moves_right_steady_right_moves_left_steady_and_single_step_per_control(self) -> None:
        backend = DualArmMockBackend()
        ex = DualArmWorldExecutor(backend)
        ep = ex.reset("d1-iso")["episodeId"]
        ex.sync_goal(arm_id="left", request_id="gl1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_L1")
        ex.sync_goal(arm_id="right", request_id="gr1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_R1")

        # Missing armId must be rejected
        bad = ex.submit_opcode({"episodeId": ep, "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [2, 0, 0]})
        self.assertEqual(bad["status"], "FAILED")
        self.assertEqual(bad["note"], "missing_or_invalid_arm_id")
        self.assertEqual(backend.env_step_count, 0)

        # Move left arm +4cm in base X (= +4cm world Y) -> right arm must not move
        r0 = backend.get_arm_telemetry("right").tcp_world_cm
        l0 = backend.get_arm_telemetry("left").tcp_world_cm
        rec_l = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [4.0, 0.0, 0.0]})
        self.assertEqual(rec_l["status"], "COMPLETED")
        l1 = backend.get_arm_telemetry("left").tcp_world_cm
        r1 = backend.get_arm_telemetry("right").tcp_world_cm
        self.assertAlmostEqual(l1[1] - l0[1], 4.0, places=3)
        self.assertEqual(r1, r0)
        self.assertEqual(backend.env_step_count, backend.clock.control_steps)

        # Duplicate actionId with same payload returns cached receipt without stepping; conflicting payload fails
        steps_before = backend.env_step_count
        rec_dup = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [4.0, 0.0, 0.0]})
        self.assertEqual(rec_dup["status"], "COMPLETED")
        self.assertEqual(backend.env_step_count, steps_before)
        rec_conflict = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [6.0, 0.0, 0.0]})
        self.assertEqual(rec_conflict["status"], "FAILED")
        self.assertEqual(rec_conflict["note"], "action_id_conflict")
        self.assertEqual(backend.env_step_count, steps_before)

        # Move right arm +4cm in base X (= -4cm world Y) -> left arm must not move
        rec_r = ex.submit_opcode({"episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "id": 1, "op": "move_delta", "args": [4.0, 0.0, 0.0]})
        self.assertEqual(rec_r["status"], "COMPLETED")
        l2 = backend.get_arm_telemetry("left").tcp_world_cm
        r2 = backend.get_arm_telemetry("right").tcp_world_cm
        self.assertEqual(l2, l1)
        self.assertAlmostEqual(r2[1] - r1[1], -4.0, places=3)
        self.assertEqual(backend.env_step_count, backend.clock.control_steps)

    def test_d1_collision_lock_cannot_be_bypassed_by_switching_arm(self) -> None:
        backend = DualArmMockBackend()
        ex = DualArmWorldExecutor(backend)
        ep = ex.reset("d1-lock")["episodeId"]
        ex.sync_goal(arm_id="left", request_id="gl1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_L1")
        ex.sync_goal(arm_id="right", request_id="gr1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_R1")

        backend.set_contact_force("left", 25.0)
        rec_estop = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_L1", "id": 1, "op": "move_delta", "args": [2.0, 0.0, 0.0]})
        self.assertEqual(rec_estop["status"], "FAILED")
        self.assertEqual(rec_estop["note"], "COLLISION_ESTOP")
        self.assertTrue(ex.world_locked)

        # Trying to move right arm while world is locked must be rejected without stepping
        steps_before = backend.env_step_count
        rec_right = ex.submit_opcode({"episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_R1", "id": 1, "op": "move_delta", "args": [2.0, 0.0, 0.0]})
        self.assertEqual(rec_right["status"], "FAILED")
        self.assertEqual(rec_right["note"], "world_reflex_locked")
        self.assertEqual(backend.env_step_count, steps_before)

    def test_d2_scripted_turn_taking_two_robot_stack_cube(self) -> None:
        backend = DualArmMockBackend()
        ex = DualArmWorldExecutor(backend)
        ep = ex.reset("d2-stack")["episodeId"]
        ex.sync_goal(arm_id="right", request_id="gr1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_RIGHT_PLACE_B")
        ex.sync_goal(arm_id="left", request_id="gl1", episode_id=ep, epoch=1, goal_seq=1, goal_id="G_LEFT_STACK_A")

        # 1) Right arm picks cubeB at (0, 12, 2), places at target (0, 0, 2), and retreats
        for idx, (op, args) in enumerate([
            ("move_to_world", [0.0, 12.0, 2.0]),
            ("grip", ["hold"]),
            ("move_to_world", [0.0, 12.0, 10.0]),
            ("move_to_world", [0.0, 0.0, 10.0]),
            ("move_to_world", [0.0, 0.0, 2.5]),
            ("grip", ["release"]),
            ("move_to_world", [0.0, 15.0, 16.0]),
        ], start=1):
            r = ex.submit_opcode({"episodeId": ep, "armId": "right", "epoch": 1, "goalId": "G_RIGHT_PLACE_B", "id": idx, "op": op, "args": args})
            self.assertEqual(r["status"], "COMPLETED", f"right step {idx} failed: {r}")

        # 2) Left arm picks cubeA at (0, -12, 2), stacks on top of cubeB at (0, 0, 6), and releases
        for idx, (op, args) in enumerate([
            ("move_to_world", [0.0, -12.0, 2.0]),
            ("grip", ["hold"]),
            ("move_to_world", [0.0, -12.0, 12.0]),
            ("move_to_world", [0.0, 0.0, 12.0]),
            ("move_to_world", [0.0, 0.0, 6.5]),
            ("grip", ["release"]),
            ("move_to_world", [0.0, -12.0, 16.0]),
        ], start=1):
            r = ex.submit_opcode({"episodeId": ep, "armId": "left", "epoch": 1, "goalId": "G_LEFT_STACK_A", "id": idx, "op": op, "args": args})
            self.assertEqual(r["status"], "COMPLETED", f"left step {idx} failed: {r}")

        ev = ex.evaluate()
        self.assertTrue(ev["success"], f"Expected scripted dual-arm stack to succeed, got: {ev}")
        self.assertEqual(ev["score"], 1)
        self.assertEqual(backend.env_step_count, backend.clock.control_steps)


if __name__ == "__main__":
    unittest.main()
