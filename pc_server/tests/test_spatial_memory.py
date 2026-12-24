"""Unit tests for Brain-owned Dynamic Spatial Memory and attached rigid-body FK."""

from __future__ import annotations

import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.server import build_telemetry_message


class DynamicSpatialMemoryTests(unittest.TestCase):
    def test_ray_depth_visibility_occlusion_and_disturbed(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("smem-ray", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 20.0)
        backend.cube_b_pose_cm = (6.0, -4.0, 2.0)  # top surface at z=4.0
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()

        ack = executor.sync_spatial_memory("r1", ep, {
            "upsert": [{"id": "green_cube", "posCm": [6.0, -4.0, 4.0], "source": "base_rgbd", "radiusCm": 2.0}],
        })
        self.assertTrue(ack["ok"])

        # 1) Cube is physically present at (6, -4, 4): base ray matches depth -> VISIBLE
        obs1 = executor.capture_observation()
        sm1 = obs1["sensor"]["spatialMemory"]
        self.assertEqual(len(sm1), 1)
        self.assertEqual(sm1[0]["state"], "VISIBLE")
        self.assertLessEqual(sm1[0]["uncertaintyCm"], 0.25)

        # 2) Move cube_b far away so ray sees past (6, -4, 4) to tabletop (z=0) -> DISTURBED
        backend.cube_b_pose_cm = (-15.0, 15.0, 2.0)
        obs2 = executor.capture_observation()
        sm2 = obs2["sensor"]["spatialMemory"]
        self.assertEqual(sm2[0]["state"], "DISTURBED")

        # 3) Historical observation obs1 stays immutable (still VISIBLE)
        msg1 = build_telemetry_message(executor, obs1)
        self.assertEqual(msg1["sensor"]["spatialMemory"][0]["state"], "VISIBLE")

    def test_occlusion_preserves_anchor_and_contact_disturbs_nearby(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("smem-occ", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 20.0)
        backend.cube_b_pose_cm = (6.0, -4.0, 2.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()
        executor.sync_spatial_memory("r1", ep, {
            "upsert": [{"id": "green_cube", "posCm": [6.0, -4.0, 4.0], "source": "base_rgbd"}],
        })
        obs = executor.capture_observation()
        # Simulate an occluder closer to both cameras than the stored anchor
        for cal in obs["calibrations"].values():
            orig = cal.depth_sampler
            cal.depth_sampler = lambda u, v, o=orig: max(1.0, (o(u, v) or 10.0) - 5.0)
        snap = executor.spatial_memory.update_from_observation(
            obs,
            tcp_pos_cm=backend.ee_pos_cm,
            tcp_rpy_deg=backend.ee_rpy_deg,
            holding=False,
            hold_state="OPEN",
            contact_state="FREE",
        )
        self.assertEqual(snap[0]["state"], "OCCLUDED")
        self.assertEqual(snap[0]["posCm"], [6.0, -4.0, 4.0])

        # Unexpected contact near the anchor marks it DISTURBED
        backend.ee_pos_cm = (6.0, -4.0, 6.0)
        backend.contact_force_n = 4.0
        obs_hit = executor.capture_observation()
        self.assertEqual(obs_hit["sensor"]["spatialMemory"][0]["state"], "DISTURBED")

    def test_swept_motion_proximity_disturbs_anchor(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("smem-sweep", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 4.0)
        backend.cube_b_pose_cm = (4.0, 0.0, 2.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0})
        executor.heartbeat()
        executor.sync_spatial_memory("r1", ep, {
            "upsert": [{"id": "green_cube", "posCm": [4.0, 0.0, 4.0], "source": "base_rgbd"}],
        })
        obs = executor.capture_observation()
        self.assertEqual(obs["sensor"]["spatialMemory"][0]["state"], "VISIBLE")
        # Move directly through (4, 0, 4) -> swept path overlap marks DISTURBED
        rcpt = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [8.0, 0.0, 0.0],
        })
        self.assertEqual(rcpt["status"], "COMPLETED")
        self.assertEqual(executor.last_observation["sensor"]["spatialMemory"][0]["state"], "DISTURBED")

    def test_attached_tool_keypoint_rigid_body_fk_and_release_invalidation(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("smem-fk", task="PickCube-v1")["episodeId"]
        backend.ee_pos_cm = (backend.cube_pose_cm[0], backend.cube_pose_cm[1], backend.cube_pose_cm[2])
        backend.ee_rpy_deg = (0.0, 0.0, 0.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0, "holdProfile": "normal"})
        executor.heartbeat()
        obs0 = executor.capture_observation()
        # Grasp object so hold_state == HOLDING
        rcpt_g = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs0["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["hold", "normal"],
        })
        self.assertEqual(rcpt_g["status"], "COMPLETED")
        tcp0 = backend.ee_pos_cm
        # Bind tool keypoint 6 cm ahead along +X from TCP while holding
        tip0 = [tcp0[0] + 6.0, tcp0[1], tcp0[2] - 1.0]
        ack = executor.sync_spatial_memory("r-tip", ep, {
            "upsert": [{"id": "hook_tip", "posCm": tip0, "attached": True, "source": "base_rgbd"}],
        })
        self.assertTrue(ack["ok"])
        self.assertEqual(ack["spatialMemory"][0]["state"], "ATTACHED")

        # Translate (+4, -2, +5) and rotate yaw +90 deg: local (+6, 0, -1) rotates to (0, +6, -1)
        obs1 = executor.capture_observation()
        executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b2", "id": 2,
            "observationId": obs1["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [4.0, -2.0, 5.0],
        })
        obs2 = executor.capture_observation()
        executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b3", "id": 3,
            "observationId": obs2["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "rotate", "args": [90.0],
        })
        obs3 = executor.last_observation
        entry = obs3["sensor"]["spatialMemory"][0]
        self.assertEqual(entry["state"], "ATTACHED")
        expected_tip = (backend.ee_pos_cm[0], backend.ee_pos_cm[1] + 6.0, backend.ee_pos_cm[2] - 1.0)
        err = math.dist(tuple(entry["posCm"]), expected_tip)
        self.assertLess(err, 0.15, f"FK error too high: got {entry['posCm']} expected {expected_tip}")

        # Release grip -> attached tool keypoint automatically turns DISTURBED and detached
        executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b4", "id": 4,
            "observationId": obs3["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "grip", "args": ["release"],
        })
        entry_after = executor.last_observation["sensor"]["spatialMemory"][0]
        self.assertEqual(entry_after["state"], "DISTURBED")
        self.assertFalse(entry_after["attached"])

    def test_vision_mode_hides_spatial_memory(self) -> None:
        backend = MockSimBackend(observation_mode="vision")
        executor = ActionExecutor(backend)
        ep = executor.reset("smem-vis")["episodeId"]
        ack = executor.sync_spatial_memory("r1", ep, {
            "upsert": [{"id": "green_cube", "posCm": [6.0, -4.0, 4.0]}],
        })
        self.assertFalse(ack["ok"])
        obs = executor.capture_observation()
        msg = build_telemetry_message(executor, obs)
        self.assertEqual(msg["sensor"]["spatialMemory"], "unknown")


if __name__ == "__main__":
    unittest.main()
