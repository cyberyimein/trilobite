import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.config.explore import EXPLORE_MAX_WALL_TIME_MS
from pc_server.maniskill_env import MockSimBackend
from pc_server.memory import BodyMemory, DynamicSpatialMemory


class P4MemoryAndExploreBoundaryTests(unittest.TestCase):
    def test_body_and_spatial_memory_full_lifecycle_sequence(self) -> None:
        """Section 4.2: grasp -> repeated reads -> slip -> release (restores anchor) -> re-grasp -> reset."""
        world = DynamicSpatialMemory()
        body = BodyMemory()

        world.apply_patch(
            {
                "upsert": [
                    {
                        "id": "peg",
                        "posCm": [10.0, 2.0, 4.0],
                        "source": "base_rgbd",
                        "axis3D": [1.0, 0.0, 0.0],
                        "endpointsCm": [[5.0, 2.0, 4.0], [15.0, 2.0, 4.0]],
                    }
                ]
            },
            observation_id=1,
        )
        self.assertEqual(len(world.snapshot()), 1)

        # 1. Grasp migrates World anchor -> BodyMemory
        body.on_grasp_established(
            tcp_pos_cm=(10.0, 2.0, 4.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=2.0,
            observation_id=2,
            world_memory=world,
        )
        self.assertEqual(len(world.snapshot()), 0, "Grasped anchor must migrate out of World Memory")
        self.assertIsNotNone(body.held_object)
        self.assertEqual(body.held_object.id, "peg")

        # 2. Repeated build_snapshot reads without subscriber remain stable & idempotent
        s1 = body.build_snapshot(
            tcp_pos_cm=(12.0, 3.0, 8.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=2.0,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=3,
            world_memory=world,
        )
        s2 = body.build_snapshot(
            tcp_pos_cm=(12.0, 3.0, 8.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=2.0,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=4,
            world_memory=world,
        )
        self.assertEqual(s1["heldObject"]["confidence"], "HIGH")
        self.assertEqual(s2["heldObject"]["confidence"], "HIGH")
        self.assertFalse(s2["heldObject"]["disturbed"])
        self.assertEqual(s1["heldObject"]["centerCm"], s2["heldObject"]["centerCm"])

        # 3. Slip / hard contact degrades confidence and flags disturbed
        s_slip = body.build_snapshot(
            tcp_pos_cm=(12.0, 3.0, 8.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=2.0,
            holding=True,
            hold_state="SLIP_COMPENSATING",
            contact_state="HARD_CONTACT",
            joint_margins_deg=None,
            observation_id=5,
            world_memory=world,
        )
        self.assertTrue(s_slip["heldObject"]["disturbed"])
        self.assertNotEqual(s_slip["heldObject"]["confidence"], "HIGH")

        # 4. Release clears held_object and restores anchor into World Memory at updated pose
        s_rel = body.build_snapshot(
            tcp_pos_cm=(12.0, 3.0, 8.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=7.5,
            holding=False,
            hold_state="OPEN",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=6,
            world_memory=world,
        )
        self.assertIsNone(s_rel["heldObject"])
        self.assertIsNone(body.held_object)
        restored = world.snapshot()
        self.assertEqual(len(restored), 1, "Releasing held object must restore World anchor")
        self.assertEqual(restored[0]["id"], "peg")
        self.assertAlmostEqual(restored[0]["posCm"][0], 12.0, places=1)
        self.assertAlmostEqual(restored[0]["posCm"][1], 3.0, places=1)

        # 5. Re-grasp at updated pose re-migrates anchor cleanly
        body.on_grasp_established(
            tcp_pos_cm=(12.0, 3.0, 8.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=2.0,
            observation_id=7,
            world_memory=world,
        )
        self.assertEqual(len(world.snapshot()), 0)
        self.assertIsNotNone(body.held_object)
        self.assertEqual(body.held_object.id, "peg")

        # 6. Reset clears both BodyMemory and DynamicSpatialMemory
        body.reset()
        world.reset()
        self.assertIsNone(body.held_object)
        self.assertEqual(world.snapshot(), [])

    def test_explore_timeout_and_return_failure_preserves_actual_endpoint(self) -> None:
        """Section 4.2: Explore timeout rejects further motion; blocked return preserves actual measured endpoint."""
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        reset = executor.reset(task="PickCube-v1")
        backend.clock.max_control_steps = 500
        ep_id = reset["episodeId"]

        start = executor.explore_start("r-exp", ep_id, 0, "", "explore boundary test")
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        obs_id = start["startObservationId"]
        start_pos = tuple(backend.ee_pos_cm)

        # Move away from start pose in two steps during EXPLORE
        move_ack1 = executor.explore_action(sid, ep_id, 0, 1, obs_id, "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(move_ack1["status"], "COMPLETED")
        obs_id = move_ack1["observationId"]
        move_ack2 = executor.explore_action(sid, ep_id, 0, 2, obs_id, "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(move_ack2["status"], "COMPLETED")
        moved_pos = tuple(backend.ee_pos_cm)
        self.assertGreater(moved_pos[0] - start_pos[0], 3.0)
        obs_id = move_ack2["observationId"]

        # Timeout check: exceeding EXPLORE_MAX_WALL_TIME_MS rejects further motion
        executor.explore.session.started_mono_ms -= EXPLORE_MAX_WALL_TIME_MS + 100.0
        timeout_ack = executor.explore_action(sid, ep_id, 0, 3, obs_id, "move_delta", [0.5, 0.0, 0.0])
        self.assertEqual(timeout_ack["status"], "FAILED")
        self.assertIn("time", str(timeout_ack.get("note", "")).lower())

        # Simulate obstacle blocking reverse return -> return fails and preserves actual measured endpoint
        orig_cf = backend.contact_force_at
        backend.contact_force_at = lambda _z: 5.0
        end_res = executor.explore_end(sid, "end-1", "timeout_return")
        backend.contact_force_at = orig_cf
        self.assertFalse(end_res["ok"])
        self.assertEqual(end_res["returnResult"], "BLOCKED")
        self.assertEqual(end_res["state"], "RECOVERY_REQUIRED")
        actual_end_pos = tuple(backend.ee_pos_cm)
        # Blocked return stopped mid-way and reported the exact actual measured pose
        self.assertGreater(actual_end_pos[0] - start_pos[0], 1.0)
        obs_pos = end_res["observation"]["sensor"]["eePosCm"]
        for i in range(3):
            self.assertAlmostEqual(obs_pos[i], actual_end_pos[i], places=2)

        # State-machine round-trip: RECOVERY_REQUIRED must synchronize ReflexEngine lock so
        # Brain sees locked=True, approves recovery, clears both states, and resumes normal execution!
        self.assertTrue(executor.reflex.locked)
        self.assertIsNotNone(executor.reflex.lock_id)
        self.assertEqual(executor.reflex.lock_reason, "EXPLORE_RETURN_FAILED")

        executor.heartbeat()
        rec = executor.request_recovery(
            request_id="rec-explore-1",
            episode_id=ep_id,
            lock_id=executor.reflex.lock_id,
        )
        self.assertTrue(rec["approved"], f"Expected recovery approval after blocked explore return: {rec}")
        self.assertFalse(executor.reflex.locked)
        self.assertEqual(executor.explore.state, "NORMAL")

        # Subsequent normal goal & motion execute cleanly without permanent deadlock
        sync = executor.sync_goal("req-post-rec", ep_id, 1, 1, "G_POST_REC", {"maxStepCm": 8.0})
        self.assertEqual(sync["goalId"], "G_POST_REC")
        fresh_obs = executor.capture_observation()
        move_rcpt = executor.submit_opcode(
            {
                "type": "opcode",
                "episodeId": ep_id,
                "epoch": 1,
                "goalId": "G_POST_REC",
                "batchId": "b-post-rec",
                "id": 99,
                "observationId": fresh_obs["observationId"],
                "validForMs": 5000,
                "dependsOn": [],
                "op": "move_delta",
                "args": [-1.0, 0.0, 0.0],
            }
        )
        self.assertEqual(move_rcpt["status"], "COMPLETED")


if __name__ == "__main__":
    unittest.main()
