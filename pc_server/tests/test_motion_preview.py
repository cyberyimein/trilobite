import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.motion_preview import preview_motion_candidates
from pc_server.reflex_engine import ReflexEngine


def _make_pitch_j6_limit_ik(j6_upper_block_deg: float = 40.0):
    """Deterministic IK stub where +pitch exhausts J6 upper near 40 deg while -pitch stays open."""

    def _ik(state, cur_pos, cur_rpy, next_pos, next_rpy):
        pitch = ((float(next_rpy[1]) + 180.0) % 360.0) - 180.0
        yaw = ((float(next_rpy[2]) + 180.0) % 360.0) - 180.0
        if next_pos[2] > 55.0:
            return None  # simulate IK_UNREACHABLE
        # J6 upper margin shrinks linearly with +pitch and crosses 3 deg right past 40 deg
        j6_upper = max(-5.0, (j6_upper_block_deg + 3.0) - pitch)
        j6_lower = max(-5.0, 110.0 + pitch)
        j4_lower = max(12.6, 40.0 - abs(pitch) * 0.25)
        j7_upper = max(-5.0, 165.0 - yaw)
        j7_lower = max(-5.0, 165.0 + yaw)
        return [
            (90.0, 90.0),
            (60.0, 60.0),
            (90.0, 90.0),
            (j4_lower, 60.0),
            (90.0, 90.0),
            (j6_lower, j6_upper),
            (j7_lower, j7_upper),
        ]

    return _ik


class MotionPreviewTests(unittest.TestCase):
    def setUp(self):
        self.backend = MockSimBackend()
        self.backend.reset("ep-preview")
        self.reflex = ReflexEngine()

    def test_zero_side_effects_invariant_across_all_outcomes(self):
        self.backend.ee_pos_cm = (8.0, 2.0, 15.0)
        self.backend.ee_rpy_deg = (180.0, 0.0, 90.0)
        self.backend._preview_ik_fn = _make_pitch_j6_limit_ik(40.0)
        self.backend.joint_margins_deg = _make_pitch_j6_limit_ik(40.0)(None, None, None, self.backend.ee_pos_cm, self.backend.ee_rpy_deg)

        before_state = (
            self.backend.clock.physics_steps,
            self.backend.clock.control_steps,
            self.backend.ee_pos_cm,
            self.backend.ee_rpy_deg,
            self.backend.grip_width_cm,
            self.backend.contact_force_n,
            len(self.reflex.events),
            self.reflex.locked,
        )

        res = preview_motion_candidates(
            self.backend,
            self.reflex,
            [
                {"id": "j6_blocked", "steps": [{"op": "orient", "args": [180, 85, 90]}]},
                {"id": "j6_clear", "steps": [{"op": "orient", "args": [180, -85, 90]}]},
                # Workspace clamped edge (should NOT emit WORKSPACE_CLAMPED into reflex.events!)
                {"id": "ws_clamped", "steps": [{"op": "move_to", "args": [self.reflex.workspace[0][1] + 0.5, 0.0, 15.0]}]},
                # Workspace rejected far outside bounds
                {"id": "ws_rejected", "steps": [{"op": "move_to", "args": [90.0, 0.0, 15.0]}]},
            ],
            episode_id="ep-preview",
            observation_id=42,
        )

        after_state = (
            self.backend.clock.physics_steps,
            self.backend.clock.control_steps,
            self.backend.ee_pos_cm,
            self.backend.ee_rpy_deg,
            self.backend.grip_width_cm,
            self.backend.contact_force_n,
            len(self.reflex.events),
            self.reflex.locked,
        )
        self.assertEqual(before_state, after_state)
        self.assertTrue(res["ok"])
        self.assertFalse(res["collisionChecked"])
        self.assertEqual(res["physicsStep"], 0)
        self.assertEqual(res["observationId"], 42)

        by_id = {r["id"]: r for r in res["results"]}
        self.assertFalse(by_id["j6_blocked"]["reachable"])
        self.assertEqual(by_id["j6_blocked"]["blockedReason"], "JOINT_LIMIT")
        self.assertEqual(by_id["j6_blocked"]["failedStepIndex"], 0)
        self.assertEqual(by_id["j6_blocked"]["limitingJoint"]["joint"], 6)
        self.assertEqual(by_id["j6_blocked"]["limitingJoint"]["side"], "upper")
        self.assertAlmostEqual(by_id["j6_blocked"]["reachedRpyDeg"][1], 40.0, delta=5.0)
        self.assertLess(by_id["j6_blocked"]["reachedFraction"], 1.0)

        self.assertTrue(by_id["j6_clear"]["reachable"])
        self.assertEqual(by_id["j6_clear"]["completedSteps"], 1)
        self.assertIsNone(by_id["j6_clear"]["failedStepIndex"])
        self.assertAlmostEqual(by_id["j6_clear"]["reachedRpyDeg"][1], -85.0, delta=0.5)
        self.assertGreaterEqual(by_id["j6_clear"]["minJointMarginDeg"], 12.0)

        self.assertTrue(by_id["ws_clamped"]["workspaceClamped"])
        self.assertEqual(by_id["ws_rejected"]["blockedReason"], "WORKSPACE_REJECTED")
        self.assertFalse(by_id["ws_rejected"]["reachable"])

    def test_multistep_chained_pregrasp_to_flip_and_move_ee(self):
        self.backend.ee_pos_cm = (5.0, 0.0, 15.0)
        self.backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.backend._preview_ik_fn = _make_pitch_j6_limit_ik(40.0)

        res = preview_motion_candidates(
            self.backend,
            self.reflex,
            [
                {
                    "id": "rotate_descend_lift_flip_neg",
                    "steps": [
                        {"op": "rotate", "args": [90]},
                        {"op": "descend", "args": [-8]},
                        {"op": "move_delta", "args": [0, 0, 12]},
                        {"op": "orient", "args": [180, -85, 90]},
                    ],
                },
                {
                    "id": "move_ee_after_yaw",
                    "steps": [
                        {"op": "rotate", "args": [90]},
                        {"op": "move_ee", "args": [4, 0, 0]},
                    ],
                },
            ],
        )
        by_id = {r["id"]: r for r in res["results"]}
        chain = by_id["rotate_descend_lift_flip_neg"]
        self.assertTrue(chain["reachable"])
        self.assertEqual(chain["completedSteps"], 4)
        self.assertEqual(chain["reachedPosCm"], [5.0, 0.0, 19.0])
        self.assertEqual(chain["reachedRpyDeg"], [180.0, -85.0, 90.0])

        # With roll=180, pitch=0, yaw=90: local +X maps to base +Y!
        ee_res = by_id["move_ee_after_yaw"]
        self.assertTrue(ee_res["reachable"])
        self.assertAlmostEqual(ee_res["reachedPosCm"][0], 5.0, places=1)
        self.assertAlmostEqual(ee_res["reachedPosCm"][1], 4.0, places=1)

    def test_ik_unreachable_reports_last_valid_pose(self):
        self.backend.ee_pos_cm = (0.0, 0.0, 35.0)
        self.reflex.workspace = ((-40.0, 40.0), (-40.0, 40.0), (0.0, 70.0))
        self.backend._preview_ik_fn = _make_pitch_j6_limit_ik(40.0)
        res = preview_motion_candidates(
            self.backend,
            self.reflex,
            [{"id": "too_high", "steps": [{"op": "move_to", "args": [0.0, 0.0, 65.0]}]}],
        )
        r = res["results"][0]
        self.assertFalse(r["reachable"])
        self.assertEqual(r["blockedReason"], "IK_UNREACHABLE")
        self.assertLessEqual(r["reachedPosCm"][2], 55.0)
        self.assertGreater(r["reachedPosCm"][2], 50.0)

    def test_keep_level_clamps_orient_roll_pitch(self):
        self.backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.backend._preview_ik_fn = _make_pitch_j6_limit_ik(40.0)
        res = preview_motion_candidates(
            self.backend,
            self.reflex,
            [{"id": "try_pitch", "steps": [{"op": "orient", "args": [180, 85, 45]}]}],
            keep_level=True,
        )
        r = res["results"][0]
        self.assertTrue(r["reachable"])
        # Because keep_level clamped pitch back to 0.0, J6 upper did not trigger and yaw reached 45
        self.assertEqual(r["reachedRpyDeg"], [180.0, 0.0, 45.0])

    def test_whitelist_and_vision_mode_rejection(self):
        executor = ActionExecutor(self.backend)
        ep = executor.reset("ep-v")["episodeId"]

        for bad_candidates in [
            [],
            [{"id": "bad_grip", "steps": [{"op": "grip", "args": ["hold"]}]}],
            [{"id": "bad_home", "steps": [{"op": "home", "args": []}]}],
            [{"id": "bad_descend", "steps": [{"op": "descend", "args": [5]}]}],
            [{"id": f"c{i}", "steps": [{"op": "rotate", "args": [10]}]} for i in range(5)],
        ]:
            res = executor.preview_motion(ep, bad_candidates)
            self.assertFalse(res["ok"])
            self.assertFalse(res["collisionChecked"])

        self.backend.set_observation_mode("vision")
        res = executor.preview_motion(ep, [{"id": "ok_op", "steps": [{"op": "rotate", "args": [30]}]}])
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "vision_mode_disabled")

    def test_explore_readonly_preview_motion_allows_descend_and_orient_without_moving(self):
        executor = ActionExecutor(self.backend)
        ep = executor.reset("ep-exp")["episodeId"]
        executor.sync_goal("sync-g1", ep, 1, 1, "G1", {"maxStepCm": 8.0})
        self.backend._preview_ik_fn = _make_pitch_j6_limit_ik(40.0)
        start = executor.explore_start("req-1", ep, 1, "G1", "Check grasp + flip kinematics", True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        obs_id = start["startObservationId"]
        traj_before = len(executor.explore.session.trajectory)
        phys_before = self.backend.clock.physics_steps

        ack = executor.explore_action(
            sid,
            ep,
            1,
            1,
            obs_id,
            "preview_motion",
            [
                {
                    "id": "yaw_pos_flip_pos",
                    "steps": [
                        {"op": "rotate", "args": [90]},
                        {"op": "descend", "args": [-8]},
                        {"op": "move_delta", "args": [0, 0, 12]},
                        {"op": "orient", "args": [180, 85, 90]},
                    ],
                },
                {
                    "id": "yaw_pos_flip_neg",
                    "steps": [
                        {"op": "rotate", "args": [90]},
                        {"op": "descend", "args": [-8]},
                        {"op": "move_delta", "args": [0, 0, 12]},
                        {"op": "orient", "args": [180, -85, 90]},
                    ],
                },
            ],
        )
        self.assertEqual(ack["status"], "COMPLETED")
        self.assertEqual(ack["note"], "PREVIEWED")
        self.assertEqual(self.backend.clock.physics_steps, phys_before)
        self.assertEqual(executor.explore.session.actions_executed, 0)
        self.assertEqual(len(executor.explore.session.trajectory), traj_before)
        preview = ack["motionPreview"]
        self.assertTrue(preview["ok"])
        self.assertFalse(preview["collisionChecked"])
        by_id = {r["id"]: r for r in preview["results"]}
        self.assertFalse(by_id["yaw_pos_flip_pos"]["reachable"])
        self.assertTrue(by_id["yaw_pos_flip_neg"]["reachable"])

        # Returning from EXPLORE still verifies cleanly since no motion occurred
        end = executor.explore_end(sid, "end-1", "done")
        self.assertTrue(end["ok"])
        self.assertEqual(end["returnResult"], "VERIFIED")

    def test_explore_region_measurement_records_real_confidence_and_camera_facing_normal(self):
        executor = ActionExecutor(self.backend)
        ep = executor.reset("ep-exp-reg")["episodeId"]
        executor.sync_goal("sync-g1", ep, 1, 1, "G1", {"maxStepCm": 8.0})
        start = executor.explore_start("req-reg", ep, 1, "G1", "Measure region confidence", True)
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        obs_id = start["startObservationId"]

        ack = executor.explore_action(sid, ep, 1, 1, obs_id, "measure_pixel", ["wrist", 256, 256, 12])
        self.assertEqual(ack["status"], "COMPLETED")
        region = ack.get("regionMeasurement")
        self.assertIsNotNone(region)
        self.assertTrue(region["surfaces"])
        surf = region["surfaces"][0]
        self.assertIsNotNone(surf.get("normalBase"))
        # Flat tabletop/cube top viewed from above must point +Z toward camera, never -Z
        self.assertGreater(surf["normalBase"][2], 0.9)
        mid = surf["measurementId"]

        end = executor.explore_end(sid, "end-reg", "done")
        self.assertTrue(end["ok"])
        summary_ack = executor.explore_summary({
            "sessionId": sid,
            "episodeId": ep,
            "observations": [{"object": "surface_a", "measurementId": mid}],
        })
        self.assertTrue(summary_ack["ok"])
        obs_list = summary_ack["summary"]["observations"]
        self.assertEqual(len(obs_list), 1)
        self.assertIn(obs_list[0]["confidence"], ("high", "medium", "low"))
        self.assertNotEqual(obs_list[0]["confidence"], "unknown")
        self.assertIn("coverage", obs_list[0])


if __name__ == "__main__":
    unittest.main()
