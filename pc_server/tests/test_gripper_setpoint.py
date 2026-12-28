import unittest
from types import SimpleNamespace

from pc_server.backend.maniskill import ManiSkillBackend


def _make_stub_backend() -> ManiSkillBackend:
    backend = ManiSkillBackend.__new__(ManiSkillBackend)
    backend.clock = SimpleNamespace(sealed=False, termination_reason=None)
    backend.active_arm_id = "arm"
    backend.is_dual_arm = False
    backend.grasped = False
    backend.grip_width_cm = 8.0
    backend.hold_force_cap_n = 14.0
    backend.ee_pos_cm = (0.0, 0.0, 15.0)
    backend.ee_rpy_deg = (180.0, 0.0, 0.0)
    backend._arm_gripper_setpoint = {}
    backend._recorded_grippers = []

    def fake_step_action(delta, gripper, rpy_delta=(0.0, 0.0, 0.0), gentle=False):
        backend._recorded_grippers.append(float(gripper))
        target_width = (float(gripper) + 1.0) * 4.0
        # Simulate gradual PD convergence (2 cm per control step)
        diff = target_width - backend.grip_width_cm
        step = max(-2.0, min(2.0, diff))
        backend.grip_width_cm = round(backend.grip_width_cm + step, 4)
        return True

    def fake_env_step_action(delta, gripper):
        return fake_step_action(delta, gripper)

    backend._step_action = fake_step_action
    backend._env_step_action = fake_env_step_action
    backend._refresh_robot_state = lambda: None
    backend._settle_gripper = lambda *, opening: "OPEN" if opening else None
    backend._is_grasping = lambda: False
    backend._read_grip_width_cm = lambda: backend.grip_width_cm
    return backend


class GripperSetpointTests(unittest.TestCase):
    def test_set_gripper_settles_and_persists_across_motion_and_idle(self) -> None:
        backend = _make_stub_backend()
        backend.set_gripper(0.2)
        expected_cmd = 0.2 * 2.0 - 1.0  # -0.6 -> target width 1.6 cm
        self.assertAlmostEqual(backend.grip_width_cm, 1.6, places=2)
        self.assertGreater(len(backend._recorded_grippers), 1)
        self.assertTrue(all(abs(g - expected_cmd) < 1e-6 for g in backend._recorded_grippers))

        # Subsequent motion and idle steps must keep the setpoint instead of snapping back to 1.0 (OPEN)
        backend._recorded_grippers.clear()
        backend.move_tcp((1.0, 0.0, 15.0), {"gripper": "open"})
        backend.idle_control_step({"gripper": "open"})
        self.assertEqual(len(backend._recorded_grippers), 2)
        self.assertAlmostEqual(backend._recorded_grippers[0], expected_cmd, places=6)
        self.assertAlmostEqual(backend._recorded_grippers[1], expected_cmd, places=6)

        # Release clears the setpoint and restores default open (1.0)
        backend.release_object()
        self.assertAlmostEqual(backend._motion_gripper({"gripper": "open"}), 1.0, places=6)

    def test_set_gripper_setpoint_is_isolated_per_arm_and_overridden_by_hold(self) -> None:
        backend = _make_stub_backend()
        backend.active_arm_id = "left"
        backend.set_gripper(0.0)
        self.assertAlmostEqual(backend._motion_gripper({"gripper": "open"}), -1.0, places=6)

        # Switching to right arm must NOT inherit left arm's setpoint
        backend.active_arm_id = "right"
        self.assertAlmostEqual(backend._motion_gripper({"gripper": "open"}), 1.0, places=6)

        # Switching back to left arm keeps left's setpoint, and hold_object clears it
        backend.active_arm_id = "left"
        self.assertAlmostEqual(backend._motion_gripper({"gripper": "open"}), -1.0, places=6)
        backend.hold_object("normal")
        self.assertAlmostEqual(backend._motion_gripper({"gripper": "open"}), 1.0, places=6)

    def test_base_centered_workspace_allows_rollball_and_rejects_far_points(self) -> None:
        from pc_server.reflex.engine import ReflexEngine

        backend = _make_stub_backend()
        backend.env = SimpleNamespace(
            unwrapped=SimpleNamespace(
                agent=SimpleNamespace(
                    robot=SimpleNamespace(pose=SimpleNamespace(p=[-0.10, 1.00, 0.0]))
                )
            )
        )
        backend._unbatch = lambda v: v
        bounds = backend.get_arm_workspace_bounds("arm")
        self.assertIsNotNone(bounds)
        reflex = ReflexEngine(workspace=bounds)
        # RollBall-v1 ball at (5.5, 64.6, 3.5) cm is right in front of base (-10, 100, 0)
        clamped, note = reflex.guard_workspace((5.5, 64.6, 3.5))
        self.assertIsNone(note)
        self.assertEqual(clamped, (5.5, 64.6, 3.5))
        with self.assertRaisesRegex(ValueError, "WORKSPACE_REJECTED"):
            reflex.guard_workspace((5.5, 250.0, 3.5))

    def test_micro_move_free_air_pd_sag_never_triggers_false_hard_stall(self) -> None:
        from pc_server.backend.mock import MockSimBackend
        from pc_server.motion.controller import MotionController, MotionError
        from pc_server.reflex.engine import ReflexEngine

        backend = MockSimBackend()
        backend.reset("micro-sag")
        controller = MotionController()
        reflex = ReflexEngine()
        orig_move = backend.move_tcp

        def saggy_move(target, control=None):
            # 0.20 cm steady-state gravity sag in free air (contact_force_n = 0.0)
            ok = orig_move((target[0], target[1], target[2] - 0.20), control)
            backend.contact_force_n = 0.0
            backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
            return ok

        backend.move_tcp = saggy_move  # type: ignore[method-assign]
        for delta in ([0.40, -0.05, 0.30], [0.06, 0.45, 0.0]):
            try:
                controller.execute("move_delta", delta, backend, reflex)
            except MotionError as err:
                # May report non-locking position_not_reached, never HARD_STALL / REFLEX_LOCKED
                self.assertEqual(str(err), "position_not_reached")
            self.assertFalse(reflex.locked, "Free-air micro-move PD sag must never lock HARD_STALL")
            self.assertFalse(any(ev.get("code") == "HARD_STALL" for ev in reflex.events))

    def test_single_arm_rotated_base_transforms_world_delta_to_base_frame(self) -> None:
        import math
        import sys
        from unittest.mock import patch

        backend = _make_stub_backend()
        # Base rotated -90 deg around Z (facing -Y in world, like RollBall-v1)
        half = -math.pi / 4.0
        backend.env = SimpleNamespace(
            unwrapped=SimpleNamespace(
                agent=SimpleNamespace(
                    robot=SimpleNamespace(
                        pose=SimpleNamespace(
                            p=[-0.10, 1.00, 0.0],
                            q=[math.cos(half), 0.0, 0.0, math.sin(half)],
                        )
                    )
                )
            )
        )
        backend._init_arm_descriptors()
        self.assertFalse(backend.is_dual_arm)
        self.assertIsNotNone(backend._active_arm_descriptor())
        # World -Y move is forward (+X) in the -90 deg rotated robot base frame
        fake_np = SimpleNamespace(asarray=lambda v, dtype=None: list(v), float32=float)
        with patch.dict(sys.modules, {"numpy": fake_np}):
            action = backend._make_action((0.0, -4.0, 0.0), 1.0)
        self.assertGreater(float(action[0]), 0.5)
        self.assertAlmostEqual(float(action[1]), 0.0, places=5)
        self.assertAlmostEqual(float(action[2]), 0.0, places=5)

    def test_home_uses_backend_home_pos_cm_when_present(self) -> None:
        from pc_server.backend.mock import MockSimBackend
        from pc_server.motion.controller import MotionController
        from pc_server.reflex.engine import ReflexEngine

        backend = MockSimBackend()
        backend.reset("rollball-home")
        backend.ee_pos_cm = (-14.0, 65.0, 16.0)
        backend.home_pos_cm = (-10.0, 62.0, 18.0)
        reflex = ReflexEngine(workspace=((-100.0, 80.0), (10.0, 190.0), (0.5, 95.0)))
        controller = MotionController()
        controller.execute("home", [], backend, reflex)
        self.assertAlmostEqual(backend.ee_pos_cm[0], -10.0, delta=0.5)
        self.assertAlmostEqual(backend.ee_pos_cm[1], 62.0, delta=0.5)
        self.assertAlmostEqual(backend.ee_pos_cm[2], 18.0, delta=0.5)

    def test_insert_spiral_search_finds_offset_hole_and_seats(self) -> None:
        import math
        from pc_server.backend.mock import MockSimBackend
        from pc_server.motion.controller import MotionController
        from pc_server.reflex.engine import ReflexEngine

        backend = MockSimBackend()
        backend.reset("insert-spiral")
        backend.clock.max_control_steps = 400
        backend.ee_pos_cm = (0.0, 0.0, 12.0)
        # Simulated vertical faceplate at x = 1.0 cm with a 0.25 cm radius hole at (y=0.35, z=11.75)
        hole_y, hole_z, hole_r = 0.35, 11.75, 0.25
        orig_move = backend.move_tcp

        def hole_move(target, control=None):
            tx, ty, tz = target
            if tx > 1.0 and math.hypot(ty - hole_y, tz - hole_z) > hole_r:
                # Blocked by rigid faceplate at x = 1.0 cm with a transient 20 N spike (> force_stop_n)
                ok = orig_move((1.0, ty, tz), control)
                backend.contact_force_n = 20.0
                backend.contact_force_vector_n = (-20.0, 0.0, 0.0)
                return ok
            ok = orig_move((tx, ty, tz), control)
            backend.contact_force_n = 0.0
            backend.contact_force_vector_n = (0.0, 0.0, 0.0)
            return ok

        backend.move_tcp = hole_move  # type: ignore[method-assign]
        reflex = ReflexEngine()
        controller = MotionController()
        res = controller.execute("insert", [5.0, 0.0, 0.0, 1.0], backend, reflex)
        self.assertEqual(res["note"], "COMPLETED")
        self.assertTrue(res["holeFound"])
        self.assertGreater(res["spiralProbes"], 0)
        self.assertGreaterEqual(backend.ee_pos_cm[0], 4.7)
        self.assertFalse(reflex.locked)


if __name__ == "__main__":
    unittest.main()
