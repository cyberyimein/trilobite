import math
import unittest
from unittest.mock import Mock

from pc_server.maniskill_env import CameraCalibration, ManiSkillBackend, MockSimBackend
from pc_server.motion_controller import MotionController, MotionError
from pc_server.reflex_engine import ReflexEngine


class MotionFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.backend = MockSimBackend()
        self.backend.reset("feedback")
        self.motion = MotionController()
        self.reflex = ReflexEngine()

    def execute_op(self, op, args=()):
        return self.motion.execute(op, args, self.backend, self.reflex)

    def test_invalid_motion_never_steps(self):
        for op, args in [
            ("descend", [1]), ("descend", [0]), ("descend", [-1, 2, 3]),
            ("rotate", [181]), ("move_delta", [1, 0, 0, -1]),
            ("move_to", [0, 0, 15, 1, 1]), ("home", [1]),
        ]:
            with self.subTest(op=op, args=args):
                with self.assertRaisesRegex(MotionError, "invalid_arguments"):
                    self.execute_op(op, args)
        self.assertEqual(self.backend.clock.physics_steps, 0)

    def test_unreached_translation_fails(self):
        self.backend.move_tcp = Mock(return_value=True)
        with self.assertRaisesRegex(MotionError, "position_not_reached"):
            self.execute_op("move_delta", [2, 0, 0])

    def test_home_checks_collision_on_wrist_correction(self):
        self.backend.home_rpy_deg = (0, 0, 45)
        move = self.backend.move_tcp
        self.backend.move_tcp = lambda target, control: move(target, {})
        def collide(target, control):
            self.backend.contact_force_n = 25
            return True
        self.backend.orient_tcp = Mock(side_effect=collide)
        with self.assertRaisesRegex(MotionError, "COLLISION_ESTOP"):
            self.execute_op("home")
        self.backend.orient_tcp.assert_called_once()
        self.assertTrue(self.reflex.locked)

    def test_home_requires_orientation(self):
        self.backend.home_rpy_deg = (0, 0, 45)
        move = self.backend.move_tcp
        self.backend.move_tcp = lambda target, control: move(target, {})
        self.backend.orient_tcp = Mock(return_value=True)
        with self.assertRaisesRegex(MotionError, "orientation_not_reached"):
            self.execute_op("home")

    def test_rotation_reports_actual_translation(self):
        rotate = self.backend.rotate_tcp
        def drifting_rotate(angle, control):
            self.backend.ee_pos_cm = (0.2, 0, 15)
            return rotate(angle, control)
        self.backend.rotate_tcp = drifting_rotate
        self.assertEqual(self.execute_op("rotate", [5])["deltaCm"], [0.2, 0, 0])

    def test_half_turn_has_nonzero_axis(self):
        for target in [(0, 0, 180), (180, 0, 90)]:
            delta = ManiSkillBackend._base_rot_delta_deg((0, 0, 0), target)
            self.assertAlmostEqual(math.hypot(*delta), 180, places=4)

    def test_orientation_preserves_gripper_force_target(self):
        backend = ManiSkillBackend.__new__(ManiSkillBackend)
        backend.ee_rpy_deg = (0, 0, 0)
        backend.grasped = True
        backend.hold_force_cap_n = 10
        backend._step_action = Mock(return_value=True)
        control = {"gripperForceTargetN": 3}
        backend.rotate_tcp(2, control)
        backend.orient_tcp((0, 0, 3), control)
        for call in backend._step_action.call_args_list:
            self.assertAlmostEqual(call.args[1], -0.3)

    def test_clearance_rejects_foreground_and_resolves_substep_height(self):
        cal = CameraCalibration(100, 100, 128, 128, 256, 256,
            T_base_cam=((1,0,0,0),(0,-1,0,0),(0,0,-1,15),(0,0,0,1)))
        for depth, expected in [(4, (None, None)), (10.83, (4.17, 3.83)), (15, (0, 8))]:
            cal.depth_sampler = lambda u, v: depth
            with self.subTest(depth=depth):
                self.assertEqual(cal.measure_tcp_clearance((0, 0, 8)), expected)
                self.assertEqual(self.motion.measure_tcp_clearance(cal, (0, 0, 8)), expected)

    def test_invalid_calibration_cannot_generate_motion(self):
        obs = self.backend.capture_observation()
        obs["calibration"].scale_x = 0
        with self.assertRaisesRegex(MotionError, "calibration_missing"):
            self.motion.align_pixel(128, 128, obs)

    def test_mock_depth_is_visible_surface_even_at_center(self):
        self.backend.set_cube_pose((0, 0, 2))
        cal = self.backend.capture_observation()["calibration"]
        self.assertEqual(cal.depth_at(128, 128), 11)
        self.assertEqual(cal.depth_at(129, 128), 11)

    def test_crosshair_uses_same_surface_as_telemetry(self):
        from pc_server.server import _project_tcp_crosshair
        cal = CameraCalibration(100, 100, 128, 128, 256, 256,
            T_base_cam=((1,0,0,0),(0,-1,0,-4),(0,0,-1,15),(0,0,0,1)),
            depth_sampler=lambda u, v: 10.83)
        pos = (0, 0, 8)
        surface, _ = cal.measure_tcp_clearance(pos)
        pixel = _project_tcp_crosshair({"calibration": cal}, {"eePosCm": pos}, 256, 256)
        self.assertEqual(pixel, (128, round(128 - 400 / 10.83)))
        self.assertEqual(surface, 4.17)

    def test_nonfinite_feedback_cannot_complete(self):
        def corrupt(target, control):
            self.backend.ee_pos_cm = (math.nan, 0, 15)
            return True
        self.backend.move_tcp = corrupt
        with self.assertRaisesRegex(MotionError, "invalid_feedback"):
            self.execute_op("move_delta", [1, 0, 0])

    def test_existing_contact_stops_before_first_descent_step(self):
        self.backend.contact_force_n = 3
        result = self.execute_op("descend", [-2])
        self.assertEqual(result["note"], "CONTACT_STOP")
        self.assertEqual(result["deltaCm"], [0, 0, 0])
        self.assertEqual(self.backend.clock.physics_steps, 0)

    def test_existing_hard_contact_locks_before_descent(self):
        self.backend.contact_force_n = 20
        with self.assertRaisesRegex(MotionError, "COLLISION_ESTOP"):
            self.execute_op("descend", [-2])
        self.assertTrue(self.reflex.locked)
        self.assertEqual(self.backend.clock.physics_steps, 0)

    def test_vision_alignment_does_not_disclose_measurement(self):
        self.backend.set_observation_mode("vision")
        result = self.motion.execute("align_pixel", [128, 128], self.backend, self.reflex,
                                     self.backend.capture_observation())
        self.assertNotIn("measurement", result)
