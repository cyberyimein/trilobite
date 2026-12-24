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

    def test_contact_estimator_boundaries_and_missing_force(self):
        from pc_server.contact import CONTACT_DIRS, CONTACT_STATES, estimate_contact

        cases = [
            (2.5, 1.8, 1.79, "FREE"),
            (2.5, 1.8, 1.80, "SOFT_TOUCH"),
            (2.5, 1.8, 1.81, "SOFT_TOUCH"),
            (2.5, 3.0, 2.50, "SOFT_TOUCH"),
            (2.5, 1.8, 15.00, "HARD_CONTACT"),
            (2.5, 1.8, None, "unknown"),
        ]
        for default_t, action_t, force, expected in cases:
            eff_t = min(default_t, action_t)
            out = estimate_contact(force, (0.0, 0.0, force or 0.0), touch_stop_n=eff_t, force_stop_n=15.0)
            self.assertEqual(out["contactState"], expected, f"case={(default_t, action_t, force)}")
            self.assertIn(out["contactState"], CONTACT_STATES)
            self.assertIn(out["contactDir"], CONTACT_DIRS)

    def test_immutable_observation_snapshot_and_publisher_ssot_invariants(self):
        from pc_server.action_executor import ActionExecutor
        from pc_server.server import LatestFrameBuffer, TelemetryPublisher, build_telemetry_message

        class LightTouchBackend(MockSimBackend):
            def move_tcp(self, target_cm, control=None):
                ok = super().move_tcp(target_cm, control)
                if self.ee_pos_cm[2] <= 7.0:
                    self.contact_force_n = 1.85
                    self.contact_force_vector_n = (0.0, 0.0, 1.85)
                return ok

        backend = LightTouchBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("ssot-invariants")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 7.5)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 5.0, "touchStopN": 2.5})
        executor.heartbeat()
        rcpt = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "descend", "args": [-1.0, 1.8],
        })
        self.assertEqual(rcpt["note"], "CONTACT_STOP")
        frozen_obs = executor.last_observation

        # 1) Publisher signature, frozen observation sensor, and built telemetry all agree on SOFT_TOUCH.
        pub = TelemetryPublisher(executor, LatestFrameBuffer())
        self.assertEqual(pub._state_signature()[5], "SOFT_TOUCH")
        self.assertEqual(frozen_obs["sensor"]["contactState"], "SOFT_TOUCH")
        msg_before = build_telemetry_message(executor, frozen_obs)
        self.assertEqual(msg_before["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertIn("contact_stop", msg_before["sensor"]["signals"])

        # 2) Switching goal mutates executor thresholds, but re-reading the historical observation is immutable.
        executor.sync_goal("g2", ep, 2, 2, "g2", {"maxStepCm": 5.0, "touchStopN": 2.5})
        msg_after = build_telemetry_message(executor, frozen_obs)
        self.assertEqual(msg_after["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertAlmostEqual(msg_after["sensor"]["contactForceN"], 1.85, places=2)
        self.assertIn("contact_stop", msg_after["sensor"]["signals"])

        # 3) Missing force in a historical observation must stay unknown even if live backend force is 16N.
        backend.contact_force_n = 16.0
        missing_obs = {
            "episodeId": ep, "observationId": 99, "captureMonoMs": 5000.0, "physicsStep": 5,
            "sensor": {"eePosCm": [0, 0, 10]}, "rawSummary": {"source": "mock_sensor"},
        }
        msg_missing = build_telemetry_message(executor, missing_obs)
        self.assertEqual(msg_missing["sensor"]["contactState"], "unknown")
        self.assertEqual(msg_missing["sensor"]["contactForceN"], "unknown")

    def test_config_propagation_and_ts_protocol_enum_parity(self) -> None:
        import re
        from pathlib import Path
        from pc_server.action_executor import ActionExecutor
        from pc_server.contact import CONTACT_DIRS, CONTACT_STATES
        from pc_server.server import LatestFrameBuffer, TelemetryPublisher, build_telemetry_message

        # 1) Updating reflex thresholds via sync_goal propagates consistently across all modules.
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("threshold-propagation")["episodeId"]
        backend.contact_force_n = 1.6
        backend.contact_force_vector_n = (0.0, 0.0, 1.6)
        pub = TelemetryPublisher(executor, LatestFrameBuffer())

        executor.sync_goal("g-high", ep, 1, 1, "g-high", {"touchStopN": 2.5, "forceStopN": 12.0})
        obs_high = executor.capture_observation()
        self.assertEqual(obs_high["sensor"]["contactState"], "FREE")
        self.assertEqual(pub._state_signature()[5], "FREE")
        self.assertEqual(build_telemetry_message(executor, obs_high)["sensor"]["contactState"], "FREE")

        executor.sync_goal("g-low", ep, 2, 2, "g-low", {"touchStopN": 1.5, "forceStopN": 12.0})
        obs_low = executor.capture_observation()
        self.assertEqual(obs_low["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertEqual(pub._state_signature()[5], "SOFT_TOUCH")
        self.assertEqual(build_telemetry_message(executor, obs_low)["sensor"]["contactState"], "SOFT_TOUCH")

        # 2) Python and TypeScript contact protocol enums stay in lockstep when repo root is present.
        ts_types = Path(__file__).resolve().parents[2] / "src" / "robot-types.ts"
        if ts_types.exists():
            text = ts_types.read_text(encoding="utf-8")
            cs_match = re.search(r"export type ContactState\s*=\s*([^\n]+)", text)
            cd_match = re.search(r"contactDir\?:\s*([^\n]+)", text)
            self.assertIsNotNone(cs_match)
            self.assertIsNotNone(cd_match)
            ts_states = set(re.findall(r"'([^']+)'", cs_match.group(1)))
            ts_dirs = set(re.findall(r"'([^']+)'", cd_match.group(1)))
            self.assertEqual(CONTACT_STATES, ts_states)
            self.assertEqual(CONTACT_DIRS, ts_dirs)

    def test_dual_camera_base_measure_and_align(self) -> None:
        from pc_server.action_executor import ActionExecutor

        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("dual-cam", task="StackCube-v1")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 18.0)
        backend.cube_b_pose_cm = (6.0, -4.0, 2.0)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 8.0, "speedScale": 1.0})
        executor.heartbeat()
        obs = executor.capture_observation()
        base_cal = obs["calibrations"]["base"]
        u, v = base_cal.project_base_point((6.0, -4.0, 4.0))

        rcpt_m = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "measure_pixel", "args": ["base", u, v],
        })
        self.assertEqual(rcpt_m["status"], "COMPLETED")
        meas = rcpt_m["measurement"]
        self.assertEqual(meas["camera"], "base")
        self.assertAlmostEqual(meas["xCm"], 6.0, delta=0.25)
        self.assertAlmostEqual(meas["yCm"], -4.0, delta=0.25)
        self.assertAlmostEqual(meas["surfaceZCm"], 4.0, delta=0.25)

        rcpt_a = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b2", "id": 2,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "align_pixel", "args": ["base", u, v],
        })
        self.assertEqual(rcpt_a["status"], "COMPLETED")
        self.assertAlmostEqual(backend.ee_pos_cm[0], 6.0, delta=0.35)
        self.assertAlmostEqual(backend.ee_pos_cm[1], -4.0, delta=0.35)

        rcpt_bad = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b3", "id": 3,
            "observationId": obs["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "measure_pixel", "args": ["side", u, v],
        })
        self.assertEqual(rcpt_bad["status"], "FAILED")
