import unittest

from pc_server.maniskill_env import MockSimBackend, ManiSkillBackend
from pc_server.motion_controller import MotionController, MotionError
from pc_server.reflex_engine import ReflexEngine, HoldState
from pc_server.action_executor import ActionExecutor


class MotionReliability(unittest.TestCase):
    def setUp(self):
        self.b = MockSimBackend()
        self.b.reset("test")
        self.m = MotionController()
        self.r = ReflexEngine()

    def test_stationary_backend_never_completes_micro_commands(self):
        b = self.b
        b.move_tcp = b.rotate_tcp = b.orient_tcp = lambda *args: b.clock.step_control()
        for op, args in [
            ("move_delta", [0.07, 0, 0]),
            ("descend", [-0.1]),
            ("rotate", [-1]),
            ("orient", [180, 0, 2]),
        ]:
            with self.subTest(op=op), self.assertRaises(MotionError):
                self.m.execute(op, args, b, ReflexEngine())

    def test_orient_stationary_axis_noise_does_not_falsely_reject_converged_rotation(self):
        b = self.b
        # Reproduce real ManiSkill3 MF #29: pitch +10 deg with 0.0028/0.0003 deg initial noise on roll/yaw
        b.ee_rpy_deg = (179.9972, 0.0036, 89.9997)
        orig_orient = b.orient_tcp

        def slightly_noisy_orient(rpy, control=None):
            ok = orig_orient(rpy, control)
            b.ee_rpy_deg = (rpy[0] - 0.025, rpy[1] - 0.14, rpy[2] - 0.017)
            return ok

        b.orient_tcp = slightly_noisy_orient  # type: ignore[method-assign]
        res = self.m.execute("orient", [180.0, 10.0, 90.0], b, ReflexEngine())
        self.assertEqual(res["note"], "COMPLETED")

    def test_orient_large_rotation_gets_pd_tracking_step_budget(self):
        b = self.b
        b.ee_rpy_deg = (180.0, 0.0, 90.0)

        def pd_like_orient(rpy, control=None):
            if not b.clock.step_control():
                return False
            # Simulate 20Hz PD controller moving ~2.2 deg/step toward commanded rpy
            cur = list(b.ee_rpy_deg)
            for i in range(3):
                diff = ((rpy[i] - cur[i] + 180.0) % 360.0) - 180.0
                cur[i] = ((cur[i] + max(-2.2, min(2.2, diff)) + 180.0) % 360.0) - 180.0
            b.ee_rpy_deg = tuple(cur)
            return True

        b.orient_tcp = pd_like_orient  # type: ignore[method-assign]
        res = self.m.execute("orient", [180.0, 80.0, 90.0], b, ReflexEngine())
        self.assertEqual(res["note"], "COMPLETED")
        self.assertAlmostEqual(b.ee_rpy_deg[1], 80.0, delta=1.5)

    def test_orient_at_pitch_90_gimbal_lock_uses_so3_geodesic_error(self):
        b = self.b
        # Exact reproduction of LiftPegUpright ACT #45:
        # target=(-175, 90, 94), actual=(-91.80, 89.90, 177.24) => yaw - roll matches within 0.04 deg (SO(3) err ~0.11 deg)
        b.ee_rpy_deg = (-167.13, 76.22, 102.21)

        def gimbal_lock_orient(rpy, control=None):
            if not b.clock.step_control():
                return False
            b.ee_rpy_deg = (-91.80, 89.90, 177.24)
            return True

        b.orient_tcp = gimbal_lock_orient  # type: ignore[method-assign]
        res = self.m.execute("orient", [-175.0, 90.0, 94.0], b, ReflexEngine())
        self.assertEqual(res["note"], "COMPLETED")

        # Genuinely unreached pitch (70 deg vs 90 deg => 20 deg SO(3) error) must still fail
        b.ee_rpy_deg = (-167.13, 70.0, 102.21)
        b.orient_tcp = lambda rpy, control=None: b.clock.step_control()  # type: ignore[method-assign]
        with self.assertRaises(MotionError):
            self.m.execute("orient", [-175.0, 90.0, 94.0], b, ReflexEngine())

    def test_omnidirectional_directional_touch_stop_and_retreat(self):
        b = self.b
        r = ReflexEngine()
        r.apply_goal_constraints({"touchStopN": 2.5, "speedScale": 0.3})
        b.ee_pos_cm = (0.0, 0.0, 10.0)
        orig_move = b.move_tcp

        # Virtual wall at y = +2.0 cm pushing back with -Y reaction force = -3.2 N
        def wall_move(target, control=None):
            ok = orig_move(target, control)
            if b.ee_pos_cm[1] >= 1.9:
                b.contact_force_n = 3.2
                b.contact_force_vector_n = (0.0, -3.2, 0.0)
            else:
                b.contact_force_n = 0.0
                b.contact_force_vector_n = (0.0, 0.0, 0.0)
            return ok

        b.move_tcp = wall_move  # type: ignore[method-assign]

        # 1. Push +Y into wall -> soft CONTACT_STOP without locking reflex!
        res = self.m.execute("move_delta", [0.0, 5.0, 0.0], b, r)
        self.assertEqual(res["note"], "CONTACT_STOP")
        self.assertFalse(r.locked)
        self.assertLess(b.ee_pos_cm[1], 2.6)
        self.assertGreaterEqual(b.ee_pos_cm[1], 1.9)
        self.assertEqual(self.m.last_feedback.get("contactStopDir"), "left")
        self.assertAlmostEqual(self.m.last_feedback.get("contactStopOpposingN"), 3.2, places=1)

        # 2. Pushing further +Y into the same wall immediately returns CONTACT_STOP with ~0 travel
        y_stuck = b.ee_pos_cm[1]
        res_again = self.m.execute("move_delta", [0.0, 2.0, 0.0], b, r)
        self.assertEqual(res_again["note"], "CONTACT_STOP")
        self.assertAlmostEqual(b.ee_pos_cm[1], y_stuck, places=3)
        self.assertFalse(r.locked)

        # 3. Orthogonal slide along +Z (parallel to wall) is NOT blocked by -Y normal force!
        res_slide = self.m.execute("move_delta", [0.0, 0.0, 1.5], b, r)
        self.assertEqual(res_slide["note"], "COMPLETED")
        self.assertAlmostEqual(b.ee_pos_cm[2], 11.5, places=2)

        # 4. Retreating -Y away from wall is allowed cleanly and clears contact!
        res_back = self.m.execute("move_delta", [0.0, -1.5, 0.0], b, r)
        self.assertEqual(res_back["note"], "COMPLETED")
        self.assertLess(b.ee_pos_cm[1], 1.5)
        self.assertEqual(b.contact_force_n, 0.0)

    def test_lifting_off_tabletop_is_not_blocked_by_bottom_contact(self):
        b = self.b
        r = ReflexEngine()
        r.apply_goal_constraints({"touchStopN": 2.0})
        b.ee_pos_cm = (0.0, 0.0, 3.0)
        # Tabletop pushes UP (+Z) with 3.5 N while robot holds object resting on table
        b.contact_force_n = 3.5
        b.contact_force_vector_n = (0.0, 0.0, 3.5)
        orig_move = b.move_tcp

        def lift_move(target, control=None):
            ok = orig_move(target, control)
            if b.ee_pos_cm[2] > 3.2:
                b.contact_force_n = 0.0
                b.contact_force_vector_n = (0.0, 0.0, 0.0)
            return ok

        b.move_tcp = lift_move  # type: ignore[method-assign]
        # Lifting +Z moves AWAY from bottom contact -> must complete freely!
        res = self.m.execute("move_delta", [0.0, 0.0, 4.0], b, r)
        self.assertEqual(res["note"], "COMPLETED")
        self.assertAlmostEqual(b.ee_pos_cm[2], 7.0, places=2)

    def test_failed_receipt_preserves_actual_rotational_drift(self):
        e = ActionExecutor(self.b)
        ep = e.reset("test")["episodeId"]
        e.sync_goal("sg", ep, 1, 1, "g", {})
        e.heartbeat()

        def drift(*args):
            x, y, z = self.b.ee_pos_cm
            self.b.ee_pos_cm = (x, y, z - 0.01)
            return self.b.clock.step_control()

        self.b.rotate_tcp = drift
        receipt = e.submit_opcode(
            dict(
                episodeId=ep,
                epoch=1,
                goalId="g",
                batchId="b",
                id=1,
                observationId=e.capture_observation()["observationId"],
                validForMs=1000,
                dependsOn=[],
                op="rotate",
                args=[5],
            )
        )
        self.assertEqual(receipt["status"], "FAILED")
        self.assertLess(receipt["deltaCm"][2], 0)
        self.assertEqual(receipt["motionFeedback"]["actualRpyDeltaDeg"][2], 0)

    def near_limit(self):
        self.b.min_joint_margin_deg = 0.23
        self.b.joint_margins_deg = [(90, 0.23), (1, 90)]
        self.b.predict_joint_margins = lambda *args: [(89, 0.6), (0.9, 90)]

    def test_all_axes_and_home_reject_secondary_limit_without_moving(self):
        self.near_limit()
        for op, args in [
            ("rotate", [1]),
            ("orient", [180, 0, 1]),
            ("home", []),
            ("move_delta", [0, 0, 1]),
        ]:
            with (
                self.subTest(op=op),
                self.assertRaisesRegex(MotionError, "JOINT_LIMIT"),
            ):
                self.m.execute(op, args, self.b, self.r)
            self.assertEqual(self.b.clock.physics_steps, 0)
            self.assertEqual(self.m.last_feedback["joint"]["joint"], 2)

    def test_horizontal_escape_and_stop_on_actual_regression(self):
        self.near_limit()
        b = self.b
        b.predict_joint_margins = lambda *args: [(89, 0.6), (2, 89)]
        move = b.move_tcp

        def recover(*args):
            b.joint_margins_deg = [(89, 0.5), (2, 89)]
            return move(*args)

        b.move_tcp = recover
        self.m.execute("move_delta", [-0.1, 0, 0], b, self.r)
        self.assertAlmostEqual(self.m.last_feedback["joint"]["actualMarginDeg"], 0.5)
        b.predict_joint_margins = lambda *args: [(89, 0.7), (3, 88)]
        before = b.clock.control_steps
        with self.assertRaisesRegex(MotionError, "JOINT_LIMIT"):
            self.m.execute("move_delta", [0, 0, 0.1, 0.1], b, self.r)
        self.assertEqual(b.clock.control_steps, before + 1)

    def test_calibrated_force_does_not_override_bad_width_or_negative_contact(self):
        for w, contact in [(0.1, True), (7.6, True), (4, False)]:
            r = ReflexEngine(force_calibration_verified=True)
            self.assertEqual(
                r.activate_hold("normal", w, contact, left_force_n=4, right_force_n=4),
                HoldState.EMPTY,
            )

    def test_small_stalled_commands_trigger_detection(self):
        self.r.observe_motion(0.1, 0, 0)
        self.assertEqual(self.r.observe_motion(0.1, 0, 500)["code"], "MOTION_STALL")

    def test_jammed_release_does_not_report_open(self):
        b = ManiSkillBackend.__new__(ManiSkillBackend)
        b.clock = self.b.clock
        b.grip_width_cm = 4
        b.grasped = True
        b._step_action = lambda *args: b.clock.step_control()
        b._refresh_robot_state = lambda: None
        with self.assertRaisesRegex(RuntimeError, "gripper_not_open"):
            b.release_object()

    def test_explore_return_does_not_skip_joint_guard(self):
        from pc_server.simulation_clock import SimulationClock

        b = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=200))
        e = ActionExecutor(b)
        ep = e.reset("guard")["episodeId"]
        e.sync_goal("sg", ep, 1, 1, "g", {})
        e.heartbeat()
        start = e.explore_start("start", ep, 1, "g", "inspect", allow_motion=True)
        sid = start["sessionId"]
        move = e.explore_action(
            sid, ep, 1, 1, start["startObservationId"], "move_delta", [1, 0, 0]
        )
        self.assertEqual(move["status"], "COMPLETED")
        b.min_joint_margin_deg = 0.2
        steps = b.clock.physics_steps
        self.assertEqual(e.explore_end(sid, "end", "done")["returnResult"], "BLOCKED")
        self.assertEqual(b.clock.physics_steps, steps)

    def test_rejected_step_suggests_only_a_preflighted_direction(self):
        self.near_limit()
        b = self.b
        x = b.ee_pos_cm[0]
        b.predict_joint_margins = lambda target, rpy: (
            [(90, 0.6), (2, 89)] if target[0] < x else [(90, 0.1), (2, 89)]
        )
        with self.assertRaisesRegex(MotionError, "JOINT_LIMIT"):
            self.m.execute("move_delta", [0, 0, 0.1], b, self.r)
        self.assertAlmostEqual(self.m.last_feedback["recoveryDeltaCm"][0], -0.1)
        self.assertEqual(self.m.last_feedback["recoveryDeltaCm"][1:], [0, 0])
        self.assertEqual(b.clock.physics_steps, 0)

    def test_adapter_predicts_without_writing_arm_targets(self):
        from unittest.mock import MagicMock, patch
        from types import SimpleNamespace
        import math

        b = ManiSkillBackend.__new__(ManiSkillBackend)
        arm = MagicMock()
        arm.config.use_target = False
        arm.config.use_delta = True
        arm.scene.gpu_sim_enabled = False
        b.env = SimpleNamespace(
            agent=SimpleNamespace(controller=SimpleNamespace(controllers={"arm": arm}))
        )
        b.ee_pos_cm = (0, 0, 10)
        b.ee_rpy_deg = (180, 0, 0)
        b.arm_limits = [(-math.pi, math.pi)] * 7
        b._make_action = lambda *args: [0.0] * 7
        arm.kinematics.compute_ik.return_value = [[math.pi / 2] * 7]
        with patch.dict("sys.modules", torch=MagicMock()):
            pred = b.predict_joint_margins((0, 0, 11), None)
            self.assertEqual(pred, [(270.0, 90.0)] * 7)
            arm.kinematics.compute_ik.return_value = None
            self.assertIsNone(b.predict_joint_margins((0, 0, 11), None))
        arm.set_action.assert_not_called()
        arm.set_drive_targets.assert_not_called()

    def test_release_at_termination_requires_measured_separation(self):
        for force, reason, ok in [
            (0.0, "terminated", True),
            (2.0, "terminated", False),
            (0.0, "truncated", False),
        ]:
            b = ManiSkillBackend.__new__(ManiSkillBackend)
            b.clock = MockSimBackend().clock
            b.grip_width_cm = 4.0
            b.grasped = True

            def step(*args):
                self.assertFalse(b.clock.sealed)
                b.clock._seal(reason)
                b.grip_width_cm = 5.8
                b.grasped = False
                b.left_finger_contact_force_n = b.right_finger_contact_force_n = force
                return True

            b._step_action = step
            b._refresh_robot_state = lambda: None
            if ok:
                self.assertEqual(b.release_object(), "RELEASED_AT_TERMINATION")
            else:
                with self.assertRaisesRegex(RuntimeError, "episode_sealed"):
                    b.release_object()
