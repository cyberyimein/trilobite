import asyncio
import contextlib
import io
import math
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pc_server import calibrate as calibrate_module
from pc_server import server as server_module
from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import CameraCalibration, ManiSkillBackend, MockSimBackend, depth_pixel_to_cm
from pc_server.motion_controller import MotionController, MotionError
from pc_server.reflex_engine import HoldState, ReflexEngine
from pc_server.server import LatestFrameBuffer, _create_service, _requires_auth, _token_matches, _validate_server_auth, submit_opcode_nonblocking
from pc_server.simulation_clock import SimulationClock


class FakeMonotonic:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value

    def advance(self, milliseconds):
        self.value += milliseconds / 1000.0


class CollisionSimBackend(MockSimBackend):
    def move_tcp(self, target_cm, control=None):
        moved = super().move_tcp(target_cm, control)
        if moved:
            self.contact_force_n = 20.0
        return moved


class NthStepCollisionBackend(MockSimBackend):
    def __init__(self, collision_step=2, **kwargs):
        super().__init__(**kwargs)
        self.collision_step = collision_step
        self.motion_steps = 0

    def move_tcp(self, target_cm, control=None):
        moved = super().move_tcp(target_cm, control)
        if moved:
            self.motion_steps += 1
            self.contact_force_n = 20.0 if self.motion_steps == self.collision_step else 0.0
        return moved


class AnyMotionNthStepCollisionBackend(MockSimBackend):
    def __init__(self, collision_step=2, **kwargs):
        super().__init__(**kwargs)
        self.collision_step = collision_step
        self.motion_steps = 0

    def _record_step(self, advanced):
        if advanced:
            self.motion_steps += 1
            self.contact_force_n = 20.0 if self.motion_steps == self.collision_step else 0.0
        return advanced

    def move_tcp(self, target_cm, control=None):
        return self._record_step(super().move_tcp(target_cm, control))

    def rotate_tcp(self, yaw_delta_deg, control=None):
        return self._record_step(super().rotate_tcp(yaw_delta_deg, control))

    def orient_tcp(self, rpy_deg, control=None):
        return self._record_step(super().orient_tcp(rpy_deg, control))


class AngularRecordingBackend(MockSimBackend):
    def __init__(self):
        super().__init__()
        self.angular_increments_rad = []

    def rotate_tcp(self, yaw_delta_deg, control=None):
        self.angular_increments_rad.append(abs(math.radians(yaw_delta_deg)))
        return super().rotate_tcp(yaw_delta_deg, control)

    def orient_tcp(self, rpy_deg, control=None):
        current = self.ee_rpy_deg
        self.angular_increments_rad.extend(
            abs(math.radians(float(rpy_deg[index]) - current[index])) for index in range(3)
        )
        return super().orient_tcp(rpy_deg, control)


class SlowMotionBackend(MockSimBackend):
    def __init__(self):
        super().__init__()
        self.first_step = threading.Event()

    def move_tcp(self, target_cm, control=None):
        moved = super().move_tcp(target_cm, control)
        if moved:
            self.first_step.set()
            time.sleep(0.03)
        return moved


class FakeNumpyArray:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class FakeTorchTensor:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return FakeNumpyArray(self.values)


class FakeManiSkillEnvironment:
    def __init__(self):
        self.unwrapped = SimpleNamespace(agent=SimpleNamespace(
            tcp=SimpleNamespace(
                pose=SimpleNamespace(
                    p=FakeTorchTensor([[0.0224, 0.0132, 0.2067]]),
                    q=FakeTorchTensor([[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]]),
                )
            ),
            robot=SimpleNamespace(
                get_qpos=lambda: FakeTorchTensor([[0.0] * 7 + [0.04, 0.04]]),
                get_qlimits=lambda: FakeTorchTensor([[[-2., 2.]] * 7 + [[0., .04]] * 2]),
            ),
        ))
        identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        intrinsic = [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
        self.observation = {
            "sensor_param": {
                "base_camera": {"intrinsic_cv": intrinsic, "extrinsic_cv": identity},
                "hand_camera": {"intrinsic_cv": intrinsic, "extrinsic_cv": identity},
                "side_camera": {"intrinsic_cv": intrinsic, "extrinsic_cv": identity},
            },
            "sensor_data": {
                "base_camera": {"rgb": [[[1, 2, 3]] * 3] * 3, "depth": [[1.25] * 3] * 3},
                "hand_camera": {"rgb": [[[4, 5, 6]] * 3] * 3, "depth": [[0.75] * 3] * 3},
                "side_camera": {"rgb": [[[7, 8, 9]] * 3] * 3, "depth": [[2.0] * 3] * 3},
            },
        }

    def reset(self, seed=None):
        return self.observation, {}

    def step(self, action):
        pose = self.unwrapped.agent.tcp.pose.p.values[0]
        for index, delta_cm in enumerate(action[:3]):
            pose[index] += float(delta_cm) / 100.0
        return self.observation, 0.0, False, False, {}


class ManiSkillBackendAdapterTests(unittest.TestCase):
    def _backend(self):
        backend = ManiSkillBackend.__new__(ManiSkillBackend)
        backend.clock = SimulationClock()
        backend.task = "PickCube-v1"
        backend._env_options = {}
        backend._gym = None
        backend.env = FakeManiSkillEnvironment()
        backend.predict_joint_margins = lambda target, rpy: backend.joint_margins_deg
        backend.observation_mode = "sensors"
        backend._episode_id = ""
        backend._observations = {}
        backend._next_observation_id = 0
        backend._last_obs = None
        backend._last_info = None
        backend.ee_pos_cm = (0.0, 0.0, 15.0)
        backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
        backend.grip_width_cm = 8.0
        backend.contact_force_n = None
        backend.contact_force_vector_n = None
        backend.left_finger_contact_force_n = None
        backend.right_finger_contact_force_n = None
        backend.min_joint_margin_deg = None
        backend.grasped = False
        backend.z_table_cm = 0.0
        backend._has_reset = False
        backend.force_calibration_verified = False
        backend.hold_force_cap_n = 14.0
        backend.commanded_squeeze_target_n = 0.0
        backend.width_contraction_rate_cm_s = 0.0
        backend._make_action = lambda delta_cm, _gripper, _rpy_delta_deg=(0.0, 0.0, 0.0): list(delta_cm)
        return backend

    def test_batched_agent_state_depth_camera_preference_and_motion_delta(self):
        backend = self._backend()
        reset = backend.reset("fake-mani-skill")
        observation = reset["observation"]

        for actual, expected in zip(observation["sensor"]["eePosCm"], (2.24, 1.32, 20.67)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(observation["sensor"]["eeRpyDeg"], (0.0, 0.0, 90.0)):
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(observation["sensor"]["gripWidthCm"], 8.0)
        self.assertEqual(observation["cameraName"], "hand_camera")
        self.assertAlmostEqual(observation["sensor"]["centerDepthCm"], 75.0)
        self.assertEqual(observation["sensor"]["depthGridCm"], [75.0] * 9)
        self.assertIn("base_camera", observation["cameraViews"])
        self.assertIn("hand_camera", observation["cameraViews"])

        backend._last_obs["sensor_param"] = {
            "side_camera": backend.env.observation["sensor_param"]["side_camera"],
            "base_camera": backend.env.observation["sensor_param"]["base_camera"],
        }
        fallback = backend.capture_observation()
        self.assertEqual(fallback["cameraName"], "base_camera")
        self.assertAlmostEqual(fallback["sensor"]["centerDepthCm"], 125.0)
        self.assertEqual(fallback["sensor"]["depthGridCm"], [125.0] * 9)

        result = MotionController().execute("move_delta", [1.0, -0.5, 0.25], backend, ReflexEngine())
        for actual, expected in zip(result["deltaCm"], (1.0, -0.5, 0.25)):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(backend.ee_vel_cm_s, (20.0, -10.0, 5.0)):
            self.assertAlmostEqual(actual, expected)


class ManiSkillBackendCliTests(unittest.TestCase):
    def test_server_cli_passes_backend_options(self):
        uvicorn = SimpleNamespace(run=lambda *_args, **_kwargs: None)
        arguments = ["server", "--task", "PickCube-v1", "--sim-backend", "cpu", "--render-backend", "cpu", "--robot-uids", "panda_wristcam"]
        with patch.dict(sys.modules, {"uvicorn": uvicorn}), patch.object(server_module, "create_app", return_value=object()) as create_app, patch.object(sys, "argv", arguments):
            server_module.main()

        self.assertEqual(
            create_app.call_args.kwargs,
            {
                "mock": False,
                "task": "PickCube-v1",
                "host": "127.0.0.1",
                "sim_backend": "cpu",
                "render_backend": "cpu",
                "robot_uids": "panda_wristcam",
            },
        )

    def test_empty_server_backend_options_are_omitted(self):
        with patch.object(server_module, "ManiSkillBackend") as backend_type:
            server_module._create_service(mock=False, sim_backend="", render_backend="", robot_uids="")
            server_module._create_service(
                mock=False,
                sim_backend="cpu",
                render_backend="gpu",
                robot_uids="panda_wristcam",
            )

        self.assertEqual(
            backend_type.call_args_list[0].kwargs,
            {"task": "PickCube-v1", "observation_mode": "sensors"},
        )
        self.assertEqual(
            backend_type.call_args_list[1].kwargs,
            {
                "task": "PickCube-v1",
                "observation_mode": "sensors",
                "sim_backend": "cpu",
                "render_backend": "gpu",
                "robot_uids": "panda_wristcam",
            },
        )

    def test_calibration_forwards_backend_options_and_omits_empty_values(self):
        fake_backend = SimpleNamespace(clock=SimulationClock())
        with patch.object(calibrate_module, "ManiSkillBackend", return_value=fake_backend) as backend_type:
            calibrate_module.run_calibration(
                mock=False,
                task="PickCube-v1",
                sim_backend="",
                render_backend="gpu",
                robot_uids="panda_wristcam",
            )

        backend_type.assert_called_once_with(
            task="PickCube-v1",
            render_backend="gpu",
            robot_uids="panda_wristcam",
        )

    def test_calibrate_cli_passes_backend_options(self):
        report = {"phase1": {"pass": True}}
        arguments = ["calibrate", "--task", "PickCube-v1", "--sim-backend", "cpu", "--render-backend", "cpu", "--robot-uids", "panda_wristcam"]
        with contextlib.redirect_stdout(io.StringIO()), patch.object(calibrate_module, "run_calibration", return_value=report) as run_calibration, patch.object(sys, "argv", arguments):
            self.assertEqual(calibrate_module.main(), 0)

        run_calibration.assert_called_once_with(
            mock=False,
            task="PickCube-v1",
            sim_backend="cpu",
            render_backend="cpu",
            robot_uids="panda_wristcam",
        )


class SimulationClockTests(unittest.TestCase):
    def test_same_seed_mock_scene_is_stable_across_clock_modes(self):
        poses = []
        for mode, scale in (("paused", 1.0), ("real_time", 1.0), ("scaled_time", 0.25)):
            backend = MockSimBackend(seed=91, clock=SimulationClock(mode=mode, scale=scale))
            observation = backend.reset("seeded", seed=91)["observation"]
            poses.append((backend.cube_pose_cm, observation["sensor"]["eePosCm"]))
        self.assertEqual(poses[0], poses[1])
        self.assertEqual(poses[1], poses[2])

    def test_clock_modes_step_and_budget_seal(self):
        snapshots = []
        for mode, scale in (("paused", 1.0), ("real_time", 1.0), ("scaled_time", 0.25)):
            mono = FakeMonotonic()
            clock = SimulationClock(mode=mode, scale=scale, max_control_steps=100, monotonic_fn=mono)
            clock.reset()
            clock.advance_wall_time(1000)
            expected_steps = {"paused": 0, "real_time": 20, "scaled_time": 5}[mode]
            self.assertEqual(clock.control_steps, expected_steps)
            self.assertEqual(clock.physics_steps, expected_steps * 5)
            self.assertAlmostEqual(clock.simulation_time_ms, expected_steps * 50)
            snapshots.append((clock.control_hz, clock.physics_hz, clock.substeps_per_control))
        self.assertEqual(snapshots, [(20.0, 100.0, 5)] * 3)

        clock = SimulationClock(max_control_steps=3, monotonic_fn=FakeMonotonic())
        self.assertTrue(clock.step_control())
        self.assertTrue(clock.step_control())
        self.assertTrue(clock.step_control())
        self.assertFalse(clock.step_control())
        self.assertTrue(clock.sealed)
        self.assertEqual(clock.termination_reason, "budget_exhausted")
        before = clock.physics_steps
        self.assertFalse(clock.step_control())
        self.assertEqual(clock.physics_steps, before)
        with self.assertRaises(RuntimeError):
            clock.reset()
        clock.evaluate()
        clock.reset()
        self.assertFalse(clock.sealed)

    def test_terminal_and_truncated_episodes_are_sealed_until_evaluate(self):
        for terminal, expected in (("terminated", "terminated"), ("truncated", "truncated")):
            clock = SimulationClock(max_control_steps=8)
            clock.step_control(**{terminal: True})
            self.assertTrue(clock.sealed)
            self.assertEqual(clock.termination_reason, expected)
            self.assertFalse(clock.step_control())
            with self.assertRaises(RuntimeError):
                clock.reset()
            clock.evaluate()
            clock.reset()
            self.assertEqual(clock.control_steps, 0)

    def test_paused_idle_freezes_but_active_steps_advance(self):
        clock = SimulationClock(mode="paused")
        clock.advance_wall_time(5000)
        self.assertEqual(clock.simulation_time_ms, 0)
        clock.step_control()
        self.assertEqual(clock.simulation_time_ms, 50)
        self.assertEqual(clock.physics_steps, 5)

    def test_reset_starts_episode_wall_time_at_zero(self):
        mono = FakeMonotonic(4.0)
        clock = SimulationClock(monotonic_fn=mono)
        clock.advance_wall_time(250)
        self.assertEqual(clock.wall_time_ms, 250)
        mono.advance(500)
        clock.reset()
        self.assertEqual(clock.wall_time_ms, 0)


class ProjectionTests(unittest.TestCase):
    def _projection_case(self, yaw_deg, tcp_z_cm):
        backend = MockSimBackend(seed=17)
        backend.reset("projection")
        backend.set_tcp_pose((1.0, -2.0, tcp_z_cm), yaw_deg=yaw_deg)
        target = (3.25, 0.75, 1.5)
        backend.set_cube_pose(target)
        observation = backend.capture_observation()
        calibration = observation["calibration"]
        # The depth sensor sees the top face, not the cube's interior.
        top = (target[0], target[1], target[2] + backend.cube_size_cm / 2)
        pixel = calibration.project_base_point(top)
        controller = MotionController(max_step_cm=10.0)
        dx, dy, dz = controller.align_pixel(pixel[0], pixel[1], observation)
        expected = (target[0] - 1.0, target[1] - (-2.0), 0.0)
        self.assertAlmostEqual(dx, expected[0], delta=0.001)
        self.assertAlmostEqual(dy, expected[1], delta=0.001)
        self.assertAlmostEqual(dz, 0.0, delta=0.001)

    def test_align_pixel_projects_at_zero_and_ninety_degrees_and_two_heights(self):
        for yaw in (0.0, 90.0):
            for height in (15.0, 25.0):
                with self.subTest(yaw=yaw, height=height):
                    self._projection_case(yaw, height)

    def test_align_pixel_rejects_missing_calibration_invalid_depth_and_out_of_bounds(self):
        controller = MotionController(clock_ms=lambda: 0)
        with self.assertRaises(MotionError):
            controller.align_pixel(4, 4, {"observationId": 1, "captureMonoMs": 0})

        calibration = CameraCalibration(
            fx=100.0,
            fy=100.0,
            cx=50.0,
            cy=50.0,
            width=100,
            height=100,
            T_base_cam=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            depth_sampler=lambda u, v: float("nan"),
        )
        observation = {"observationId": 2, "captureMonoMs": 0, "calibration": calibration}
        with self.assertRaisesRegex(MotionError, "depth"):
            controller.align_pixel(50, 50, observation)
        with self.assertRaisesRegex(MotionError, "bounds"):
            controller.align_pixel(100, 50, observation)

    def test_align_pixel_rejects_stale_observation(self):
        calibration = CameraCalibration(
            fx=100.0,
            fy=100.0,
            cx=50.0,
            cy=50.0,
            width=100,
            height=100,
            T_base_cam=((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            depth_sampler=lambda u, v: 10.0,
        )
        controller = MotionController(clock_ms=lambda: 2000.0, max_observation_age_ms=100)
        with self.assertRaisesRegex(MotionError, "stale"):
            controller.align_pixel(50, 50, {"observationId": 3, "captureMonoMs": 0, "calibration": calibration})

    def test_maniskill_depth_pixels_convert_millimeters_and_float_meters_to_cm(self):
        self.assertEqual(depth_pixel_to_cm(1250, "uint16"), 125.0)
        self.assertEqual(depth_pixel_to_cm(-1, "int16"), None)
        self.assertEqual(depth_pixel_to_cm(1.25, "float32"), 125.0)
        self.assertEqual(depth_pixel_to_cm(1250.0, "float32"), 125.0)

    def test_large_rotation_is_split_into_panda_sized_angular_steps(self):
        backend = AngularRecordingBackend()
        backend.reset("angular")
        controller = MotionController()
        reflex = ReflexEngine()
        controller.execute("rotate", [90.0], backend, reflex)
        self.assertGreater(len(backend.angular_increments_rad), 1)
        self.assertLessEqual(max(backend.angular_increments_rad), 0.1 + 1e-9)
        self.assertAlmostEqual(backend.ee_rpy_deg[2], 90.0, delta=1.0)
        backend.angular_increments_rad.clear()
        controller.execute("orient", [180.0, 0.0, 90.0], backend, reflex)
        self.assertGreater(len(backend.angular_increments_rad), 1)
        self.assertLessEqual(max(backend.angular_increments_rad), 0.1 + 1e-9)
        self.assertAlmostEqual(backend.ee_rpy_deg[2], 90.0, delta=1.0)


class ReflexEngineTests(unittest.TestCase):
    def test_constraints_only_tighten_local_limits(self):
        reflex = ReflexEngine(max_step_cm=8.0, force_stop_n=15.0, touch_stop_n=2.5)
        actual = reflex.apply_goal_constraints({"maxStepCm": 20, "speedScale": 1.5, "forceStopN": 20, "touchStopN": 3})
        self.assertEqual(actual["maxStepCm"], 8.0)
        self.assertEqual(actual["speedScale"], 1.0)
        self.assertEqual(actual["forceStopN"], 15.0)
        self.assertEqual(actual["touchStopN"], 2.5)
        tightened = reflex.apply_goal_constraints({"maxStepCm": 3, "speedScale": 0.4, "forceStopN": 12, "touchStopN": 1.0})
        self.assertEqual(tightened["maxStepCm"], 3.0)
        self.assertEqual(tightened["speedScale"], 0.4)
        self.assertEqual(tightened["forceStopN"], 12.0)
        self.assertEqual(tightened["touchStopN"], 1.0)
        with self.assertRaisesRegex(ValueError, "invalid_constraint:speedScale"):
            reflex.apply_goal_constraints({"maxStepCm": 2.0, "speedScale": float("nan")})
        self.assertEqual(reflex.max_step_cm, 3.0)

    def test_grasp_hold_persists_independently_of_arm_cancel_and_lost_locks(self):
        events = []
        reflex = ReflexEngine(event_sink=events.append)
        self.assertEqual(reflex.activate_hold("normal", 4.0, True), HoldState.HOLDING)
        command = reflex.compose_control({"arm": (0, 0, 1)})
        self.assertEqual(command["gripper"], "hold")
        reflex.cancel_arm_trajectory()
        self.assertEqual(reflex.hold_state, HoldState.HOLDING)
        self.assertEqual(reflex.compose_control({})["gripper"], "hold")
        reflex.update_hold_feedback(False, 0.2, 0)
        reflex.update_hold_feedback(False, 0.2, 149)
        self.assertEqual(reflex.hold_state, HoldState.HOLDING)
        reflex.update_hold_feedback(False, 0.2, 150)
        self.assertEqual(reflex.hold_state, HoldState.LOST)
        self.assertTrue(reflex.locked)
        self.assertEqual([event["code"] for event in events[-2:]], ["GRIP_LOST", "REFLEX_LOCKED"])

    def test_empty_hold_release_and_watchdog_preserves_holding(self):
        reflex = ReflexEngine()
        self.assertEqual(reflex.activate_hold("normal", 0.2, False), HoldState.EMPTY)
        self.assertEqual(reflex.release_hold(), HoldState.OPEN)
        reflex.activate_hold("normal", 4.0, True)
        reflex.heartbeat(10)
        event = reflex.check_watchdog(1511, session_active=True)
        self.assertEqual(event["code"], "WATCHDOG_STOP")
        self.assertEqual(reflex.hold_state, HoldState.HOLDING)
        self.assertTrue(reflex.locked)

    def test_workspace_step_joint_touch_collision_stall_and_recovery_guards(self):
        reflex = ReflexEngine(max_step_cm=8.0)
        self.assertEqual(reflex.guard_workspace((51, 0, 10)), ((50.0, 0.0, 10.0), "WORKSPACE_CLAMPED"))
        with self.assertRaisesRegex(ValueError, "WORKSPACE_REJECTED"):
            reflex.guard_workspace((54, 0, 10))
        delta, event = reflex.limit_step((12, 0, 0))
        self.assertEqual(event, "STEP_CLAMPED")
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in delta)), 8.0)
        from pc_server.joint_guard import check_margins
        with self.assertRaisesRegex(ValueError, "JOINT_LIMIT"):
            check_margins([(60, 3.1)], [(60.2, 2.9)], {})
        self.assertTrue(reflex.touch_stop("descend", 2.5))
        lock1 = reflex.collision_estop(15.0, residual_displacement=(0.2, 0.0, 0.0))
        self.assertEqual(reflex.residual_displacement_cm, (0.2, 0.0, 0.0))
        self.assertFalse(reflex.evaluate_recovery("old", True, True, False)["approved"])
        lock2 = reflex.collision_estop(20.0)
        self.assertNotEqual(lock1, lock2)
        self.assertFalse(reflex.evaluate_recovery(lock1, True, True, False)["approved"])
        self.assertTrue(reflex.evaluate_recovery(lock2, True, True, False)["approved"])
        reflex.observe_motion(3.0, 0.1, 0)
        minor = reflex.observe_motion(3.0, 0.1, 500)
        self.assertEqual(minor["code"], "MOTION_STALL")
        reflex.observe_motion(3.0, 0.1, 600)
        critical = reflex.observe_motion(3.0, 0.1, 1100)
        self.assertEqual(critical["code"], "HARD_STALL")

    def test_control_vector_keeps_grip_hold_during_arm_trajectory(self):
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        episode_id = executor.reset("control-vector")["episodeId"]
        executor.sync_goal("control-vector-goal", episode_id, 1, 1, "g1", {})
        executor.reflex.activate_hold("normal", 4.0, True)
        observation = backend.capture_observation()
        command = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": observation["observationId"], "validForMs": 500, "dependsOn": [],
            "requires": {"holdState": "HOLDING"}, "op": "move_delta", "args": [0, 0, 1],
        }
        self.assertEqual(executor.submit_opcode(command)["status"], "COMPLETED")
        self.assertEqual(backend.last_control_vector["gripper"], "hold")
        self.assertEqual(backend.last_control_vector["writer"], "reflex_engine")

class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.backend = MockSimBackend(seed=4)
        self.executor = ActionExecutor(self.backend)
        self.episode_id = self.executor.reset("episode-1")["episodeId"]
        self.executor.sync_goal("sync-1", self.episode_id, 1, 1, "goal-1", {})

    def _opcode(self, action_id, op="move_delta", args=(0, 0, 1), **overrides):
        command = {
            "episodeId": self.episode_id,
            "epoch": 1,
            "goalId": "goal-1",
            "batchId": "batch-1",
            "id": action_id,
            "observationId": self.backend.capture_observation()["observationId"],
            "validForMs": 1000,
            "dependsOn": [],
            "requires": {},
            "op": op,
            "args": list(args),
        }
        command.update(overrides)
        return command

    def test_goal_speed_scale_limits_speed_and_interpolates_control_steps(self):
        self.executor.sync_goal("slow-goal", self.episode_id, 2, 2, "goal-2", {"speedScale": 0.5})
        before = self.backend.clock.control_steps
        command = self._opcode(60, epoch=2, goalId="goal-2", args=(0.0, 0.0, 1.0, 1.0))
        self.assertEqual(self.executor.submit_opcode(command)["status"], "COMPLETED")
        self.assertEqual(self.backend.clock.control_steps - before, 2)
        self.assertEqual(self.backend.last_control_vector["speedScale"], 0.5)

    def test_invalid_goal_constraints_do_not_install_a_new_version(self):
        ack = self.executor.sync_goal("bad-constraints", self.episode_id, 2, 2, "goal-2", {"speedScale": "fast"})
        self.assertEqual(ack["status"], "FAILED")
        self.assertEqual(self.executor.active_epoch, 1)
        self.assertEqual(self.executor.active_goal_id, "goal-1")

    def test_equal_goal_sequence_with_new_goal_id_is_a_conflict(self):
        result = self.executor.sync_goal("same-seq-new-goal", self.episode_id, 1, 1, "different-goal", {})
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["note"], "goal_version_conflict")
        self.assertEqual(self.executor.active_goal_id, "goal-1")

    def test_strict_integer_versions_reject_fractional_and_boolean_values(self):
        self.assertEqual(
            self.executor.sync_goal("fractional-epoch", self.episode_id, 1.9, 2, "g2", {})["note"],
            "invalid_goal_version",
        )
        self.assertEqual(
            self.executor.sync_goal("fractional-seq", self.episode_id, 2, 1.9, "g2", {})["note"],
            "invalid_goal_version",
        )
        for action_id, observation_id in ((1.9, 1), (30, 1.9), (True, 1), (31, True)):
            with self.subTest(action_id=action_id, observation_id=observation_id):
                result = self.executor.submit_opcode(self._opcode(action_id, observationId=observation_id))
                self.assertEqual(result["status"], "FAILED")
                self.assertEqual(result["note"], "malformed_opcode")

    def test_pc_owned_validity_and_physics_age_reject_overly_old_observations(self):
        command = self._opcode(32, validForMs=1e300)
        self.assertEqual(self.executor.submit_opcode(command)["status"], "STALE")
        self.assertEqual(self.executor.actions[(self.episode_id, 32)]["note"], "validity_window_exceeded")
        old_observation = self.backend.capture_observation()
        for _ in range(self.executor.max_physics_step_age // self.backend.clock.substeps_per_control + 1):
            self.backend.clock.step_control()
        stale = self._opcode(33, observationId=old_observation["observationId"], validForMs=2000)
        self.assertEqual(self.executor.submit_opcode(stale)["status"], "STALE")
        self.assertEqual(self.executor.actions[(self.episode_id, 33)]["note"], "observation_stale")

    def test_sealed_episode_rejects_gripper_and_queued_commands_without_mutation(self):
        self.executor.reflex.activate_hold("normal", 4.0, True)
        self.backend.grasped = True
        self.backend.clock.step_control(terminated=True)
        release = self._opcode(34, "grip", ("release",))
        result = self.executor.submit_opcode(release)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["note"], "episode_sealed")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        self.assertTrue(self.backend.grasped)
        queued = self._opcode(35, "grip", ("set", 1.0))
        queued_result = self.executor.queue_opcode(queued)
        self.assertEqual(queued_result["status"], "FAILED")
        self.assertEqual(queued_result["note"], "episode_sealed")
        self.assertEqual(self.backend.grip_width_cm, 8.0)

    def test_final_budget_step_completes_and_preserves_idempotent_receipt_after_seal(self):
        backend = MockSimBackend(clock=SimulationClock(max_control_steps=1))
        executor = ActionExecutor(backend)
        episode_id = executor.reset("final-budget-step")["episodeId"]
        executor.sync_goal("final-step-goal", episode_id, 1, 1, "g1", {})
        command = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 45,
            "observationId": executor.last_observation["observationId"], "validForMs": 1000,
            "dependsOn": [], "requires": {}, "op": "move_delta", "args": [0, 0, 1],
        }
        completed = executor.submit_opcode(command)
        self.assertTrue(backend.clock.sealed)
        self.assertEqual(completed["status"], "COMPLETED")
        self.assertEqual(executor.submit_opcode(command), completed)
        conflict = dict(command, args=[0, 0, 2])
        self.assertEqual(executor.submit_opcode(conflict)["note"], "payload_conflict")

    def test_budget_seal_with_remaining_interpolation_steps_fails_action(self):
        backend = MockSimBackend(clock=SimulationClock(max_control_steps=1))
        executor = ActionExecutor(backend)
        episode_id = executor.reset("interrupted-budget-step")["episodeId"]
        executor.sync_goal("slow-goal", episode_id, 1, 1, "g1", {"speedScale": 0.5})
        command = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 46,
            "observationId": executor.last_observation["observationId"], "validForMs": 1000,
            "dependsOn": [], "requires": {}, "op": "move_delta", "args": [0, 0, 2],
        }
        receipt = executor.submit_opcode(command)
        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["note"], "episode_sealed")

    def test_reset_ignores_reused_client_episode_id_and_rejects_old_packet(self):
        old_episode_id = self.episode_id
        old_packet = self._opcode(36, episodeId=old_episode_id)
        new_episode_id = self.executor.reset("episode-1")["episodeId"]
        self.assertNotEqual(old_episode_id, new_episode_id)
        self.assertNotEqual(new_episode_id, self.executor.reset("episode-1")["episodeId"])
        self.episode_id = self.executor.episode_id
        self.assertEqual(self.executor.submit_opcode(old_packet)["status"], "STALE")

    def test_recovery_uses_only_fresh_local_state_and_rejects_pending_motion(self):
        unknown_comms_executor = ActionExecutor(MockSimBackend())
        unknown_comms_episode = unknown_comms_executor.reset("unknown-comms")["episodeId"]
        unknown_comms_executor.reflex.collision_estop(20.0)
        unknown_comms_lock = unknown_comms_executor.reflex.lock_id
        unknown_comms_executor.capture_observation()
        unknown_comms = unknown_comms_executor.request_recovery(unknown_comms_episode, "no-heartbeat", unknown_comms_lock)
        self.assertFalse(unknown_comms["approved"])
        self.assertEqual(unknown_comms["reason"], "comms_unavailable")

        stale_executor = ActionExecutor(MockSimBackend())
        stale_episode = stale_executor.reset("stale-recovery")["episodeId"]
        stale_executor.reflex.collision_estop(20.0)
        stale_lock = stale_executor.reflex.lock_id
        stale_executor.capture_observation()
        stale_executor.backend.clock.advance_wall_time(2001)
        stale = stale_executor.request_recovery(stale_episode, "stale-observation", stale_lock)
        self.assertFalse(stale["approved"])
        self.assertEqual(stale["reason"], "state_unverified")

        comms_executor = ActionExecutor(MockSimBackend())
        comms_episode = comms_executor.reset("stale-comms")["episodeId"]
        comms_executor.reflex.collision_estop(20.0)
        comms_lock = comms_executor.reflex.lock_id
        comms_executor.backend.clock.advance_wall_time(1501)
        comms_executor.capture_observation()
        stale_comms = comms_executor.request_recovery(comms_episode, "stale-comms-request", comms_lock)
        self.assertFalse(stale_comms["approved"])
        self.assertEqual(stale_comms["reason"], "comms_unavailable")

        pending_executor = ActionExecutor(MockSimBackend())
        pending_episode = pending_executor.reset("pending-recovery")["episodeId"]
        pending_executor.sync_goal("pending-goal", pending_episode, 1, 1, "g1", {})
        pending_command = {
            "episodeId": pending_episode, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": pending_executor.last_observation["observationId"], "validForMs": 500,
            "dependsOn": [], "requires": {}, "op": "move_delta", "args": [0, 0, 1],
        }
        pending_executor.queue_opcode(pending_command)
        pending_executor.reflex.collision_estop(20.0)
        pending_lock = pending_executor.reflex.lock_id
        pending_executor.capture_observation()
        pending_executor.heartbeat()
        pending = pending_executor.request_recovery(pending_episode, "pending-motion", pending_lock)
        self.assertFalse(pending["approved"])
        self.assertEqual(pending["reason"], "pending_motion")

    def test_collision_estop_stops_on_impact_step_records_displacement_and_cascades_queue(self):
        backend = NthStepCollisionBackend(collision_step=2)
        executor = ActionExecutor(backend)
        episode_id = executor.reset("mid-trajectory-collision")["episodeId"]
        executor.sync_goal("slow", episode_id, 1, 1, "g1", {"speedScale": 0.25})
        observation = executor.last_observation
        first = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": observation["observationId"], "validForMs": 1000, "dependsOn": [],
            "requires": {}, "op": "move_delta", "args": [4, 0, 0],
        }
        second = dict(first, id=2, dependsOn=[1])
        third = dict(first, id=3, dependsOn=[2])
        self.assertEqual(executor.queue_opcode(first)["status"], "QUEUED")
        self.assertEqual(executor.queue_opcode(second)["status"], "QUEUED")
        self.assertEqual(executor.queue_opcode(third)["status"], "QUEUED")
        start_steps = backend.clock.control_steps
        receipts = executor.drain_queued_actions()
        self.assertEqual([receipt["status"] for receipt in receipts], ["FAILED", "CANCELLED", "CANCELLED"])
        self.assertEqual(receipts[0]["note"], "COLLISION_ESTOP")
        self.assertEqual(backend.clock.control_steps - start_steps, 2)
        self.assertAlmostEqual(backend.ee_pos_cm[0], 2.0)
        self.assertEqual(executor.reflex.residual_displacement_cm, (1.0, 0.0, 0.0))
        self.assertEqual(executor.reflex.lock_id, "l1")

    def test_every_motion_opcode_checks_collision_at_each_control_step(self):
        motion_commands = (
            ("move_delta", [4.0, 0.0, 0.0, 1.0]),
            ("move_ee", [4.0, 0.0, 0.0, 1.0]),
            ("move_to", [4.0, 0.0, 15.0, 1.0]),
            ("align_pixel", [128.0, 128.0]),
            ("descend", [-4.0]),
            ("home", []),
            ("rotate", [90.0]),
            ("orient", [180.0, 0.0, 90.0]),
        )
        for action_id, (operation, args) in enumerate(motion_commands, 1):
            with self.subTest(operation=operation):
                backend = AnyMotionNthStepCollisionBackend(collision_step=2)
                executor = ActionExecutor(backend)
                episode_id = executor.reset(f"collision-{operation}")["episodeId"]
                executor.sync_goal("slow", episode_id, 1, 1, "g1", {"speedScale": 0.25})
                receipt = executor.submit_opcode({
                    "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": action_id,
                    "observationId": executor.last_observation["observationId"], "validForMs": 1000,
                    "dependsOn": [], "requires": {}, "op": operation, "args": args,
                })
                self.assertEqual(receipt["status"], "FAILED")
                self.assertEqual(receipt["note"], "COLLISION_ESTOP")
                self.assertEqual(backend.motion_steps, 2)
                self.assertTrue(executor.reflex.locked)

    def test_live_preempt_interrupts_multistep_motion_at_the_next_control_boundary(self):
        backend = SlowMotionBackend()
        executor = ActionExecutor(backend)
        episode_id = executor.reset("live-preempt")["episodeId"]
        executor.sync_goal("slow", episode_id, 1, 1, "g1", {"speedScale": 0.1})
        command = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": executor.last_observation["observationId"], "validForMs": 1000,
            "dependsOn": [], "requires": {}, "op": "move_delta", "args": [8, 0, 0],
        }
        receipts = []
        worker = threading.Thread(target=lambda: receipts.append(executor.submit_opcode(command)))
        worker.start()
        self.assertTrue(backend.first_step.wait(1.0))
        started = time.monotonic()
        cancelled = executor.preempt(episode_id, 1, "g1", "b1")
        elapsed = time.monotonic() - started
        worker.join(1.0)
        self.assertTrue(cancelled)
        self.assertFalse(worker.is_alive())
        self.assertEqual(receipts[0]["status"], "CANCELLED")
        self.assertLess(backend.clock.control_steps, 10)
        self.assertLess(elapsed, 0.5)

    def test_outer_worker_queue_cancellation_cascades_to_queued_dependents(self):
        first = self._opcode(92, batchId="worker-batch")
        second = self._opcode(93, batchId="worker-batch", dependsOn=[92])
        self.assertEqual(self.executor.queue_opcode(first)["status"], "QUEUED")
        self.assertEqual(self.executor.queue_opcode(second)["status"], "QUEUED")
        cancelled = self.executor.cancel_unstarted_opcode(first)
        self.assertEqual(cancelled["status"], "CANCELLED")
        self.assertEqual(self.executor.actions[(self.episode_id, 93)]["status"], "CANCELLED")

    def test_motion_rejects_large_workspace_overshoot_before_step_clamping(self):
        receipt = self.executor.submit_opcode(self._opcode(90, "move_to", (100.0, 0.0, 15.0)))
        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["note"], "WORKSPACE_REJECTED")

    def test_scripted_closed_loop_pick_and_trial_lift(self):
        observation = self.backend.capture_observation()
        command = self._opcode(1, "align_pixel", (observation["calibration"].cx, observation["calibration"].cy), observationId=observation["observationId"])
        self.assertEqual(self.executor.submit_opcode(command)["status"], "COMPLETED")
        command = self._opcode(2, "descend", (-8.0,))
        self.assertEqual(self.executor.submit_opcode(command)["status"], "COMPLETED")
        command = self._opcode(3, "grip", ("hold", "normal"))
        receipt = self.executor.submit_opcode(command)
        self.assertEqual(receipt["status"], "COMPLETED")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        command = self._opcode(4, "move_delta", (0, 0, 3), requires={"holdState": "HOLDING"})
        self.assertEqual(self.executor.submit_opcode(command)["status"], "COMPLETED")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        self.assertGreater(self.backend.cube_pose_cm[2], 2.0)

    def test_empty_grasp_forbids_lift_and_duplicate_is_idempotent(self):
        self.backend.grasp_available = False
        observation = self.backend.capture_observation()
        grip = self._opcode(10, "grip", ("hold", "normal"), observationId=observation["observationId"])
        first = self.executor.submit_opcode(grip)
        second = self.executor.submit_opcode(grip)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "COMPLETED")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.EMPTY)
        lift = self._opcode(11, "move_delta", (0, 0, 3), requires={"holdState": "HOLDING"})
        failed = self.executor.submit_opcode(lift)
        self.assertEqual(failed["status"], "FAILED")
        self.assertEqual(failed["note"], "precondition_failed")
        conflict = dict(grip, args=["hold", "firm"])
        self.assertEqual(self.executor.submit_opcode(conflict)["note"], "payload_conflict")
        dependent = self._opcode(12, "move_delta", (0, 0, 3), dependsOn=[11])
        self.assertEqual(self.executor.submit_opcode(dependent)["status"], "CANCELLED")

    def test_descend_soft_stops_on_table_contact(self):
        first = self.executor.submit_opcode(self._opcode(30, "descend", (-8.0,)))
        self.assertEqual(first["status"], "COMPLETED")
        second = self.executor.submit_opcode(self._opcode(31, "descend", (-8.0,), dependsOn=[30]))
        self.assertEqual(second["status"], "COMPLETED")
        self.assertEqual(second["note"], "CONTACT_STOP")
        self.assertEqual(self.backend.ee_pos_cm[2], 0.5)

    def test_collision_lock_cancels_dependent_action_and_requires_fresh_recovery(self):
        backend = CollisionSimBackend(seed=6)
        executor = ActionExecutor(backend)
        episode_id = executor.reset("collision-episode")["episodeId"]
        executor.sync_goal("collision-goal", episode_id, 1, 1, "g1", {})
        command = {
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 70,
            "observationId": executor.last_observation["observationId"], "validForMs": 1000, "dependsOn": [],
            "requires": {}, "op": "move_delta", "args": [1, 0, 0],
        }
        stopped = executor.submit_opcode(command)
        self.assertEqual(stopped["status"], "FAILED")
        self.assertEqual(stopped["note"], "COLLISION_ESTOP")
        lock_id = executor.reflex.lock_id
        self.assertEqual(lock_id, "l1")
        dependent = dict(command, id=71, dependsOn=[70], observationId=backend.capture_observation()["observationId"])
        self.assertEqual(executor.submit_opcode(dependent)["status"], "CANCELLED")
        refused = executor.request_recovery(episode_id, "recover-not-fresh", "stale-lock")
        self.assertFalse(refused["approved"])
        self.assertTrue(executor.reflex.locked)
        backend.contact_force_n = 0.0
        executor.capture_observation()
        executor.heartbeat()
        approved = executor.request_recovery(episode_id, "recover-fresh", lock_id)
        self.assertTrue(approved["approved"])
        self.assertTrue(executor.idle_ready)

    def test_epoch_goal_observation_freshness_and_old_episode_rejections(self):
        fresh = self.backend.capture_observation()
        self.assertEqual(self.executor.submit_opcode(self._opcode(20, epoch=0))["status"], "STALE")
        self.assertEqual(self.executor.submit_opcode(self._opcode(21, epoch=2))["status"], "STALE")
        self.assertEqual(self.executor.submit_opcode(self._opcode(22, goalId="old"))["status"], "STALE")
        old_goal = self.executor.sync_goal("sync-2", self.episode_id, 1, 0, "old-goal", {})
        self.assertEqual(old_goal["status"], "STALE")
        stale = self._opcode(23, observationId=fresh["observationId"], validForMs=10)
        self.backend.clock.advance_wall_time(11)
        self.assertEqual(self.executor.submit_opcode(stale)["status"], "STALE")
        unknown = self._opcode(24, observationId=999999)
        self.assertEqual(self.executor.submit_opcode(unknown)["status"], "STALE")
        old_episode_id = self.episode_id
        self.episode_id = self.executor.reset("episode-2")["episodeId"]
        self.assertNotEqual(old_episode_id, self.episode_id)
        self.assertEqual(self.executor.submit_opcode(self._opcode(25, episodeId=old_episode_id))["status"], "STALE")

    def test_sync_goal_idempotency_lock_persistence_recovery_and_preempt_scope(self):
        one = self.executor.sync_goal("sync-a", self.episode_id, 2, 2, "goal-2", {"maxStepCm": 3})
        duplicate = self.executor.sync_goal("sync-a", self.episode_id, 2, 2, "goal-2", {"maxStepCm": 3})
        self.assertEqual(one, duplicate)
        self.executor.reflex.activate_hold("normal", 4.0, True)
        self.executor.reflex.collision_estop(16.0)
        lock_id = self.executor.reflex.lock_id
        self.executor.sync_goal("sync-b", self.episode_id, 3, 3, "goal-3", {})
        self.assertTrue(self.executor.reflex.locked)
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        release = self._opcode(40, "grip", ("release",), epoch=3, goalId="goal-3")
        self.assertEqual(self.executor.submit_opcode(release)["note"], "reflex_locked")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        old_lock = lock_id
        new_lock = self.executor.reflex.collision_estop(17.0)
        self.assertNotEqual(old_lock, new_lock)
        self.executor.capture_observation()
        self.executor.heartbeat()
        self.assertFalse(self.executor.request_recovery(self.episode_id, "recover-1", old_lock)["approved"])
        recovery = self.executor.request_recovery(self.episode_id, "recover-2", new_lock)
        self.assertTrue(recovery["approved"])
        self.assertTrue(recovery["idleReady"])
        self.executor.sync_goal("sync-c", self.episode_id, 4, 4, "goal-4", {})
        queued = self._opcode(80, epoch=4, goalId="goal-4", batchId="batch-1")
        self.assertEqual(self.executor.queue_opcode(queued)["status"], "QUEUED")
        self.assertTrue(self.executor.preempt(self.episode_id, 4, "goal-4", "batch-1"))
        self.assertEqual(self.executor.actions[(self.episode_id, 80)]["status"], "CANCELLED")
        self.executor.sync_goal("sync-d", self.episode_id, 5, 5, "goal-5", {})
        newer = self._opcode(81, epoch=5, goalId="goal-5", batchId="batch-2")
        self.assertEqual(self.executor.queue_opcode(newer)["status"], "QUEUED")
        self.assertFalse(self.executor.preempt(self.episode_id, 4, "goal-4", "batch-2"))
        self.assertEqual(len(self.executor._queued_actions), 1)
        self.assertEqual(self.executor.drain_queued_actions()[0]["status"], "COMPLETED")

    def test_malformed_packets_and_observation_permissions(self):
        malformed = self.executor.submit_opcode({"episodeId": self.episode_id, "id": "bad"})
        self.assertEqual(malformed["status"], "FAILED")
        self.assertEqual(malformed["note"], "malformed_opcode")
        self.backend.set_observation_mode("vision")
        vision = self.backend.capture_observation()
        self.assertNotIn("sensor", vision)
        self.assertNotIn("cubePoseCm", vision["rawSummary"])
        self.assertNotIn("isGrasping", vision["rawSummary"])
        self.backend.set_observation_mode("oracle")
        oracle = self.backend.capture_observation()
        self.assertIn("sensor", oracle)
        self.assertIn("cubePoseCm", oracle["rawSummary"])
        self.assertIn("isGrasping", oracle["rawSummary"])

    def test_maniskill_sensor_mode_never_uses_or_exposes_is_grasped_extra(self):
        backend = object.__new__(ManiSkillBackend)
        backend.clock = SimulationClock()
        backend.task = "test"
        backend.env = SimpleNamespace(agent=SimpleNamespace())
        backend.observation_mode = "sensors"
        backend._episode_id = "sensor-test"
        backend._next_observation_id = 0
        backend._observations = {}
        backend._last_obs = {
            "extra": {"is_grasped": True, "contact_force_n": 0.0},
            "sensor_param": {},
            "sensor_data": {},
        }
        backend._last_info = {}
        backend.ee_pos_cm = (0.0, 0.0, 15.0)
        backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
        backend.grip_width_cm = 8.0
        backend.contact_force_n = None
        backend.contact_force_vector_n = None
        backend.min_joint_margin_deg = None
        backend.grasped = False
        backend.capture_observation()
        observation = backend.capture_observation()
        self.assertEqual(observation["sensor"]["holdState"], "OPEN")
        self.assertEqual(observation["sensor"]["holdStateSource"], "estimated")
        self.assertNotIn("extra", observation["rawSummary"])
        self.assertNotIn("is_grasped", str(observation))

        backend.observation_mode = "oracle"
        oracle = backend.capture_observation()
        self.assertIn("is_grasped", oracle["rawSummary"]["extra"])

    def test_non_oracle_grasp_estimate_requires_bilateral_finger_contact(self):
        class ContactRobot:
            links_map = {
                "panda_link3": object(),
                "panda_leftfinger": object(),
                "panda_rightfinger": object(),
            }

            def __init__(self):
                self.forces = [[0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

            def get_net_contact_forces(self, link_names):
                return [self.forces]

        robot = ContactRobot()
        backend = object.__new__(ManiSkillBackend)
        backend.clock = SimulationClock()
        backend.task = "test"
        backend.env = SimpleNamespace(agent=SimpleNamespace(robot=robot))
        backend.observation_mode = "sensors"
        backend._episode_id = "finger-contact-test"
        backend._next_observation_id = 0
        backend._observations = {}
        backend._last_obs = {
            "extra": {"is_grasped": True},
            "sensor_param": {},
            "sensor_data": {},
        }
        backend._last_info = {}
        backend.ee_pos_cm = (0.0, 0.0, 15.0)
        backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
        backend.grip_width_cm = 4.0
        backend.contact_force_n = None
        backend.contact_force_vector_n = None
        backend.left_finger_contact_force_n = None
        backend.right_finger_contact_force_n = None
        backend.min_joint_margin_deg = None
        backend.grasped = False
        observation = backend.capture_observation()
        self.assertGreaterEqual(observation["rawSummary"]["contactForceN"], 1.0)
        self.assertEqual(observation["sensor"]["holdState"], "OPEN")

        # Same-direction table impact on both fingers must NOT be mistaken for HOLDING.
        robot.forces = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.2], [0.0, 0.0, 1.1]]
        same_dir = backend.capture_observation()
        self.assertEqual(same_dir["sensor"]["holdState"], "OPEN")

        # Opposing bilateral jaw squeeze must estimate HOLDING.
        robot.forces = [[0.0, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, -1.1, 0.0]]
        bilateral = backend.capture_observation()
        self.assertEqual(bilateral["sensor"]["holdState"], "HOLDING")

    def test_watchdog_locks_but_keeps_grip_held(self):
        self.executor.reflex.activate_hold("normal", 4.0, True)
        self.executor.heartbeat()
        self.backend.clock.advance_wall_time(1501)
        event = self.executor.check_watchdog(session_active=True)
        self.assertEqual(event["code"], "WATCHDOG_STOP")
        self.assertEqual(self.executor.reflex.hold_state, HoldState.HOLDING)
        self.assertTrue(self.executor.reflex.locked)

    def test_overlapping_websocket_sessions_keep_watchdog_active_after_old_disconnect(self):
        executor = ActionExecutor(MockSimBackend())
        executor.reset("overlapping-sockets")
        executor.register_session("socket-old")
        executor.register_session("socket-new")
        executor.unregister_session("socket-old")
        self.assertTrue(executor.session_active)
        executor.backend.clock.advance_wall_time(1501)
        event = executor.check_watchdog()
        self.assertIsNotNone(event)
        self.assertEqual(event["code"], "WATCHDOG_STOP")
        self.assertTrue(executor.session_active)


class GatewayBufferTests(unittest.TestCase):
    def test_priority_messages_precede_latest_telemetry_and_frames_coalesce(self):
        buffer = LatestFrameBuffer()
        buffer.publish_telemetry({"type": "telemetry", "observationId": 1})
        buffer.publish_telemetry({"type": "telemetry", "observationId": 2})
        buffer.publish_priority({"type": "receipt", "id": 4})
        self.assertEqual(buffer.pop(), {"type": "receipt", "id": 4})
        self.assertEqual(buffer.pop(), {"type": "telemetry", "observationId": 2})
        self.assertIsNone(buffer.pop())

    def test_real_time_idle_keeps_the_gripper_control_active(self):
        backend = MockSimBackend(clock=SimulationClock(mode="real_time"))
        executor = ActionExecutor(backend)
        episode_id = executor.reset("idle-hold")["episodeId"]
        executor.sync_goal("idle-hold-goal", episode_id, 1, 1, "g1", {})
        backend.grasped = True
        backend.grip_width_cm = 4.0
        executor.reflex.activate_hold("normal", 4.0, True)
        self.assertEqual(executor.advance_idle_wall_time(1000, update_wall=True), 20)
        self.assertEqual(backend.clock.physics_steps, 100)
        self.assertEqual(backend.last_control_vector["gripper"], "hold")
        self.assertEqual(executor.reflex.hold_state, HoldState.HOLDING)

    def test_server_requires_explicit_mock_mode_and_reports_backend_and_reflex_mode(self):
        mock_service = _create_service(mock=True)
        reset = mock_service.reset("client-name")
        self.assertEqual(reset["backend"], "mock")
        self.assertEqual(reset["reflexMode"], "control_step_baseline")
        self.assertEqual(mock_service.get_health()["backend"], "mock")
        with patch("pc_server.server.ManiSkillBackend", side_effect=RuntimeError("ManiSkill missing")):
            with self.assertRaisesRegex(RuntimeError, "ManiSkill missing"):
                _create_service(mock=False)

    def test_non_loopback_server_auth_accepts_bearer_and_header_tokens(self):
        self.assertFalse(_requires_auth("127.0.0.1"))
        self.assertTrue(_requires_auth("0.0.0.0"))
        self.assertTrue(_token_matches("secret", "Bearer secret", None))
        self.assertTrue(_token_matches("secret", None, "secret"))
        self.assertFalse(_token_matches("secret", "Bearer other", None))
        with self.assertRaisesRegex(RuntimeError, "RUA_SERVER_TOKEN"):
            _validate_server_auth("0.0.0.0", None)
        self.assertFalse(_validate_server_auth("127.0.0.1", None))

    def test_nonblocking_opcode_runner_keeps_event_loop_responsive_to_heartbeat_and_preempt(self):
        async def scenario():
            backend = SlowMotionBackend()
            executor = ActionExecutor(backend)
            episode_id = executor.reset("async-runner")["episodeId"]
            executor.sync_goal("async-goal", episode_id, 1, 1, "g1", {"speedScale": 0.1})
            command = {
                "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 7,
                "observationId": executor.last_observation["observationId"], "validForMs": 1000,
                "dependsOn": [], "requires": {}, "op": "move_delta", "args": [8, 0, 0],
            }
            action_task = asyncio.create_task(submit_opcode_nonblocking(executor, command))
            self.assertTrue(await asyncio.to_thread(backend.first_step.wait, 1.0))
            preempt_task = asyncio.create_task(asyncio.to_thread(executor.preempt, episode_id, 1, "g1", "b1"))
            await asyncio.sleep(0)
            heartbeat = executor.heartbeat()
            cancelled = await asyncio.wait_for(preempt_task, 1.0)
            receipt = await asyncio.wait_for(action_task, 1.0)
            return heartbeat, cancelled, receipt

        heartbeat, cancelled, receipt = asyncio.run(scenario())
        self.assertEqual(heartbeat["type"], "heartbeat_ack")
        self.assertTrue(cancelled)
        self.assertEqual(receipt["status"], "CANCELLED")

    def test_depth_grid_computes_3x3_region_medians_and_obj_relief(self):
        # 6x6 depth map in millimeters (int16 -> /10.0 cm):
        # outer 8 tiles = 200mm (20.0cm), center 2x2 tile = 150mm (15.0cm) with an invalid 0 outlier.
        depth_mm = [[200 for _ in range(6)] for _ in range(6)]
        depth_mm[2][2] = 0
        depth_mm[2][3] = 150
        depth_mm[3][2] = 150
        depth_mm[3][3] = 150
        grid, center, relief = ManiSkillBackend._compute_depth_grid_and_relief(depth_mm, "int16")
        self.assertEqual(grid, [20.0, 20.0, 20.0, 20.0, 15.0, 20.0, 20.0, 20.0, 20.0])
        self.assertAlmostEqual(center, 15.0)
        self.assertAlmostEqual(relief, 5.0)

    def test_make_clock_reads_actual_env_frequencies_and_max_steps(self):
        fake_env = SimpleNamespace(
            _max_episode_steps=120,
            unwrapped=SimpleNamespace(control_freq=25, sim_freq=200),
        )
        clock = ManiSkillBackend._make_clock_from_env(fake_env)
        self.assertEqual(clock.control_hz, 25.0)
        self.assertEqual(clock.physics_hz, 200.0)
        self.assertEqual(clock.substeps_per_control, 8)
        self.assertEqual(clock.max_control_steps, 120)

    def test_project_tcp_crosshair_uses_calibration_and_angle_wrap_handles_180_boundary(self):
        from pc_server.server import _project_tcp_crosshair

        calibration = CameraCalibration(
            fx=128.0,
            fy=128.0,
            cx=128.0,
            cy=128.0,
            width=256,
            height=256,
            scale_x=1.0,
            scale_y=1.0,
            T_base_cam=(
                (1.0, 0.0, 0.0, -2.0),
                (0.0, -1.0, 0.0, 4.0),
                (0.0, 0.0, -1.0, 25.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )
        px, py = _project_tcp_crosshair(
            {"calibration": calibration},
            {"eePosCm": [0.0, 0.0, 18.0], "centerDepthCm": 16.0},
            256,
            256,
        )
        self.assertGreater(px, 128)
        self.assertGreater(py, 128)
        self.assertAlmostEqual(ManiSkillBackend._wrap_angle_deg(179.5 - (-179.8)), -0.7, places=6)

    def test_audit_regressions_collision_recovery_clipped_release_move_ee_and_retreat(self):
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        episode_id = executor.reset("audit-reg")["episodeId"]
        executor.sync_goal("sg1", episode_id, 1, 1, "g1", {"maxStepCm": 2.0})
        executor.heartbeat()

        # P0-01: ongoing 100N collision force must deny recovery
        backend.contact_force_n = 100.0
        lock_id = executor.reflex.collision_estop(100.0)
        executor._record_post_lock_observation()
        executor.heartbeat()
        denied = executor.request_recovery(episode_id, "r1", lock_id)
        self.assertFalse(denied["approved"])
        self.assertEqual(denied["reason"], "collision_force_still_high")
        backend.contact_force_n = 0.0
        approved = executor.request_recovery(episode_id, "r2", lock_id)
        self.assertTrue(approved["approved"])

        # P0-06: clipped approach cancels dependent grip release
        executor.sync_goal("sg2", episode_id, 2, 2, "g2", {"maxStepCm": 2.0})
        obs_id = executor.last_observation["observationId"]
        move_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 2, "goalId": "g2", "batchId": "b1", "id": 10,
            "observationId": obs_id, "validForMs": 5000, "dependsOn": [], "op": "move_delta", "args": [6, 0, 0],
        })
        self.assertEqual(move_rcpt["note"], "STEP_CLAMPED")
        rel_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 2, "goalId": "g2", "batchId": "b1", "id": 11,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000,
            "dependsOn": [10], "op": "grip", "args": ["release"],
        })
        self.assertEqual(rel_rcpt["status"], "CANCELLED")
        self.assertEqual(rel_rcpt["note"], "dependency_clipped")

        # P1-08: move_ee (0,0,1) at RPY=(180,0,0) moves -1cm in world Z
        z_before = backend.ee_pos_cm[2]
        ee_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 2, "goalId": "g2", "batchId": "b2", "id": 12,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000,
            "dependsOn": [], "op": "move_ee", "args": [0, 0, 1],
        })
        self.assertEqual(ee_rcpt["status"], "COMPLETED")
        self.assertAlmostEqual(backend.ee_pos_cm[2], z_before - 1.0, places=3)

        # Without a predictive model no direction proves escape from a low margin.
        backend.min_joint_margin_deg = 1.9
        lat_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 2, "goalId": "g2", "batchId": "b3", "id": 13,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000,
            "dependsOn": [], "op": "move_delta", "args": [2, 0, 0],
        })
        self.assertEqual(lat_rcpt["status"], "FAILED")
        self.assertEqual(lat_rcpt["note"], "JOINT_LIMIT")
        up_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 2, "goalId": "g2", "batchId": "b4", "id": 14,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000,
            "dependsOn": [], "op": "move_delta", "args": [0, 0, 2],
        })
        self.assertEqual(up_rcpt["status"], "FAILED")
        self.assertEqual(up_rcpt["note"], "JOINT_LIMIT")

    def test_bilateral_net_external_force_cancels_squeeze_but_detects_held_object_bump(self):
        class FingerForceRobot:
            links_map = {
                "panda_link3": object(),
                "panda_leftfinger": object(),
                "panda_rightfinger": object(),
            }

            def __init__(self, forces):
                self.forces = forces

            def get_net_contact_forces(self, link_names):
                return [self.forces]

        backend = object.__new__(ManiSkillBackend)
        backend.clock = SimulationClock()
        backend.task = "StackCube-v1"
        backend.observation_mode = "sensors"
        backend._episode_id = "net-ext-force"
        backend._next_observation_id = 0
        backend._observations = {}
        backend._last_obs = {"extra": {}, "sensor_param": {}, "sensor_data": {}}
        backend._last_info = {}
        backend.ee_pos_cm = (0.0, 0.0, 5.0)
        backend.ee_rpy_deg = (180.0, 0.0, 0.0)
        backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
        backend.grip_width_cm = 4.0
        backend.contact_force_n = None
        backend.contact_force_vector_n = None
        backend.left_finger_contact_force_n = None
        backend.right_finger_contact_force_n = None
        backend.min_joint_margin_deg = 25.0
        backend.grasped = True

        # Pure opposing 20N jaw squeeze cancels to ~0N external force
        robot = FingerForceRobot([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [-20.0, 0.0, 0.0]])
        backend.env = SimpleNamespace(agent=SimpleNamespace(robot=robot))
        obs_clean = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 0.0, places=4)
        self.assertEqual(obs_clean["sensor"]["contactState"], "FREE")

        # Held cube bumps sideways (+6N Y on each finger -> 12N net external force)
        robot.forces = [[0.0, 0.0, 0.0], [20.0, 6.0, 0.0], [-20.0, 6.0, 0.0]]
        obs_bump = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 12.0, places=4)
        self.assertEqual(obs_bump["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertEqual(obs_bump["sensor"]["contactDir"], "right")

        # Lifting off a tabletop sheds any initial 4.4N table-contact tare via monotonic downward ratchet,
        # while a subsequent 5N contact still immediately triggers SOFT_TOUCH.
        backend._hold_finger_residual_local_n = None
        robot.forces = [[0.0, 0.0, 0.0], [20.0, 2.2, 0.0], [-20.0, 2.2, 0.0]]  # 4.4N while pressed on table
        backend.capture_observation()
        robot.forces = [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [-20.0, 0.0, 0.0]]  # lifted into free air (0N)
        obs_lifted = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 0.0, places=4)
        self.assertEqual(obs_lifted["sensor"]["contactState"], "FREE")
        robot.forces = [[0.0, 0.0, 0.0], [20.0, 0.0, 2.5], [-20.0, 0.0, 2.5]]  # real 5N touchdown on green cube
        obs_touch = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 5.0, places=4)
        self.assertEqual(obs_touch["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertEqual(obs_touch["sensor"]["contactDir"], "bottom")

        # Exact Newton's 3rd Law external F/T via scene.get_contacts():
        # Even if PhysX finger links have a 21N internal solver residual in free air,
        # zero external contacts on {robot + held_body} must report 0.0N / FREE;
        # real contact between held_body and an external support reports exact force and bottom dir.
        fake_contacts = [
            SimpleNamespace(bodies=[SimpleNamespace(name="panda_leftfinger"), SimpleNamespace(name="cubeA")], points=[SimpleNamespace(impulse=[0.34, 0.0, 0.0])]),
            SimpleNamespace(bodies=[SimpleNamespace(name="panda_rightfinger"), SimpleNamespace(name="cubeA")], points=[SimpleNamespace(impulse=[-0.21, -0.15, 0.0])]),
        ]
        robot.forces = [[0.0, 0.0, 0.0], [34.0, 0.0, 0.0], [-21.0, -15.0, 0.0]]
        backend.env = SimpleNamespace(
            agent=SimpleNamespace(robot=robot),
            scene=SimpleNamespace(get_contacts=lambda: fake_contacts),
        )
        obs_free_scene = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 0.0, places=4)
        self.assertEqual(obs_free_scene["sensor"]["contactState"], "FREE")

        # Held cubeA touches external cubeB with +6N upward (+Z) over dt=0.01s (impulse=+0.06)
        fake_contacts.append(
            SimpleNamespace(bodies=[SimpleNamespace(name="cubeA"), SimpleNamespace(name="cubeB")], points=[SimpleNamespace(impulse=[0.0, 0.0, 0.06])])
        )
        obs_ext_scene = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 6.0, places=4)
        self.assertEqual(obs_ext_scene["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertEqual(obs_ext_scene["sensor"]["contactDir"], "bottom")

    def test_p1_realtime_final_idle_step_and_unevaluated_reset_guard(self):
        # P1-16: 1-step real_time clock must invoke on_control_step before sealing
        clock = SimulationClock(mode="real_time", control_hz=20.0, max_control_steps=1)
        clock.reset()
        calls = []
        steps = clock.advance_wall_time(50.0, on_control_step=lambda: (calls.append(clock.sealed) or True))
        self.assertEqual(steps, 1)
        self.assertEqual(calls, [False])
        self.assertTrue(clock.sealed)

        # P1-17: ActionExecutor.reset() refuses unevaluated sealed episode before mutating task
        backend = MockSimBackend(clock=SimulationClock(mode="paused", max_control_steps=1))
        executor = ActionExecutor(backend)
        executor.reset(task="PickCube-v1")
        backend.clock.step_control()
        self.assertTrue(backend.clock.sealed)
        with self.assertRaisesRegex(RuntimeError, "evaluated"):
            executor.reset(task="StackCube-v1")
        self.assertEqual(backend.task, "PickCube-v1")
        executor.evaluate()
        executor.reset(task="StackCube-v1")
        self.assertEqual(backend.task, "StackCube-v1")

    def test_crosshair_ray_depth_matches_align_pixel_inverse(self):
        from pc_server.server import _project_tcp_crosshair

        # Offset wrist camera looking straight down from (0, -4, 14.7) while TCP is at (0, 0, 7.8)
        # directly above a 4cm-tall cube top (z=4.0cm), while image center sees the tabletop (z=0cm).
        t_base_cam = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, -4.0),
            (0.0, 0.0, -1.0, 14.7),
            (0.0, 0.0, 0.0, 1.0),
        )
        # At (0, 0, 4.0), camera coords are (0, -4.0, 10.7) -> pixel (128, 128 - 200*4/10.7) = (128, 53.2)
        # Depth map returns 10.7cm on the cube top (near y <= 90) and 14.7cm on the tabletop.
        def depth_sampler(u: float, v: float) -> float:
            return 10.7 if v <= 80.0 else 14.7

        cal = CameraCalibration(
            fx=200.0, fy=200.0, cx=128.0, cy=128.0, width=256, height=256,
            T_base_cam=t_base_cam, depth_sampler=depth_sampler,
        )
        sensor = {"eePosCm": [0.0, 0.0, 7.8], "centerDepthCm": 14.7}
        raw_obs = {"calibration": cal, "captureMonoMs": 1000.0, "sensor": sensor}
        px, py = _project_tcp_crosshair(raw_obs, sensor, 256, 256)
        # Must hit cube top (z=4.0 -> py ~ 53), NOT tabletop (z=0.0 -> py ~ 74).
        self.assertLess(py, 60)
        controller = MotionController(clock_ms=lambda: 1000.0)
        delta = controller.align_pixel(px, py, raw_obs, current_tcp_cm=(0.0, 0.0, 7.8))
        self.assertLess(abs(delta[0]), 0.3)
        self.assertLess(abs(delta[1]), 0.3)

    def test_collision_estop_compliant_backoff_unblocks_recovery(self):
        class PinContactBackend(MockSimBackend):
            def move_tcp(self, target_cm, control=None):
                ok = super().move_tcp(target_cm, control)
                if self.ee_pos_cm[2] <= 2.2:
                    self.contact_force_n = 20.0
                    self.contact_force_vector_n = (0.0, 0.0, 20.0)
                else:
                    self.contact_force_n = 0.0
                    self.contact_force_vector_n = (0.0, 0.0, 0.0)
                return ok

        backend = PinContactBackend()
        executor = ActionExecutor(backend)
        episode_id = executor.reset("backoff-test")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 3.0)
        executor.sync_goal("sg1", episode_id, 1, 1, "g1", {"maxStepCm": 5.0})
        executor.heartbeat()
        obs_id = executor.last_observation["observationId"]
        receipt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs_id, "validForMs": 5000, "dependsOn": [], "op": "move_delta", "args": [0, 0, -1.5],
        })
        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["note"], "COLLISION_ESTOP")
        self.assertTrue(executor.reflex.locked)
        # Impact stops immediately while pinned; requesting recovery triggers L0 backoff and unlocks.
        self.assertGreaterEqual(backend.contact_force_n, executor.reflex.force_stop_n)
        executor.heartbeat()
        ack = executor.request_recovery(episode_id, "rec-1", executor.reflex.lock_id)
        self.assertTrue(ack["approved"])
        self.assertFalse(executor.reflex.locked)
        self.assertGreater(backend.ee_pos_cm[2], 2.2)
        self.assertLess(backend.contact_force_n, executor.reflex.force_stop_n * 0.5)

    def test_mosaic_draws_view_labels_and_extrinsic_base_axes_hud(self):
        from pc_server.server import _draw_base_axes_hud

        class FakeDraw:
            def __init__(self) -> None:
                self.lines: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] = []
                self.texts: list[tuple[tuple[int, int], str]] = []
            def rectangle(self, *_args, **_kwargs) -> None:
                pass
            def ellipse(self, *_args, **_kwargs) -> None:
                pass
            def line(self, xy, fill=(0, 0, 0), **_kwargs) -> None:
                self.lines.append((xy, fill))
            def text(self, xy, text, **_kwargs) -> None:
                self.texts.append((xy, text))

        # 90-deg rotated camera: base +X maps to image +v (down), base +Y maps to image -u (left).
        t_rot90 = (
            (0.0, 1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 20.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        draw = FakeDraw()
        _draw_base_axes_hud(draw, t_rot90, (220, 220), axis_len=20)
        labels = [label for _, label in draw.texts]
        self.assertEqual(labels, ["X", "Y"])
        # +X line goes straight down: (220, 220) -> (220, 240)
        self.assertEqual(draw.lines[0][0], (220, 220, 220, 240))
        # +Y line goes straight left: (220, 220) -> (200, 220)
        self.assertEqual(draw.lines[1][0], (220, 220, 200, 220))

    def test_measure_pixel_align_measurement_and_strict_tcp_clearance(self):
        # 1) Strict TCP clearance: returns real depth hit or (None, None) when missing (never fabricates).
        t_base_cam = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, -4.0),
            (0.0, 0.0, -1.0, 14.7),
            (0.0, 0.0, 0.0, 1.0),
        )
        cal_ok = CameraCalibration(
            fx=200.0, fy=200.0, cx=128.0, cy=128.0, width=256, height=256,
            T_base_cam=t_base_cam, depth_sampler=lambda u, v: 10.7 if v <= 80.0 else 14.7,
        )
        surf_z, clr = cal_ok.measure_tcp_clearance((0.0, 0.0, 7.8))
        self.assertIsNotNone(surf_z)
        self.assertIsNotNone(clr)
        self.assertAlmostEqual(surf_z, 3.8, delta=0.6)
        self.assertAlmostEqual(clr, 7.8 - surf_z, delta=0.05)

        cal_no_depth = CameraCalibration(
            fx=200.0, fy=200.0, cx=128.0, cy=128.0, width=256, height=256,
            T_base_cam=t_base_cam, depth_sampler=None,
        )
        self.assertEqual(cal_no_depth.measure_tcp_clearance((0.0, 0.0, 7.8)), (None, None))

        # 2) Read-only measure_pixel consumes 0 control steps and returns measurement; align_pixel also attaches measurement.
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        episode_id = executor.reset("measure-test")["episodeId"]
        executor.sync_goal("sg1", episode_id, 1, 1, "g1", {"maxStepCm": 5.0})
        executor.heartbeat()
        obs_id = executor.last_observation["observationId"]
        steps_before = backend.clock.control_steps
        m_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": obs_id, "validForMs": 5000, "dependsOn": [], "op": "measure_pixel", "args": [128, 128],
        })
        self.assertEqual(m_rcpt["status"], "COMPLETED")
        self.assertEqual(m_rcpt["note"], "MEASURED")
        self.assertEqual(backend.clock.control_steps, steps_before)
        self.assertIn("measurement", m_rcpt)
        self.assertIn(m_rcpt["measurement"]["confidence"], {"high", "medium"})
        self.assertIsNotNone(m_rcpt["measurement"]["surfaceZCm"])
        flat_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 10,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "measure_pixel", "args": [20, 20],
        })
        self.assertEqual(flat_rcpt["measurement"]["confidence"], "high")

        a_rcpt = executor.submit_opcode({
            "episodeId": episode_id, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 2,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "align_pixel", "args": [132, 128],
        })
        self.assertEqual(a_rcpt["status"], "COMPLETED")
        self.assertIn("measurement", a_rcpt)
        self.assertIsNotNone(a_rcpt["measurement"]["surfaceZCm"])

        # 3) Vision mode disables measure_pixel.
        vision_backend = MockSimBackend(observation_mode="vision")
        vision_exec = ActionExecutor(vision_backend)
        v_ep = vision_exec.reset("measure-vision")["episodeId"]
        vision_exec.sync_goal("sgv", v_ep, 1, 1, "g1", {"maxStepCm": 5.0})
        vision_exec.heartbeat()
        v_rcpt = vision_exec.submit_opcode({
            "episodeId": v_ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": vision_exec.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "measure_pixel", "args": [128, 128],
        })
        self.assertEqual(v_rcpt["status"], "FAILED")
        self.assertEqual(v_rcpt["note"], "vision_mode_disabled")

    def test_low_holding_backoff_adds_upward_z_and_local_heightmap(self):
        # 1) Low/holding lateral collision backoff must include upward +Z lift to clear tabletop.
        class LateralPinBackend(MockSimBackend):
            def move_tcp(self, target_cm, control=None):
                ok = super().move_tcp(target_cm, control)
                if self.ee_pos_cm[2] <= 4.3:
                    self.contact_force_n = 18.0
                    self.contact_force_vector_n = (18.0, 0.0, 0.0)
                else:
                    self.contact_force_n = 0.0
                    self.contact_force_vector_n = (0.0, 0.0, 0.0)
                return ok

        backend = LateralPinBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("lat-backoff")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 4.5)
        executor.sync_goal("sg1", ep, 1, 1, "g1", {"maxStepCm": 5.0})
        executor.heartbeat()
        rcpt = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "move_delta", "args": [0, 0, -0.5],
        })
        self.assertEqual(rcpt["note"], "COLLISION_ESTOP")
        executor.heartbeat()
        ack = executor.request_recovery(ep, "rec-lat", executor.reflex.lock_id)
        self.assertTrue(ack["approved"])
        self.assertGreater(backend.ee_pos_cm[2], 4.3)

        # 2) Base-frame 7x7 local heightmap captures elevated center cube vs flat tabletop and returns None without depth.
        t_topdown = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 15.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        # Cube of +/-2cm around (0,0) has z=4cm -> depth=11cm; tabletop z=0cm -> depth=15cm.
        def cube_depth(u: float, v: float) -> float:
            # At depth 11cm, +/-2cm spans +/-36px around (128,128).
            if abs(u - 128.0) <= 32.0 and abs(v - 128.0) <= 32.0:
                return 11.0
            return 15.0

        cal = CameraCalibration(
            fx=200.0, fy=200.0, cx=128.0, cy=128.0, width=256, height=256,
            T_base_cam=t_topdown, depth_sampler=cube_depth,
        )
        hm = cal.build_local_heightmap((0.0, 0.0, 10.0), grid_size=7, cell_cm=1.5, pixel_stride=4)
        self.assertIsNotNone(hm)
        self.assertEqual(hm["size"], 7)
        self.assertAlmostEqual(hm["gridCm"][3][3], 4.0, delta=0.2)
        self.assertAlmostEqual(hm["gridCm"][0][0], 0.0, delta=0.2)

        cal_none = CameraCalibration(
            fx=200.0, fy=200.0, cx=128.0, cy=128.0, width=256, height=256,
            T_base_cam=t_topdown, depth_sampler=None,
        )
        self.assertIsNone(cal_none.build_local_heightmap((0.0, 0.0, 10.0)))

    def test_base_rot_delta_and_holding_force_tare_and_clearance(self):
        # 1) Pure yaw change at inverted roll=180, yaw=90 produces pure base wz with zero wx/wy.
        wx, wy, wz = ManiSkillBackend._base_rot_delta_deg((180.0, 0.0, 90.0), (180.0, 0.0, 105.0))
        self.assertAlmostEqual(wx, 0.0, places=4)
        self.assertAlmostEqual(wy, 0.0, places=4)
        self.assertAlmostEqual(wz, 15.0, places=4)

        # 2) Holding static residual (4N asymmetric squeeze) is tared to FREE; new 10N bump triggers SOFT_TOUCH.
        backend = ManiSkillBackend.__new__(ManiSkillBackend)
        backend.observation_mode = "sensors"
        backend.task = "StackCube-v1"
        backend.clock = SimulationClock(mode="paused")
        backend.ee_pos_cm = (0.0, 0.0, 14.0)
        backend.ee_rpy_deg = (180.0, 0.0, 90.0)
        backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
        backend.grip_width_cm = 4.0
        backend.grasped = True
        backend.min_joint_margin_deg = 25.0
        backend._last_obs = {}
        backend._observations = {}
        backend._next_observation_id = 0
        backend._episode_id = "ep-tare"
        backend._hold_finger_residual_vec_n = None
        forces_state = {"f": [[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, -16.0, 0.0]]}

        class FakeRobot:
            links_map = {"panda_hand": 0, "panda_leftfinger": 1, "panda_rightfinger": 2}
            def get_net_contact_forces(self, _names):
                return forces_state["f"]
            def get_qpos(self):
                return [0.0] * 7 + [0.02, 0.02]

        class FakeAgent:
            robot = FakeRobot()
            tcp = None

        class FakeEnv:
            agent = FakeAgent()

        backend.env = FakeEnv()
        obs_free = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 0.0, places=4)
        self.assertEqual(obs_free["sensor"]["contactState"], "FREE")
        self.assertIsNone(obs_free["sensor"]["tcpClearanceCm"])

        # Add 10N bottom impact while holding -> must trigger SOFT_TOUCH.
        forces_state["f"] = [[0.0, 0.0, 0.0], [0.0, 20.0, 5.0], [0.0, -16.0, 5.0]]
        obs_hit = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 10.0, places=4)
        self.assertEqual(obs_hit["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertEqual(obs_hit["sensor"]["contactDir"], "bottom")

        # 3) Deep grasp with 20N palm internal contact on panda_hand is tared cleanly to FREE,
        # while an external arm-link collision still triggers HARD_CONTACT immediately.
        backend._hold_finger_residual_local_n = None
        forces_state["f"] = [[0.0, 0.0, 20.0], [0.0, 18.0, 0.0], [0.0, -18.0, 0.0]]
        obs_palm = backend.capture_observation()
        self.assertAlmostEqual(backend.contact_force_n, 0.0, places=4)
        self.assertEqual(obs_palm["sensor"]["contactState"], "FREE")

    def test_contact_state_single_source_of_truth_matches_descend_touch_threshold(self):
        from pc_server.server import build_telemetry_message

        class LightTouchBackend(MockSimBackend):
            def move_tcp(self, target_cm, control=None):
                ok = super().move_tcp(target_cm, control)
                if self.ee_pos_cm[2] <= 7.0:
                    self.contact_force_n = 1.85
                    self.contact_force_vector_n = (0.0, 0.0, 1.85)
                return ok

        backend = LightTouchBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset("ssot-contact")["episodeId"]
        backend.ee_pos_cm = (0.0, 0.0, 7.5)
        executor.sync_goal("g1", ep, 1, 1, "g1", {"maxStepCm": 5.0, "touchStopN": 2.5})
        executor.heartbeat()
        rcpt = executor.submit_opcode({
            "episodeId": ep, "epoch": 1, "goalId": "g1", "batchId": "b1", "id": 1,
            "observationId": executor.last_observation["observationId"], "validForMs": 5000, "dependsOn": [],
            "op": "descend", "args": [-1.0, 1.8],
        })
        self.assertEqual(rcpt["status"], "COMPLETED")
        self.assertEqual(rcpt["note"], "CONTACT_STOP")
        msg = build_telemetry_message(executor, executor.last_observation)
        self.assertEqual(msg["sensor"]["contactState"], "SOFT_TOUCH")
        self.assertAlmostEqual(msg["sensor"]["contactForceN"], 1.85, places=2)
        self.assertEqual(msg["sensor"]["contactDir"], "bottom")
        self.assertIn("contact_stop", msg["sensor"]["signals"])

if __name__ == "__main__":
    unittest.main()
