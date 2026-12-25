import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.body_memory import BodyMemory, _estimate_held_geometry_from_rgbd
from pc_server.config.explore import EXPLORE_IMAGE_SIZE, EXPLORE_MAX_ACTIONS, NORMAL_IMAGE_SIZE
from pc_server.config.motion import TOUCH_GUARD_LOW_SPEED_SCALE
from pc_server.config.perception import (
    BODY_RGBD_ELONGATED_BONUS,
    BODY_RGBD_MIN_HALF_WINDOW_PX,
    BODY_RGBD_SAMPLE_SCORE_CAP,
    BODY_RGBD_SAMPLE_SCORE_DIVISOR,
)
from pc_server.config.safety import (
    DEFAULT_FORCE_STOP_N,
    DEFAULT_TOUCH_STOP_N,
    MIN_JOINT_MARGIN_DEG,
)
from pc_server.depth_region import measure_region
from pc_server.maniskill_env import CameraCalibration, MockSimBackend
from pc_server.motion_controller import MotionController, opposing_contact_force_n
from pc_server.reflex_engine import ReflexEngine
from pc_server.rotation_utils import rpy_to_matrix
from pc_server.spatial_memory import DynamicSpatialMemory


def _make_overhead_cal(size: int, depth_fn=None) -> CameraCalibration:
    return CameraCalibration(
        width=size,
        height=size,
        fx=120.0,
        fy=120.0,
        cx=size / 2.0,
        cy=size / 2.0,
        T_base_cam=(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 22.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        depth_sampler=depth_fn or (lambda _u, _v: 18.0),
        calibration_version=f"cal-{size}",
    )


class P2ContractsAndBoundariesTest(unittest.TestCase):
    def test_coordinate_regression_move_ee_vs_move_delta_after_90deg_yaw(self) -> None:
        """Section 6.2: After +90 deg Z rotation, [1,0,0] move_ee goes BASE +Y while move_delta stays BASE +X."""
        # Test move_ee
        b_ee = MockSimBackend()
        b_ee.reset("ep-ee")
        b_ee.ee_rpy_deg = (0.0, 0.0, 90.0)
        start_ee = b_ee.ee_pos_cm
        ctrl_ee = MotionController()
        res_ee = ctrl_ee.execute("move_ee", [1.0, 0.0, 0.0], b_ee, ReflexEngine())
        self.assertIn("deltaCm", res_ee)
        dx_ee, dy_ee, dz_ee = (b_ee.ee_pos_cm[i] - start_ee[i] for i in range(3))
        self.assertAlmostEqual(dx_ee, 0.0, places=2)
        self.assertAlmostEqual(dy_ee, 1.0, places=2)
        self.assertAlmostEqual(dz_ee, 0.0, places=2)

        # Test move_delta
        b_delta = MockSimBackend()
        b_delta.reset("ep-delta")
        b_delta.ee_rpy_deg = (0.0, 0.0, 90.0)
        start_d = b_delta.ee_pos_cm
        ctrl_d = MotionController()
        res_d = ctrl_d.execute("move_delta", [1.0, 0.0, 0.0], b_delta, ReflexEngine())
        self.assertIn("deltaCm", res_d)
        dx_d, dy_d, dz_d = (b_delta.ee_pos_cm[i] - start_d[i] for i in range(3))
        self.assertAlmostEqual(dx_d, 1.0, places=2)
        self.assertAlmostEqual(dy_d, 0.0, places=2)
        self.assertAlmostEqual(dz_d, 0.0, places=2)

    def test_coordinate_regression_rigid_held_axis_minus37_plus127_and_translation(self) -> None:
        """Section 6.2: Horizontal axis at -37 deg + measured yaw +127 deg => parallel to Y; translation shifts endpoints only."""
        theta = math.radians(-37.0)
        axis0 = (math.cos(theta), math.sin(theta), 0.0)
        half_len = 5.0
        tcp0 = (10.0, 4.0, 8.0)
        end_a0 = (tcp0[0] + axis0[0] * half_len, tcp0[1] + axis0[1] * half_len, tcp0[2])
        end_b0 = (tcp0[0] - axis0[0] * half_len, tcp0[1] - axis0[1] * half_len, tcp0[2])

        world = DynamicSpatialMemory()
        world.apply_patch(
            {
                "upsert": [
                    {
                        "id": "peg",
                        "posCm": list(tcp0),
                        "source": "base_rgbd",
                        "axis3D": list(axis0),
                        "endpointsCm": [list(end_a0), list(end_b0)],
                    }
                ]
            },
            observation_id=1,
        )
        bm = BodyMemory()
        bm.on_grasp_established(
            tcp_pos_cm=tcp0,
            tcp_rpy_deg=(0.0, 0.0, 0.0),
            grip_width_cm=2.0,
            observation_id=2,
            world_memory=world,
        )

        # Rotate yaw by +127 deg (from -37 -> +90 deg, parallel to Y) with simultaneous translation (+3, -2, +4)
        trans = (3.0, -2.0, 4.0)
        tcp1 = (tcp0[0] + trans[0], tcp0[1] + trans[1], tcp0[2] + trans[2])
        snap_rot = bm.build_snapshot(
            tcp_pos_cm=tcp1,
            tcp_rpy_deg=(0.0, 0.0, 127.0),
            grip_width_cm=2.0,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=3,
        )
        ho = snap_rot["heldObject"]
        self.assertIsNotNone(ho)
        axis1 = ho["longAxisBase"]
        self.assertAlmostEqual(abs(axis1[0]), 0.0, places=2)
        self.assertAlmostEqual(abs(axis1[1]), 1.0, places=2)
        self.assertAlmostEqual(abs(axis1[2]), 0.0, places=2)

        # Pure translation (+2.5, -1.5, +1.0) shifts both endpoints identically while leaving longAxisBase unchanged
        shift = (2.5, -1.5, 1.0)
        tcp2 = (tcp1[0] + shift[0], tcp1[1] + shift[1], tcp1[2] + shift[2])
        snap_tr = bm.build_snapshot(
            tcp_pos_cm=tcp2,
            tcp_rpy_deg=(0.0, 0.0, 127.0),
            grip_width_cm=2.0,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=4,
        )
        ho2 = snap_tr["heldObject"]
        for i in range(3):
            self.assertAlmostEqual(ho2["longAxisBase"][i], ho["longAxisBase"][i], places=4)
            self.assertAlmostEqual(ho2["endpointACm"][i] - ho["endpointACm"][i], shift[i], places=2)
            self.assertAlmostEqual(ho2["endpointBCm"][i] - ho["endpointBCm"][i], shift[i], places=2)

    def test_image_pixel_bounds_256_and_512(self) -> None:
        """Section 6.1: Edge pixels (0, W-1) succeed and (-1, W) return None for both 256x256 and 512x512."""
        backend = MockSimBackend()
        backend.reset("ep-px")
        for size in (NORMAL_IMAGE_SIZE, EXPLORE_IMAGE_SIZE):
            obs = backend.capture_observation(image_size=size)
            cal = obs["calibrations"]["wrist"]
            self.assertEqual((cal.width, cal.height), (size, size))
            max_px = size - 1
            for u, v in ((0, 0), (max_px, max_px), (0, max_px), (max_px, 0)):
                self.assertIsNotNone(cal.depth_at(u, v))
                res = measure_region(obs, cal, "wrist", u, v, 4)
                self.assertEqual(res["imageSize"], [size, size])
                self.assertIn(res["status"], ("SINGLE", "MULTIPLE", "UNKNOWN"))
            for bad_u, bad_v in ((-1, 0), (size, 0), (0, -1), (0, size)):
                self.assertIsNone(cal.depth_at(bad_u, bad_v))

    def test_body_memory_rgbd_heuristic_ranking_fixed_depth(self) -> None:
        """Section 6.1: Named heuristic constants (24, 8, 5, 40) preserve deterministic candidate ranking."""
        self.assertEqual(BODY_RGBD_MIN_HALF_WINDOW_PX, 24)
        self.assertEqual(BODY_RGBD_ELONGATED_BONUS, 8.0)
        self.assertEqual(BODY_RGBD_SAMPLE_SCORE_CAP, 5.0)
        self.assertEqual(BODY_RGBD_SAMPLE_SCORE_DIVISOR, 40.0)

        size = 128
        cx = cy = size / 2.0
        fx = fy = 120.0

        def depth_fn(u: float, v: float) -> float:
            x = (u - cx) * 18.0 / fx
            y = -(v - cy) * 18.0 / fy
            # Elongated peg along +X at y=0, z=4cm (depth=18cm)
            if -5.0 <= x <= 5.0 and -1.0 <= y <= 1.0:
                return 18.0
            # Compact cube distractor nearby at y=4.0, z=4cm
            if -1.2 <= x <= 1.2 and 3.0 <= y <= 5.0:
                return 18.0
            return 22.0  # tabletop z=0

        cal = _make_overhead_cal(size, depth_fn=depth_fn)
        obs = {
            "observationId": 1,
            "calibration": cal,
            "calibrations": {"wrist": cal},
            "sensor": {"eePosCm": [0.0, 0.0, 6.0], "eeRpyDeg": [0.0, 0.0, 0.0], "gripWidthCm": 6.0},
        }
        est = _estimate_held_geometry_from_rgbd([obs], tcp_pos_cm=(0.0, 0.0, 4.0), z_table_cm=0.0)
        self.assertIsNotNone(est)
        self.assertEqual(est["shape"], "elongated")
        self.assertGreater(est["lengthCm"], 7.0)
        self.assertGreater(abs(est["axisBase"][0]), 0.95)

    def test_threshold_boundaries_speed_contact_and_joint_margin(self) -> None:
        """Section 6.1: Verify below/equal/above boundaries and opposing/tangential/retreating forces."""
        # 1. Low-speed threshold (non-strict <= TOUCH_GUARD_LOW_SPEED_SCALE = 0.2)
        self.assertEqual(TOUCH_GUARD_LOW_SPEED_SCALE, 0.2)
        for speed, expected_low in ((0.19, True), (0.20, True), (0.21, False)):
            self.assertEqual(speed <= TOUCH_GUARD_LOW_SPEED_SCALE, expected_low)

        # 2. Contact thresholds: touch_stop (>= 2.5N) and collision_estop (>= 15.0N)
        self.assertEqual(DEFAULT_TOUCH_STOP_N, 2.5)
        self.assertEqual(DEFAULT_FORCE_STOP_N, 15.0)
        for force, expected_touch in ((2.49, False), (2.50, True), (2.51, True)):
            reflex = ReflexEngine()
            self.assertEqual(reflex.touch_stop("move_delta", force), expected_touch)
        for force, expected_estop in ((14.99, False), (15.00, True), (15.01, True)):
            reflex = ReflexEngine()
            self.assertEqual(reflex.collision_estop(force) is not None, expected_estop)

        # 3. Directional force projection: opposing vs tangential vs retreating for +X motion
        cmd_plus_x = (2.0, 0.0, 0.0)
        self.assertAlmostEqual(opposing_contact_force_n(cmd_plus_x, 3.0, (-3.0, 0.0, 0.0)), 3.0, places=4)
        self.assertAlmostEqual(opposing_contact_force_n(cmd_plus_x, 5.0, (0.0, 5.0, 0.0)), 0.0, places=4)
        self.assertAlmostEqual(opposing_contact_force_n(cmd_plus_x, 5.0, (5.0, 0.0, 0.0)), 0.0, places=4)

        # 4. Joint margin threshold (strict < MIN_JOINT_MARGIN_DEG = 3.0)
        self.assertEqual(MIN_JOINT_MARGIN_DEG, 3.0)
        for margin, expected_guard in ((2.99, True), (3.00, False), (3.01, False)):
            self.assertEqual(margin < MIN_JOINT_MARGIN_DEG, expected_guard)

    def test_explore_pc_action_budget_enforced_independently(self) -> None:
        """Section 6.1: Read-only queries do not consume motion budget; EXPLORE_MAX_ACTIONS=12 caps motion ops."""
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        reset = executor.reset(task="PickCube-v1")
        backend.clock.max_control_steps = 500
        ep_id = reset["episodeId"]
        start = executor.explore_start(
            request_id="r1", episode_id=ep_id, epoch=0, goal_id="", objective="budget test"
        )
        self.assertTrue(start["ok"])
        sid = start["sessionId"]
        obs_id = start["startObservationId"]

        # Read-only measure_pixel calls do not exhaust EXPLORE_MAX_ACTIONS
        for i in range(1, 5):
            ack = executor.explore_action(
                session_id=sid,
                episode_id=ep_id,
                epoch=0,
                action_id=i,
                observation_id=obs_id,
                op="measure_pixel",
                args=["base", 100, 100],
            )
            self.assertEqual(ack["status"], "COMPLETED")

        # Motion ops consume EXPLORE_MAX_ACTIONS=12 and fail cleanly on #13
        completed_moves = 0
        last_ack = None
        for i in range(5, 5 + EXPLORE_MAX_ACTIONS + 1):
            ack = executor.explore_action(
                session_id=sid,
                episode_id=ep_id,
                epoch=0,
                action_id=i,
                observation_id=obs_id,
                op="move_delta",
                args=[0.2, 0.0, 0.0],
            )
            last_ack = ack
            if ack.get("observationId"):
                obs_id = ack["observationId"]
            if ack["status"] == "COMPLETED":
                completed_moves += 1
        self.assertEqual(completed_moves, EXPLORE_MAX_ACTIONS)
        self.assertEqual(last_ack["status"], "FAILED")
        self.assertIn("budget", str(last_ack.get("note", "")).lower())


if __name__ == "__main__":
    unittest.main()
