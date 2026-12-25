import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import CameraCalibration, MockSimBackend
from pc_server.motion_controller import MotionController, MotionError
from pc_server.reflex_engine import ReflexEngine


def camera(depth):
    return CameraCalibration(
        100,
        100,
        64,
        64,
        128,
        128,
        T_base_cam=((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 20), (0, 0, 0, 1)),
        depth_sampler=depth,
    )


def scene(depth):
    return dict(
        episodeId="test",
        observationId=7,
        captureMonoMs=0,
        physicsStep=0,
        calibrations={"wrist": camera(depth)},
        sensor=dict(eePosCm=[0, 0, 8], eeRpyDeg=[180, 0, 0], gripWidthCm=8),
    )


class DepthTests(unittest.TestCase):
    def setUp(self):
        self.arm = MockSimBackend()
        self.arm.reset("test")
        self.arm.ee_pos_cm = (0, 0, 8)
        self.motion = MotionController(clock_ms=lambda: 0)

    def query(self, obs, args):
        result = self.motion.execute(
            "measure_pixel", args, self.arm, ReflexEngine(), obs
        )
        self.assertNotIn("measurement", result)
        self.assertEqual(self.arm.clock.physics_steps, 0)
        return result["regionMeasurement"]

    def test_offset_click_keeps_table_and_narrow_peg_separate(self):
        obs = scene(lambda u, v: 15.8 if u < 58 else 20)
        r = self.query(obs, ["wrist", 64, 64, 32])
        self.assertEqual(r["status"], "MULTIPLE")
        self.assertEqual(r["windowXYWH"], [48, 48, 32, 32])
        by_z = {s["posCm"][2]: s for s in r["surfaces"]}
        self.assertEqual(set(by_z), {0, 4.2})
        self.assertEqual(r["centerSurfaceId"], by_z[0]["id"])
        self.assertLess(by_z[4.2]["sampleUV"][0], 58)
        self.assertAlmostEqual(abs(by_z[4.2]["axisDeg"]), 90)
        self.assertEqual(r["observationId"], 7)

    def test_slope_missing_depth_and_clipped_window(self):
        r = self.query(scene(lambda u, v: 15 / (1 + u / 200)), ["wrist", 8, 8, 32])
        self.assertEqual(r["status"], "SINGLE")
        self.assertLess(r["surfaces"][0]["planeResidualCm"], 0.01)
        self.assertGreater(r["clippedFraction"], 0)
        r = self.query(scene(lambda u, v: math.nan), ["wrist", 0, 0, 16])
        self.assertEqual(r["status"], "UNKNOWN")
        self.assertEqual(r["unknownFraction"], 1)

    def test_input_validation_and_vision(self):
        for side in [0, 1, -2, 2.5, True, 10000]:
            with self.assertRaisesRegex(MotionError, "invalid_arguments"):
                self.query(scene(lambda u, v: 20), ["wrist", 64, 64, side])
        self.arm.set_observation_mode("vision")
        with self.assertRaisesRegex(MotionError, "vision_mode_disabled"):
            self.query(scene(lambda u, v: 20), ["wrist", 64, 64, 16])

    def test_lateral_obstacle_and_unknown(self):
        from pc_server.depth_geometry import grasp_depth, path_check

        for sign, side in [(-1, "left"), (1, "right")]:
            obs = scene(lambda u, v: 15.8 if sign * (u - 64) > 20 else 20)
            g = grasp_depth(obs)
            self.assertAlmostEqual(g[side + "ClearanceCm"], 2.6, delta=0.1)
            self.assertEqual(path_check(g, -4, -1)["result"], "CLEAR")
            self.assertEqual(path_check(g, -4, -4)[side], "BLOCKED")
        g = grasp_depth(scene(lambda u, v: None))
        self.assertEqual(path_check(g, -1, -1)["result"], "UNKNOWN")

    def test_hd_query_registers_original_evidence(self):
        executor = ActionExecutor(self.arm)
        ep = executor.reset("hd")["episodeId"]
        executor.sync_goal("g", ep, 1, 1, "g", {})
        start = executor.explore_start("r", ep, 1, "g", "inspect", allow_motion=False)
        oid = start["observation"]["observationId"]
        ack = executor.explore_action(
            start["sessionId"], ep, 1, 1, oid, "measure_pixel", ["base", 256, 256, 32]
        )
        self.assertEqual(ack["status"], "COMPLETED")
        r = ack["regionMeasurement"]
        self.assertEqual(r["imageSize"], [512, 512])
        mid = r["surfaces"][0]["measurementId"]
        self.assertEqual(
            executor.explore.session.measurements[mid]["observationId"], oid
        )

    def test_normal_receipt_and_bounded_path(self):
        executor = ActionExecutor(self.arm)
        ep = executor.reset("depth")["episodeId"]
        executor.sync_goal("sg", ep, 1, 1, "g", {"maxStepCm": 1})
        executor.heartbeat()
        obs = executor.capture_observation()
        command = dict(
            episodeId=ep,
            epoch=1,
            goalId="g",
            batchId="b",
            id=1,
            observationId=obs["observationId"],
            validForMs=1000,
            dependsOn=[],
            op="measure_pixel",
            args=["wrist", 128, 128, 16],
        )
        r = executor.submit_opcode(command)
        self.assertEqual(r["regionMeasurement"]["observationId"], obs["observationId"])
        self.assertNotIn("measurement", r)
        self.assertEqual(executor.submit_opcode(command), r)
        self.assertEqual(self.arm.clock.physics_steps, 0)
        check = executor.submit_opcode(
            dict(command, op="move_delta", args=[0, 0, -3], id=2)
        )
        self.assertEqual(check["pathCheck"]["boundedDzCm"], -1)
        self.assertEqual(check["pathCheck"]["requestedDzCm"], -3)
        self.assertTrue(check["pathCheck"]["advisory"])

    def test_stale_region_and_two_camera_conflict(self):
        from pc_server.depth_geometry import grasp_depth

        obs = scene(lambda u, v: 16)
        obs["calibrations"]["base"] = camera(lambda u, v: 20)
        self.assertIsNone(grasp_depth(obs)["leftClearanceCm"])
        obs["captureMonoMs"] = -99999
        with self.assertRaisesRegex(MotionError, "observation_stale"):
            self.query(obs, ["wrist", 64, 64, 16])

    def test_holding_keeps_finger_readings_without_assessing_descent(self):
        executor = ActionExecutor(self.arm)
        ep = executor.reset("depth")["episodeId"]
        executor.sync_goal("sg", ep, 1, 1, "g", {})
        executor.heartbeat()
        executor.reflex.activate_hold("normal", 4.0, True)
        obs = executor.capture_observation()
        self.assertEqual(obs["_snapshotHoldState"], "HOLDING")
        self.assertIn("graspDepth", obs["sensor"])
        self.assertNotIn("placement", obs["sensor"])
        receipt = executor.submit_opcode(dict(
            episodeId=ep, epoch=1, goalId="g", batchId="b", id=1,
            observationId=obs["observationId"], validForMs=1000,
            dependsOn=[], op="move_delta", args=[0, 0, -1],
        ))
        self.assertEqual(receipt["status"], "COMPLETED")
        self.assertNotIn("pathCheck", receipt)

    def test_oblique_base_camera_plane_stays_single_while_step_stays_split(self):
        # Oblique 3rd-person camera looking down at ~30 deg pitch onto a horizontal plane z=7.35 cm:
        # Adjacent rows differ by ~1.5-2.0 cm in camera depth (> REGION_EDGE_CM=0.35), yet lie on one plane.
        pitch = math.radians(20.0)
        cp, sp = math.cos(pitch), math.sin(pitch)
        # Camera optical axis +Z_c points forward (+Y) and downward (-Z): ray_z = -cp * y_n - sp
        T_base_cam = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, sp, cp, -35.0),
            (0.0, -cp, -sp, 35.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        fx = fy = 220.0
        cx = cy = 128.0

        def plane_depth(z_plane_cm: float):
            def sampler(u: float, v: float) -> float:
                yn = (v - cy) / fy
                dz = -cp * yn - sp
                return (z_plane_cm - 35.0) / dz
            return sampler

        cal_single = CameraCalibration(fx, fy, cx, cy, 256, 256, T_base_cam=T_base_cam, depth_sampler=plane_depth(7.35))
        # Confirm per-row depth step is indeed >> REGION_EDGE_CM (0.35 cm)
        self.assertGreater(abs(cal_single.depth_at(128, 127) - cal_single.depth_at(128, 128)), 0.7)
        obs_single = dict(
            episodeId="test", observationId=10, captureMonoMs=0, physicsStep=0,
            calibrations={"base": cal_single},
            sensor=dict(eePosCm=[0, 0, 15], eeRpyDeg=[180, 0, 0], gripWidthCm=8),
        )
        r = self.query(obs_single, ["base", 128, 128, 8])
        self.assertEqual(r["status"], "SINGLE")
        self.assertEqual(len(r["surfaces"]), 1)
        self.assertAlmostEqual(r["surfaces"][0]["coverage"], 1.0, places=4)
        self.assertIsNotNone(r["surfaces"][0]["normalBase"])
        self.assertAlmostEqual(abs(r["surfaces"][0]["normalBase"][2]), 1.0, places=3)
        self.assertLess(r["surfaces"][0]["planeResidualCm"], 0.01)

        # Two oblique horizontal planes separated by a 1.5 cm height step must still split into MULTIPLE
        def step_sampler(u: float, v: float) -> float:
            return plane_depth(8.85 if u < 128 else 7.35)(u, v)

        cal_step = CameraCalibration(fx, fy, cx, cy, 256, 256, T_base_cam=T_base_cam, depth_sampler=step_sampler)
        obs_step = dict(obs_single, calibrations={"base": cal_step})
        r_step = self.query(obs_step, ["base", 128, 128, 8])
        self.assertEqual(r_step["status"], "MULTIPLE")
        self.assertEqual(len(r_step["surfaces"]), 2)
        zs = sorted(round(s["posCm"][2], 2) for s in r_step["surfaces"])
        self.assertEqual(zs, [7.35, 8.85])

    def test_render_base_height_map_distinguishes_elevation_and_unknown(self):
        import base64
        from io import BytesIO
        try:
            import numpy as _np  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("requires PIL and numpy")
        from pc_server.server import render_base_height_jpeg_b64

        # Top-down camera at z=30 cm looking straight down (-Z):
        # left half tabletop z=0 cm (d=30), right-top upright peg z=15 cm (d=15), bottom-right NaN
        def sampler(u: float, v: float) -> float:
            if u >= 96 and v >= 96:
                return math.nan
            if u >= 96 and v < 64:
                return 15.0
            return 30.0

        cal = CameraCalibration(
            100, 100, 64, 64, 128, 128,
            T_base_cam=((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 30), (0, 0, 0, 1)),
            depth_sampler=sampler,
        )
        obs = dict(episodeId="test", observationId=12, captureMonoMs=0, physicsStep=0, calibrations={"base": cal})
        b64 = render_base_height_jpeg_b64(obs)
        self.assertIsNotNone(b64)
        img = Image.open(BytesIO(base64.b64decode(b64)))
        self.assertEqual(img.size, (256, 304))  # 256x256 height map + 48px legend bar
        # Tabletop (z=0 cm) -> navy blue (B > R)
        table_rgb = img.getpixel((40, 40))
        self.assertGreater(table_rgb[2], table_rgb[0] + 40)
        # Elevated peg top (z=15 cm) -> bright yellow (R > 200, G > 180, B < 90)
        peg_rgb = img.getpixel((220, 40))
        self.assertGreater(peg_rgb[0], 200)
        self.assertGreater(peg_rgb[1], 180)
        self.assertLess(peg_rgb[2], 90)
        # Missing/NaN region -> near-black
        unk_rgb = img.getpixel((220, 220))
        self.assertLess(max(unk_rgb), 20)

        # Verify 3-tile mosaic (WRIST | BASE | BASE HEIGHT Z) when includeBaseDepth=True,
        # 2-tile mosaic when False, and strict blocking in vision mode
        import numpy as np
        from pc_server.server import build_telemetry_message

        executor = ActionExecutor(self.arm)
        ep = executor.reset("depth-3tile")["episodeId"]
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        obs_3 = dict(
            obs,
            episodeId=ep,
            cameraViews={"hand_camera": {"rgb": rgb}, "base_camera": {"rgb": rgb}},
            sensor=dict(eePosCm=[0, 0, 10], eeRpyDeg=[180, 0, 0], gripWidthCm=8, holdState="OPEN"),
        )
        executor.sync_goal("sg1", ep, 1, 1, "g1", {"includeBaseDepth": False})
        m2 = build_telemetry_message(executor, obs_3)
        img2 = Image.open(BytesIO(base64.b64decode(m2["mosaicJpegB64"])))
        self.assertEqual(img2.size, (512, 304))

        executor.sync_goal("sg2", ep, 1, 2, "g2", {"includeBaseDepth": True})
        m3 = build_telemetry_message(executor, obs_3)
        img3 = Image.open(BytesIO(base64.b64decode(m3["mosaicJpegB64"])))
        self.assertEqual(img3.size, (768, 304))
        # Third tile (x=512..767) shows elevated peg yellow at (512+220, 40)
        peg3 = img3.getpixel((512 + 220, 40))
        self.assertGreater(peg3[0], 200)
        self.assertGreater(peg3[1], 180)

        # Vision mode must NOT include the 3rd height tile even if includeBaseDepth=True
        self.arm.set_observation_mode("vision")
        mv = build_telemetry_message(executor, obs_3)
        imgv = Image.open(BytesIO(base64.b64decode(mv["mosaicJpegB64"])))
        self.assertEqual(imgv.size, (512, 256))

    def test_3d_principal_axis_inclination_and_z_range(self):
        # Side-looking camera along +Y (cam +X = base +X, cam +Y = base -Z, cam +Z = base +Y) at (0, -40, 10)
        T_side = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, -40.0),
            (0.0, -1.0, 0.0, 10.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        # 1) Horizontal bar lying along X (30 px wide, 4 px tall) -> inclinationDeg ≈ 0, small zRangeCm
        def horiz_bar(u, v):
            return 40.0 if 48 <= u < 78 and 62 <= v < 66 else math.nan

        cal_h = CameraCalibration(100, 100, 64, 64, 128, 128, T_base_cam=T_side, depth_sampler=horiz_bar)
        obs_h = dict(episodeId="test", observationId=20, captureMonoMs=0, physicsStep=0, calibrations={"base": cal_h})
        rh = self.query(obs_h, ["base", 64, 64, 40])
        self.assertEqual(rh["status"], "SINGLE")
        sh = rh["surfaces"][0]
        self.assertIsNotNone(sh["axis3D"])
        self.assertAlmostEqual(sh["inclinationDeg"], 0.0, delta=0.5)
        self.assertLess(sh["zRangeCm"], 1.5)

        # 2) Vertical standing bar along Z (4 px wide, 30 px tall) -> inclinationDeg ≈ 90, large zRangeCm
        def vert_bar(u, v):
            return 40.0 if 62 <= u < 66 and 48 <= v < 78 else math.nan

        cal_v = CameraCalibration(100, 100, 64, 64, 128, 128, T_base_cam=T_side, depth_sampler=vert_bar)
        obs_v = dict(obs_h, calibrations={"base": cal_v})
        rv = self.query(obs_v, ["base", 64, 64, 40])
        self.assertEqual(rv["status"], "SINGLE")
        sv = rv["surfaces"][0]
        self.assertIsNotNone(sv["axis3D"])
        self.assertAlmostEqual(sv["inclinationDeg"], 90.0, delta=0.5)
        self.assertGreater(sv["zRangeCm"], 10.0)

        # 3) Square isotropic patch -> axis3D and inclinationDeg must be None (no fake direction)
        def square_patch(u, v):
            return 40.0 if 56 <= u < 72 and 56 <= v < 72 else math.nan

        cal_sq = CameraCalibration(100, 100, 64, 64, 128, 128, T_base_cam=T_side, depth_sampler=square_patch)
        obs_sq = dict(obs_h, calibrations={"base": cal_sq})
        rsq = self.query(obs_sq, ["base", 64, 64, 24])
        self.assertEqual(rsq["status"], "SINGLE")
        self.assertIsNone(rsq["surfaces"][0]["axis3D"])
        self.assertIsNone(rsq["surfaces"][0]["inclinationDeg"])
