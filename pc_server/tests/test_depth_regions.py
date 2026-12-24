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
