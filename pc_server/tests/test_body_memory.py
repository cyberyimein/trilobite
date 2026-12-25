import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.body_memory import BodyMemory
from pc_server.maniskill_env import CameraCalibration, MockSimBackend
from pc_server.server import build_telemetry_message
from pc_server.spatial_memory import DynamicSpatialMemory


def _make_elongated_peg_obs(
    obs_id: int,
    *,
    peg_center: tuple[float, float, float] = (0.0, 0.0, 4.0),
    peg_half_len_x: float = 8.0,
    peg_half_w_y: float = 1.5,
) -> dict:
    """Synthetic wrist overhead RGB-D frame (128x128) viewing an elongated peg along +X at z=4cm."""
    width = height = 128
    cam_z = 22.0
    fx = fy = 120.0
    cx = cy = 64.0
    # Camera looking straight down (-Z_base = +Z_cam), +X_cam = +X_base, +Y_cam = -Y_base
    t_base_cam = (
        (1.0, 0.0, 0.0, peg_center[0]),
        (0.0, -1.0, 0.0, peg_center[1]),
        (0.0, 0.0, -1.0, cam_z),
        (0.0, 0.0, 0.0, 1.0),
    )

    def depth_fn(u: float, v: float) -> float:
        # Project pixel onto z=peg_center[2] plane to check if inside peg footprint
        d_peg = cam_z - peg_center[2]
        x_at_peg = peg_center[0] + (u - cx) * d_peg / fx
        y_at_peg = peg_center[1] - (v - cy) * d_peg / fy
        if abs(x_at_peg - peg_center[0]) <= peg_half_len_x and abs(y_at_peg - peg_center[1]) <= peg_half_w_y:
            return d_peg
        return cam_z  # tabletop at z=0

    cal = CameraCalibration(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        T_base_cam=t_base_cam,
        depth_sampler=depth_fn,
        calibration_version="test-peg-rgbd",
    )
    return {
        "episodeId": "ep-body",
        "observationId": obs_id,
        "captureMonoMs": 1000.0,
        "physicsStep": 0,
        "calibration": cal,
        "calibrations": {"wrist": cal},
        "sensor": {"eePosCm": [peg_center[0], peg_center[1], cam_z], "eeRpyDeg": [180.0, 0.0, 0.0]},
    }


class BodyMemoryTests(unittest.TestCase):
    def test_proprioception_jaw_and_approach_axes_match_calibrated_panda(self):
        bm = BodyMemory()
        snap = bm.build_snapshot(
            tcp_pos_cm=(5.0, -2.0, 15.0),
            tcp_rpy_deg=(180.0, 0.0, 90.0),
            grip_width_cm=8.0,
            holding=False,
            hold_state="OPEN",
            contact_state="FREE",
            joint_margins_deg=[(60.0, 60.0), (50.0, 50.0), (60.0, 60.0), (14.5, 50.0), (60.0, 60.0), (30.0, 30.0), (40.0, 40.0)],
            observation_id=1,
        )
        # At roll=180, pitch=0, yaw=90: col1 (+Y_ee) = (+1, 0, 0) jaw axis, col2 (+Z_ee) = (0, 0, -1) approach
        self.assertAlmostEqual(abs(snap["jawAxisBase"][0]), 1.0, places=3)
        self.assertAlmostEqual(snap["approachAxisBase"][2], -1.0, places=3)
        self.assertEqual(snap["tightestJoint"], {"joint": 4, "side": "lower", "marginDeg": 14.5})
        self.assertIsNone(snap["heldObject"])

    def test_world_memory_migration_rigid_tracking_and_release(self):
        wm = DynamicSpatialMemory()
        bm = BodyMemory()
        wm.apply_patch(
            {
                "upsert": [
                    {
                        "id": "peg",
                        "posCm": [0.0, 0.0, 3.0],
                        "axis3D": [1.0, 0.0, 0.0],
                        "endpointsCm": [[8.0, 0.0, 3.0], [-8.0, 0.0, 3.0]],
                    },
                    {
                        "id": "box_hole",
                        "posCm": [0.0, 20.0, 8.0],
                        "normalBase": [0.0, -1.0, 0.0],
                        "axis3D": [0.0, 1.0, 0.0],
                    },
                ]
            },
            observation_id=1,
        )
        # Grasp near peg midpoint at yaw=0
        snap0 = bm.on_grasp_established(
            tcp_pos_cm=(0.0, 0.0, 3.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=3.8,
            observation_id=2,
            world_memory=wm,
        )
        # peg migrated out of WorldMemory into BodyMemory; box_hole remains in WorldMemory!
        self.assertEqual([a["id"] for a in wm.snapshot()], ["box_hole"])
        ho0 = snap0["heldObject"]
        self.assertIsNotNone(ho0)
        self.assertEqual(ho0["id"], "peg")
        self.assertEqual(ho0["confidence"], "HIGH")
        self.assertAlmostEqual(ho0["lengthCm"], 16.0, places=1)

        # Lift +10 cm and rotate yaw +90 deg -> peg axis must become +Y and endpoints at y = +/-8 cm!
        snap1 = bm.build_snapshot(
            tcp_pos_cm=(0.0, 0.0, 13.0),
            tcp_rpy_deg=(180.0, 0.0, 90.0),
            grip_width_cm=3.8,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=3,
            world_memory=wm,
        )
        ho1 = snap1["heldObject"]
        self.assertAlmostEqual(ho1["rotSinceGraspDeg"], 90.0, delta=0.5)
        self.assertAlmostEqual(abs(ho1["longAxisBase"][1]), 1.0, places=3)
        self.assertAlmostEqual(ho1["endpointACm"][1], 8.0, delta=0.2)
        self.assertAlmostEqual(ho1["endpointBCm"][1], -8.0, delta=0.2)
        self.assertAlmostEqual(ho1["endpointACm"][2], 13.0, delta=0.2)

        # Hard contact downgrades confidence HIGH -> MEDIUM
        snap2 = bm.build_snapshot(
            tcp_pos_cm=(0.0, 0.0, 13.0),
            tcp_rpy_deg=(180.0, 0.0, 90.0),
            grip_width_cm=3.8,
            holding=True,
            hold_state="HOLDING",
            contact_state="HARD_CONTACT",
            joint_margins_deg=None,
            observation_id=4,
            world_memory=wm,
        )
        self.assertEqual(snap2["heldObject"]["confidence"], "MEDIUM")
        self.assertTrue(snap2["heldObject"]["disturbed"])

        # Release returns peg to WorldMemory at latest pose and clears heldObject
        snap3 = bm.build_snapshot(
            tcp_pos_cm=(0.0, 0.0, 13.0),
            tcp_rpy_deg=(180.0, 0.0, 90.0),
            grip_width_cm=8.0,
            holding=False,
            hold_state="OPEN",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=5,
            world_memory=wm,
        )
        self.assertIsNone(snap3["heldObject"])
        wm_by_id = {a["id"]: a for a in wm.snapshot()}
        self.assertIn("peg", wm_by_id)
        self.assertAlmostEqual(wm_by_id["peg"]["posCm"][2], 13.0, delta=0.2)

    def test_auto_rgbd_held_object_estimation_without_world_memory(self):
        wm = DynamicSpatialMemory()  # Completely empty! Brain wrote nothing!
        bm = BodyMemory()
        bm.record_pregrasp_observation(_make_elongated_peg_obs(10), holding=False)

        snap = bm.on_grasp_established(
            tcp_pos_cm=(0.0, 0.0, 3.0),
            tcp_rpy_deg=(180.0, 0.0, 0.0),
            grip_width_cm=3.0,
            observation_id=11,
            world_memory=wm,
            z_table_cm=0.0,
        )
        ho = snap["heldObject"]
        self.assertIsNotNone(ho)
        self.assertEqual(ho["source"], "auto_wrist_rgbd")
        self.assertEqual(ho["shape"], "elongated")
        self.assertAlmostEqual(abs(ho["longAxisBase"][0]), 1.0, delta=0.1)
        self.assertGreater(ho["lengthCm"], 13.0)
        self.assertLess(ho["lengthCm"], 17.5)

        # Rotate wrist +90 deg and verify auto-estimated endpoints rotate rigidly to +Y
        snap_rot = bm.build_snapshot(
            tcp_pos_cm=(0.0, 0.0, 12.0),
            tcp_rpy_deg=(180.0, 0.0, 90.0),
            grip_width_cm=3.0,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=12,
            world_memory=wm,
        )
        ho_rot = snap_rot["heldObject"]
        self.assertAlmostEqual(abs(ho_rot["longAxisBase"][1]), 1.0, delta=0.1)
        self.assertGreater(ho_rot["endpointACm"][1], 6.0)
        self.assertLess(ho_rot["endpointBCm"][1], -6.0)

    def test_vision_mode_masks_body_memory(self):
        backend = MockSimBackend(observation_mode="vision")
        executor = ActionExecutor(backend)
        reset = executor.reset("ep-vis", observationMode="vision")
        frame = build_telemetry_message(executor, reset["observation"])
        self.assertEqual(frame["sensor"]["bodyMemory"], "unknown")
        self.assertEqual(frame["sensor"]["spatialMemory"], "unknown")


if __name__ == "__main__":
    unittest.main()
