import base64
from io import BytesIO
import unittest
from unittest.mock import patch

try:
    from PIL import Image
    import numpy as np
    HAS_PIL_NUMPY = True
except ImportError:
    HAS_PIL_NUMPY = False

from pc_server import depth_geometry, depth_region, server
from pc_server.action_executor import ActionExecutor
from pc_server.body import (
    finger_mask as body_finger_mask,
    grasp_depth as body_grasp_depth_fn,
    measure_region as body_measure_region,
    path_check as body_path_check,
    point_at as body_point_at,
)
import pc_server.body.display as display
from pc_server.maniskill_env import MockSimBackend


class P3BodyDisplayTests(unittest.TestCase):
    def test_compatibility_reexports_point_to_body_package(self) -> None:
        self.assertIs(depth_geometry.grasp_depth, body_grasp_depth_fn)
        self.assertIs(depth_geometry.path_check, body_path_check)
        self.assertIs(depth_geometry.finger_mask, body_finger_mask)
        self.assertIs(depth_region.measure_region, body_measure_region)
        self.assertIs(depth_region.point_at, body_point_at)
        self.assertIs(server._mosaic_jpeg_b64, display.mosaic_jpeg_b64)
        self.assertIs(server._render_base_height_tile, display.render_base_height_tile)
        self.assertIs(server.render_base_height_jpeg_b64, display.render_base_height_jpeg_b64)
        self.assertIs(server._project_tcp_crosshair, display.project_tcp_crosshair)
        self.assertIs(server._snapshot_camera_fields, display.snapshot_camera_fields)

    def test_optional_heightmap_skipped_when_unrequested_or_in_vision_mode(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        executor.reset(task="PickCube-v1")
        obs = executor.capture_observation()

        # Default goal (includeBaseDepth not enabled): render_base_height_tile is never called
        with patch.object(display, "render_base_height_tile", wraps=display.render_base_height_tile) as spy:
            msg = server.build_telemetry_message(executor, obs)
            self.assertEqual(spy.call_count, 0)
        self.assertIsInstance(msg["mosaicJpegB64"], str)

        # Vision mode: even with includeBaseDepth=True, render_base_height_tile is never called
        backend.observation_mode = "vision"
        executor.active_constraints["includeBaseDepth"] = True
        with patch.object(display, "render_base_height_tile", wraps=display.render_base_height_tile) as spy:
            msg_vis = server.build_telemetry_message(executor, obs)
            self.assertEqual(spy.call_count, 0)
        self.assertEqual(msg_vis["sensor"]["minJointMargin"], "unknown")
        self.assertEqual(msg_vis["sensor"]["objReliefCm"], "unknown")

    def test_snapshot_camera_fields_and_precomputed_tile_guard(self) -> None:
        fields = display.snapshot_camera_fields({
            "wrist_camera": {"rgb": "wrist-b64"},
            "base_camera": {"rgb": "base-b64"},
            "side_camera": {"rgb": "side-b64"},
        })
        self.assertEqual(fields, {"baseRgb": "base-b64", "wristRgb": "wrist-b64", "sideRgb": "side-b64"})

        # Passing a precomputed tile into render_base_height_jpeg_b64 skips render_base_height_tile
        sentinel = object()
        with patch.object(display, "render_base_height_tile") as spy:
            display.render_base_height_jpeg_b64({}, precomputed_tile=sentinel)
            self.assertEqual(spy.call_count, 0)

    @unittest.skipUnless(HAS_PIL_NUMPY, "Pillow and numpy required for pixel-level mosaic verification")
    def test_mosaic_tile_order_and_same_observation_reuse_pixel_equivalence(self) -> None:
        backend = MockSimBackend()
        backend.reset("ep-p3")
        obs = backend.capture_observation(image_size=256)
        wrist_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        wrist_rgb[:, :] = (220, 40, 40)
        base_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        base_rgb[:, :] = (40, 40, 220)
        obs["cameraViews"] = {
            "base_camera": {"rgb": base_rgb},
            "wrist_camera": {"rgb": wrist_rgb},
        }
        sensor = obs["sensor"]

        with patch.object(display, "render_base_height_tile", wraps=display.render_base_height_tile) as spy:
            b64_two = display.mosaic_jpeg_b64(obs, sensor=sensor, raw_observation=obs, show_hud=True, include_base_depth=False)
            self.assertEqual(spy.call_count, 0)
        img_two = Image.open(BytesIO(base64.b64decode(b64_two)))
        self.assertEqual(img_two.size, (512, 256 + 48))
        r_l, _g_l, b_l = img_two.getpixel((10, 10))
        r_r, _g_r, b_r = img_two.getpixel((266, 10))
        self.assertGreater(r_l, b_l + 80)
        self.assertGreater(b_r, r_r + 80)

        b64_three_direct = display.mosaic_jpeg_b64(obs, sensor=sensor, raw_observation=obs, show_hud=True, include_base_depth=True)
        b64_height_direct = display.render_base_height_jpeg_b64(obs)
        img_three = Image.open(BytesIO(base64.b64decode(b64_three_direct)))
        self.assertEqual(img_three.size, (768, 256 + 48))

        precomputed = display.render_base_height_tile(obs)
        self.assertIsNotNone(precomputed)
        with patch.object(display, "render_base_height_tile", wraps=display.render_base_height_tile) as spy:
            b64_three_reused = display.mosaic_jpeg_b64(
                obs,
                sensor=sensor,
                raw_observation=obs,
                show_hud=True,
                include_base_depth=True,
                precomputed_height_tile=precomputed,
            )
            b64_height_reused = display.render_base_height_jpeg_b64(obs, precomputed_tile=precomputed)
            self.assertEqual(spy.call_count, 0)
        self.assertEqual(b64_three_reused, b64_three_direct)
        self.assertEqual(b64_height_reused, b64_height_direct)


if __name__ == "__main__":
    unittest.main()
