# PC Body Sensing, Geometry & Display (`pc_server/body/`)

## 1. Responsibilities & Entry Points
- **Pure, stateless sensing/geometry computation and telemetry rendering** for WinPC:
  - [grasp_depth.py](grasp_depth.py): `finger_mask`, `grasp_depth`, `path_check` (re-exported via [../depth_geometry.py](../depth_geometry.py)).
  - [region.py](region.py): `point_at`, `measure_region` with 3D PCA axis/normal estimation (re-exported via [../depth_region.py](../depth_region.py)).
  - [display.py](display.py): `project_tcp_crosshair`, `draw_base_axes_hud`, `height_colormap_rgb`, `render_base_height_tile`, `draw_base_height_legend`, `render_base_height_jpeg_b64`, `mosaic_jpeg_b64`, `encode_snapshot_view`, `snapshot_camera_fields`.

## 2. Inputs, Outputs & Units
- **Inputs**: Frozen observation dicts (`calibrations`, `cameraViews`, `sensor`, `observationId`, `captureMonoMs`). Coordinates in `cm` (`BASE` frame), pixel indices in `px` (`0..width-1`, `0..height-1`), angles in `deg`, clearances in `cm`.
- **Outputs**: Pure dicts (`GraspDepth`, `PathCheck`, `RegionMeasurement`), PIL RGB tiles, and base64-encoded JPEG strings.

## 3. State & Lifecycle
- **Stateless**: No global caches, no episode state, no mutation of `BodyMemory`, `DynamicSpatialMemory`, or simulator physics.
- **Same-observation reuse**: `highres_snapshot(include_base_depth=True)` may pass a locally rendered `precomputed_tile` into both `mosaic_jpeg_b64` (only when tile dimensions match) and `render_base_height_jpeg_b64` for the same frozen observation; optional heightmap rendering is skipped when unrequested or in `vision` mode.

## 4. Dependencies & Consumers
- **Depends on**: [../config/perception.py](../config/perception.py), [../config/explore.py](../config/explore.py), `numpy`, `Pillow` (for display encoding).
- **Consumed by**: [../action_executor.py](../action_executor.py), [../motion_controller.py](../motion_controller.py), [../server.py](../server.py), [../depth_geometry.py](../depth_geometry.py), [../depth_region.py](../depth_region.py).

## 5. Configuration Sources
- Geometric and display thresholds come from [../config/perception.py](../config/perception.py) and [../config/explore.py](../config/explore.py).

## 6. Error Handling
- Invalid/missing calibration or depth returns `None` or structured `"UNKNOWN"` / `"geometry_unavailable"` outputs rather than fabricating zero clearance.

## 7. Disabling & Scope
- `region.py`, `finger_mask`, central surface height, and `display.py` are **required** for perception and telemetry.
- Advisory left/right fingertip descent clearance (`_finger_samples` + `path_check`) will be wired to the static `contracts/body.json` switch in Phase P3a.

## 8. Minimal Verification
```sh
python3 -m unittest pc_server/tests/test_depth_regions.py pc_server/tests/test_p3_body_display.py
```
