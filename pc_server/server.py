"""Optional FastAPI and WebSocket gateway for a local simulation executor."""

from __future__ import annotations

import asyncio
import argparse
import base64
import hmac
import ipaddress
import math
import os
import threading
import time
import uuid
from collections import deque
from io import BytesIO
from typing import Any

try:
    from fastapi import WebSocket as _FastAPIWebSocket
except ImportError:
    _FastAPIWebSocket = Any  # type: ignore[misc,assignment]

from .action_executor import ActionExecutor, TERMINAL_STATUSES
from .config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from .config.perception import (
    BASE_HEIGHT_CONTOUR_STEP_CM,
    BASE_HEIGHT_MAX_CM,
    BASE_HEIGHT_MIN_CM,
    MIN_VALID_DEPTH_CM,
)
from .config.timing import DEFAULT_FAST_FPS, MANISKILL_WATCHDOG_TIMEOUT_MS, WS_IDLE_TIMEOUT_S
from .contact import estimate_contact
from .maniskill_env import ManiSkillBackend, MockSimBackend
from .simulation_clock import SimulationClock


class LatestFrameBuffer:
    """Non-blocking latest telemetry slot with a small priority event queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_generation = 0
        self._delivered_generation = 0
        self._priority: deque[dict[str, Any]] = deque()

    def publish_telemetry(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(frame)
            self._latest_generation += 1

    def publish_priority(self, message: dict[str, Any]) -> None:
        with self._lock:
            self._priority.append(dict(message))

    def pop(self) -> dict[str, Any] | None:
        with self._lock:
            if self._priority:
                return self._priority.popleft()
            if self._latest is not None and self._delivered_generation != self._latest_generation:
                self._delivered_generation = self._latest_generation
                return dict(self._latest)
            return None


class TelemetryPublisher:
    """Schedule coalesced telemetry captures without waiting on the physics loop."""

    def __init__(self, executor: ActionExecutor, buffer: LatestFrameBuffer, fast_fps: float = DEFAULT_FAST_FPS) -> None:
        if not isinstance(fast_fps, (int, float)) or not math.isfinite(float(fast_fps)) or fast_fps <= 0:
            raise ValueError("fast_fps must be a positive finite number")
        self.executor = executor
        self.buffer = buffer
        self.interval_ms = 1000.0 / float(fast_fps)
        self._last_publish_ms: float | None = None
        self._last_signature: tuple[Any, ...] | None = None
        self._capture_task: asyncio.Task[Any] | None = None

    def _state_signature(self) -> tuple[Any, ...]:
        service = self.executor
        if service.reflex.locked:
            contact_state = "COLLISION"
        else:
            contact_info = estimate_contact(
                getattr(service.backend, "contact_force_n", None),
                getattr(service.backend, "contact_force_vector_n", None),
                touch_stop_n=service.effective_touch_stop_n(),
                force_stop_n=service.reflex.force_stop_n,
            )
            contact_state = contact_info["contactState"]
        return (
            service.episode_id,
            service.active_epoch,
            service.active_goal_id,
            service.reflex.hold_state.value,
            service.reflex.hold_profile,
            contact_state,
            service.reflex.locked,
            service.reflex.lock_id,
        )

    def tick(self, now_mono_ms: float) -> None:
        if self.executor.episode_id is None:
            return
        signature = self._state_signature()
        changed = signature != self._last_signature
        periodic = self._last_publish_ms is None or now_mono_ms - self._last_publish_ms >= self.interval_ms
        if not changed and not periodic:
            return
        if self._capture_task is not None and not self._capture_task.done():
            return
        self._last_signature = signature
        self._last_publish_ms = now_mono_ms
        self._capture_task = asyncio.create_task(self._capture_and_publish())

    async def _capture_and_publish(self) -> None:
        observation = await asyncio.to_thread(self.executor.capture_observation)
        self.buffer.publish_telemetry(build_telemetry_message(self.executor, observation))

    async def wait(self) -> None:
        if self._capture_task is not None:
            await self._capture_task


async def submit_opcode_nonblocking(executor: ActionExecutor, payload: dict[str, Any]) -> dict[str, Any]:
    """Run synchronous control work off the FastAPI event loop."""
    return await asyncio.to_thread(executor.submit_opcode, payload)


def _wire_observation(observation: dict[str, Any] | None, *, include_raw_cameras: bool = False) -> dict[str, Any] | None:
    if observation is None:
        return None
    excluded = {"calibration", "calibrations"} if include_raw_cameras else {"calibration", "calibrations", "cameraData", "cameraViews"}
    result = {key: value for key, value in observation.items() if key not in excluded}
    def wire_value(value: Any) -> Any:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, dict):
            return {key: wire_value(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [wire_value(item) for item in value]
        if isinstance(value, list):
            return [wire_value(item) for item in value]
        return value

    if include_raw_cameras:
        if "cameraData" in result:
            result["cameraData"] = wire_value(result["cameraData"])
        if "cameraViews" in result:
            result["cameraViews"] = wire_value(result["cameraViews"])
    calibration = observation.get("calibration")
    if isinstance(calibration, dict):
        result["calibration"] = wire_value(calibration)
    elif calibration is not None:
        result["calibration"] = {
            "fx": calibration.fx,
            "fy": calibration.fy,
            "cx": calibration.cx,
            "cy": calibration.cy,
            "width": calibration.width,
            "height": calibration.height,
            "cropX": calibration.crop_x,
            "cropY": calibration.crop_y,
            "scaleX": calibration.scale_x,
            "scaleY": calibration.scale_y,
            "TBaseCam": calibration.T_base_cam,
            "calibrationVersion": calibration.calibration_version,
        }
    return result


_TINY_JPEG_B64 = "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAyAP/bAEMACAYGBwYHCAgICAgICQkJCgoKCQkJCQoKCgoKCgwMDAoKCgoKCgoMDAwMDQ4NDQ0MDQ4ODw8PEhIRERUVFRkZH//EAEsAAQEAAAAAAAAAAAAAAAAAAAAIAQEAAAAAAAAAAAAAAAAAAAAAEAEAAAAAAAAAAAAAAAAAAAAAEQEAAAAAAAAAAAAAAAAAAAAA/8AAEQgAAgACAwEiAAIRAAMRAP/aAAwDAQACEQMRAD8An8AH/9k="


def _project_tcp_crosshair(
    raw_observation: dict[str, Any] | None,
    sensor: dict[str, Any] | None,
    tile_w: int,
    tile_h: int,
) -> tuple[int, int]:
    """Project the TCP drop point at the actual surface under TCP into the wrist camera tile."""
    default_xy = (tile_w // 2, tile_h // 2)
    if not isinstance(raw_observation, dict) or not isinstance(sensor, dict):
        return default_xy
    calibration = raw_observation.get("calibration")
    project = getattr(calibration, "project_base_point", None)
    ee_pos = sensor.get("eePosCm")
    if not callable(project) or not isinstance(ee_pos, (list, tuple)) or len(ee_pos) < 3:
        return default_xy
    try:
        ee_x, ee_y, ee_z = float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])
        cal_w = float(getattr(calibration, "width", tile_w) or tile_w)
        cal_h = float(getattr(calibration, "height", tile_h) or tile_h)
        t_base_cam = getattr(calibration, "T_base_cam", None)
        measure = getattr(calibration, "measure_tcp_clearance", None)
        z_plane: float | None = None
        if ee_z <= 5.0:
            # At grasping height, project the actual TCP midpoint between fingers.
            z_plane = ee_z
        elif callable(measure):
            z_plane, _ = measure(ee_pos)

        if z_plane is None:
            # Fallback when depth map is unavailable or ray misses: estimate from centerDepthCm.
            cam_z = float(t_base_cam[2][3]) if t_base_cam is not None and len(t_base_cam) >= 3 else ee_z + 6.9
            center_depth = sensor.get("centerDepthCm")
            if isinstance(center_depth, (int, float)) and center_depth > 1.0:
                z_plane = max(0.0, min(ee_z - 1.0, cam_z - float(center_depth)))
            else:
                z_plane = min(2.0, max(0.0, ee_z - 1.0))

        u, v = project((ee_x, ee_y, z_plane))
        px = int(round(float(u) * tile_w / cal_w))
        py = int(round(float(v) * tile_h / cal_h))
        if 8 <= px <= tile_w - 8 and 8 <= py <= tile_h - 8:
            return (px, py)
    except (TypeError, ValueError):
        pass
    return default_xy


def _draw_base_axes_hud(
    draw: Any,
    t_base_cam: Any,
    origin_xy: tuple[int, int],
    axis_len: int = 14,
) -> None:
    """Draw the base-frame +X (red), +Y (green), +Z (blue) axes projected into a camera tile."""
    if not isinstance(t_base_cam, (list, tuple)) or len(t_base_cam) < 3:
        return
    try:
        ox, oy = int(origin_xy[0]), int(origin_xy[1])
        pad = axis_len + 8
        draw.rectangle((ox - pad, oy - pad, ox + pad, oy + pad), fill=(18, 24, 30), outline=(60, 72, 84))
        axes = (
            ("X", (255, 80, 80), 0),
            ("Y", (80, 255, 110), 1),
            ("Z", (90, 185, 255), 2),
        )
        for label, color, row in axes:
            # R_cam_base = R_base_cam^T, so base unit axis e_row maps to camera (u_right, v_down)
            # given by (T_base_cam[row][0], T_base_cam[row][1]).
            dx = float(t_base_cam[row][0])
            dy = float(t_base_cam[row][1])
            norm = (dx * dx + dy * dy) ** 0.5
            if norm < 0.12:
                draw.ellipse((ox - 2, oy - 2, ox + 2, oy + 2), fill=color)
                continue
            ex = int(round(ox + dx * axis_len))
            ey = int(round(oy + dy * axis_len))
            draw.line((ox, oy, ex, ey), fill=color, width=2)
            lx = int(round(ox + dx * (axis_len + 5))) - 3
            ly = int(round(oy + dy * (axis_len + 5))) - 5
            draw.text((lx, ly), label, fill=color)
        draw.ellipse((ox - 2, oy - 2, ox + 2, oy + 2), fill=(240, 240, 240))
    except (TypeError, ValueError, IndexError):
        return


def _height_colormap_rgb(z_cm: Any, valid: Any) -> Any:
    """Map base-frame height Z (cm) over [BASE_HEIGHT_MIN_CM, BASE_HEIGHT_MAX_CM] to vivid RGB."""
    import numpy as np

    lo = float(BASE_HEIGHT_MIN_CM)
    hi = float(BASE_HEIGHT_MAX_CM)
    span = max(hi - lo, 1e-6)
    t = np.clip((z_cm - lo) / span, 0.0, 1.0)
    # 5-stop perceptual ramp: 0=navy, 5=cyan, 10=green, 15=yellow, 20+=red
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [18.0, 36.0, 108.0],
            [0.0, 196.0, 224.0],
            [48.0, 218.0, 72.0],
            [248.0, 220.0, 32.0],
            [235.0, 52.0, 32.0],
        ],
        dtype=np.float32,
    )
    flat = t.reshape(-1)
    r = np.interp(flat, stops, colors[:, 0])
    g = np.interp(flat, stops, colors[:, 1])
    b = np.interp(flat, stops, colors[:, 2])
    rgb = np.stack([r, g, b], axis=-1).reshape((*z_cm.shape, 3))
    rgb[~valid] = 0.0
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _render_base_height_tile(raw_observation: dict[str, Any] | None, target_size: tuple[int, int] | None = None) -> Any | None:
    """Render the bare RGB PIL tile of base-frame Z height (cm) from the fixed base RGB-D camera."""
    if not isinstance(raw_observation, dict):
        return None
    calibrations = raw_observation.get("calibrations")
    cal = calibrations.get("base") if isinstance(calibrations, dict) else None
    if cal is None or not cal.valid_geometry():
        return None
    try:
        import numpy as np
        from PIL import Image

        width = int(getattr(cal, "width", 0))
        height = int(getattr(cal, "height", 0))
        if width <= 0 or height <= 0:
            return None

        depth_cm: Any = None
        views = raw_observation.get("cameraViews")
        if isinstance(views, dict):
            base_view = views.get("base_camera")
            if base_view is None:
                for name, view in views.items():
                    if "base" in str(name).lower() and isinstance(view, dict):
                        base_view = view
                        break
            raw_depth = base_view.get("depth") if isinstance(base_view, dict) else None
            if raw_depth is not None:
                dtype_str = str(getattr(raw_depth, "dtype", ""))
                arr = raw_depth.detach().cpu().numpy() if hasattr(raw_depth, "detach") else np.asarray(raw_depth)
                while arr.ndim > 3 and arr.shape[0] == 1:
                    arr = arr[0]
                if arr.ndim == 3 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
                    arr_f = arr.astype(np.float32, copy=False)
                    if "int" in dtype_str:
                        arr_f = arr_f / 10.0
                    else:
                        arr_f = arr_f * 100.0
                    if arr_f.shape != (height, width):
                        ys = np.clip(np.round(np.arange(height, dtype=np.float32) / float(cal.scale_y)).astype(np.int32), 0, arr_f.shape[0] - 1)
                        xs = np.clip(np.round(np.arange(width, dtype=np.float32) / float(cal.scale_x)).astype(np.int32), 0, arr_f.shape[1] - 1)
                        depth_cm = arr_f[np.ix_(ys, xs)]
                    else:
                        depth_cm = arr_f

        if depth_cm is None:
            depth_cm = np.full((height, width), np.nan, dtype=np.float32)
            for row in range(height):
                for col in range(width):
                    d_val = cal.depth_at(col, row)
                    if d_val is not None and math.isfinite(d_val):
                        depth_cm[row, col] = float(d_val)

        valid = np.isfinite(depth_cm) & (depth_cm > float(MIN_VALID_DEPTH_CM))
        us = np.arange(width, dtype=np.float32)[None, :]
        vs = np.arange(height, dtype=np.float32)[:, None]
        safe_d = np.where(valid, depth_cm, 0.0)
        x_c = (us / float(cal.scale_x) + float(cal.crop_x) - float(cal.cx)) * safe_d / float(cal.fx)
        y_c = (vs / float(cal.scale_y) + float(cal.crop_y) - float(cal.cy)) * safe_d / float(cal.fy)
        row_z = cal.T_base_cam[2]
        z_base = (
            float(row_z[0]) * x_c
            + float(row_z[1]) * y_c
            + float(row_z[2]) * safe_d
            + float(row_z[3])
        )
        rgb = _height_colormap_rgb(z_base, valid)

        step = float(BASE_HEIGHT_CONTOUR_STEP_CM)
        if step > 0:
            bins = np.floor(np.where(valid, z_base, 0.0) / step).astype(np.int32)
            contour = np.zeros((height, width), dtype=bool)
            contour[:, 1:] |= valid[:, 1:] & valid[:, :-1] & (bins[:, 1:] != bins[:, :-1])
            contour[1:, :] |= valid[1:, :] & valid[:-1, :] & (bins[1:, :] != bins[:-1, :])
            rgb[contour] = (rgb[contour].astype(np.float32) * 0.35).astype(np.uint8)

        tile = Image.fromarray(rgb, mode="RGB")
        if target_size is not None and tile.size != target_size:
            tile = tile.resize(target_size, Image.Resampling.NEAREST)
        elif target_size is None and tile.size != (NORMAL_IMAGE_SIZE, NORMAL_IMAGE_SIZE) and max(tile.size) < NORMAL_IMAGE_SIZE:
            tile = tile.resize((NORMAL_IMAGE_SIZE, NORMAL_IMAGE_SIZE), Image.Resampling.NEAREST)
        return tile
    except Exception:
        return None


def _draw_base_height_legend(canvas: Any, hud: Any, x0: int, tile_w: int, tile_h: int) -> None:
    """Draw the calibrated BASE HEIGHT Z legend bar inside the 48px bottom HUD strip."""
    import numpy as np
    from PIL import Image

    step = int(BASE_HEIGHT_CONTOUR_STEP_CM)
    hud.text((x0 + 6, tile_h + 4), f"BASE HEIGHT Z (cm) | CONTOUR={step}cm | BLACK=UNK", fill=(235, 245, 255))
    bar_x0, bar_x1 = x0 + 8, x0 + tile_w - 8
    bar_y0, bar_y1 = tile_h + 20, tile_h + 30
    bar_w = max(1, bar_x1 - bar_x0)
    grad_z = np.linspace(float(BASE_HEIGHT_MIN_CM), float(BASE_HEIGHT_MAX_CM), bar_w, dtype=np.float32)[None, :]
    grad_rgb = _height_colormap_rgb(grad_z, np.ones_like(grad_z, dtype=bool))
    bar_img = Image.fromarray(np.repeat(grad_rgb, bar_y1 - bar_y0, axis=0), mode="RGB")
    canvas.paste(bar_img, (bar_x0, bar_y0))
    hud.rectangle((bar_x0, bar_y0, bar_x1, bar_y1), outline=(140, 155, 170), width=1)
    for tick in (0, 4, 8, 12, 16, 20):
        frac = (tick - float(BASE_HEIGHT_MIN_CM)) / max(float(BASE_HEIGHT_MAX_CM) - float(BASE_HEIGHT_MIN_CM), 1e-6)
        tx = int(round(bar_x0 + frac * (bar_w - 1)))
        label = f"{tick}+" if tick == 20 else str(tick)
        lx = max(x0 + 2, min(x0 + tile_w - 20, tx - 4))
        hud.text((lx, tile_h + 33), label, fill=(205, 220, 235))


def render_base_height_jpeg_b64(raw_observation: dict[str, Any] | None) -> str | None:
    """Render a standalone calibrated base-frame Z height map (cm) from the fixed base RGB-D camera."""
    tile = _render_base_height_tile(raw_observation)
    if tile is None:
        return None
    try:
        from PIL import Image, ImageDraw

        tile_w, tile_h = tile.size
        hud_h = 48
        canvas = Image.new("RGB", (tile_w, tile_h + hud_h), (12, 16, 20))
        canvas.paste(tile, (0, 0))
        hud = ImageDraw.Draw(canvas)
        hud.line((0, tile_h, tile_w, tile_h), fill=(70, 82, 96), width=1)
        _draw_base_height_legend(canvas, hud, 0, tile_w, tile_h)
        stream = BytesIO()
        canvas.save(stream, format="JPEG", quality=85)
        return base64.b64encode(stream.getvalue()).decode("ascii")
    except Exception:
        return None


def _mosaic_jpeg_b64(
    observation: dict[str, Any],
    sensor: dict[str, Any] | None = None,
    raw_observation: dict[str, Any] | None = None,
    *,
    show_hud: bool = True,
    include_base_depth: bool = False,
) -> str:
    """Build a wrist/base mosaic with projected TCP crosshair and a non-occluding bottom HUD bar."""
    views = observation.get("cameraViews") or {}
    if not isinstance(views, dict):
        views = {}
    extrinsics_map = (raw_observation.get("cameraExtrinsics") if isinstance(raw_observation, dict) else None) or {}
    cal_t_base_cam = getattr(raw_observation.get("calibration") if isinstance(raw_observation, dict) else None, "T_base_cam", None)
    try:
        from PIL import Image, ImageDraw
        import numpy as np

        images = []
        view_extrinsics: list[Any] = []
        ordered = sorted(views.items(), key=lambda item: ("wrist" not in item[0].lower() and "hand" not in item[0].lower(), item[0]))
        raw_img_size = raw_observation.get("imageSize") if isinstance(raw_observation, dict) else None
        tile_w = int(raw_img_size) if isinstance(raw_img_size, int) and raw_img_size in (NORMAL_IMAGE_SIZE, EXPLORE_IMAGE_SIZE) else NORMAL_IMAGE_SIZE
        tile_h = tile_w
        for view_index, (view_name, view) in enumerate(ordered[:2]):
            pixels = view.get("rgb") if isinstance(view, dict) else None
            if pixels is None:
                continue
            if hasattr(pixels, "detach"):
                pixels = pixels.detach().cpu().numpy()
            array = np.asarray(pixels)
            while array.ndim > 3 and array.shape[0] == 1:
                array = array[0]
            if array.ndim != 3 or array.shape[-1] < 3:
                continue
            array = array[..., :3]
            if array.dtype != np.uint8:
                if np.issubdtype(array.dtype, np.floating) and float(array.max(initial=0)) <= 1.0:
                    array = array * 255.0
                array = np.clip(array, 0, 255).astype(np.uint8)
            image = Image.fromarray(array, mode="RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            is_wrist = view_index == 0 and ("wrist" in view_name.lower() or "hand" in view_name.lower())
            view_ext = extrinsics_map.get(view_name) if isinstance(extrinsics_map, dict) else None
            if view_ext is None and is_wrist:
                view_ext = cal_t_base_cam
            if is_wrist:
                draw = ImageDraw.Draw(image)
                cx, cy = _project_tcp_crosshair(raw_observation, sensor, tile_w, tile_h)
                draw.line((cx - 12, cy, cx + 12, cy), fill=(0, 255, 80), width=2)
                draw.line((cx, cy - 12, cx, cy + 12), fill=(0, 255, 80), width=2)
                draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=(0, 255, 80), width=1)
                # Subtle jaw-closing brackets ([ + ]) showing the physical left-right jaw closing axis.
                draw.line((cx - 16, cy - 6, cx - 16, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx - 16, cy - 6, cx - 13, cy - 6), fill=(0, 220, 120), width=1)
                draw.line((cx - 16, cy + 6, cx - 13, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy - 6, cx + 16, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy - 6, cx + 13, cy - 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy + 6, cx + 13, cy + 6), fill=(0, 220, 120), width=1)
            images.append(image)
            view_extrinsics.append(view_ext)
        if images:
            height_tile = _render_base_height_tile(raw_observation, (tile_w, tile_h)) if (include_base_depth and show_hud) else None
            total_tiles = len(images) + (1 if height_tile is not None else 0)
            hud_h = 48 if (show_hud and isinstance(sensor, dict)) else 0
            canvas = Image.new("RGB", (tile_w * total_tiles, tile_h + hud_h), (12, 16, 20))
            for index, image in enumerate(images):
                canvas.paste(image, (index * tile_w, 0))
            if height_tile is not None:
                canvas.paste(height_tile, (len(images) * tile_w, 0))
            if hud_h > 0 and isinstance(sensor, dict):
                hud = ImageDraw.Draw(canvas)
                ee_pos = sensor.get("eePosCm")
                z_str = f"{ee_pos[2]:.1f}" if isinstance(ee_pos, (list, tuple)) and len(ee_pos) >= 3 and isinstance(ee_pos[2], (int, float)) else "?"
                clr = sensor.get("tcpClearanceCm")
                clr_str = f"{clr:.1f}" if isinstance(clr, (int, float)) else "?"
                grip = str(sensor.get("holdState") or "?")
                max_px = tile_w - 1
                hud.line((0, tile_h, canvas.width, tile_h), fill=(70, 82, 96), width=1)
                hud.text((6, tile_h + 6), f"WRIST | Z:{z_str}cm CLR:{clr_str}cm", fill=(235, 245, 255))
                hud.text((6, tile_h + 24), f"GRIP:{grip}  (u,v in 0..{max_px})", fill=(190, 210, 230))
                if view_extrinsics and view_extrinsics[0] is not None:
                    _draw_base_axes_hud(hud, view_extrinsics[0], (tile_w - 26, tile_h + hud_h // 2), axis_len=13)
                if len(images) >= 2:
                    hud.line((tile_w, tile_h, tile_w, tile_h + hud_h), fill=(70, 82, 96), width=1)
                    hud.text((tile_w + 6, tile_h + 6), f"BASE | (u,v in 0..{max_px})", fill=(235, 245, 255))
                    hud.text((tile_w + 6, tile_h + 24), "Base axes: +X:R +Y:G +Z:B", fill=(190, 210, 230))
                    if len(view_extrinsics) >= 2 and view_extrinsics[1] is not None:
                        _draw_base_axes_hud(hud, view_extrinsics[1], (tile_w * 2 - 26, tile_h + hud_h // 2), axis_len=13)
                if height_tile is not None:
                    hx0 = len(images) * tile_w
                    hud.line((hx0, 0, hx0, tile_h + hud_h), fill=(70, 82, 96), width=1)
                    _draw_base_height_legend(canvas, hud, hx0, tile_w, tile_h)
            stream = BytesIO()
            canvas.save(stream, format="JPEG", quality=75, optimize=True)
            return base64.b64encode(stream.getvalue()).decode("ascii")
    except (ImportError, TypeError, ValueError, OSError):
        pass
    return _TINY_JPEG_B64


def build_telemetry_message(
    executor: ActionExecutor,
    observation: dict[str, Any] | None,
    *,
    message_type: str = "telemetry",
) -> dict[str, Any]:
    wire = _wire_observation(observation, include_raw_cameras=False) or {}
    mode = getattr(executor.backend, "observation_mode", "sensors")
    sensor = dict(wire.get("sensor") or {})
    sensor_defaults = {
        "eePosCm": "unknown",
        "eeRpyDeg": "unknown",
        "eeVelCmS": "unknown",
        "depthGridCm": "unknown",
        "centerDepthCm": "unknown",
        "gripWidthCm": "unknown",
        "contactState": "unknown",
        "contactDir": "unknown",
        "contactSurface": "unknown",
    }
    for key, default in sensor_defaults.items():
        sensor.setdefault(key, default)
    raw_dict = observation if isinstance(observation, dict) else {}
    hold_state = str(raw_dict.get("_snapshotHoldState", executor.reflex.hold_state.value))
    hold_profile = str(raw_dict.get("_snapshotHoldProfile", executor.reflex.hold_profile))
    locked = bool(raw_dict.get("_snapshotLocked", executor.reflex.locked))
    lock_id = raw_dict.get("_snapshotLockId", executor.reflex.lock_id)
    snap_epoch = raw_dict.get("_snapshotEpoch", executor.active_epoch)
    snap_goal_id = raw_dict.get("_snapshotGoalId", executor.active_goal_id or "")
    active_reflexes = sensor.get("activeReflexes")
    active_reflexes = list(active_reflexes) if isinstance(active_reflexes, list) else []
    if hold_state in {"HOLDING", "SLIP_COMPENSATING"}:
        hold_reflex = f"GRASP_HOLD:{hold_profile}"
        if hold_reflex not in active_reflexes:
            active_reflexes.append(hold_reflex)
    if hold_state == "COMPLIANT_SEAT" and "COMPLIANT_SEAT" not in active_reflexes:
        active_reflexes.append("COMPLIANT_SEAT")
    if hold_state == "SLIP_COMPENSATING" and "SLIP_COMPENSATING" not in active_reflexes:
        active_reflexes.append("SLIP_COMPENSATING")
    if executor.reflex.degraded_mode and "POSITION_HOLD_BASELINE" not in active_reflexes:
        active_reflexes.append("POSITION_HOLD_BASELINE")
    if locked and "REFLEX_LOCK" not in active_reflexes:
        active_reflexes.append("REFLEX_LOCK")
    signals = sensor.get("signals")
    signals = list(signals) if isinstance(signals, list) else []
    derived_signal = {
        "HOLDING": "holding_stable",
        "SLIP_COMPENSATING": "slip_compensating",
        "EMPTY": "grip_empty",
        "LOST": "grip_lost",
        "CLOSING": "grip_closing",
        "OPEN": "grip_open",
    }.get(hold_state)
    if derived_signal and derived_signal not in signals:
        signals.append(derived_signal)
    if locked and "reflex_locked" not in signals:
        signals.append("reflex_locked")
    min_joint_margin = sensor.get("minJointMarginDeg", sensor.get("minJointMargin", "unknown"))
    if min_joint_margin is None:
        min_joint_margin = "unknown"
    obj_relief = sensor.get("objReliefCm", "unknown")
    if obj_relief is None:
        obj_relief = "unknown"
    if executor.active_constraints.get("keepLevel") and "KEEP_LEVEL" not in active_reflexes:
        active_reflexes.append("KEEP_LEVEL")
    # Read immutable contact state frozen onto the observation snapshot. Never fall back to live
    # backend force or mutable executor thresholds when formatting a historical observation.
    obs_dict = observation if isinstance(observation, dict) else {}
    if mode == "vision":
        sensor.pop("graspDepth", None)
        snap_contact_state = "unknown"
        snap_contact_force: Any = "unknown"
        snap_contact_dir = "unknown"
        snap_contact_surface = "unknown"
        snap_contact_stop = False
    elif "_snapshotContactState" in obs_dict:
        snap_contact_state = str(obs_dict["_snapshotContactState"])
        raw_snap_force = obs_dict.get("_snapshotContactForceN")
        snap_contact_force = "unknown" if raw_snap_force is None else raw_snap_force
        snap_contact_dir = str(obs_dict.get("_snapshotContactDir", "unknown"))
        snap_contact_surface = str(obs_dict.get("_snapshotContactSurface", sensor.get("contactSurface", "unknown")))
        snap_contact_stop = bool(obs_dict.get("_snapshotContactStopActive", False))
    else:
        # Unfrozen observation (e.g., direct unit-test dict): compute strictly from this observation's
        # own rawSummary using reflex defaults; missing force strictly yields unknown.
        raw_summary = wire.get("rawSummary") if isinstance(wire.get("rawSummary"), dict) else {}
        contact_info = estimate_contact(
            raw_summary.get("contactForceN"),
            raw_summary.get("contactForceVectorN"),
            touch_stop_n=executor.reflex.touch_stop_n,
            force_stop_n=executor.reflex.force_stop_n,
        )
        snap_contact_state = contact_info["contactState"]
        snap_contact_force = "unknown" if contact_info["contactForceN"] is None else contact_info["contactForceN"]
        snap_contact_dir = contact_info["contactDir"]
        snap_contact_surface = contact_info["contactSurface"]
        snap_contact_stop = False
    if mode != "vision" and snap_contact_stop and "contact_stop" not in signals:
        signals.append("contact_stop")
    snap_spatial_memory: Any = "unknown" if mode == "vision" else obs_dict.get("_snapshotSpatialMemory", sensor.get("spatialMemory", []))
    snap_body_memory: Any = "unknown" if mode == "vision" else obs_dict.get("_snapshotBodyMemory", sensor.get("bodyMemory", "unknown"))
    sensor.update({
        "holdState": "unknown" if mode == "vision" else hold_state,
        "holdProfile": "unknown" if mode == "vision" else hold_profile,
        "contactState": snap_contact_state,
        "contactForceN": snap_contact_force,
        "contactDir": snap_contact_dir,
        "contactSurface": snap_contact_surface,
        "bodyMemory": snap_body_memory,
        "spatialMemory": snap_spatial_memory,
        "reflexLocked": locked,
        "lockId": lock_id,
        "forceCalibrationVerified": executor.reflex.force_calibration_verified,
        "degradedMode": executor.reflex.degraded_mode,
        "reflexState": executor.reflex.get_state(),
        "reflexMetrics": executor.reflex.get_metrics(),
        "activeReflexes": [] if mode == "vision" else active_reflexes,
        "motionState": "RUNNING" if executor._active_action_context is not None else "IDLE",
        **({"eeVelCmS": [0.0, 0.0, 0.0]} if executor._active_action_context is None and mode != "vision" else {}),
        "wsWarn": "REFLEX_LOCKED" if locked else sensor.get("wsWarn", "none"),
        "minJointMargin": "unknown" if mode == "vision" else min_joint_margin,
        "objReliefCm": "unknown" if mode == "vision" else obj_relief,
        "signals": [] if mode == "vision" else signals,
    })
    frame: dict[str, Any] = {
        "type": message_type,
        "episodeId": wire.get("episodeId", executor.episode_id),
        "epoch": snap_epoch,
        "goalId": snap_goal_id,
        "observationId": wire.get("observationId", 0),
        "captureMonoMs": wire.get("captureMonoMs", executor.backend.clock.capture_mono_ms()),
        "physicsStep": wire.get("physicsStep", executor.backend.clock.physics_steps),
        "sensor": sensor,
        "reflexMetrics": executor.reflex.get_metrics(),
        "mosaicJpegB64": _mosaic_jpeg_b64(
            observation or wire,
            sensor=sensor,
            raw_observation=observation,
            show_hud=(mode != "vision"),
            include_base_depth=(
                mode != "vision"
                and bool(executor.active_constraints.get("includeBaseDepth", False))
                and not executor.explore.active
            ),
        ),
    }
    if mode == "oracle" and "rawSummary" in wire:
        frame["rawSummary"] = wire["rawSummary"]
        if "oracle" in wire:
            frame["oracle"] = wire["oracle"]
    elif mode == "sensors" and isinstance(wire.get("rawSummary"), dict):
        allowed_raw_keys = (
            "source",
            "contactForceN",
            "contactForceVectorN",
            "contactForceAvailable",
            "gripForceN",
            "gripWidthCm",
        )
        sanitized = {key: wire["rawSummary"][key] for key in allowed_raw_keys if key in wire["rawSummary"]}
        if sanitized:
            frame["rawSummary"] = sanitized
    for key in ("calibration", "cameraName"):
        if key in wire:
            frame[key] = wire[key]
    if message_type == "snapshot":
        raw_views = observation.get("cameraViews") if isinstance(observation, dict) else None
        frame.update(_snapshot_camera_fields(raw_views))
    return frame


def _encode_snapshot_view(pixels: Any, *, draw_base_axes: bool = False) -> Any:
    if isinstance(pixels, str):
        return pixels
    try:
        from PIL import Image, ImageDraw
        import numpy as np

        data = pixels.detach().cpu().numpy() if hasattr(pixels, "detach") else pixels
        array = np.asarray(data)
        while array.ndim > 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 3 or array.shape[-1] < 3 or array.shape[0] < 32 or array.shape[1] < 32:
            return pixels
        array = array[..., :3]
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and float(array.max(initial=0)) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array, mode="RGB")
        if draw_base_axes:
            draw = ImageDraw.Draw(image)
            ox, oy = 18, image.height - 18
            draw.rectangle((4, image.height - 46, 108, image.height - 4), fill=(12, 16, 20))
            draw.line((ox, oy, ox + 18, oy), fill=(255, 80, 80), width=2)
            draw.line((ox, oy, ox - 10, oy - 8), fill=(80, 255, 80), width=2)
            draw.line((ox, oy, ox, oy - 18), fill=(80, 160, 255), width=2)
            draw.text((40, image.height - 43), "BASE AXES", fill=(230, 235, 240))
            draw.text((40, image.height - 31), "+X  +Y  +Z", fill=(220, 230, 240))
        stream = BytesIO()
        image.save(stream, format="JPEG", quality=85, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    except (ImportError, TypeError, ValueError, OSError):
        return pixels


def _snapshot_camera_fields(camera_views: Any) -> dict[str, Any]:
    if not isinstance(camera_views, dict):
        return {}
    views = [
        (str(name).lower(), view.get("rgb"))
        for name, view in camera_views.items()
        if isinstance(view, dict) and view.get("rgb") is not None
    ]
    if not views:
        return {}

    def matching(*words: str) -> Any:
        return next((rgb for name, rgb in views if any(word in name for word in words)), None)

    wrist = matching("wrist", "hand")
    side = matching("side")
    base = matching("base", "main", "external", "agent")
    if base is None:
        base = next((rgb for name, rgb in views if "wrist" not in name and "hand" not in name and "side" not in name), None)
    if base is None and wrist is None and side is None:
        base = views[0][1]
    result = {}
    if base is not None:
        result["baseRgb"] = _encode_snapshot_view(base, draw_base_axes=True)
    if wrist is not None:
        result["wristRgb"] = _encode_snapshot_view(wrist)
    if side is not None:
        result["sideRgb"] = _encode_snapshot_view(side)
    return result


def heartbeat_response(executor: ActionExecutor, message_type: str) -> dict[str, Any]:
    acknowledgement = executor.heartbeat()
    if message_type == "ping":
        return {"type": "pong", "ts": acknowledgement["captureMonoMs"]}
    return acknowledgement


def opcode_ack(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "opcode_ack",
        "episodeId": payload.get("episodeId"),
        "epoch": payload.get("epoch"),
        "goalId": payload.get("goalId"),
        "id": payload.get("id"),
        "status": "QUEUED",
    }


def normalize_evaluate(result: dict[str, Any], clock: dict[str, Any]) -> dict[str, Any]:
    raw = result.get("result", result)
    raw = raw if isinstance(raw, dict) else {"value": raw}
    success = raw.get("success")
    score = raw.get("score")
    if success is None and isinstance(score, (int, float)):
        success = bool(score >= 1.0)
    if score is None and isinstance(success, bool):
        score = 1.0 if success else 0.0
    reason = result.get("terminationReason", clock.get("terminationReason"))
    return {
        "success": success,
        "score": score,
        "terminated": bool(result.get("terminated", clock.get("terminated", reason == "terminated"))),
        "truncated": bool(result.get("truncated", clock.get("truncated", reason not in {None, "terminated"}))),
        "terminationReason": reason,
        "raw": raw,
    }


def _create_service(
    mock: bool = False,
    task: str = "PickCube-v1",
    observation_mode: str = "sensors",
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    robot_uids: str = "panda_wristcam",
    max_control_steps: int | None = None,
) -> ActionExecutor:
    if mock:
        mock_kwargs: dict[str, Any] = {"observation_mode": observation_mode}
        if max_control_steps is not None:
            mock_kwargs["clock"] = SimulationClock(max_control_steps=max_control_steps)
        return ActionExecutor(MockSimBackend(**mock_kwargs))
    backend_options: dict[str, Any] = {
        "sim_backend": sim_backend,
        "render_backend": render_backend,
        "robot_uids": robot_uids,
    }
    backend_options = {key: value for key, value in backend_options.items() if value}
    if max_control_steps is not None:
        backend_options["max_episode_steps"] = int(max_control_steps)
    executor = ActionExecutor(ManiSkillBackend(task=task, observation_mode=observation_mode, **backend_options))
    executor.reflex.watchdog_timeout_ms = MANISKILL_WATCHDOG_TIMEOUT_MS
    return executor


def _requires_auth(host: str) -> bool:
    normalized = host.strip().strip("[]").lower()
    if normalized == "localhost":
        return False
    try:
        return not ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return True


def _validate_server_auth(host: str, token: str | None) -> bool:
    required = _requires_auth(host)
    if required and not token:
        raise RuntimeError("RUA_SERVER_TOKEN must be configured when binding to a non-loopback host")
    return required or bool(token)


def _token_matches(
    expected: str | None,
    authorization: str | None,
    header_token: str | None,
    query_token: str | None = None,
) -> bool:
    if not expected:
        return False
    if header_token and hmac.compare_digest(header_token, expected):
        return True
    if query_token and hmac.compare_digest(query_token, expected):
        return True
    if authorization:
        scheme, separator, supplied = authorization.partition(" ")
        if separator and scheme.lower() == "bearer" and hmac.compare_digest(supplied.strip(), expected):
            return True
    return False


def create_app(
    executor: ActionExecutor | None = None,
    *,
    mock: bool = False,
    task: str | None = None,
    observation_mode: str | None = None,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    robot_uids: str = "panda_wristcam",
    max_control_steps: int | None = None,
    fast_fps: float | None = None,
    host: str = "127.0.0.1",
    token: str | None = None,
) -> Any:
    """Build the FastAPI app, importing web dependencies only when requested."""
    server_token = os.environ.get("RUA_SERVER_TOKEN") if token is None else token
    auth_required = _validate_server_auth(host, server_token)
    service = executor or _create_service(
        mock=mock,
        task=task or os.environ.get("MANISKILL_TASK", "PickCube-v1"),
        observation_mode=observation_mode or os.environ.get("OBSERVATION_MODE", "sensors"),
        sim_backend=sim_backend,
        render_backend=render_backend,
        robot_uids=robot_uids,
        max_control_steps=max_control_steps,
    )
    if executor is not None and observation_mode is not None and hasattr(service.backend, "set_observation_mode"):
        service.backend.set_observation_mode(observation_mode)  # type: ignore[attr-defined]
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
    except ImportError as error:
        raise RuntimeError("FastAPI is required to create the PC server app") from error

    buffer = LatestFrameBuffer()
    app = FastAPI(
        title="Rua PC Simulation Server",
        docs_url=None if auth_required else "/docs",
        redoc_url=None if auth_required else "/redoc",
        openapi_url=None if auth_required else "/openapi.json",
    )
    app.state.executor = service
    app.state.telemetry_buffer = buffer
    telemetry_publisher = TelemetryPublisher(
        service,
        buffer,
        fast_fps=float(fast_fps if fast_fps is not None else os.environ.get("FAST_FPS", "3")),
    )
    app.state.telemetry_publisher = telemetry_publisher
    app.state.backend = service.backend_mode
    app.state.reflex_mode = "control_step_baseline"

    async def verify_http_auth(
        authorization: str | None = Header(default=None),
        x_rua_server_token: str | None = Header(default=None),
    ) -> None:
        if auth_required and not _token_matches(server_token, authorization, x_rua_server_token):
            raise HTTPException(status_code=401, detail="unauthorized")

    auth_dependencies = [Depends(verify_http_auth)] if auth_required else []

    @app.on_event("startup")
    async def start_simulation_loop() -> None:
        async def run_loop() -> None:
            last_mono_ms = time.monotonic() * 1000.0
            last_watchdog_ms = last_mono_ms
            while True:
                await asyncio.sleep(0.01)
                now_mono_ms = time.monotonic() * 1000.0
                await asyncio.to_thread(service.advance_idle_wall_time, now_mono_ms - last_mono_ms, False)
                last_mono_ms = now_mono_ms
                telemetry_publisher.tick(now_mono_ms)
                for event in service.drain_reflex_events():
                    buffer.publish_priority(event)
                if now_mono_ms - last_watchdog_ms >= 500.0:
                    await asyncio.to_thread(service.check_watchdog, service.session_active)
                    for event in service.drain_reflex_events():
                        buffer.publish_priority(event)
                    last_watchdog_ms = now_mono_ms

        app.state.simulation_loop = asyncio.create_task(run_loop())

    @app.on_event("shutdown")
    async def stop_simulation_loop() -> None:
        task = getattr(app.state, "simulation_loop", None)
        if task is not None:
            task.cancel()

    @app.post("/reset", dependencies=auth_dependencies)
    async def reset_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        result = await asyncio.to_thread(
            service.reset,
            seed=payload.get("seed"),
            mode=payload.get("clockMode"),
            scale=payload.get("scale"),
            task=payload.get("task"),
            observationMode=payload.get("observationMode"),
        )
        frame = build_telemetry_message(service, result.get("observation"))
        result["observation"] = frame
        if payload.get("task"):
            result["task"] = payload["task"]
        buffer.publish_telemetry(frame)
        return result

    @app.get("/snapshot/highres", dependencies=auth_dependencies)
    async def highres_snapshot(include_base_depth: bool = False) -> dict[str, Any]:
        observation = await asyncio.to_thread(service.capture_observation)
        payload = build_telemetry_message(service, observation, message_type="snapshot")
        if include_base_depth and getattr(service.backend, "observation_mode", "sensors") != "vision":
            height_b64 = await asyncio.to_thread(render_base_height_jpeg_b64, observation)
            if height_b64:
                payload["baseHeightRgb"] = height_b64
        return payload

    def _format_explore_response(res: dict[str, Any]) -> dict[str, Any]:
        out = dict(res)
        obs = out.get("observation")
        if isinstance(obs, dict):
            out["observation"] = build_telemetry_message(service, obs, message_type="snapshot")
        return out

    @app.post("/explore/start", dependencies=auth_dependencies)
    async def explore_start_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_start,
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("episodeId", service.episode_id or "")),
            int(payload.get("epoch", service.active_epoch)),
            str(payload.get("goalId", service.active_goal_id or "")),
            str(payload.get("objective", "")),
            bool(payload.get("allowMotion", True)),
        )
        return _format_explore_response(res)

    @app.post("/explore/action", dependencies=auth_dependencies)
    async def explore_action_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_action,
            str(payload.get("sessionId", "")),
            str(payload.get("episodeId", service.episode_id or "")),
            int(payload.get("epoch", service.active_epoch)),
            int(payload.get("actionId", 0)),
            int(payload.get("observationId", 0)),
            str(payload.get("op", "")),
            list(payload.get("args") or []),
        )
        return _format_explore_response(res)

    @app.post("/explore/end", dependencies=auth_dependencies)
    async def explore_end_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_end,
            str(payload.get("sessionId", "")),
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("reason", "evidence_collected")),
        )
        return _format_explore_response(res)

    @app.post("/explore/summary", dependencies=auth_dependencies)
    async def explore_summary_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(service.explore_summary, payload)

    @app.post("/preview/motion", dependencies=auth_dependencies)
    async def preview_motion_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.preview_motion,
            str(payload.get("episodeId", service.episode_id or "")),
            payload.get("candidates"),
            payload.get("keepLevel"),
        )

    @app.post("/spatial_memory", dependencies=auth_dependencies)
    async def spatial_memory_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.sync_spatial_memory,
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("episodeId", service.episode_id or "")),
            payload.get("patch") if isinstance(payload.get("patch"), dict) else {},
        )

    @app.post("/evaluate", dependencies=auth_dependencies)
    async def evaluate_endpoint() -> dict[str, Any]:
        result = await asyncio.to_thread(service.evaluate)
        return normalize_evaluate(result, service.backend.clock.snapshot())

    @app.get("/health", dependencies=auth_dependencies)
    async def health_endpoint() -> dict[str, Any]:
        return service.get_health()

    @app.websocket("/ws/control")
    async def control_socket(socket: _FastAPIWebSocket) -> None:
        if auth_required and not _token_matches(
            server_token,
            socket.headers.get("authorization"),
            socket.headers.get("x-rua-server-token"),
            socket.query_params.get("token"),
        ):
            await socket.close(code=4401)
            return
        await socket.accept()
        connection_id = uuid.uuid4().hex
        conn_buffer = LatestFrameBuffer()
        service.register_session(connection_id)
        opcode_tail: asyncio.Task[Any] | None = None
        background_tasks: set[asyncio.Task[Any]] = set()
        pending_opcodes: list[tuple[dict[str, Any], threading.Event]] = []

        def track(task: asyncio.Task[Any]) -> None:
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        async def execute_opcode(
            payload: dict[str, Any],
            previous: asyncio.Task[Any] | None,
            cancel_event: threading.Event,
        ) -> None:
            try:
                if previous is not None:
                    try:
                        await previous
                    except asyncio.CancelledError:
                        return
                    except Exception:
                        pass
                if cancel_event.is_set():
                    receipt = await asyncio.to_thread(service.cancel_unstarted_opcode, payload, "preempted")
                else:
                    receipt = await submit_opcode_nonblocking(service, payload)
                if receipt.get("type") == "receipt" and receipt.get("status") not in TERMINAL_STATUSES:
                    conn_buffer.publish_priority(opcode_ack(payload))
                else:
                    conn_buffer.publish_priority(receipt)
                observation = await asyncio.to_thread(service.capture_observation)
                conn_buffer.publish_telemetry(build_telemetry_message(service, observation))
            finally:
                pending_opcodes[:] = [item for item in pending_opcodes if item[1] is not cancel_event]

        async def publish_executor_call(
            message_type: str,
            callable_value: Any,
            arguments: tuple[Any, ...],
            previous: asyncio.Task[Any] | None = None,
            response_fields: dict[str, Any] | None = None,
        ) -> None:
            if previous is not None:
                try:
                    await previous
                except asyncio.CancelledError:
                    return
                except Exception:
                    pass
            result = await asyncio.to_thread(callable_value, *arguments)
            if message_type == "preempt_ack":
                result = {"type": "preempt_ack", "cancelled": bool(result), **(response_fields or {})}
            conn_buffer.publish_priority(result)
            if message_type == "goal_ack" and result.get("episodeId") == service.episode_id and result.get("goalId") == service.active_goal_id:
                observation = await asyncio.to_thread(service.capture_observation)
                conn_buffer.publish_telemetry(build_telemetry_message(service, observation))

        try:
            while True:
                try:
                    payload = await asyncio.wait_for(socket.receive_json(), timeout=WS_IDLE_TIMEOUT_S)
                except asyncio.TimeoutError:
                    while True:
                        queued = conn_buffer.pop() or buffer.pop()
                        if queued is None:
                            break
                        await socket.send_json(queued)
                    continue
                message_type = payload.get("type")
                event_count = len(service.reflex.events)
                if message_type == "sync_goal":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "goal_ack",
                        service.sync_goal,
                        (
                            payload.get("requestId", ""), payload.get("episodeId", ""), payload.get("epoch", -1),
                            payload.get("goalSeq", -1), payload.get("goalId", ""), payload.get("constraints", {}),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "sync_goal", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_start":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_start_ack",
                        lambda *a: _format_explore_response(service.explore_start(*a)),
                        (
                            payload.get("requestId", ""),
                            payload.get("episodeId", ""),
                            payload.get("epoch", -1),
                            payload.get("goalId", ""),
                            payload.get("objective", ""),
                            bool(payload.get("allowMotion", True)),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_start", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_action":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_action_ack",
                        lambda *a: _format_explore_response(service.explore_action(*a)),
                        (
                            payload.get("sessionId", ""),
                            payload.get("episodeId", ""),
                            payload.get("epoch", -1),
                            payload.get("actionId", 0),
                            payload.get("observationId", 0),
                            payload.get("op", ""),
                            list(payload.get("args") or []),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_action", "status": "QUEUED"}
                elif message_type == "explore_end":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_result",
                        lambda *a: _format_explore_response(service.explore_end(*a)),
                        (
                            payload.get("sessionId", ""),
                            payload.get("requestId", ""),
                            payload.get("reason", "evidence_collected"),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_end", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_summary":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_summary_ack",
                        service.explore_summary,
                        (payload,),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_summary", "status": "QUEUED"}
                elif message_type == "sync_spatial_memory":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "spatial_memory_ack",
                        service.sync_spatial_memory,
                        (
                            payload.get("requestId", ""),
                            payload.get("episodeId", ""),
                            payload.get("patch") if isinstance(payload.get("patch"), dict) else {},
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "sync_spatial_memory", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "opcode":
                    previous = opcode_tail
                    cancel_event = threading.Event()
                    pending_opcodes.append((payload, cancel_event))
                    task = asyncio.create_task(execute_opcode(payload, previous, cancel_event))
                    opcode_tail = task
                    track(task)
                    response = opcode_ack(payload)
                elif message_type in {"ping", "heartbeat"}:
                    response = heartbeat_response(service, message_type)
                elif message_type == "preempt":
                    requested_epoch = payload.get("epoch", -1)
                    if isinstance(requested_epoch, int) and not isinstance(requested_epoch, bool):
                        for pending_payload, cancel_event in tuple(pending_opcodes):
                            if (
                                str(pending_payload.get("episodeId")) == str(payload.get("episodeId", ""))
                                and pending_payload.get("epoch") == requested_epoch
                                and str(pending_payload.get("goalId")) == str(payload.get("goalId", ""))
                                and (payload.get("batchId") is None or str(pending_payload.get("batchId")) == str(payload.get("batchId")))
                                and pending_payload.get("interruptible", True)
                            ):
                                cancel_event.set()
                    task = asyncio.create_task(publish_executor_call(
                        "preempt_ack",
                        service.preempt,
                        (
                            payload.get("episodeId", ""), payload.get("epoch", -1),
                            payload.get("goalId", ""), payload.get("batchId"),
                        ),
                        None,
                        {
                            "requestId": payload.get("requestId"),
                            "episodeId": payload.get("episodeId", ""),
                            "epoch": payload.get("epoch", -1),
                            "goalId": payload.get("goalId", ""),
                            **({"batchId": payload["batchId"]} if payload.get("batchId") is not None else {}),
                            "reason": payload.get("reason"),
                        },
                    ))
                    track(task)
                    response = {"type": "request_ack", "requestType": "preempt", "status": "QUEUED"}
                elif message_type == "request_recovery":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "recovery_ack",
                        service.request_recovery,
                        (payload.get("episodeId", ""), payload.get("requestId", ""), payload.get("lockId", "")),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "request_recovery", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                else:
                    response = {"type": "error", "reason": "unknown_message_type"}
                for event in service.drain_reflex_events():
                    buffer.publish_priority(event)
                await socket.send_json(response)
                while True:
                    queued = conn_buffer.pop() or buffer.pop()
                    if queued is None:
                        break
                    if queued != response:
                        await socket.send_json(queued)
        except WebSocketDisconnect:
            pass
        finally:
            service.unregister_session(connection_id)
            pending = tuple(pending_opcodes)
            for pending_payload, cancel_event in pending:
                cancel_event.set()
                pending_epoch = pending_payload.get("epoch", -1)
                if isinstance(pending_epoch, int) and not isinstance(pending_epoch, bool):
                    await asyncio.to_thread(
                        service.preempt,
                        pending_payload.get("episodeId", ""),
                        pending_epoch,
                        pending_payload.get("goalId", ""),
                        pending_payload.get("batchId"),
                    )
            for task in background_tasks:
                task.cancel()

    return app


def main() -> None:
    try:
        import uvicorn
    except ImportError as error:
        raise SystemExit("Install pc_server/requirements.txt to run the FastAPI server") from error
    parser = argparse.ArgumentParser(description="Run the Rua PC simulation server")
    parser.add_argument("--mock", action="store_true", help="Use the deterministic Python mock backend")
    parser.add_argument("--task", default=os.environ.get("MANISKILL_TASK", "PickCube-v1"))
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument("--render-backend", default="cpu")
    parser.add_argument("--robot-uids", default="panda_wristcam")
    parser.add_argument("--max-control-steps", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    app_kwargs: dict[str, Any] = {
        "mock": arguments.mock,
        "task": arguments.task,
        "host": arguments.host,
        "sim_backend": arguments.sim_backend,
        "render_backend": arguments.render_backend,
        "robot_uids": arguments.robot_uids,
    }
    if arguments.max_control_steps is not None:
        app_kwargs["max_control_steps"] = arguments.max_control_steps
    uvicorn.run(
        create_app(**app_kwargs),
        host=arguments.host,
        port=arguments.port,
    )


if __name__ == "__main__":
    main()
