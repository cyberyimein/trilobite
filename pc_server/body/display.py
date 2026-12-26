"""Pure telemetry display, HUD, base heightmap, and JPEG mosaic encoding helpers."""

from __future__ import annotations

import base64
from io import BytesIO
import math
from typing import Any

from ..config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from ..config.perception import (
    BASE_HEIGHT_CONTOUR_STEP_CM,
    BASE_HEIGHT_MAX_CM,
    BASE_HEIGHT_MIN_CM,
    MIN_VALID_DEPTH_CM,
)

TINY_JPEG_B64 = "/9j/4AAQSkZJRgABAgAAAQABAAD//gAPTGF2YzYzLjEuMTAyAP/bAEMACAYGBwYHCAgICAgICQkJCgoKCQkJCQoKCgoKCgwMDAoKCgoKCgoMDAwMDQ4NDQ0MDQ4ODw8PEhIRERUVFRkZH//EAEsAAQEAAAAAAAAAAAAAAAAAAAAIAQEAAAAAAAAAAAAAAAAAAAAAEAEAAAAAAAAAAAAAAAAAAAAAEQEAAAAAAAAAAAAAAAAAAAAA/8AAEQgAAgACAwEiAAIRAAMRAP/aAAwDAQACEQMRAD8An8AH/9k="


def project_tcp_crosshair(
    raw_observation: dict[str, Any] | None,
    sensor: dict[str, Any] | None,
    tile_w: int,
    tile_h: int,
) -> tuple[int, int]:
    """Project the TCP drop point onto the wrist camera tile."""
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
            z_plane = ee_z
        elif callable(measure):
            z_plane, _ = measure(ee_pos)

        if z_plane is None:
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


def draw_base_axes_hud(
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


def height_colormap_rgb(z_cm: Any, valid: Any) -> Any:
    """Map base-frame height Z (cm) over [BASE_HEIGHT_MIN_CM, BASE_HEIGHT_MAX_CM] to vivid RGB."""
    import numpy as np

    lo = float(BASE_HEIGHT_MIN_CM)
    hi = float(BASE_HEIGHT_MAX_CM)
    span = max(hi - lo, 1e-6)
    t = np.clip((z_cm - lo) / span, 0.0, 1.0)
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


def render_base_height_tile(
    raw_observation: dict[str, Any] | None,
    target_size: tuple[int, int] | None = None,
) -> Any | None:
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
        rgb = height_colormap_rgb(z_base, valid)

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


def draw_base_height_legend(canvas: Any, hud: Any, x0: int, tile_w: int, tile_h: int) -> None:
    """Draw the calibrated BASE HEIGHT Z legend bar inside the 48px bottom HUD strip."""
    import numpy as np
    from PIL import Image

    step = int(BASE_HEIGHT_CONTOUR_STEP_CM)
    hud.text((x0 + 6, tile_h + 4), f"BASE HEIGHT Z (cm) | CONTOUR={step}cm | BLACK=UNK", fill=(235, 245, 255))
    bar_x0, bar_x1 = x0 + 8, x0 + tile_w - 8
    bar_y0, bar_y1 = tile_h + 20, tile_h + 30
    bar_w = max(1, bar_x1 - bar_x0)
    grad_z = np.linspace(float(BASE_HEIGHT_MIN_CM), float(BASE_HEIGHT_MAX_CM), bar_w, dtype=np.float32)[None, :]
    grad_rgb = height_colormap_rgb(grad_z, np.ones_like(grad_z, dtype=bool))
    bar_img = Image.fromarray(np.repeat(grad_rgb, bar_y1 - bar_y0, axis=0), mode="RGB")
    canvas.paste(bar_img, (bar_x0, bar_y0))
    hud.rectangle((bar_x0, bar_y0, bar_x1, bar_y1), outline=(140, 155, 170), width=1)
    for tick in (0, 4, 8, 12, 16, 20):
        frac = (tick - float(BASE_HEIGHT_MIN_CM)) / max(float(BASE_HEIGHT_MAX_CM) - float(BASE_HEIGHT_MIN_CM), 1e-6)
        tx = int(round(bar_x0 + frac * (bar_w - 1)))
        label = f"{tick}+" if tick == 20 else str(tick)
        lx = max(x0 + 2, min(x0 + tile_w - 20, tx - 4))
        hud.text((lx, tile_h + 33), label, fill=(205, 220, 235))


def render_base_height_jpeg_b64(
    raw_observation: dict[str, Any] | None,
    *,
    precomputed_tile: Any | None = None,
) -> str | None:
    """Render a standalone calibrated base-frame Z height map (cm) from the fixed base RGB-D camera."""
    tile = precomputed_tile if precomputed_tile is not None else render_base_height_tile(raw_observation)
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
        draw_base_height_legend(canvas, hud, 0, tile_w, tile_h)
        stream = BytesIO()
        canvas.save(stream, format="JPEG", quality=85)
        return base64.b64encode(stream.getvalue()).decode("ascii")
    except Exception:
        return None


def mosaic_jpeg_b64(
    observation: dict[str, Any],
    sensor: dict[str, Any] | None = None,
    raw_observation: dict[str, Any] | None = None,
    *,
    show_hud: bool = True,
    include_base_depth: bool = False,
    precomputed_height_tile: Any | None = None,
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
                cx, cy = project_tcp_crosshair(raw_observation, sensor, tile_w, tile_h)
                draw.line((cx - 12, cy, cx + 12, cy), fill=(0, 255, 80), width=2)
                draw.line((cx, cy - 12, cx, cy + 12), fill=(0, 255, 80), width=2)
                draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=(0, 255, 80), width=1)
                draw.line((cx - 16, cy - 6, cx - 16, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx - 16, cy - 6, cx - 13, cy - 6), fill=(0, 220, 120), width=1)
                draw.line((cx - 16, cy + 6, cx - 13, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy - 6, cx + 16, cy + 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy - 6, cx + 13, cy - 6), fill=(0, 220, 120), width=1)
                draw.line((cx + 16, cy + 6, cx + 13, cy + 6), fill=(0, 220, 120), width=1)
            elif show_hud and isinstance(sensor, dict) and sensor.get("activeArmId") in ("left", "right"):
                # Dual-arm BASE view: project compact L/R markers at each arm's live TCP
                arms_map = sensor.get("arms")
                calibrations = raw_observation.get("calibrations") if isinstance(raw_observation, dict) else None
                base_cal = calibrations.get("base") if isinstance(calibrations, dict) else None
                proj_fn = getattr(base_cal, "project_base_point", None)
                if isinstance(arms_map, dict) and callable(proj_fn):
                    draw = ImageDraw.Draw(image)
                    cal_w = float(getattr(base_cal, "width", tile_w) or tile_w)
                    cal_h = float(getattr(base_cal, "height", tile_h) or tile_h)
                    sx = tile_w / max(1.0, cal_w)
                    sy = tile_h / max(1.0, cal_h)
                    active_arm = str(sensor.get("activeArmId"))
                    arm_colors = {"left": (80, 220, 255), "right": (255, 190, 70)}
                    for aid, tag in (("left", "L"), ("right", "R")):
                        st = arms_map.get(aid)
                        tcp = st.get("tcpWorldCm") if isinstance(st, dict) else None
                        if not isinstance(tcp, (list, tuple)) or len(tcp) < 3:
                            continue
                        try:
                            pu, pv = proj_fn((float(tcp[0]), float(tcp[1]), float(tcp[2])))
                            ix, iy = int(round(pu * sx)), int(round(pv * sy))
                        except (TypeError, ValueError):
                            continue
                        if not (0 <= ix < tile_w and 0 <= iy < tile_h):
                            continue
                        color = arm_colors[aid]
                        r = 7 if aid == active_arm else 5
                        draw.ellipse((ix - r, iy - r, ix + r, iy + r), outline=color, width=2 if aid == active_arm else 1)
                        lx = min(tile_w - 14, max(2, ix + r + 2))
                        ly = min(tile_h - 14, max(2, iy - 6))
                        draw.rectangle((lx - 1, ly - 1, lx + 9, ly + 10), fill=(12, 16, 20))
                        draw.text((lx + 1, ly), tag, fill=color)
            images.append(image)
            view_extrinsics.append(view_ext)
        if images:
            height_tile = None
            if include_base_depth and show_hud:
                if precomputed_height_tile is not None and getattr(precomputed_height_tile, "size", None) == (tile_w, tile_h):
                    height_tile = precomputed_height_tile
                else:
                    height_tile = render_base_height_tile(raw_observation, (tile_w, tile_h))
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
                active_arm = sensor.get("activeArmId")
                dual_arm_hud = active_arm in ("left", "right")
                arm_label = str(active_arm).upper() if dual_arm_hud else ""
                wrist_title_color = (80, 220, 255) if active_arm == "left" else ((255, 190, 70) if active_arm == "right" else (235, 245, 255))
                wrist_prefix = f"{arm_label} WRIST" if dual_arm_hud else "WRIST"
                hud.line((0, tile_h, canvas.width, tile_h), fill=(70, 82, 96), width=1)
                hud.text((6, tile_h + 6), f"{wrist_prefix} | Z:{z_str}cm CLR:{clr_str}cm", fill=wrist_title_color)
                hud.text((6, tile_h + 24), f"GRIP:{grip}  (u,v in 0..{max_px})", fill=(190, 210, 230))
                if view_extrinsics and view_extrinsics[0] is not None:
                    draw_base_axes_hud(hud, view_extrinsics[0], (tile_w - 26, tile_h + hud_h // 2), axis_len=13)
                if len(images) >= 2:
                    hud.line((tile_w, tile_h, tile_w, tile_h + hud_h), fill=(70, 82, 96), width=1)
                    base_title = f"BASE | ACTIVE:{arm_label} (L/R)" if dual_arm_hud else f"BASE | (u,v in 0..{max_px})"
                    base_sub = f"WORLD +X:R +Y:G +Z:B (0..{max_px})" if dual_arm_hud else "Base axes: +X:R +Y:G +Z:B"
                    hud.text((tile_w + 6, tile_h + 6), base_title, fill=(235, 245, 255))
                    hud.text((tile_w + 6, tile_h + 24), base_sub, fill=(190, 210, 230))
                    if len(view_extrinsics) >= 2 and view_extrinsics[1] is not None:
                        draw_base_axes_hud(hud, view_extrinsics[1], (tile_w * 2 - 26, tile_h + hud_h // 2), axis_len=13)
                if height_tile is not None:
                    hx0 = len(images) * tile_w
                    hud.line((hx0, 0, hx0, tile_h + hud_h), fill=(70, 82, 96), width=1)
                    draw_base_height_legend(canvas, hud, hx0, tile_w, tile_h)
            stream = BytesIO()
            canvas.save(stream, format="JPEG", quality=75, optimize=True)
            return base64.b64encode(stream.getvalue()).decode("ascii")
    except (ImportError, TypeError, ValueError, OSError):
        pass
    return TINY_JPEG_B64


def encode_snapshot_view(pixels: Any, *, draw_base_axes: bool = False) -> Any:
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


def snapshot_camera_fields(camera_views: Any) -> dict[str, Any]:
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
        result["baseRgb"] = encode_snapshot_view(base, draw_base_axes=True)
    if wrist is not None:
        result["wristRgb"] = encode_snapshot_view(wrist)
    if side is not None:
        result["sideRgb"] = encode_snapshot_view(side)
    return result
