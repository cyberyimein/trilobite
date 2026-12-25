"""Camera calibration, depth unit conversion, and TCP heightmap/clearance projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from ..config.perception import (
    HEIGHTMAP_DEFAULT_CELL_CM,
    HEIGHTMAP_DEFAULT_SIZE,
    HEIGHTMAP_FINGER_CLEARANCE_CM,
    HEIGHTMAP_MIN_Z_CM,
    HEIGHTMAP_PIXEL_STRIDE,
    MIN_VALID_DEPTH_CM,
)

Matrix4 = tuple[tuple[float, float, float, float], ...]


def depth_pixel_to_cm(value: Any, dtype_name: str | None = None) -> float | None:
    """Convert ManiSkill depth pixels to centimeters without losing their units."""
    try:
        depth = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(depth) or depth <= 0:
        return None

    dtype = (dtype_name or "").lower()
    is_integer_depth = "int" in dtype and "float" not in dtype
    if is_integer_depth or (not dtype and isinstance(value, int) and not isinstance(value, bool)):
        return depth / 10.0

    # ManiSkill's integer RGBD maps use millimeters; floating maps are meters.
    # A float map above 100 is treated as millimeters to support wrappers that
    # cast the integer sensor buffer to float without changing its scale.
    if depth >= 100.0:
        return depth / 10.0
    return depth * 100.0


def _mat_vec(matrix: Matrix4, vector: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return tuple(sum(matrix[row][column] * vector[column] for column in range(4)) for row in range(4))  # type: ignore[return-value]


@dataclass
class CameraCalibration:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    crop_x: float = 0.0
    crop_y: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    T_base_cam: Matrix4 | None = None
    depth_sampler: Callable[[float, float], float | None] | None = None
    calibration_version: str = "mock-v1"

    def valid_geometry(self) -> bool:
        try:
            return (
                all(math.isfinite(x) and x > 0 for x in (self.fx, self.fy, self.scale_x, self.scale_y))
                and all(math.isfinite(x) for x in (self.cx, self.cy, self.crop_x, self.crop_y))
                and self.T_base_cam is not None
                and all(math.isfinite(self.T_base_cam[i][j]) for i in range(3) for j in range(4))
            )
        except (TypeError, IndexError):
            return False

    def depth_at(self, u: float, v: float) -> float | None:
        if self.depth_sampler is None:
            return None
        return self.depth_sampler(float(u), float(v))

    def project_base_point(self, point_cm: tuple[float, float, float]) -> tuple[float, float]:
        if self.T_base_cam is None:
            raise ValueError("camera extrinsics are missing")
        translation = tuple(self.T_base_cam[index][3] for index in range(3))
        rotation = tuple(tuple(self.T_base_cam[row][column] for column in range(3)) for row in range(3))
        delta = tuple(point_cm[index] - translation[index] for index in range(3))
        camera = tuple(sum(rotation[row][column] * delta[row] for row in range(3)) for column in range(3))
        if camera[2] <= 0:
            raise ValueError("point is behind the camera")
        full_u = self.fx * camera[0] / camera[2] + self.cx
        full_v = self.fy * camera[1] / camera[2] + self.cy
        return (full_u - self.crop_x) * self.scale_x, (full_v - self.crop_y) * self.scale_y

    def measure_tcp_clearance(self, ee_pos_cm: tuple[float, float, float] | list[float]) -> tuple[float | None, float | None]:
        """Strictly measure (surfaceZCm, clearanceCm) directly below TCP from the depth map.

        Returns (None, None) whenever depth measurement fails or misses; never fabricates estimates.
        """
        if not self.valid_geometry() or self.depth_sampler is None:
            return (None, None)
        try:
            ee_x, ee_y, ee_z = float(ee_pos_cm[0]), float(ee_pos_cm[1]), float(ee_pos_cm[2])
            if not (math.isfinite(ee_x) and math.isfinite(ee_y) and math.isfinite(ee_z)) or ee_z <= MIN_VALID_DEPTH_CM:
                return (None, None)
            tx, ty, tz = float(self.T_base_cam[0][3]), float(self.T_base_cam[1][3]), float(self.T_base_cam[2][3])
            r02, r12, r22 = float(self.T_base_cam[0][2]), float(self.T_base_cam[1][2]), float(self.T_base_cam[2][2])
            if r22 >= -1e-6:
                return (None, None)
            steps = math.ceil(ee_z / MIN_VALID_DEPTH_CM)
            for idx in range(steps + 1):
                z_cand = max(0.0, ee_z - MIN_VALID_DEPTH_CM * idx)
                cam_z_cand = r02 * (ee_x - tx) + r12 * (ee_y - ty) + r22 * (z_cand - tz)
                if cam_z_cand <= MIN_VALID_DEPTH_CM:
                    continue
                try:
                    u_cand, v_cand = self.project_base_point((ee_x, ee_y, z_cand))
                except ValueError:
                    continue
                if not (0.0 <= u_cand < self.width and 0.0 <= v_cand < self.height):
                    continue
                d_img = self.depth_at(u_cand, v_cand)
                if d_img is not None and math.isfinite(float(d_img)) and float(d_img) > MIN_VALID_DEPTH_CM:
                    # Refine the crossing along the vertical, then check visibility
                    # at the refined pixel. A closer foreground is not a hit.
                    surface = z_cand + (float(d_img) - cam_z_cand) / r22
                    if not -0.05 <= surface <= ee_z or abs(surface - z_cand) > MIN_VALID_DEPTH_CM:
                        continue
                    surface = max(0.0, surface)
                    u, v = self.project_base_point((ee_x, ee_y, surface))
                    if not (0 <= u < self.width and 0 <= v < self.height):
                        continue
                    check = self.depth_at(u, v)
                    if check is not None and abs(check - d_img) <= 0.1:
                        return (round(surface, 2), round(ee_z - surface, 2))
        except (TypeError, ValueError, IndexError):
            pass
        return (None, None)

    def build_local_heightmap(
        self,
        ee_pos_cm: tuple[float, float, float] | list[float],
        grid_size: int = HEIGHTMAP_DEFAULT_SIZE,
        cell_cm: float = HEIGHTMAP_DEFAULT_CELL_CM,
        pixel_stride: int = HEIGHTMAP_PIXEL_STRIDE,
    ) -> dict[str, Any] | None:
        """Build a base-frame TCP-centered local heightmap (cm) strictly from wrist RGB-D depth.

        Rows run +Y (top) -> -Y (bottom); columns run -X (left) -> +X (right).
        Unobserved/occluded cells remain None (unknown); never fabricates estimates.
        """
        if not self.valid_geometry() or self.depth_sampler is None:
            return None
        try:
            ee_x, ee_y, ee_z = float(ee_pos_cm[0]), float(ee_pos_cm[1]), float(ee_pos_cm[2])
            if not (math.isfinite(ee_x) and math.isfinite(ee_y) and math.isfinite(ee_z)):
                return None
            half = grid_size // 2
            buckets: list[list[list[float]]] = [[[] for _ in range(grid_size)] for _ in range(grid_size)]
            t = self.T_base_cam
            r00, r01, r02, tx = float(t[0][0]), float(t[0][1]), float(t[0][2]), float(t[0][3])
            r10, r11, r12, ty = float(t[1][0]), float(t[1][1]), float(t[1][2]), float(t[1][3])
            r20, r21, r22, tz = float(t[2][0]), float(t[2][1]), float(t[2][2]), float(t[2][3])
            inv_fx = 1.0 / float(self.fx)
            inv_fy = 1.0 / float(self.fy)
            inv_sx = 1.0 / float(self.scale_x)
            inv_sy = 1.0 / float(self.scale_y)
            stride = max(1, int(pixel_stride))
            any_point = False
            for v in range(0, int(self.height), stride):
                cy_term = (v * inv_sy + self.crop_y - self.cy) * inv_fy
                for u in range(0, int(self.width), stride):
                    d = self.depth_sampler(float(u), float(v))
                    if d is None or not math.isfinite(float(d)) or float(d) <= MIN_VALID_DEPTH_CM:
                        continue
                    df = float(d)
                    xc = (u * inv_sx + self.crop_x - self.cx) * inv_fx * df
                    yc = cy_term * df
                    bx = r00 * xc + r01 * yc + r02 * df + tx
                    by = r10 * xc + r11 * yc + r12 * df + ty
                    bz = r20 * xc + r21 * yc + r22 * df + tz
                    # Filter out pixels belonging to the gripper fingers/body around TCP
                    if bz >= ee_z - HEIGHTMAP_FINGER_CLEARANCE_CM or bz < HEIGHTMAP_MIN_Z_CM:
                        continue
                    col = int(math.floor((bx - ee_x) / cell_cm + half + 0.5))
                    row = int(math.floor((ee_y - by) / cell_cm + half + 0.5))
                    if 0 <= row < grid_size and 0 <= col < grid_size:
                        buckets[row][col].append(bz)
                        any_point = True
            if not any_point:
                return None
            grid: list[list[float | None]] = []
            for row in range(grid_size):
                row_vals: list[float | None] = []
                for col in range(grid_size):
                    pts = buckets[row][col]
                    if not pts:
                        row_vals.append(None)
                    else:
                        pts.sort()
                        # Use upper-quartile (75th percentile) to capture object tops robustly without single-pixel spikes
                        idx = min(len(pts) - 1, int(0.75 * (len(pts) - 1)))
                        row_vals.append(round(max(0.0, pts[idx]), 1))
                grid.append(row_vals)
            return {
                "size": grid_size,
                "cellCm": cell_cm,
                "originBaseCm": [round(ee_x, 2), round(ee_y, 2)],
                "gridCm": grid,
            }
        except (TypeError, ValueError, IndexError):
            return None


