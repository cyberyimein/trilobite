"""Simulation backends, camera calibration, and filtered observations.

The mock backend uses only the Python standard library. ManiSkill imports are
deferred until a real backend is constructed on the Windows simulation host.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from ..reflex.engine import HOLD_PROFILE_BOUNDS
from ..reflex.joint_guard import margins_deg
from ..config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from ..config.motion import (
    GRIP_CONTROL_BUDGET, GRIP_STABLE_SAMPLES, GRIP_SETTLE_CM,
    PD_ACTION_POS_SCALE_CM,
    PD_ACTION_ROT_SCALE_RAD,
    PD_GENTLE_TOUCH_GAIN,
    PD_LOW_DESCENT_GAIN,
    PD_LOW_DESCENT_Z_CM,
    PD_POS_GAIN,
    PD_ROT_GAIN,
)
from ..config.perception import (
    CLOSED_GRIPPER_WIDTH_CM,
    GRIP_MAX_OPEN_CM, GRIP_SIGNAL_FLOOR_N,
    GRASP_MAX_WIDTH_CM,
    GRASP_MIN_FINGER_FORCE_N,
    GRASP_MIN_WIDTH_CM,
    HEIGHTMAP_DEFAULT_CELL_CM,
    HEIGHTMAP_DEFAULT_SIZE,
    HEIGHTMAP_FINGER_CLEARANCE_CM,
    HEIGHTMAP_MIN_Z_CM,
    HEIGHTMAP_PIXEL_STRIDE,
    MAX_CACHED_OBSERVATIONS,
    MIN_VALID_DEPTH_CM,
    OPPOSING_SQUEEZE_COS_MAX,
)
from ..config.safety import HOLD_ASSEMBLY_TARE_MAX_N
from ..reflex.contact import estimate_contact
from .clock import SimulationClock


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


class SimBackend(Protocol):
    clock: SimulationClock

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]: ...

    def capture_observation(self) -> dict[str, Any]: ...

    def get_observation(self, observation_id: int) -> dict[str, Any] | None: ...

    def evaluate(self) -> dict[str, Any]: ...


class MockSimBackend:
    """Pure-Python deterministic tabletop robot with a pinhole wrist camera."""

    backend_name: str = "mock"

    def __init__(
        self,
        seed: int = 0,
        clock: SimulationClock | None = None,
        observation_mode: str = "sensors",
    ) -> None:
        if observation_mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")
        self.seed = int(seed)
        self.random = random.Random(self.seed)
        self.clock = clock or SimulationClock()
        self.observation_mode = observation_mode
        self.task = "PickCube-v1"
        self._observations: dict[int, dict[str, Any]] = {}
        self._next_observation_id = 0
        self.episode_id = ""
        self.ee_pos_cm = (0.0, 0.0, 15.0)
        self.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.ee_vel_cm_s = (0.0, 0.0, 0.0)
        self.grip_width_cm = 8.0
        self.contact_force_n = 0.0
        self.contact_force_vector_n = (0.0, 0.0, 0.0)
        self.grip_force_total_n = 0.0
        self.grasp_available = True
        self.grasped = False
        self.cube_pose_cm = (0.0, 0.0, 2.0)
        self.cube_initial_pose_cm = self.cube_pose_cm
        self.cube_size_cm = 4.0
        self.cube_b_pose_cm = (8.0, 0.0, 2.0)
        self.cubeA_pose_cm = self.cube_pose_cm
        self.cubeB_pose_cm = self.cube_b_pose_cm
        self.z_table_cm = 0.0
        self.min_joint_margin_deg = 30.0
        self.last_control_vector: dict[str, Any] | None = None
        self._clock_reset_pending = True
        self.force_calibration_verified = True
        self.hold_force_cap_n = 14.0
        self.commanded_squeeze_target_n = 0.0
        self.left_finger_contact_force_n = 0.0
        self.right_finger_contact_force_n = 0.0
        self.eccentric_initial_alignment_cm = 0.0
        self.grasp_alignment_offset_cm = 0.0
        self.seating_shift_total_cm = 0.0
        self._pending_seating_shift_cm: float | None = None
        self.commanded_squeeze_target_n = 0.0
        self._active_hold_profile = "normal"
        self._slip_mode: str | None = None
        self._slip_force_fraction = 1.0
        self._slip_duration_ms = 0.0
        self._slip_started_ms: float | None = None
        self._stable_grip_forces = (0.0, 0.0)
        self._roll_pitch_disturbance: tuple[float, float] | None = None
        self.level_correction_count = 0
        self.control_history: list[dict[str, Any]] = []
        self.width_contraction_rate_cm_s = 0.0
        self._preview_ik_fn: Any = None

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed = int(seed)
        self.random = random.Random(self.seed)
        if not self._clock_reset_pending or self.clock.control_steps or self.clock.sealed:
            self.clock.reset()
        self._clock_reset_pending = False
        self.episode_id = str(episode_id)
        self._observations.clear()
        self._next_observation_id = 0
        self.ee_pos_cm = (0.0, 0.0, 15.0)
        self.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.ee_vel_cm_s = (0.0, 0.0, 0.0)
        self.grip_width_cm = 8.0
        self.contact_force_n = 0.0
        self.contact_force_vector_n = (0.0, 0.0, 0.0)
        self.grip_force_total_n = 0.0
        self.left_finger_contact_force_n = 0.0
        self.right_finger_contact_force_n = 0.0
        self.grasp_available = True
        self.grasped = False
        self.cube_pose_cm = (0.0, 0.0, 2.0)
        self.cube_initial_pose_cm = self.cube_pose_cm
        self.cube_b_pose_cm = (8.0, 0.0, 2.0)
        self.cubeA_pose_cm = self.cube_pose_cm
        self.cubeB_pose_cm = self.cube_b_pose_cm
        self.eccentric_initial_alignment_cm = 0.0
        self.grasp_alignment_offset_cm = 0.0
        self.seating_shift_total_cm = 0.0
        self._pending_seating_shift_cm = None
        self._slip_mode = None
        self._slip_force_fraction = 1.0
        self._slip_duration_ms = 0.0
        self._slip_started_ms = None
        self._stable_grip_forces = (0.0, 0.0)
        self._roll_pitch_disturbance = None
        self.level_correction_count = 0
        self.control_history.clear()
        self.width_contraction_rate_cm_s = 0.0
        if self.task == "StackCube-v1":
            self.cube_b_pose_cm = (8.0, 0.0, 2.0)
            self.cubeB_pose_cm = self.cube_b_pose_cm
        observation = self.capture_observation()
        return {"episodeId": self.episode_id, "observation": observation, "clock": self.clock.snapshot()}

    def set_tcp_pose(self, position_cm: tuple[float, float, float], yaw_deg: float | None = None) -> None:
        self.ee_pos_cm = tuple(float(value) for value in position_cm)
        if yaw_deg is not None:
            self.ee_rpy_deg = (self.ee_rpy_deg[0], self.ee_rpy_deg[1], float(yaw_deg))

    def set_cube_pose(self, position_cm: tuple[float, float, float]) -> None:
        self.cube_pose_cm = tuple(float(value) for value in position_cm)
        self.cubeA_pose_cm = self.cube_pose_cm

    def _camera_matrix(self) -> Matrix4:
        yaw = math.radians(self.ee_rpy_deg[2])
        cosine, sine = math.cos(yaw), math.sin(yaw)
        # Wrist camera forward points down; image right/down rotate with the wrist.
        r00, r01, r02 = cosine, sine, 0.0
        r10, r11, r12 = sine, -cosine, 0.0
        r20, r21, r22 = 0.0, 0.0, -1.0
        x, y, z = self.ee_pos_cm
        return (
            (r00, r01, r02, x),
            (r10, r11, r12, y),
            (r20, r21, r22, z),
            (0.0, 0.0, 0.0, 1.0),
        )

    @staticmethod
    def _inverse_rotation(matrix: Matrix4) -> tuple[tuple[float, float, float], ...]:
        # Camera rotation is orthonormal, so its inverse is its transpose.
        return tuple(tuple(matrix[column][row] for column in range(3)) for row in range(3))

    def _make_calibration_for_matrix(self, matrix: Matrix4, version: str, image_size: int = NORMAL_IMAGE_SIZE) -> CameraCalibration:
        scale = float(image_size) / float(NORMAL_IMAGE_SIZE)
        center = (128.0 * scale, 128.0 * scale)
        calibration = CameraCalibration(
            fx=200.0 * scale,
            fy=200.0 * scale,
            cx=center[0],
            cy=center[1],
            width=int(image_size),
            height=int(image_size),
            T_base_cam=matrix,
            calibration_version=version,
        )
        origin = tuple(matrix[index][3] for index in range(3))
        half = self.cube_size_cm / 2.0
        boxes = [
            (
                tuple(self.cube_pose_cm[index] - half for index in range(3)),
                tuple(self.cube_pose_cm[index] + half for index in range(3)),
            )
        ]
        if self.cube_b_pose_cm is not None:
            boxes.append(
                (
                    tuple(self.cube_b_pose_cm[index] - half for index in range(3)),
                    tuple(self.cube_b_pose_cm[index] + half for index in range(3)),
                )
            )

        def sample_depth(u: float, v: float) -> float | None:
            if not (0 <= u < calibration.width and 0 <= v < calibration.height):
                return None
            x_cam = (u - calibration.cx) / calibration.fx
            y_cam = (v - calibration.cy) / calibration.fy
            direction = tuple(
                sum(matrix[row][column] * (x_cam, y_cam, 1.0)[column] for column in range(3))
                for row in range(3)
            )
            best_t = float("inf")
            for box_min, box_max in boxes:
                near, far = 0.0, float("inf")
                for axis in range(3):
                    if abs(direction[axis]) < 1e-9:
                        if origin[axis] < box_min[axis] or origin[axis] > box_max[axis]:
                            near = float("inf")
                            break
                        continue
                    first = (box_min[axis] - origin[axis]) / direction[axis]
                    second = (box_max[axis] - origin[axis]) / direction[axis]
                    near = max(near, min(first, second))
                    far = min(far, max(first, second))
                if math.isfinite(near) and far >= near and far > 0:
                    t_hit = max(0.0, near)
                    if t_hit < best_t:
                        best_t = t_hit
            if math.isfinite(best_t):
                return best_t
            if abs(direction[2]) < 1e-9:
                return None
            table_depth = (self.z_table_cm - origin[2]) / direction[2]
            if table_depth > 0:
                return table_depth
            return None

        calibration.depth_sampler = sample_depth
        return calibration

    def _make_calibration(self, image_size: int = NORMAL_IMAGE_SIZE) -> CameraCalibration:
        return self._make_calibration_for_matrix(self._camera_matrix(), f"mock-wrist-{image_size}-v1", image_size=image_size)

    def _make_base_calibration(self, image_size: int = NORMAL_IMAGE_SIZE) -> CameraCalibration:
        # Fixed oblique 3rd-person camera at (40, 0, 40) cm looking down at (0, 0, 0) cm.
        # Camera +Z = forward toward origin = (-s, 0, -s); +X = right = (0, 1, 0); +Y = down = (s, 0, -s)
        # Wait: check det(R) = +1: x_cam=(0,1,0), y_cam=(s,0,-s), z_cam=(-s,0,-s) => x cross y = (-s,0,-s) = z!
        s = math.sqrt(0.5)
        base_matrix: Matrix4 = (
            (0.0, s, -s, 40.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -s, -s, 40.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        return self._make_calibration_for_matrix(base_matrix, f"mock-base-{image_size}-v1", image_size=image_size)

    def read_joint_state(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        q7 = (
            self.ee_pos_cm[0] * 0.02,
            self.ee_pos_cm[1] * 0.02,
            self.ee_pos_cm[2] * 0.02,
            -1.5,
            0.0,
            1.5,
            math.radians(self.ee_rpy_deg[2]),
        )
        qv7 = (self.ee_vel_cm_s[0] * 0.02, self.ee_vel_cm_s[1] * 0.02, self.ee_vel_cm_s[2] * 0.02, 0.0, 0.0, 0.0, 0.0)
        return (q7, qv7)

    @staticmethod
    def _default_mock_margins(
        pos_cm: tuple[float, float, float],
        rpy_deg: tuple[float, float, float],
    ) -> list[tuple[float, float]]:
        """Deterministic mock 7-DoF margins (lower, upper) in degrees for offline kinematic preview."""
        radial_cm = math.hypot(pos_cm[0], pos_cm[1], pos_cm[2] - 15.0)
        reach_margin = max(0.0, 65.0 - radial_cm)
        pitch = ((float(rpy_deg[1]) + 180.0) % 360.0) - 180.0
        yaw = ((float(rpy_deg[2]) + 180.0) % 360.0) - 180.0
        return [
            (90.0, 90.0),
            (reach_margin, reach_margin),
            (90.0, 90.0),
            (reach_margin, reach_margin),
            (90.0, 90.0),
            (120.0 + pitch, 120.0 - pitch),
            (165.0 + yaw, 165.0 - yaw),
        ]

    def begin_kinematic_preview(self) -> dict[str, Any]:
        pos = tuple(float(v) for v in self.ee_pos_cm[:3])
        rpy = tuple(float(v) for v in self.ee_rpy_deg[:3])
        existing = getattr(self, "joint_margins_deg", None)
        if existing:
            margins = list(existing)
        elif callable(self._preview_ik_fn):
            seeded = self._preview_ik_fn(None, pos, rpy, pos, rpy)
            if isinstance(seeded, tuple) and len(seeded) == 2 and isinstance(seeded[0], dict):
                margins = list(seeded[1])
            elif seeded is not None:
                margins = list(seeded)
            else:
                margins = self._default_mock_margins(pos, rpy)
        else:
            margins = self._default_mock_margins(pos, rpy)
        return {
            "pos_cm": pos,
            "rpy_deg": rpy,
            "margins": margins,
        }

    def step_kinematic_preview(
        self,
        state: dict[str, Any],
        cur_pos_cm: tuple[float, float, float],
        cur_rpy_deg: tuple[float, float, float],
        next_pos_cm: tuple[float, float, float],
        next_rpy_deg: tuple[float, float, float],
    ) -> tuple[dict[str, Any], list[tuple[float, float]]] | None:
        if callable(self._preview_ik_fn):
            result = self._preview_ik_fn(state, cur_pos_cm, cur_rpy_deg, next_pos_cm, next_rpy_deg)
            if result is None:
                return None
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict):
                return result
            return ({"pos_cm": next_pos_cm, "rpy_deg": next_rpy_deg, "margins": result}, result)
        next_margins = self._default_mock_margins(next_pos_cm, next_rpy_deg)
        return ({"pos_cm": next_pos_cm, "rpy_deg": next_rpy_deg, "margins": next_margins}, next_margins)

    def capture_observation(self, image_size: int = NORMAL_IMAGE_SIZE) -> dict[str, Any]:
        self._next_observation_id += 1
        calibration = self._make_calibration(image_size=image_size)
        base_calibration = self._make_base_calibration(image_size=image_size)
        center_depth = calibration.depth_at(calibration.cx, calibration.cy)
        grid = []
        for row in (-1, 0, 1):
            for column in (-1, 0, 1):
                value = calibration.depth_at(calibration.cx + column * 4, calibration.cy + row * 4)
                grid.append(None if value is None else round(value, 3))
        outer_valid = [grid[i] for i in (0, 1, 2, 3, 5, 6, 7, 8) if grid[i] is not None]
        obj_relief = round(float(statistics.median(outer_valid)) - center_depth, 3) if center_depth is not None and outer_valid else None
        contact_info = estimate_contact(
            self.contact_force_n,
            [0.0, 0.0, self.contact_force_n],
            default_surface="table",
        )
        sensor = {
            "eePosCm": [round(value, 4) for value in self.ee_pos_cm],
            "eeRpyDeg": [round(value, 3) for value in self.ee_rpy_deg],
            "eeVelCmS": [round(value, 3) for value in self.ee_vel_cm_s],
            "depthGridCm": grid,
            "centerDepthCm": None if center_depth is None else round(center_depth, 3),
            "objReliefCm": obj_relief,
            "holdState": "HOLDING" if self._estimated_grasped() else "OPEN",
            "holdStateSource": "estimated",
            "holdProfile": "normal" if self._estimated_grasped() else "off",
            "gripWidthCm": round(self.grip_width_cm, 3),
            "contactState": contact_info["contactState"],
            "contactForceN": contact_info["contactForceN"],
            "contactDir": contact_info["contactDir"],
            "contactSurface": contact_info["contactSurface"],
            "minJointMarginDeg": self.min_joint_margin_deg,
        }
        observation: dict[str, Any] = {
            "episodeId": self.episode_id,
            "observationId": self._next_observation_id,
            "captureMonoMs": self.clock.capture_mono_ms(),
            "physicsStep": self.clock.physics_steps,
            "calibration": calibration,
            "calibrations": {"wrist": calibration, "base": base_calibration},
            "imageSize": int(image_size),
            "sensor": sensor,
            "rawSummary": {
                "contactForceN": self.contact_force_n,
                "contactForceVectorN": [0.0, 0.0, self.contact_force_n],
                "gripForceN": self.grip_force_total_n,
                "gripWidthCm": self.grip_width_cm,
                "source": "mock_sensor",
            },
        }
        if self.observation_mode == "vision":
            observation.pop("sensor")
            observation["rawSummary"] = {"source": "mock_camera"}
        if self.observation_mode == "oracle":
            observation["sensor"]["holdState"] = "HOLDING" if self.grasped else "OPEN"
            observation["sensor"]["holdStateSource"] = "oracle"
            observation["sensor"]["holdProfile"] = "normal" if self.grasped else "off"
            observation["rawSummary"].update({"cubePoseCm": list(self.cube_pose_cm), "isGrasping": self.grasped})
        self._observations[self._next_observation_id] = observation
        if len(self._observations) > MAX_CACHED_OBSERVATIONS:
            oldest = next(iter(self._observations))
            self._observations.pop(oldest, None)
        return observation

    def get_observation(self, observation_id: int) -> dict[str, Any] | None:
        return self._observations.get(int(observation_id))

    def set_observation_mode(self, mode: str) -> None:
        if mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")
        self.observation_mode = mode

    def set_task(self, task: str) -> None:
        self.task = str(task)
        if self.task == "StackCube-v1":
            self.cube_b_pose_cm = (8.0, 0.0, 2.0)
            self.cubeB_pose_cm = self.cube_b_pose_cm

    @property
    def cube_a_pose_cm(self) -> tuple[float, float, float]:
        return self.cube_pose_cm

    @property
    def cubeA(self) -> dict[str, Any]:
        return {"name": "cubeA", "color": "red", "pickable": True, "poseCm": self.cube_pose_cm}

    @property
    def cubeB(self) -> dict[str, Any]:
        return {"name": "cubeB", "color": "green", "pickable": False, "poseCm": self.cube_b_pose_cm}

    @property
    def cube_b_position_cm(self) -> tuple[float, float, float]:
        return self.cube_b_pose_cm

    def set_force_calibration_verified(self, verified: bool) -> None:
        self.force_calibration_verified = bool(verified)

    def set_hold_force_cap_n(self, maximum_force_n: float) -> None:
        self.hold_force_cap_n = max(0.0, float(maximum_force_n))

    def set_squeeze_target_n(self, target_force_n: float) -> None:
        self.commanded_squeeze_target_n = min(self.hold_force_cap_n, max(0.0, float(target_force_n)))
        if not self.grasped:
            return
        total_force = self.left_finger_contact_force_n + self.right_finger_contact_force_n
        left_ratio = self.left_finger_contact_force_n / total_force if total_force > 0.0 else 0.5
        slip_fraction = self._slip_force_fraction if self._slip_started_ms is not None else 1.0
        self._set_finger_forces(
            self.commanded_squeeze_target_n * left_ratio * slip_fraction,
            self.commanded_squeeze_target_n * (1.0 - left_ratio) * slip_fraction,
        )

    def inject_eccentric_alignment(self, offset_cm: float) -> None:
        self.eccentric_initial_alignment_cm = float(offset_cm)
        self.grasp_alignment_offset_cm = float(offset_cm)
        self.seating_shift_total_cm = 0.0

    def inject_transient_slip(self, duration_ms: float = 100.0, force_fraction: float = 0.2) -> None:
        self._slip_mode = "transient"
        self._slip_duration_ms = max(0.0, float(duration_ms))
        self._slip_force_fraction = max(0.0, min(1.0, float(force_fraction)))
        self._slip_started_ms = None

    def inject_severe_slip(self, force_fraction: float = 0.1) -> None:
        self._slip_mode = "severe"
        self._slip_duration_ms = float("inf")
        self._slip_force_fraction = max(0.0, min(1.0, float(force_fraction)))
        self._slip_started_ms = None

    def inject_roll_pitch_drift(self, roll_deg: float = 8.0, pitch_deg: float = -5.0) -> None:
        self._roll_pitch_disturbance = (float(roll_deg), float(pitch_deg))

    def get_finger_contact_forces(self) -> tuple[float, float]:
        return self.left_finger_contact_force_n, self.right_finger_contact_force_n

    def _set_finger_forces(self, left_force_n: float, right_force_n: float) -> None:
        self.left_finger_contact_force_n = max(0.0, float(left_force_n))
        self.right_finger_contact_force_n = max(0.0, float(right_force_n))
        self.grip_force_total_n = self.left_finger_contact_force_n + self.right_finger_contact_force_n

    def _refresh_seating_forces(self, profile: str) -> None:
        bounds = HOLD_PROFILE_BOUNDS[profile]
        target_force = min(bounds["F_target"], self.hold_force_cap_n)
        if abs(self.grasp_alignment_offset_cm) <= 0.2:
            target = target_force / 2.0
            self._set_finger_forces(target, target)
        elif self.grasp_alignment_offset_cm > 0.0:
            self._set_finger_forces(min(self.hold_force_cap_n, max(0.8, target_force / 2.0)), 0.05)
        else:
            self._set_finger_forces(0.05, min(self.hold_force_cap_n, max(0.8, target_force / 2.0)))

    def apply_seating_micro_shift(self, shift_cm: float) -> bool:
        if not self.clock.step_control():
            return False
        shift = float(shift_cm)
        self.ee_pos_cm = (self.ee_pos_cm[0] + shift, self.ee_pos_cm[1], self.ee_pos_cm[2])
        self.grasp_alignment_offset_cm -= shift
        self.seating_shift_total_cm += abs(shift)
        self.ee_vel_cm_s = (shift * self.clock.control_hz, 0.0, 0.0)
        self.last_control_vector = {"jawAxisMicroShiftCm": shift, "gripper": "close", "writer": "reflex_engine"}
        self.control_history.append(dict(self.last_control_vector))
        self._refresh_seating_forces(self._active_hold_profile)
        return True

    def begin_seating_micro_shift(self, shift_cm: float) -> None:
        self._pending_seating_shift_cm = float(shift_cm)

    def cancel_seating_micro_shift(self) -> None:
        self._pending_seating_shift_cm = None

    def finish_seating_micro_shift(self, shift_cm: float) -> None:
        shift = float(shift_cm)
        self.grasp_alignment_offset_cm -= shift
        self.seating_shift_total_cm += abs(shift)
        self._refresh_seating_forces(self._active_hold_profile)
        self._pending_seating_shift_cm = None

    def step_control(self) -> bool:
        advanced = self.clock.step_control()
        if advanced:
            self._update_slip_state()
        return advanced

    def contact_force_at(self, z_cm: float) -> float:
        return 2.8 if z_cm <= self.z_table_cm + 0.5 else 0.0

    def move_tcp(self, target_cm: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        if not self.clock.step_control():
            return False
        old = self.ee_pos_cm
        target = tuple(float(value) for value in target_cm)
        control = dict(control or {})
        seating_shift = control.get("jawAxisMicroShiftCm")
        if seating_shift is not None:
            control["jawAxisMicroShiftCm"] = float(seating_shift)
        force_target = control.get("gripperForceTargetN")
        if force_target is not None:
            self.set_squeeze_target_n(float(force_target))
        if self._roll_pitch_disturbance is not None:
            roll_delta, pitch_delta = self._roll_pitch_disturbance
            self.ee_rpy_deg = (self.ee_rpy_deg[0] + roll_delta, self.ee_rpy_deg[1] + pitch_delta, self.ee_rpy_deg[2])
            self._roll_pitch_disturbance = None
        target_rpy = control.get("rpyDeg")
        if isinstance(target_rpy, (tuple, list)) and len(target_rpy) >= 3:
            current_roll_pitch = self.ee_rpy_deg[:2]
            if any(abs(current_roll_pitch[index] - float(target_rpy[index])) > 1e-9 for index in range(2)):
                self.level_correction_count += 1
            self.ee_rpy_deg = tuple(float(value) for value in target_rpy[:3])
        self.last_control_vector = control
        self.control_history.append(dict(control))
        self.ee_pos_cm = target
        self.ee_vel_cm_s = tuple((target[index] - old[index]) * self.clock.control_hz for index in range(3))
        self.contact_force_n = 0.0 if self.grasped else self.contact_force_at(target[2])
        if self.grasped and seating_shift is None:
            self.cube_pose_cm = (self.cube_pose_cm[0] + target[0] - old[0], self.cube_pose_cm[1] + target[1] - old[1], self.cube_pose_cm[2] + target[2] - old[2])
            self.cubeA_pose_cm = self.cube_pose_cm
            if any(abs(target[index] - old[index]) > 1e-9 for index in range(3)):
                self._start_slip_if_pending()
            self._update_slip_state()
        return True

    def rotate_tcp(self, yaw_delta_deg: float, control: dict[str, Any] | None = None) -> bool:
        if not self.clock.step_control():
            return False
        next_rpy = (self.ee_rpy_deg[0], self.ee_rpy_deg[1], self.ee_rpy_deg[2] + float(yaw_delta_deg))
        if control is not None and isinstance(control.get("rpyDeg"), (tuple, list)):
            target = control["rpyDeg"]
            next_rpy = (float(target[0]), float(target[1]), next_rpy[2])
        self.ee_rpy_deg = next_rpy
        self.last_control_vector = control
        self.control_history.append(dict(control or {}))
        return True

    def orient_tcp(self, rpy_deg: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        if not self.clock.step_control():
            return False
        self.ee_rpy_deg = tuple(float(value) for value in rpy_deg)
        self.last_control_vector = control
        self.control_history.append(dict(control or {}))
        return True

    def hold_object(self, profile: str) -> tuple[float, bool]:
        if self.clock.sealed:
            return self.grip_width_cm, self.grasped
        horizontal = math.hypot(self.ee_pos_cm[0] - self.cube_pose_cm[0], self.ee_pos_cm[1] - self.cube_pose_cm[1])
        vertical = abs(self.ee_pos_cm[2] - self.cube_pose_cm[2])
        contact = self.grasp_available and horizontal <= 3.0 and vertical <= 6.0
        self._active_hold_profile = profile
        self.commanded_squeeze_target_n = min(HOLD_PROFILE_BOUNDS[profile]["F_target"], self.hold_force_cap_n)
        self.grasp_alignment_offset_cm = self.eccentric_initial_alignment_cm
        self.grasped = bool(contact)
        self.grip_width_cm = self.cube_size_cm if contact else 0.2
        self._refresh_seating_forces(profile) if contact else self._set_finger_forces(0.0, 0.0)
        self.contact_force_n = 0.0 if contact else self.contact_force_at(self.ee_pos_cm[2])
        return self.grip_width_cm, contact

    def release_object(self) -> None:
        if self.clock.sealed:
            return
        self.grasped = False
        self.grip_width_cm = 8.0
        self._set_finger_forces(0.0, 0.0)
        self._slip_mode = None
        self._slip_started_ms = None

    def set_gripper(self, open_fraction: float) -> None:
        if self.clock.sealed:
            return
        self.grip_width_cm = 8.0 * float(open_fraction)

    def _estimated_grasped(self) -> bool:
        return GRASP_MIN_WIDTH_CM <= self.grip_width_cm <= GRASP_MAX_WIDTH_CM and self.grip_force_total_n >= GRIP_SIGNAL_FLOOR_N

    def idle_control_step(self, control: dict[str, Any]) -> bool:
        if self.clock.sealed:
            return False
        self.last_control_vector = control
        self.control_history.append(dict(control))
        force_target = control.get("gripperForceTargetN")
        if force_target is not None:
            self.set_squeeze_target_n(float(force_target))
        self.contact_force_n = 0.0 if self.grasped else self.contact_force_at(self.ee_pos_cm[2])
        self.ee_vel_cm_s = (0.0, 0.0, 0.0)
        self._update_slip_state()
        return True

    def _start_slip_if_pending(self) -> None:
        if self._slip_mode is None or self._slip_started_ms is not None or not self.grasped:
            return
        self._slip_started_ms = self.clock.simulation_time_ms
        self._stable_grip_forces = self.get_finger_contact_forces()

    def _update_slip_state(self) -> None:
        if self._slip_mode is None or self._slip_started_ms is None or not self.grasped:
            return
        elapsed = self.clock.simulation_time_ms - self._slip_started_ms
        if self._slip_mode == "transient" and elapsed >= self._slip_duration_ms:
            self._set_finger_forces(*self._stable_grip_forces)
            self._slip_mode = None
            self._slip_started_ms = None
            return
        self._set_finger_forces(
            self.commanded_squeeze_target_n
            * (self._stable_grip_forces[0] / sum(self._stable_grip_forces) if sum(self._stable_grip_forces) > 0.0 else 0.5)
            * self._slip_force_fraction,
            self.commanded_squeeze_target_n
            * (self._stable_grip_forces[1] / sum(self._stable_grip_forces) if sum(self._stable_grip_forces) > 0.0 else 0.5)
            * self._slip_force_fraction,
        )

    def inject_perturbation(self, kind: str, **parameters: Any) -> None:
        methods = {
            "eccentric_alignment": self.inject_eccentric_alignment,
            "transient_slip": self.inject_transient_slip,
            "severe_slip": self.inject_severe_slip,
            "roll_pitch_drift": self.inject_roll_pitch_drift,
        }
        if kind == "force_calibration_failure":
            self.set_force_calibration_verified(False)
            return
        method = methods.get(str(kind))
        if method is None:
            raise ValueError("unsupported_perturbation")
        method(**parameters)

    def evaluate(self) -> dict[str, Any]:
        if self.task == "StackCube-v1":
            xy_error = math.hypot(self.cube_pose_cm[0] - self.cube_b_pose_cm[0], self.cube_pose_cm[1] - self.cube_b_pose_cm[1])
            cube_bottom = self.cube_pose_cm[2] - self.cube_size_cm / 2.0
            base_top = self.cube_b_pose_cm[2] + self.cube_size_cm / 2.0
            score = bool(not self.grasped and self.grip_width_cm >= 7.5 and xy_error <= 1.0 and abs(cube_bottom - base_top) <= 0.5)
            result = {
                "success": score,
                "cubeAPoseCm": list(self.cube_pose_cm),
                "cubeBPoseCm": list(self.cube_b_pose_cm),
                "gripperOpen": not self.grasped and self.grip_width_cm >= 7.5,
                "terminationReason": self.clock.termination_reason,
            }
            self.clock.evaluate(result)
            return result
        score = bool(self.cube_pose_cm[2] >= self.cube_initial_pose_cm[2] + 2.0)
        result = {"success": score, "cubePoseCm": list(self.cube_pose_cm), "terminationReason": self.clock.termination_reason}
        self.clock.evaluate(result)
        return result

    def calibration_trace(self) -> list[dict[str, float]]:
        """Return deterministic force samples at the configured control period."""
        return [
            {"samplePeriodMs": 1000.0 / self.clock.control_hz, "contactForceN": self.contact_force_at(z)}
            for z in (2.0, 0.5, 0.0)
        ]


class ManiSkillBackend:
    """Thin adapter for a ManiSkill3 environment installed on the PC host."""

    backend_name: str = "maniskill"

    def __init__(self, task: str = "PickCube-v1", observation_mode: str = "sensors", **env_options: Any) -> None:
        try:
            import gymnasium as gym
            import mani_skill  # noqa: F401
        except ImportError as error:
            raise RuntimeError("ManiSkillBackend requires gymnasium and mani_skill in the PC environment") from error
        self.task = task
        self._env_options = dict(env_options)
        self._env_options.setdefault("sensor_configs", {"width": EXPLORE_IMAGE_SIZE, "height": EXPLORE_IMAGE_SIZE})
        self._env_options.setdefault("max_episode_steps", 200)
        self._gym = gym
        self.env = gym.make(task, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **self._env_options)
        self.clock = self._make_clock_from_env(self.env)
        self.observation_mode = observation_mode
        self._episode_id = ""
        self._observations: dict[int, dict[str, Any]] = {}
        self._next_observation_id = 0
        self._last_obs: Any = None
        self._last_info: Any = None
        self.ee_pos_cm = (0.0, 0.0, 15.0)
        self.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.ee_vel_cm_s = (0.0, 0.0, 0.0)
        self.grip_width_cm = 8.0
        self.contact_force_n: float | None = None
        self.contact_force_vector_n: tuple[float, float, float] | None = None
        self.left_finger_contact_force_n: float | None = None
        self.right_finger_contact_force_n: float | None = None
        self.min_joint_margin_deg: float | None = None
        self.grasped = False
        self.z_table_cm = 0.0
        self._has_reset = False
        self.force_calibration_verified = False
        self._hold_finger_residual_local_n: tuple[float, float, float] | None = None
        self._last_opposing_squeeze = False
        self.hold_force_cap_n = 14.0
        self.commanded_squeeze_target_n = 0.0
        self.width_contraction_rate_cm_s = 0.0
        if observation_mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")

    @staticmethod
    def _make_clock_from_env(env: Any) -> SimulationClock:
        unwrapped = getattr(env, "unwrapped", env)
        control_hz = getattr(unwrapped, "control_freq", None)
        physics_hz = getattr(unwrapped, "sim_freq", None)
        max_steps = getattr(env, "_max_episode_steps", None)
        if max_steps is None:
            spec = getattr(env, "spec", None)
            max_steps = getattr(spec, "max_episode_steps", None)
        resolved_control_hz = float(control_hz) if isinstance(control_hz, (int, float)) and control_hz > 0 else 20.0
        resolved_physics_hz = float(physics_hz) if isinstance(physics_hz, (int, float)) and physics_hz > 0 else 100.0
        substeps = max(1, int(round(resolved_physics_hz / resolved_control_hz)))
        return SimulationClock(
            control_hz=resolved_control_hz,
            physics_hz=resolved_physics_hz,
            substeps_per_control=substeps,
            max_control_steps=int(max_steps) if isinstance(max_steps, (int, float)) and max_steps > 0 else 50,
        )

    @staticmethod
    def _compute_depth_grid_and_relief(
        depth_list: Any,
        depth_dtype: str = "",
    ) -> tuple[list[float | None], float | None, float | None]:
        if not isinstance(depth_list, list) or not depth_list or not isinstance(depth_list[0], list):
            return [None] * 9, None, None
        height = len(depth_list)
        width = len(depth_list[0])
        if height <= 0 or width <= 0:
            return [None] * 9, None, None
        grid: list[float | None] = []
        for tile_row in range(3):
            r0 = (tile_row * height) // 3
            r1 = max(r0 + 1, ((tile_row + 1) * height) // 3)
            for tile_col in range(3):
                c0 = (tile_col * width) // 3
                c1 = max(c0 + 1, ((tile_col + 1) * width) // 3)
                samples: list[float] = []
                for row in range(r0, min(r1, height)):
                    row_values = depth_list[row]
                    if not isinstance(row_values, list):
                        continue
                    for col in range(c0, min(c1, len(row_values))):
                        pixel = row_values[col]
                        if isinstance(pixel, list):
                            pixel = pixel[0] if pixel else None
                        if pixel is None:
                            continue
                        cm = depth_pixel_to_cm(pixel, depth_dtype)
                        if cm is not None and cm > 0.0:
                            samples.append(cm)
                grid.append(round(float(statistics.median(samples)), 3) if samples else None)
        center = grid[4]
        outer_valid = [grid[i] for i in (0, 1, 2, 3, 5, 6, 7, 8) if grid[i] is not None]
        relief = round(float(statistics.median(outer_valid)) - center, 3) if center is not None and outer_valid else None
        return grid, center, relief

    def set_task(self, task: str) -> None:
        task = str(task)
        if task == self.task:
            return
        self.env.close()
        self.task = task
        self.env = self._gym.make(task, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **self._env_options)
        self._has_reset = False

    def set_observation_mode(self, mode: str) -> None:
        if mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")
        self.observation_mode = mode

    def set_force_calibration_verified(self, verified: bool) -> None:
        self.force_calibration_verified = bool(verified)

    def set_hold_force_cap_n(self, maximum_force_n: float) -> None:
        self.hold_force_cap_n = max(0.0, float(maximum_force_n))

    def set_squeeze_target_n(self, target_force_n: float) -> None:
        self.commanded_squeeze_target_n = min(self.hold_force_cap_n, max(0.0, float(target_force_n)))

    def get_finger_contact_forces(self) -> tuple[float | None, float | None]:
        return self.left_finger_contact_force_n, self.right_finger_contact_force_n

    def apply_seating_micro_shift(self, shift_cm: float) -> bool:
        if self.clock.sealed:
            return False
        moved = self._step_action((float(shift_cm), 0.0, 0.0), -1.0)
        self._refresh_robot_state()
        return moved

    @staticmethod
    def _plain(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: ManiSkillBackend._plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [ManiSkillBackend._plain(item) for item in value]
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            try:
                value = value.numpy()
            except (TypeError, RuntimeError):
                pass
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    @classmethod
    def _unbatch(cls, value: Any) -> Any:
        value = cls._plain(value)
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
            return value[0]
        return value

    @classmethod
    def _nested(cls, value: Any, *keys: str) -> Any:
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return value

    @staticmethod
    def _quaternion_to_rpy(quaternion: list[float]) -> tuple[float, float, float]:
        if len(quaternion) < 4:
            return (0.0, 0.0, 0.0)
        w, x, y, z = (float(value) for value in quaternion[:4])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sin_pitch)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return tuple(math.degrees(value) for value in (roll, pitch, yaw))

    @classmethod
    def _matrix4_from_extrinsic(cls, value: Any) -> Matrix4 | None:
        matrix = cls._unbatch(value)
        if not isinstance(matrix, list) or len(matrix) < 3 or any(not isinstance(row, list) or len(row) < 4 for row in matrix[:3]):
            return None
        rotation = [[float(matrix[row][column]) for column in range(3)] for row in range(3)]
        translation = [float(matrix[row][3]) for row in range(3)]
        inverse_rotation = [[rotation[column][row] for column in range(3)] for row in range(3)]
        inverse_translation = [-sum(inverse_rotation[row][column] * translation[column] for column in range(3)) * 100.0 for row in range(3)]
        return tuple(
            tuple(inverse_rotation[row][column] for column in range(3)) + (inverse_translation[row],)
            for row in range(3)
        ) + ((0.0, 0.0, 0.0, 1.0),)

    def _refresh_robot_state(self) -> None:
        self.contact_force_n = None
        self.contact_force_vector_n = None
        self.left_finger_contact_force_n = None
        self.right_finger_contact_force_n = None
        unwrapped_env = getattr(self.env, "unwrapped", self.env)
        agent = getattr(unwrapped_env, "agent", None)
        tcp = getattr(agent, "tcp", None)
        pose = getattr(tcp, "pose", None)
        position = self._unbatch(getattr(pose, "p", (0.0, 0.0, 0.15)))
        quaternion = self._unbatch(getattr(pose, "q", (1.0, 0.0, 0.0, 0.0)))
        if isinstance(position, (tuple, list)) and len(position) >= 3:
            try:
                self.ee_pos_cm = tuple(float(value) * 100.0 for value in position[:3])
            except (TypeError, ValueError, OverflowError):
                pass
        if isinstance(quaternion, (tuple, list)) and len(quaternion) >= 4:
            try:
                self.ee_rpy_deg = self._quaternion_to_rpy(list(quaternion))
            except (TypeError, ValueError, OverflowError):
                pass
        self.joint_margins_deg = None
        self.min_joint_margin_deg = None
        robot = getattr(agent, "robot", None)
        get_qpos = getattr(robot, "get_qpos", None)
        if callable(get_qpos):
            qpos = self._unbatch(get_qpos())
            if isinstance(qpos, (tuple, list)) and len(qpos) >= 2:
                try:
                    self.grip_width_cm = abs(float(qpos[-1]) + float(qpos[-2])) * 100.0
                except (TypeError, ValueError, OverflowError):
                    pass
                get_qlimits = getattr(robot, "get_qlimits", None)
                if callable(get_qlimits):
                    limits = self._unbatch(get_qlimits())
                    # Panda qpos ends in two prismatic finger joints, excluded from angular margins.
                    count = len(qpos) - 2
                    if count and isinstance(limits, list) and len(limits) >= count:
                        self.arm_limits = limits[:count]
                        self.joint_margins_deg = margins_deg(qpos[:count], self.arm_limits)
                        self.min_joint_margin_deg = min(map(min, self.joint_margins_deg))
        extra = (self._last_obs or {}).get("extra", {}) if isinstance(self._last_obs, dict) else {}
        force = extra.get("contact_force_n") if isinstance(extra, dict) else None
        robot_links = getattr(robot, "links_map", None)
        get_link_forces = getattr(robot, "get_net_contact_forces", None)
        force_vector = extra.get("contact_force_vector_n") if isinstance(extra, dict) else None
        if callable(get_link_forces) and isinstance(robot_links, dict):
            link_names = list(robot_links)
            if link_names:
                try:
                    raw_forces = self._plain(get_link_forces(link_names))
                    while isinstance(raw_forces, list) and len(raw_forces) == 1 and isinstance(raw_forces[0], list):
                        raw_forces = raw_forces[0]
                    force_vectors: list[tuple[float, float, float]] = []
                    arm_force_vectors: list[tuple[float, float, float]] = []
                    left_finger_vec: tuple[float, float, float] | None = None
                    right_finger_vec: tuple[float, float, float] | None = None
                    hand_palm_vec: tuple[float, float, float] = (0.0, 0.0, 0.0)
                    if isinstance(raw_forces, list):
                        for index, force_entry in enumerate(raw_forces[:len(link_names)]):
                            while (
                                isinstance(force_entry, list)
                                and len(force_entry) == 1
                                and isinstance(force_entry[0], list)
                            ):
                                force_entry = force_entry[0]
                            if not isinstance(force_entry, list) or len(force_entry) < 3:
                                continue
                            try:
                                vector = tuple(float(value) for value in force_entry[:3])
                            except (TypeError, ValueError):
                                continue
                            force_vectors.append(vector)
                            magnitude = math.sqrt(sum(value * value for value in vector))
                            link_name = str(link_names[index]).lower()
                            if "finger" in link_name and "left" in link_name:
                                self.left_finger_contact_force_n = magnitude
                                left_finger_vec = vector
                            elif "finger" in link_name and "right" in link_name:
                                self.right_finger_contact_force_n = magnitude
                                right_finger_vec = vector
                            elif "hand" in link_name:
                                # Gripper palm directly contacts the held object's top face during
                                # deep grasps; combine with fingers when holding, but keep in
                                # force_vectors when open.
                                hand_palm_vec = tuple(hand_palm_vec[i] + vector[i] for i in range(3))
                            elif "finger" not in link_name:
                                arm_force_vectors.append(vector)
                    opposing_squeeze = False
                    if (
                        left_finger_vec is not None
                        and right_finger_vec is not None
                        and self.left_finger_contact_force_n is not None
                        and self.right_finger_contact_force_n is not None
                        and self.left_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
                        and self.right_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
                    ):
                        dot = sum(left_finger_vec[i] * right_finger_vec[i] for i in range(3))
                        denom = self.left_finger_contact_force_n * self.right_finger_contact_force_n
                        # Opposing jaw squeeze has negative/orthogonal dot product; common-mode table impact is parallel (cos > 0.5).
                        opposing_squeeze = (dot / denom) <= OPPOSING_SQUEEZE_COS_MAX if denom > 1e-9 else False
                    self._last_opposing_squeeze = opposing_squeeze
                    holding_now = bool(self.grasped or opposing_squeeze)
                    # Preferred exact Newton's 3rd Law wrist F/T computation via scene.get_contacts():
                    # Sum external contact forces acting on {robot links + physically gripped body} from
                    # outside bodies. By Newton's 3rd Law, internal gripper<->held-object squeeze forces
                    # cancel identically to 0N (eliminating PhysX PGS solver residuals of 5-21N in free air),
                    # while any external contact on the robot or held object is reported accurately.
                    scene_ext_vec: tuple[float, float, float] | None = None
                    unwrapped = getattr(self.env, "unwrapped", self.env)
                    scene = getattr(unwrapped, "scene", None)
                    get_scene_contacts = getattr(scene, "get_contacts", None)
                    if callable(get_scene_contacts):
                        try:
                            robot_body_names: set[str] = set()
                            left_body_names: set[str] = set()
                            right_body_names: set[str] = set()
                            for lname, link_obj in robot_links.items():
                                low = str(lname).lower()
                                objs = getattr(link_obj, "_objs", None)
                                if objs:
                                    for obj in objs:
                                        bname = getattr(obj, "name", "")
                                        if bname:
                                            robot_body_names.add(bname)
                                            if "finger" in low and "left" in low:
                                                left_body_names.add(bname)
                                            elif "finger" in low and "right" in low:
                                                right_body_names.add(bname)
                                else:
                                    bname = getattr(link_obj, "name", "") or str(lname)
                                    robot_body_names.add(bname)
                                    if "finger" in low and "left" in low:
                                        left_body_names.add(bname)
                                    elif "finger" in low and "right" in low:
                                        right_body_names.add(bname)
                            if robot_body_names:
                                physics_dt = 1.0 / max(1.0, float(self.clock.physics_hz))
                                contacts = get_scene_contacts()
                                left_touched: set[str] = set()
                                right_touched: set[str] = set()
                                if holding_now:
                                    for contact in contacts:
                                        bodies = getattr(contact, "bodies", None)
                                        if not bodies or len(bodies) < 2:
                                            continue
                                        n0 = getattr(bodies[0], "name", "")
                                        n1 = getattr(bodies[1], "name", "")
                                        pts = getattr(contact, "points", ())
                                        imp_mag = sum(
                                            math.sqrt(sum(float(v) * float(v) for v in pt.impulse[:3]))
                                            for pt in pts
                                        )
                                        if imp_mag <= 1e-6:
                                            continue
                                        if n0 in left_body_names and n1 not in robot_body_names:
                                            left_touched.add(n1)
                                        elif n1 in left_body_names and n0 not in robot_body_names:
                                            left_touched.add(n0)
                                        if n0 in right_body_names and n1 not in robot_body_names:
                                            right_touched.add(n1)
                                        elif n1 in right_body_names and n0 not in robot_body_names:
                                            right_touched.add(n0)
                                held_bodies = (left_touched & right_touched) if holding_now else set()
                                assembly = robot_body_names | held_bodies
                                ext = [0.0, 0.0, 0.0]
                                for contact in contacts:
                                    bodies = getattr(contact, "bodies", None)
                                    if not bodies or len(bodies) < 2:
                                        continue
                                    n0 = getattr(bodies[0], "name", "")
                                    n1 = getattr(bodies[1], "name", "")
                                    in0 = n0 in assembly
                                    in1 = n1 in assembly
                                    if in0 == in1:
                                        continue
                                    sign = 1.0 if in0 else -1.0
                                    for pt in getattr(contact, "points", ()):
                                        for axis in range(3):
                                            ext[axis] += sign * float(pt.impulse[axis]) / physics_dt
                                scene_ext_vec = (ext[0], ext[1], ext[2])
                        except Exception:
                            scene_ext_vec = None

                    if scene_ext_vec is not None:
                        self._hold_finger_residual_local_n = None
                        self.contact_force_vector_n = scene_ext_vec
                        if force is None:
                            force = math.sqrt(sum(value * value for value in scene_ext_vec))
                    else:
                        if holding_now:
                            collision_vectors = list(arm_force_vectors)
                            if left_finger_vec is not None and right_finger_vec is not None:
                                net_external = tuple(
                                    left_finger_vec[i] + right_finger_vec[i] + hand_palm_vec[i]
                                    for i in range(3)
                                )
                                net_mag = math.sqrt(sum(value * value for value in net_external))
                                r_ee = self._rpy_to_matrix(self.ee_rpy_deg)
                                residual_local = getattr(self, "_hold_finger_residual_local_n", None)
                                res_mag = (
                                    math.sqrt(sum(v * v for v in residual_local))
                                    if residual_local is not None
                                    else float("inf")
                                )
                                if (residual_local is None and net_mag < HOLD_ASSEMBLY_TARE_MAX_N) or (
                                    residual_local is not None and net_mag < res_mag
                                ):
                                    residual_local = tuple(
                                        sum(r_ee[row][col] * net_external[row] for row in range(3))
                                        for col in range(3)
                                    )
                                    self._hold_finger_residual_local_n = residual_local
                                if residual_local is not None:
                                    residual_base = tuple(
                                        sum(r_ee[row][col] * residual_local[col] for col in range(3))
                                        for row in range(3)
                                    )
                                    delta_external = tuple(net_external[i] - residual_base[i] for i in range(3))
                                    collision_vectors.append(delta_external)
                                else:
                                    collision_vectors.append(net_external)
                        else:
                            self._hold_finger_residual_local_n = None
                            collision_vectors = force_vectors
                        if collision_vectors:
                            self.contact_force_vector_n = max(collision_vectors, key=lambda vector: math.sqrt(sum(value * value for value in vector)))
                            if force is None:
                                force = math.sqrt(sum(value * value for value in self.contact_force_vector_n))
                        elif holding_now and force is None:
                            self.contact_force_vector_n = (0.0, 0.0, 0.0)
                            force = 0.0
                except Exception:
                    self.left_finger_contact_force_n = None
                    self.right_finger_contact_force_n = None
        if force_vector is not None:
            try:
                plain_vector = self._unbatch(force_vector)
                self.contact_force_vector_n = tuple(float(value) for value in plain_vector[:3])
            except (TypeError, ValueError):
                self.contact_force_vector_n = None
        if force is not None:
            try:
                self.contact_force_n = float(self._unbatch(force))
            except (TypeError, ValueError):
                self.contact_force_n = None
        if self.observation_mode == "oracle":
            is_grasped = self._unbatch(extra.get("is_grasped")) if isinstance(extra, dict) else None
            self.grasped = bool(is_grasped) if is_grasped is not None else False
        else:
            self.grasped = self._estimated_grasped()

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]:
        if self._has_reset or self.clock.control_steps or self.clock.sealed:
            self.clock.reset()
        self._has_reset = True
        self._episode_id = str(episode_id)
        observation, info = self.env.reset(seed=seed)
        self._last_obs = observation
        self._last_info = info
        self._observations.clear()
        self._next_observation_id = 0
        self._hold_finger_residual_local_n = None
        self._last_opposing_squeeze = False
        self._refresh_robot_state()
        self.home_rpy_deg = tuple(float(v) for v in self.ee_rpy_deg)
        result: dict[str, Any] = {"episodeId": self._episode_id, "observation": self.capture_observation(), "clock": self.clock.snapshot()}
        extra = observation.get("extra", {}) if isinstance(observation, dict) else {}
        if isinstance(extra, dict) and "goal_pos" in extra:
            goal_pos = self._unbatch(extra.get("goal_pos"))
            if isinstance(goal_pos, (list, tuple)) and len(goal_pos) >= 3:
                try:
                    result["taskGoalCm"] = [round(float(value) * 100.0, 2) for value in goal_pos[:3]]
                except (TypeError, ValueError):
                    pass
        return result

    def read_joint_state(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        robot = getattr(getattr(getattr(self.env, "unwrapped", self.env), "agent", None), "robot", None)
        if robot is None:
            return None
        try:
            q_raw = self._plain(robot.get_qpos())
            while isinstance(q_raw, list) and len(q_raw) == 1 and isinstance(q_raw[0], list):
                q_raw = q_raw[0]
            qv_raw = self._plain(robot.get_qvel()) if hasattr(robot, "get_qvel") else [0.0] * 7
            while isinstance(qv_raw, list) and len(qv_raw) == 1 and isinstance(qv_raw[0], list):
                qv_raw = qv_raw[0]
            if isinstance(q_raw, list) and len(q_raw) >= 7:
                q7 = tuple(float(v) for v in q_raw[:7])
                qv7 = tuple(float(v) for v in qv_raw[:7]) if isinstance(qv_raw, list) and len(qv_raw) >= 7 else (0.0,) * 7
                return (q7, qv7)
        except Exception:
            pass
        return None

    def capture_observation(self, image_size: int = NORMAL_IMAGE_SIZE) -> dict[str, Any]:
        self._next_observation_id += 1
        self._refresh_robot_state()
        position_cm = list(self.ee_pos_cm)
        observation_data = self._last_obs if isinstance(self._last_obs, dict) else {}
        camera_params = observation_data.get("sensor_param", {})
        camera_data = observation_data.get("sensor_data", {})
        camera_names = list(camera_params) if isinstance(camera_params, dict) else []
        camera_data_names = list(camera_data) if isinstance(camera_data, dict) else []
        camera_candidates = [name for name in camera_names if name in camera_data_names] or camera_names

        def camera_priority(name: str) -> tuple[int, int]:
            normalized_name = name.lower()
            if normalized_name == "hand_camera":
                return (0, camera_names.index(name))
            if "hand" in normalized_name or "wrist" in normalized_name:
                return (1, camera_names.index(name))
            if normalized_name == "base_camera":
                return (2, camera_names.index(name))
            if "base" in normalized_name:
                return (3, camera_names.index(name))
            return (4, camera_names.index(name))

        camera_name = min(camera_candidates, key=camera_priority) if camera_candidates else None
        camera_calibration = None
        calibrations: dict[str, CameraCalibration] = {}
        selected_camera_data = None
        selected_depth_list: Any = None
        selected_depth_dtype = ""
        camera_views = {}
        camera_extrinsics: dict[str, Matrix4] = {}

        def _build_view_calibration(view_name: str, view_params: Any, view_data: Any) -> CameraCalibration | None:
            if not isinstance(view_params, dict) or not isinstance(view_data, dict):
                return None
            v_intr = self._unbatch(view_params.get("intrinsic_cv"))
            v_ext = self._matrix4_from_extrinsic(view_params.get("extrinsic_cv"))
            if not (isinstance(v_intr, list) and len(v_intr) >= 3 and v_ext is not None):
                return None
            v_depth_map = view_data.get("depth")
            if v_depth_map is None:
                return None
            v_depth_dtype = str(getattr(v_depth_map, "dtype", ""))
            # Zero-copy numpy view (0.01ms vs 221ms for .tolist() at 512x512!)
            v_depth_arr: Any = None
            try:
                import numpy as np
                raw_np = v_depth_map.detach().cpu().numpy() if hasattr(v_depth_map, "detach") else np.asarray(v_depth_map)
                while raw_np.ndim > 3 and raw_np.shape[0] == 1:
                    raw_np = raw_np[0]
                if raw_np.ndim == 3 and raw_np.shape[-1] == 1:
                    raw_np = raw_np[..., 0]
                if raw_np.ndim == 2:
                    v_depth_arr = raw_np
            except Exception:
                v_depth_arr = None

            if v_depth_arr is not None:
                v_height, v_width = int(v_depth_arr.shape[0]), int(v_depth_arr.shape[1])
            else:
                v_depth_list = self._unbatch(v_depth_map)
                v_height = len(v_depth_list) if isinstance(v_depth_list, list) else 0
                v_width = len(v_depth_list[0]) if v_height and isinstance(v_depth_list[0], list) else 0
                v_depth_arr = v_depth_list
            if not (v_height and v_width):
                return None
            v_fx, v_fy = float(v_intr[0][0]), float(v_intr[1][1])
            v_cx, v_cy = float(v_intr[0][2]), float(v_intr[1][2])
            v_sub_w, v_sub_h = int(image_size), int(image_size)
            v_sx = float(v_sub_w) / float(v_width)
            v_sy = float(v_sub_h) / float(v_height)

            def _view_depth_sampler(
                u: float,
                v: float,
                values: Any = v_depth_arr,
                h: int = v_height,
                w: int = v_width,
                sx: float = v_sx,
                sy: float = v_sy,
                dtype_str: str = v_depth_dtype,
            ) -> float | None:
                column, row = int(round(u / sx)), int(round(v / sy))
                if not (0 <= row < h and 0 <= column < w):
                    return None
                pixel = values[row, column] if hasattr(values, "shape") else values[row][column]
                if isinstance(pixel, list):
                    pixel = pixel[0] if pixel else None
                if pixel is None:
                    return None
                return depth_pixel_to_cm(float(pixel), dtype_str)

            return CameraCalibration(
                fx=v_fx,
                fy=v_fy,
                cx=v_cx,
                cy=v_cy,
                width=v_sub_w,
                height=v_sub_h,
                scale_x=v_sx,
                scale_y=v_sy,
                T_base_cam=v_ext,
                depth_sampler=_view_depth_sampler,
                calibration_version=f"{self.task}:{view_name}:{v_sub_w}",
            )

        for view_name, view_data in camera_data.items() if isinstance(camera_data, dict) else []:
            if isinstance(view_data, dict):
                allowed_fields = {"rgb"} if self.observation_mode == "vision" else {"rgb", "depth"}
                if self.observation_mode == "oracle":
                    allowed_fields.update(view_data)
                camera_views[view_name] = {key: value for key, value in view_data.items() if key in allowed_fields}
            view_params = camera_params.get(view_name, {}) if isinstance(camera_params, dict) else {}
            if isinstance(view_params, dict) and "extrinsic_cv" in view_params:
                view_ext = self._matrix4_from_extrinsic(view_params.get("extrinsic_cv"))
                if view_ext is not None:
                    camera_extrinsics[view_name] = view_ext
            if self.observation_mode != "vision":
                view_cal = _build_view_calibration(view_name, view_params, view_data)
                if view_cal is not None:
                    norm_v = view_name.lower()
                    if norm_v == "hand_camera" or ("hand" in norm_v or "wrist" in norm_v) and "wrist" not in calibrations:
                        calibrations["wrist"] = view_cal
                    elif norm_v == "base_camera" or ("base" in norm_v) and "base" not in calibrations:
                        calibrations["base"] = view_cal
        if camera_name is not None:
            params = camera_params.get(camera_name, {})
            data = camera_data.get(camera_name, {}) if isinstance(camera_data, dict) else {}
            if isinstance(data, dict):
                allowed_camera_fields = {"rgb", "depth"}
                if self.observation_mode == "oracle":
                    allowed_camera_fields.update(data)
                elif self.observation_mode == "vision":
                    allowed_camera_fields = {"rgb"}
                selected_camera_data = {key: value for key, value in data.items() if key in allowed_camera_fields}
            depth_map = data.get("depth") if isinstance(data, dict) else None
            selected_depth_dtype = str(getattr(depth_map, "dtype", ""))
            camera_calibration = calibrations.get("wrist")
            if camera_calibration is None and self.observation_mode != "vision":
                camera_calibration = _build_view_calibration(camera_name, params, data)
                if camera_calibration is not None:
                    calibrations["wrist"] = camera_calibration
            if camera_calibration is None:
                selected_depth_list = self._unbatch(depth_map)
        contact_info = estimate_contact(
            self.contact_force_n,
            self.contact_force_vector_n,
            default_surface="none",
        )
        sensor = {
            "eePosCm": position_cm,
            "eeRpyDeg": list(self.ee_rpy_deg),
            "eeVelCmS": list(self.ee_vel_cm_s),
            "depthGridCm": [None] * 9,
            "centerDepthCm": None,
            "objReliefCm": None,
            "tcpSurfaceZCm": None,
            "tcpClearanceCm": None,
            "localHeightmap": None,
            "holdState": "HOLDING" if self.grasped else "OPEN",
            "holdStateSource": "oracle" if self.observation_mode == "oracle" else "estimated",
            "holdProfile": "normal" if self.grasped else "off",
            "gripWidthCm": self.grip_width_cm,
            "contactState": contact_info["contactState"],
            "contactForceN": contact_info["contactForceN"],
            "contactDir": contact_info["contactDir"],
            "contactSurface": contact_info["contactSurface"],
            "minJointMarginDeg": self.min_joint_margin_deg,
        }
        if camera_calibration is not None and self.observation_mode != "vision":
            if not self.grasped and self.grip_width_cm >= CLOSED_GRIPPER_WIDTH_CM:
                surf_z, clearance = camera_calibration.measure_tcp_clearance(position_cm)
                sensor["tcpSurfaceZCm"] = surf_z
                sensor["tcpClearanceCm"] = clearance
            sensor["localHeightmap"] = camera_calibration.build_local_heightmap(position_cm)
        grid, center_depth, obj_relief = self._compute_depth_grid_and_relief(selected_depth_list, selected_depth_dtype)
        if any(value is not None for value in grid):
            sensor["depthGridCm"] = grid
            sensor["centerDepthCm"] = center_depth
            sensor["objReliefCm"] = obj_relief
        elif camera_calibration is not None:
            center_depth = camera_calibration.depth_at(camera_calibration.cx, camera_calibration.cy)
            sensor["centerDepthCm"] = center_depth
            fallback_grid = []
            for row in (-1, 0, 1):
                for column in (-1, 0, 1):
                    fallback_grid.append(camera_calibration.depth_at(camera_calibration.cx + column * max(1, camera_calibration.width // 64), camera_calibration.cy + row * max(1, camera_calibration.height // 64)))
            sensor["depthGridCm"] = fallback_grid
            outer_valid = [fallback_grid[i] for i in (0, 1, 2, 3, 5, 6, 7, 8) if fallback_grid[i] is not None]
            if center_depth is not None and outer_valid:
                sensor["objReliefCm"] = round(float(statistics.median(outer_valid)) - center_depth, 3)
        observation = {
            "episodeId": self._episode_id,
            "observationId": self._next_observation_id,
            "captureMonoMs": self.clock.capture_mono_ms(),
            "physicsStep": self.clock.physics_steps,
            "calibration": camera_calibration,
            "calibrations": calibrations,
            "imageSize": int(image_size),
            "sensor": sensor,
            "cameraName": camera_name,
            "cameraData": selected_camera_data,
            "cameraViews": camera_views,
            "cameraExtrinsics": camera_extrinsics,
            "rawSummary": {
                "source": "mani_skill_sensor",
                "contactForceN": self.contact_force_n,
                "contactForceVectorN": None if self.contact_force_vector_n is None else list(self.contact_force_vector_n),
                "contactForceAvailable": self.contact_force_n is not None,
            },
        }
        if self.observation_mode == "vision":
            observation.pop("sensor")
            observation["rawSummary"] = {"source": "mani_skill_camera", "cameraAvailable": camera_name is not None}
        if self.observation_mode == "oracle" and isinstance(observation_data.get("extra"), dict):
            observation["rawSummary"]["extra"] = self._plain(observation_data["extra"])
        self._observations[self._next_observation_id] = observation
        if len(self._observations) > MAX_CACHED_OBSERVATIONS:
            oldest = next(iter(self._observations))
            self._observations.pop(oldest, None)
        return observation

    def get_observation(self, observation_id: int) -> dict[str, Any] | None:
        return self._observations.get(int(observation_id))

    def evaluate(self) -> dict[str, Any]:
        target = getattr(self.env, "unwrapped", self.env)
        eval_fn = getattr(target, "evaluate", None)
        result = eval_fn() if callable(eval_fn) else self.env.evaluate()
        plain = self._plain(result)
        if isinstance(plain, dict):
            plain = {
                key: value[0] if isinstance(value, list) and len(value) == 1 else value
                for key, value in plain.items()
            }
        self.clock.evaluate(plain)
        return {"result": plain, "terminationReason": self.clock.termination_reason}

    def step_control(self) -> bool:
        if not self.clock.step_control():
            return False
        return self.idle_control_step({"gripper": "hold" if self.grasped else "open", "writer": "reflex_engine"})

    @staticmethod
    def _wrap_angle_deg(delta_deg: float) -> float:
        return ((float(delta_deg) + 180.0) % 360.0) - 180.0

    @staticmethod
    def _rpy_to_matrix(rpy_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
        roll, pitch, yaw = (math.radians(float(v)) for v in rpy_deg)
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        )

    @classmethod
    def _base_rot_delta_deg(
        cls,
        current_rpy_deg: tuple[float, float, float],
        target_rpy_deg: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Compute base-frame small-angle rotation delta (deg) from current to target orientation."""
        r_cur = cls._rpy_to_matrix(current_rpy_deg)
        r_tgt = cls._rpy_to_matrix(target_rpy_deg)
        # R_err = R_tgt @ R_cur^T
        r_err = tuple(
            tuple(sum(r_tgt[i][k] * r_cur[j][k] for k in range(3)) for j in range(3))
            for i in range(3)
        )
        trace = r_err[0][0] + r_err[1][1] + r_err[2][2]
        cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
        theta = math.acos(cos_theta)
        if theta < 1e-6:
            return (0.0, 0.0, 0.0)
        if theta < 1e-3:
            scale = 0.5
        else:
            sin_theta = math.sin(theta)
            if abs(sin_theta) < 1e-6:
                # At pi the skew part vanishes. R + I = 2 axis axis^T.
                pivot = max(range(3), key=lambda i: r_err[i][i])
                axis = [r_err[i][pivot] + int(i == pivot) for i in range(3)]
                skew = (r_err[2][1] - r_err[1][2], r_err[0][2] - r_err[2][0], r_err[1][0] - r_err[0][1])
                sign = -1 if sum(a * b for a, b in zip(axis, skew)) < 0 else 1
                return tuple(sign * math.degrees(theta) * a / math.hypot(*axis) for a in axis)
            scale = theta / (2.0 * sin_theta)
        wx = (r_err[2][1] - r_err[1][2]) * scale
        wy = (r_err[0][2] - r_err[2][0]) * scale
        wz = (r_err[1][0] - r_err[0][1]) * scale
        return (math.degrees(wx), math.degrees(wy), math.degrees(wz))

    def _make_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Any:
        # pd_ee_delta_pose with stiffness=1000/damping=100 at 20Hz tracks ~35-45% of a single-step delta;
        # apply a bounded proportional gain so each control step tracks the commanded waypoint cleanly,
        # while keeping gentle tactile-probe / low downward (-Z) motion compliant to avoid impact spikes.
        gentle = bool(getattr(self, "_gentle_touch_active", False))
        pos_gain = PD_GENTLE_TOUCH_GAIN if gentle else PD_POS_GAIN
        rot_gain = PD_ROT_GAIN
        pos = []
        for axis, value in enumerate(delta_cm):
            if gentle:
                if axis == 2:
                    # Keep full anti-gravity Z stiffness when holding altitude or lifting (+Z)
                    # so gentle horizontal/slow moves do not suffer steady-state gravity sag;
                    # soften only downward (-Z) descent to prevent tabletop impact spikes.
                    gain = PD_LOW_DESCENT_GAIN if float(value) < 0.0 else PD_POS_GAIN
                else:
                    gain = PD_GENTLE_TOUCH_GAIN
            elif axis == 2 and float(value) < 0.0 and self.ee_pos_cm[2] < PD_LOW_DESCENT_Z_CM:
                gain = PD_LOW_DESCENT_GAIN
            else:
                gain = pos_gain
            pos.append(max(-1.0, min(1.0, (float(value) / PD_ACTION_POS_SCALE_CM) * gain)))
        # ManiSkill PDEEPoseController root_aligned_body_rotation applies the inverse sign on delta_rot
        # relative to right-handed base-frame RPY; negate base-frame axis-angle delta so +yaw increases yaw.
        rotation = [
            max(-1.0, min(1.0, (-math.radians(self._wrap_angle_deg(value)) / PD_ACTION_ROT_SCALE_RAD) * rot_gain))
            for value in rpy_delta_deg
        ]
        values = pos + rotation + [max(-1.0, min(1.0, float(gripper)))]
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("numpy is required by the ManiSkill action adapter") from error
        return np.asarray(values, dtype=np.float32)

    requires_joint_prediction = True

    def predict_joint_margins(self, target, rpy):
        """Mirror ManiSkill 3.0.1 PDEEPosController.set_action without setting drives or stepping."""
        try:
            import torch
            env = getattr(self.env, "unwrapped", self.env)
            arm = env.agent.controller.controllers["arm"]
            delta = tuple(t - p for t, p in zip(target, self.ee_pos_cm))
            rotation = self._base_rot_delta_deg(self.ee_rpy_deg, rpy) if rpy is not None else (0., 0., 0.)
            raw = self._make_action(delta, 0., rotation)[:6]
            action = arm._preprocess_action(torch.as_tensor(raw, device=arm.device).reshape(1, -1))
            current = arm.ee_pose_at_base
            via_pose = arm.config.use_target or not arm.scene.gpu_sim_enabled
            origin = arm._target_pose if arm.config.use_target else current
            pose = arm.compute_target_pose(origin, action) if via_pose else action
            predicted = arm.kinematics.compute_ik(
                pose=pose, q0=arm.articulation.get_qpos().clone(),
                is_delta_pose=not via_pose and arm.config.use_delta,
                current_pose=current, solver_config=arm.config.delta_solver_config,
            )
            if predicted is None:
                return None
            return margins_deg(self._unbatch(predicted), self.arm_limits)
        except (ImportError, AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def begin_kinematic_preview(self) -> dict[str, Any]:
        """Capture an immutable virtual kinematic state for read-only multi-step IK preview."""
        try:
            env = getattr(self.env, "unwrapped", self.env)
            arm = env.agent.controller.controllers["arm"]
            if not self.joint_margins_deg or not getattr(self, "arm_limits", None):
                raise ValueError("joint_feedback_unavailable")
            return {
                "arm": arm,
                "pose": arm.ee_pose_at_base,
                "qpos": arm.articulation.get_qpos().clone(),
                "margins": list(self.joint_margins_deg),
            }
        except (AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def step_kinematic_preview(
        self,
        state: dict[str, Any],
        cur_pos_cm: tuple[float, float, float],
        cur_rpy_deg: tuple[float, float, float],
        next_pos_cm: tuple[float, float, float],
        next_rpy_deg: tuple[float, float, float],
    ) -> tuple[dict[str, Any], list[tuple[float, float]]] | None:
        """Advance a virtual kinematic state by one unamplified geometric substep via pure IK."""
        try:
            import torch

            arm = state["arm"]
            delta_cm = tuple(float(next_pos_cm[i]) - float(cur_pos_cm[i]) for i in range(3))
            rot_delta_deg = self._base_rot_delta_deg(cur_rpy_deg, next_rpy_deg)
            # Construct pure geometric delta action (gain = 1.0, no PD amplification) matching
            # PDEEPoseController's root_translation:root_aligned_body_rotation sign convention.
            raw_pos = [max(-1.0, min(1.0, float(v) / PD_ACTION_POS_SCALE_CM)) for v in delta_cm]
            raw_rot = [
                max(-1.0, min(1.0, -math.radians(self._wrap_angle_deg(v)) / PD_ACTION_ROT_SCALE_RAD))
                for v in rot_delta_deg
            ]
            action = arm._preprocess_action(
                torch.as_tensor(raw_pos + raw_rot, device=arm.device, dtype=torch.float32).reshape(1, -1)
            )
            next_pose = arm.compute_target_pose(state["pose"], action)
            predicted = arm.kinematics.compute_ik(
                pose=next_pose,
                q0=state["qpos"].clone(),
                is_delta_pose=False,
                current_pose=state["pose"],
                solver_config=arm.config.delta_solver_config,
            )
            if predicted is None:
                return None
            next_margins = margins_deg(self._unbatch(predicted), self.arm_limits)
            q_next = state["qpos"].clone()
            active_idx = getattr(arm, "active_joint_indices", None)
            if active_idx is not None:
                q_next[:, active_idx] = predicted
            else:
                q_next[:, : predicted.shape[-1]] = predicted
            return (
                {"arm": arm, "pose": next_pose, "qpos": q_next, "margins": next_margins},
                next_margins,
            )
        except (ImportError, AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def _step_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        gentle: bool = False,
    ) -> bool:
        if not self.clock.step_control():
            return False
        return self._env_step_action(delta_cm, gripper, rpy_delta_deg, gentle=gentle)

    def _env_step_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        gentle: bool = False,
    ) -> bool:
        old_position = self.ee_pos_cm
        prev_gentle = bool(getattr(self, "_gentle_touch_active", False))
        self._gentle_touch_active = bool(gentle)
        try:
            action = self._make_action(delta_cm, gripper, rpy_delta_deg)
        finally:
            self._gentle_touch_active = prev_gentle
        self._last_obs, _reward, terminated, truncated, self._last_info = self.env.step(action)
        self._refresh_robot_state()
        self.ee_vel_cm_s = tuple((self.ee_pos_cm[index] - old_position[index]) * self.clock.control_hz for index in range(3))
        if terminated or truncated:
            self.clock._seal("terminated" if terminated else "truncated")
        return True

    def idle_control_step(self, control: dict[str, Any]) -> bool:
        if self.clock.sealed:
            return False
        force_target = control.get("gripperForceTargetN")
        gripper = (
            -min(1.0, max(0.0, float(force_target)) / max(self.hold_force_cap_n, 1e-6))
            if force_target is not None
            else (-1.0 if (control.get("gripper") in {"hold", "hold_position"} or self.grasped) else 1.0)
        )
        advanced = self._env_step_action((0.0, 0.0, 0.0), gripper)
        return advanced

    def _motion_gripper(self, control: dict[str, Any]) -> float:
        force = control.get("gripperForceTargetN")
        if force is not None:
            return -min(1.0, max(0.0, float(force)) / max(self.hold_force_cap_n, 1e-6))
        return -1.0 if control.get("gripper") in {"hold", "hold_position"} or self.grasped else 1.0

    def move_tcp(self, target_cm: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        target = tuple(float(value) for value in target_cm)
        delta = tuple(target[index] - self.ee_pos_cm[index] for index in range(3))
        control = control or {}
        gripper = self._motion_gripper(control)
        target_rpy = control.get("rpyDeg")
        rpy_delta = (0.0, 0.0, 0.0)
        if isinstance(target_rpy, (tuple, list)) and len(target_rpy) >= 3:
            desired = (float(target_rpy[0]), float(target_rpy[1]), float(target_rpy[2]))
            rpy_delta = self._base_rot_delta_deg(self.ee_rpy_deg, desired)
        advanced = self._step_action(delta, gripper, rpy_delta, gentle=bool(control.get("gentleTouch", False)))
        return advanced

    def rotate_tcp(self, yaw_delta_deg: float, control: dict[str, Any] | None = None) -> bool:
        control = control or {}
        grip = self._motion_gripper(control)
        target_rpy = control.get("rpyDeg")
        if isinstance(target_rpy, (tuple, list)) and len(target_rpy) >= 2:
            desired_roll, desired_pitch = float(target_rpy[0]), float(target_rpy[1])
        else:
            desired_roll, desired_pitch = self.ee_rpy_deg[0], self.ee_rpy_deg[1]
        desired_yaw = self._wrap_angle_deg(self.ee_rpy_deg[2] + float(yaw_delta_deg))
        base_delta = self._base_rot_delta_deg(self.ee_rpy_deg, (desired_roll, desired_pitch, desired_yaw))
        return self._step_action((0.0, 0.0, 0.0), grip, base_delta)

    def orient_tcp(self, rpy_deg: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        control = control or {}
        grip = self._motion_gripper(control)
        desired = (float(rpy_deg[0]), float(rpy_deg[1]), float(rpy_deg[2]))
        base_delta = self._base_rot_delta_deg(self.ee_rpy_deg, desired)
        return self._step_action((0.0, 0.0, 0.0), grip, base_delta)

    def contact_force_at(self, z_cm: float) -> float:
        return 0.0 if self.contact_force_n is None else float(self.contact_force_n)

    def hold_object(self, profile: str) -> tuple[float, bool]:
        if self.clock.sealed:
            return self.grip_width_cm, self.grasped
        self._settle_gripper(opening=False)
        grasped = self._is_grasping()
        self.grasped = grasped
        self.grip_width_cm = self._read_grip_width_cm()
        if grasped:
            # Re-latch the gripper assembly tare on the settled post-close grasp
            # rather than keeping an early mid-closing transient from step 1.
            self._hold_finger_residual_local_n = None
            self._refresh_robot_state()
        return self.grip_width_cm, grasped

    def _is_grasping(self) -> bool:
        if self.observation_mode == "oracle":
            extra = (self._last_obs or {}).get("extra", {}) if isinstance(self._last_obs, dict) else {}
            value = self._unbatch(extra.get("is_grasped")) if isinstance(extra, dict) else False
            return bool(value)
        self._refresh_robot_state()
        return self._estimated_grasped()

    def _estimated_grasped(self) -> bool:
        return (
            math.isfinite(self.grip_width_cm)
            and GRASP_MIN_WIDTH_CM <= self.grip_width_cm <= GRASP_MAX_WIDTH_CM
            and self.left_finger_contact_force_n is not None
            and self.right_finger_contact_force_n is not None
            and self.left_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
            and self.right_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
            and bool(getattr(self, "_last_opposing_squeeze", False))
        )

    def _read_grip_width_cm(self) -> float:
        before = self.grip_width_cm
        self._refresh_robot_state()
        return self.grip_width_cm if math.isfinite(self.grip_width_cm) else before

    def _settle_gripper(self, *, opening):
        initial_width = self.grip_width_cm
        stable = 0
        for _ in range(GRIP_CONTROL_BUDGET):
            previous = self.grip_width_cm
            if not self._step_action((0.0, 0.0, 0.0), 1.0 if opening else -1.0):
                raise RuntimeError("budget_exhausted")
            width = self.grip_width_cm
            if not math.isfinite(width):
                raise RuntimeError("invalid_feedback")
            if self.clock.sealed:
                # A successful release can end the simulation before full extension.
                forces = (self.left_finger_contact_force_n, self.right_finger_contact_force_n)
                if (opening and self.clock.termination_reason == "terminated"
                        and width > initial_width + GRIP_SETTLE_CM and not self.grasped
                        and all(f is not None and 0 <= f < GRASP_MIN_FINGER_FORCE_N for f in forces)):
                    return "RELEASED_AT_TERMINATION"
                raise RuntimeError("episode_sealed")
            if opening and width >= GRIP_MAX_OPEN_CM - GRIP_SETTLE_CM and not self.grasped:
                return "OPEN"
            stable = stable + 1 if abs(previous - width) <= GRIP_SETTLE_CM else 0
            if not opening and stable >= GRIP_STABLE_SAMPLES:
                return
        raise RuntimeError("gripper_not_open" if opening else "gripper_not_settled")

    def release_object(self) -> str:
        if self.clock.sealed:
            raise RuntimeError("episode_sealed")
        return self._settle_gripper(opening=True)

    def set_gripper(self, open_fraction: float) -> None:
        if self.clock.sealed:
            return
        normalized = max(0.0, min(1.0, float(open_fraction))) * 2.0 - 1.0
        self._step_action((0.0, 0.0, 0.0), normalized)
        self._refresh_robot_state()
