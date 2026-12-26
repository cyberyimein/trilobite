"""SimBackend protocol and stdlib-only MockSimBackend for offline testing."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any, Protocol

from ..config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from ..config.motion import GRIP_CONTROL_BUDGET, GRIP_SETTLE_CM, GRIP_STABLE_SAMPLES
from ..config.perception import (
    CLOSED_GRIPPER_WIDTH_CM,
    GRASP_MAX_WIDTH_CM,
    GRASP_MIN_WIDTH_CM,
    GRIP_MAX_OPEN_CM,
    GRIP_SIGNAL_FLOOR_N,
    MAX_CACHED_OBSERVATIONS,
    MIN_VALID_DEPTH_CM,
)
from ..reflex.contact import estimate_contact
from ..reflex.engine import HOLD_PROFILE_BOUNDS
from .calibration import CameraCalibration, Matrix4, _mat_vec, depth_pixel_to_cm
from .clock import SimulationClock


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
        self.is_dual_arm = False
        self.active_arm_id = "arm"
        self.arm_ids: tuple[str, ...] = ("arm",)
        self._arm_states: dict[str, dict[str, Any]] = {}
        self.env_step_count = 0

    _DUAL_ARM_HOME_STATES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
        "left": ((-3.8, -12.3, 18.2), (180.0, 0.0, 90.0)),
        "right": ((3.8, 12.3, 18.2), (180.0, 0.0, -90.0)),
    }

    @classmethod
    def _default_arm_state(cls, arm_id: str) -> dict[str, Any]:
        pos, rpy = cls._DUAL_ARM_HOME_STATES.get(arm_id, ((0.0, 0.0, 15.0), (180.0, 0.0, 0.0)))
        return {
            "ee_pos_cm": pos,
            "ee_rpy_deg": rpy,
            "ee_vel_cm_s": (0.0, 0.0, 0.0),
            "grip_width_cm": 8.0,
            "grasped": False,
            "contact_force_n": 0.0,
            "contact_force_vector_n": (0.0, 0.0, 0.0),
            "grip_force_total_n": 0.0,
            "left_finger_contact_force_n": 0.0,
            "right_finger_contact_force_n": 0.0,
            "commanded_squeeze_target_n": 0.0,
            "hold_force_cap_n": 14.0,
            "_active_hold_profile": "normal",
            "_slip_mode": None,
            "_slip_started_ms": None,
            "_stable_grip_forces": (0.0, 0.0),
            "min_joint_margin_deg": 30.0,
        }

    def enable_dual_arm(self) -> None:
        self.is_dual_arm = True
        self.arm_ids = ("left", "right")
        self.active_arm_id = "left"
        self._arm_states = {aid: self._default_arm_state(aid) for aid in self.arm_ids}
        self._load_arm_state("left")

    def _save_arm_state(self, arm_id: str) -> None:
        if arm_id in self._arm_states:
            self._arm_states[arm_id] = {
                "ee_pos_cm": self.ee_pos_cm,
                "ee_rpy_deg": self.ee_rpy_deg,
                "ee_vel_cm_s": self.ee_vel_cm_s,
                "grip_width_cm": self.grip_width_cm,
                "grasped": self.grasped,
                "contact_force_n": self.contact_force_n,
                "contact_force_vector_n": self.contact_force_vector_n,
                "grip_force_total_n": self.grip_force_total_n,
                "left_finger_contact_force_n": self.left_finger_contact_force_n,
                "right_finger_contact_force_n": self.right_finger_contact_force_n,
                "commanded_squeeze_target_n": self.commanded_squeeze_target_n,
                "hold_force_cap_n": self.hold_force_cap_n,
                "_active_hold_profile": self._active_hold_profile,
                "_slip_mode": self._slip_mode,
                "_slip_started_ms": self._slip_started_ms,
                "_stable_grip_forces": self._stable_grip_forces,
                "min_joint_margin_deg": self.min_joint_margin_deg,
            }

    def _load_arm_state(self, arm_id: str) -> None:
        st = self._arm_states.get(arm_id)
        if st:
            self.ee_pos_cm = st["ee_pos_cm"]
            self.ee_rpy_deg = st["ee_rpy_deg"]
            self.ee_vel_cm_s = st["ee_vel_cm_s"]
            self.grip_width_cm = st["grip_width_cm"]
            self.grasped = st["grasped"]
            self.contact_force_n = st["contact_force_n"]
            self.contact_force_vector_n = st["contact_force_vector_n"]
            self.grip_force_total_n = st["grip_force_total_n"]
            self.left_finger_contact_force_n = st["left_finger_contact_force_n"]
            self.right_finger_contact_force_n = st["right_finger_contact_force_n"]
            self.commanded_squeeze_target_n = st["commanded_squeeze_target_n"]
            self.hold_force_cap_n = st["hold_force_cap_n"]
            self._active_hold_profile = st["_active_hold_profile"]
            self._slip_mode = st["_slip_mode"]
            self._slip_started_ms = st["_slip_started_ms"]
            self._stable_grip_forces = st["_stable_grip_forces"]
            self.min_joint_margin_deg = st["min_joint_margin_deg"]

    def select_active_arm(self, arm_id: str) -> None:
        if not self.is_dual_arm:
            return
        if arm_id not in self._arm_states:
            raise ValueError(f"unknown_arm_id:{arm_id}")
        self._save_arm_state(self.active_arm_id)
        self.active_arm_id = arm_id
        self._load_arm_state(arm_id)

    def simulate_arm_drop(self, arm_id: str) -> None:
        """Deterministic test helper: drop held object on the specified arm (active or inactive)."""
        if self.is_dual_arm:
            self._save_arm_state(self.active_arm_id)
            if arm_id not in self._arm_states:
                raise ValueError(f"unknown_arm_id:{arm_id}")
            st = self._arm_states[arm_id]
            st["grasped"] = False
            st["grip_width_cm"] = 0.2
            st["left_finger_contact_force_n"] = 0.0
            st["right_finger_contact_force_n"] = 0.0
            st["grip_force_total_n"] = 0.0
            st["_slip_mode"] = None
            st["_slip_started_ms"] = None
            if arm_id == self.active_arm_id:
                self._load_arm_state(arm_id)
        else:
            self.grasped = False
            self.grip_width_cm = 0.2
            self._set_finger_forces(0.0, 0.0)
            self._slip_mode = None
            self._slip_started_ms = None

    def get_arm_live_state(self, arm_id: str) -> dict[str, Any]:
        """Return live physical telemetry for a specific arm without mutating active_arm_id."""
        if not self.is_dual_arm:
            return {
                "armId": self.active_arm_id,
                "tcpWorldCm": tuple(float(v) for v in self.ee_pos_cm),
                "tcpBaseCm": tuple(float(v) for v in self.ee_pos_cm),
                "tcpRpyDeg": tuple(float(v) for v in self.ee_rpy_deg),
                "gripWidthCm": float(self.grip_width_cm),
                "grasped": bool(self.grasped),
                "contactForceN": float(self.contact_force_n),
                "contactForceVectorN": tuple(float(v) for v in self.contact_force_vector_n),
                "leftFingerForceN": float(self.left_finger_contact_force_n),
                "rightFingerForceN": float(self.right_finger_contact_force_n),
                "minJointMarginDeg": float(self.min_joint_margin_deg),
                "slipStartedMs": self._slip_started_ms,
                "sensorValid": True,
            }
        self._save_arm_state(self.active_arm_id)
        st = self._arm_states[arm_id]
        return {
            "armId": arm_id,
            "tcpWorldCm": tuple(float(v) for v in st["ee_pos_cm"]),
            "tcpBaseCm": tuple(float(v) for v in st["ee_pos_cm"]),
            "tcpRpyDeg": tuple(float(v) for v in st["ee_rpy_deg"]),
            "gripWidthCm": float(st["grip_width_cm"]),
            "grasped": bool(st["grasped"]),
            "contactForceN": float(st["contact_force_n"]),
            "contactForceVectorN": tuple(float(v) for v in st["contact_force_vector_n"]),
            "leftFingerForceN": float(st["left_finger_contact_force_n"]),
            "rightFingerForceN": float(st["right_finger_contact_force_n"]),
            "minJointMarginDeg": float(st["min_joint_margin_deg"]),
            "slipStartedMs": st["_slip_started_ms"],
            "sensorValid": True,
        }

    def get_arms_summary(self) -> dict[str, dict[str, Any]]:
        if not self.is_dual_arm:
            return {}
        self._save_arm_state(self.active_arm_id)
        return {
            aid: {
                "armId": aid,
                "agentUid": f"mock-{aid}",
                "tcpWorldCm": [round(float(v), 2) for v in st["ee_pos_cm"]],
                "tcpBaseCm": [round(float(v), 2) for v in st["ee_pos_cm"]],
                "tcpRpyDeg": [round(float(v), 2) for v in st["ee_rpy_deg"]],
                "gripWidthCm": round(float(st["grip_width_cm"]), 2),
                "grasped": bool(st["grasped"]),
                "contactForceN": round(float(st["contact_force_n"]), 3),
                "minJointMarginDeg": round(float(st["min_joint_margin_deg"]), 2),
                "sensorValid": True,
            }
            for aid, st in self._arm_states.items()
        }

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
        if self.is_dual_arm:
            self.active_arm_id = self.arm_ids[0]
            self._arm_states = {aid: self._default_arm_state(aid) for aid in self.arm_ids}
            self._load_arm_state(self.active_arm_id)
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
            **({"armId": self.active_arm_id} if self.is_dual_arm else {}),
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


