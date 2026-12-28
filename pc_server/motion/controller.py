"""Workspace checked motion primitives and wrist camera projection."""

from __future__ import annotations

import math
import time
from typing import Any

from ..config.perception import REGION_MAX_SIDE_PX, REGION_MIN_PIXELS
from ..reflex.joint_guard import preflight, check_margins, recovery_candidate
from ..body.region import measure_region, point_at
from ..body.config import BodyConfig, get_body_config
from ..body.grasp_depth import finger_mask, path_check
from ..config.motion import (
    DEFAULT_MAX_STEP_CM, MAX_REMAINING_FRACTION, YAW_TRACK_DEG_PER_STEP, LEVEL_RAMP_STEPS,
    DESCEND_MAX_STEP_CM,
    HARD_MAX_STEP_CM,
    HOME_POS_RESETTLE_STEPS,
    HOME_TARGET_CM,
    HOME_UNWIND_MAX_STEPS,
    MAX_ORIENT_SETTLE_EXTRA_STEPS,
    MAX_TRANSLATION_SETTLE_STEPS,
    PD_ACTION_ROT_SCALE_RAD,
    POSITION_REACHED_TOL_CM,
    POSITION_SETTLE_TOL_CM,
    ROTATION_REACHED_TOL_DEG,
    ROTATION_SETTLE_TOL_DEG,
    SETTLE_STATIC_PROGRESS_TOL_CM,
    TOUCH_GUARD_LOW_SPEED_SCALE,
    TOUCH_GUARD_MAX_STEP_CM,
    VELOCITY_SETTLE_TOL_CM_S,
)
from ..reflex.contact import contact_direction_from_vector, opposing_contact_force_n
from ..config.perception import (
    DEPTH_HIGH_MAX_SPREAD_CM,
    DEPTH_HIGH_MIN_NEIGHBORS,
    DEPTH_MED_MAX_SPREAD_CM,
    DEPTH_MED_MIN_NEIGHBORS,
    SELF_OCCLUSION_MARGIN_CM,
)
from ..config.safety import (
    INTER_ARM_HELD_OBJECT_EXTRA_CM,
    INTER_ARM_MIN_TCP_CLEARANCE_CM,
    INTER_ARM_ROTATION_CLEARANCE_CM,
)
from ..config.timing import DEFAULT_OBSERVATION_AGE_MS, PAUSED_MIN_VALIDITY_MS
from ..backend.maniskill import CameraCalibration
from ..reflex.engine import ReflexEngine
from .rotation import rotation_error_deg, slerp_rpy_deg


class MotionError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _point_to_segment_distance_cm(
    point: tuple[float, float, float],
    seg_a: tuple[float, float, float],
    seg_b: tuple[float, float, float],
) -> float:
    ab = (seg_b[0] - seg_a[0], seg_b[1] - seg_a[1], seg_b[2] - seg_a[2])
    ap = (point[0] - seg_a[0], point[1] - seg_a[1], point[2] - seg_a[2])
    ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    if ab_len_sq <= 1e-12:
        return math.dist(point, seg_a)
    t = max(0.0, min(1.0, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len_sq))
    closest = (seg_a[0] + ab[0] * t, seg_a[1] + ab[1] * t, seg_a[2] + ab[2] * t)
    return math.dist(point, closest)


def _check_peer_arm_proximity(
    backend: Any,
    start_cm: tuple[float, float, float],
    end_cm: tuple[float, float, float],
    *,
    min_clearance_cm: float = INTER_ARM_MIN_TCP_CLEARANCE_CM,
    active_holding: bool = False,
    active_held_extra_cm: float = 0.0,
    rotation_only: bool = False,
) -> tuple[str, str, float | None] | None:
    """Fail-closed dual-arm proximity check.

    Returns (reason, peer_arm_id, min_dist_cm) when peer state is missing/invalid
    (PEER_ARM_STATE_UNKNOWN) or when the motion violates TCP/held-object clearance
    (PEER_ARM_PROXIMITY). Allows provably safe retreat when peer state is valid.
    """
    if not getattr(backend, "is_dual_arm", False):
        return None
    active_arm = getattr(backend, "active_arm_id", None)
    arm_ids = tuple(getattr(backend, "arm_ids", ()))
    live_getter = getattr(backend, "get_arm_live_state", None)
    summary = None if callable(live_getter) else (
        backend.get_arms_summary() if callable(getattr(backend, "get_arms_summary", None)) else None
    )
    for aid in arm_ids:
        if aid == active_arm:
            continue
        live: Any = None
        if callable(live_getter):
            live = live_getter(aid)
        elif isinstance(summary, dict):
            live = summary.get(aid)
        if not isinstance(live, dict) or live.get("sensorValid") is False or live.get("stale") is True:
            return ("PEER_ARM_STATE_UNKNOWN", str(aid), None)
        raw_tcp = live.get("tcpWorldCm")
        if not isinstance(raw_tcp, (list, tuple)) or len(raw_tcp) < 3:
            return ("PEER_ARM_STATE_UNKNOWN", str(aid), None)
        try:
            peer_tcp = (float(raw_tcp[0]), float(raw_tcp[1]), float(raw_tcp[2]))
        except (TypeError, ValueError):
            return ("PEER_ARM_STATE_UNKNOWN", str(aid), None)
        if not all(math.isfinite(v) for v in peer_tcp):
            return ("PEER_ARM_STATE_UNKNOWN", str(aid), None)

        effective_clearance = INTER_ARM_ROTATION_CLEARANCE_CM if rotation_only else float(min_clearance_cm)
        if active_holding:
            effective_clearance += max(INTER_ARM_HELD_OBJECT_EXTRA_CM, float(active_held_extra_cm))
        if bool(live.get("grasped", False)):
            effective_clearance += INTER_ARM_HELD_OBJECT_EXTRA_CM

        start_dist = math.dist(start_cm, peer_tcp)
        end_dist = math.dist(end_cm, peer_tcp)
        seg_dist = _point_to_segment_distance_cm(peer_tcp, start_cm, end_cm)
        if seg_dist < effective_clearance:
            if not rotation_only and start_dist < effective_clearance and end_dist > start_dist + 1e-6 and seg_dist >= start_dist - 1e-6:
                continue
            return ("PEER_ARM_PROXIMITY", str(aid), seg_dist)
    return None


class MotionController:
    def __init__(
        self,
        max_step_cm: float = DEFAULT_MAX_STEP_CM,
        clock_ms: Any = None,
        max_observation_age_ms: float = DEFAULT_OBSERVATION_AGE_MS,
        grasp_offset_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        body_config: BodyConfig | None = None,
    ) -> None:
        self.max_step_cm = min(HARD_MAX_STEP_CM, float(max_step_cm))
        self.clock_ms = clock_ms or (lambda: time.monotonic() * 1000.0)
        self.max_observation_age_ms = float(max_observation_age_ms)
        self.grasp_offset_cm = tuple(float(value) for value in grasp_offset_cm)
        self.body_config = body_config if body_config is not None else get_body_config()
        self._path_check_fn = path_check if self.body_config.advisory.finger_descent_clearance else None
        self.last_step_was_clamped = False
        self.last_feedback = {}
        self.last_path_check: dict[str, Any] | None = None
        self.last_measurement: dict[str, Any] | None = None

    @staticmethod
    def measure_tcp_clearance(
        calibration: Any,
        ee_pos_cm: tuple[float, float, float] | list[float],
    ) -> tuple[float | None, float | None]:
        """Strictly measure (surfaceZCm, clearanceCm) directly beneath TCP using the depth map.

        Returns (None, None) whenever depth measurement is unavailable or misses; never fabricates
        fallback estimates.
        """
        if not isinstance(calibration, CameraCalibration):
            return (None, None)
        return calibration.measure_tcp_clearance(ee_pos_cm)

    @staticmethod
    def _resolve_calibration(observation: dict[str, Any], camera: str = "wrist") -> CameraCalibration:
        cam = str(camera).lower()
        if cam not in {"wrist", "base"}:
            raise MotionError("invalid_arguments")
        calibrations = observation.get("calibrations")
        if isinstance(calibrations, dict):
            cal = calibrations.get(cam)
            if isinstance(cal, CameraCalibration):
                return cal
        if cam == "wrist":
            cal = observation.get("calibration")
            if isinstance(cal, CameraCalibration):
                return cal
        raise MotionError("calibration_missing")

    def _checked_camera(self, observation, camera, u, v, max_age):
        calibration = self._resolve_calibration(observation, camera)
        if not calibration.valid_geometry():
            raise MotionError("calibration_missing")
        if not (0 <= u < calibration.width and 0 <= v < calibration.height):
            raise MotionError("pixel_out_of_bounds")
        capture_ms = observation.get("captureMonoMs")
        if capture_ms is None:
            raise MotionError("observation_timestamp_missing")
        age = self.clock_ms() - float(capture_ms)
        if not math.isfinite(age) or age > (self.max_observation_age_ms if max_age is None else max_age):
            raise MotionError("observation_stale")
        return calibration

    def deproject_pixel(
        self,
        u: float,
        v: float,
        observation: dict[str, Any],
        current_tcp_cm: tuple[float, float, float] | None = None,
        max_observation_age_ms: float | None = None,
        camera: str = "wrist",
    ) -> dict[str, Any]:
        cam = str(camera).lower()
        calibration = self._checked_camera(observation, cam, u, v, max_observation_age_ms)
        depth = calibration.depth_at(float(u), float(v))
        if depth is None or not math.isfinite(float(depth)) or float(depth) <= 0:
            raise MotionError("depth_invalid")

        # Assess local 3x3 depth consistency to distinguish flat surfaces from object edges.
        neighbors: list[float] = []
        for du in (-1.0, 0.0, 1.0):
            for dv in (-1.0, 0.0, 1.0):
                nu, nv = float(u) + du, float(v) + dv
                if 0 <= nu < calibration.width and 0 <= nv < calibration.height:
                    nd = calibration.depth_at(nu, nv)
                    if nd is not None and math.isfinite(float(nd)) and float(nd) > 0:
                        neighbors.append(float(nd))
        spread = (max(neighbors) - min(neighbors)) if neighbors else float("inf")
        if len(neighbors) >= DEPTH_HIGH_MIN_NEIGHBORS and spread <= DEPTH_HIGH_MAX_SPREAD_CM:
            confidence = "high"
        elif len(neighbors) >= DEPTH_MED_MIN_NEIGHBORS and spread <= DEPTH_MED_MAX_SPREAD_CM:
            confidence = "medium"
        else:
            confidence = "low"

        base_point = point_at(calibration, u, v, depth)
        if current_tcp_cm is None:
            sensor = observation.get("sensor", {})
            current_tcp_cm = tuple(float(value) for value in sensor.get("eePosCm", (0.0, 0.0, 0.0)))
        tcp_z = float(current_tcp_cm[2])
        surface_z = float(base_point[2])
        if cam == "wrist" and surface_z >= tcp_z - SELF_OCCLUSION_MARGIN_CM:
            confidence = "self_occluded"
        return {
            "camera": cam,
            "u": round(float(u), 1),
            "v": round(float(v), 1),
            "xCm": round(float(base_point[0]), 2),
            "yCm": round(float(base_point[1]), 2),
            "surfaceZCm": round(surface_z, 2),
            "tcpZCm": round(tcp_z, 2),
            "verticalGapCm": round(tcp_z - surface_z, 2),
            "confidence": confidence,
        }

    def align_pixel(
        self,
        u: float,
        v: float,
        observation: dict[str, Any],
        current_tcp_cm: tuple[float, float, float] | None = None,
        grasp_offset_cm: tuple[float, float, float] | None = None,
        max_observation_age_ms: float | None = None,
        camera: str = "wrist",
    ) -> tuple[float, float, float]:
        self.last_step_was_clamped = False
        self.last_measurement = None
        measurement = self.deproject_pixel(
            u,
            v,
            observation,
            current_tcp_cm=current_tcp_cm,
            max_observation_age_ms=max_observation_age_ms,
            camera=camera,
        )
        self.last_measurement = measurement
        if current_tcp_cm is None:
            sensor = observation.get("sensor", {})
            current_tcp_cm = tuple(float(value) for value in sensor.get("eePosCm", (0.0, 0.0, 0.0)))
        offset = self.grasp_offset_cm if grasp_offset_cm is None else tuple(float(value) for value in grasp_offset_cm)
        delta = (
            float(measurement["xCm"]) - current_tcp_cm[0] + offset[0],
            float(measurement["yCm"]) - current_tcp_cm[1] + offset[1],
            0.0,
        )
        distance = math.hypot(delta[0], delta[1])
        if distance > self.max_step_cm:
            ratio = self.max_step_cm / distance
            delta = (delta[0] * ratio, delta[1] * ratio, 0.0)
            self.last_step_was_clamped = True
        return delta

    def execute_compliant_seating_step(self, shift_cm: float, backend: Any, reflex: ReflexEngine) -> dict[str, Any]:
        """Run one jaw-axis seating shift through workspace and collision guards."""
        current = tuple(float(value) for value in backend.ee_pos_cm)
        yaw = math.radians(float(backend.ee_rpy_deg[2]))
        delta = (float(shift_cm) * math.cos(yaw), float(shift_cm) * math.sin(yaw), 0.0)
        target = tuple(current[axis] + delta[axis] for axis in range(3))
        try:
            _guarded_target, workspace_note = reflex.guard_workspace(target)
        except ValueError as error:
            raise MotionError(str(error)) from error
        if workspace_note is not None:
            raise MotionError("WORKSPACE_REJECTED")
        begin_seating = getattr(backend, "begin_seating_micro_shift", None)
        if callable(begin_seating):
            begin_seating(float(shift_cm))
        return self.execute(
            "move_delta",
            delta,
            backend,
            reflex,
            control_metadata={"jawAxisMicroShiftCm": float(shift_cm)},
        )

    def execute(
        self,
        operation: str,
        arguments: list[Any] | tuple[Any, ...],
        backend: Any,
        reflex: ReflexEngine,
        observation: dict[str, Any] | None = None,
        cancel_event: Any = None,
        control_metadata: dict[str, Any] | None = None,
        step_guard: Any = None,
    ) -> dict[str, Any]:
        self.last_path_check = None
        self.last_feedback = {}
        args = list(arguments)
        current = tuple(float(value) for value in backend.ee_pos_cm)
        def check_feedback() -> None:
            if not all(math.isfinite(v) for v in (*backend.ee_pos_cm, *backend.ee_rpy_deg)):
                raise MotionError("invalid_feedback")
            force = getattr(backend, "contact_force_n", None)
            if force is not None and not math.isfinite(force):
                raise MotionError("invalid_feedback")

        check_feedback()
        start_rpy = tuple(backend.ee_rpy_deg)
        feedback = self.last_feedback

        def angle_diff(end, start):
            return (end - start + 180.0) % 360.0 - 180.0

        def tolerance(request, absolute):
            return min(absolute, abs(request) * MAX_REMAINING_FRACTION)

        note: str | None = None
        motion_speed = reflex.speed_scale
        self.last_step_was_clamped = False

        def validate_numbers(values: list[Any]) -> list[float]:
            try:
                numbers = [float(value) for value in values]
            except (TypeError, ValueError) as error:
                raise MotionError("invalid_arguments") from error
            if not all(math.isfinite(value) for value in numbers):
                raise MotionError("invalid_arguments")
            return numbers

        def measured_delta() -> list[float]:
            return [float(backend.ee_pos_cm[i]) - current[i] for i in range(3)]

        if operation in {"move_delta", "move_to", "move_ee"}:
            if len(args) not in (3, 4):
                raise MotionError("invalid_arguments")
            if len(args) == 4:
                speed = validate_numbers(args[3:])[0]
                if not 0.05 <= speed <= 1.0:
                    raise MotionError("invalid_arguments")
                motion_speed = min(motion_speed, speed)

        def run_step(
            apply_step: Any,
            allow_sealed_completion: bool = False,
            completion_on_seal: Any = None,
            waypoint=None,
            orientation=None,
            estop_force_n: float | None = None,
        ) -> tuple[float, float, float]:
            if cancel_event is not None and cancel_event.is_set():
                reflex.cancel_arm_trajectory()
                raise MotionError("preempted")
            if reflex.locked:
                raise MotionError("reflex_locked")
            if backend.clock.sealed:
                raise MotionError("episode_sealed")
            previous_position = tuple(float(value) for value in backend.ee_pos_cm)
            active_holding = reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}
            if waypoint is not None:
                proximity = _check_peer_arm_proximity(
                    backend,
                    previous_position,
                    waypoint,
                    active_holding=active_holding,
                )
                if proximity is not None:
                    prox_reason, peer_id, peer_dist = proximity
                    feedback["peerArmId"] = peer_id
                    if peer_dist is not None:
                        feedback["peerClearanceCm"] = round(peer_dist, 2)
                    else:
                        feedback["peerStateMissing"] = True
                    raise MotionError(prox_reason)
            elif orientation is not None:
                proximity = _check_peer_arm_proximity(
                    backend,
                    previous_position,
                    previous_position,
                    active_holding=active_holding,
                    rotation_only=True,
                )
                if proximity is not None:
                    prox_reason, peer_id, peer_dist = proximity
                    feedback["peerArmId"] = peer_id
                    if peer_dist is not None:
                        feedback["peerClearanceCm"] = round(peer_dist, 2)
                    else:
                        feedback["peerStateMissing"] = True
                    raise MotionError(prox_reason)
            prior = None
            if waypoint is not None or orientation is not None:
                try:
                    prior = preflight(backend, waypoint or previous_position, orientation, feedback)
                except ValueError as error:
                    if str(error) == "JOINT_LIMIT" and waypoint is not None:
                        hint = recovery_candidate(backend, reflex, min(reflex.max_step_cm, math.dist(waypoint,previous_position)), orientation)
                        if hint is not None:
                            feedback["recoveryDeltaCm"] = hint
                    reflex.report_motion_refusal(str(error), feedback.get("joint"))
                    raise MotionError(str(error)) from error
            if cancel_event is not None and cancel_event.is_set():
                reflex.cancel_arm_trajectory()
                raise MotionError("preempted")
            if not apply_step():
                raise MotionError("budget_exhausted")
            check_feedback()
            if callable(step_guard):
                step_guard()
            actual_position = tuple(float(value) for value in backend.ee_pos_cm)
            feedback["executed"] = True
            feedback["actualDeltaCm"] = measured_delta()
            feedback["actualRpyDeltaDeg"] = [angle_diff(v, u) for v,u in zip(backend.ee_rpy_deg,start_rpy)]
            if "boundedDeltaCm" in feedback:
                feedback["remainingCm"] = math.dist(feedback["boundedDeltaCm"], measured_delta())
            if "requestedRpyDeltaDeg" in feedback:
                feedback["remainingDeg"] = [angle_diff(v,u) for v,u in zip(feedback["requestedRpyDeltaDeg"], feedback["actualRpyDeltaDeg"])]
            force_value = getattr(backend, "contact_force_n", 0.0)
            force = 0.0 if force_value is None else float(force_value)
            effective_estop_n = reflex.force_stop_n if estop_force_n is None else float(estop_force_n)
            if force >= effective_estop_n:
                residual_displacement = tuple(
                    actual_position[axis] - previous_position[axis] for axis in range(3)
                )
                reflex.collision_estop(force, residual_displacement)
                raise MotionError("COLLISION_ESTOP")
            if prior is not None:
                try:
                    check_margins(prior, backend.joint_margins_deg, feedback, measured=True)
                except ValueError as error:
                    reflex.report_motion_refusal(str(error), feedback.get("joint"))
                    raise MotionError(str(error)) from error
            if backend.clock.sealed and not allow_sealed_completion and not (
                completion_on_seal is not None and completion_on_seal(actual_position, force)
            ):
                raise MotionError("episode_sealed")
            return actual_position

        def update_hold_state() -> None:
            if reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}:
                reflex.update_from_backend(backend)
                if reflex.locked:
                    raise MotionError(reflex.lock_reason or "reflex_locked")

        def maintain_grip_after_motion() -> None:
            if reflex.hold_state.value != "SLIP_COMPENSATING":
                return
            for _ in range(5):
                run_step(backend.step_control, allow_sealed_completion=True)
                update_hold_state()
                if reflex.hold_state.value != "SLIP_COMPENSATING":
                    break

        def parse_camera_and_pixel(raw_args: list[Any]) -> tuple[str, float, float]:
            if len(raw_args) == 2:
                u_val, v_val = validate_numbers(raw_args)
                return ("wrist", u_val, v_val)
            if len(raw_args) == 3 and isinstance(raw_args[0], str):
                cam_name = raw_args[0].lower()
                if cam_name not in {"wrist", "base"}:
                    raise MotionError("invalid_arguments")
                u_val, v_val = validate_numbers(raw_args[1:3])
                return (cam_name, u_val, v_val)
            raise MotionError("invalid_arguments")

        if operation == "measure_pixel":
            if observation is None:
                raise MotionError("invalid_arguments")
            if getattr(backend, "observation_mode", None) == "vision":
                raise MotionError("vision_mode_disabled")
            region = len(args) == 4
            cam_name, u_val, v_val = parse_camera_and_pixel(args[:3] if region else args)
            max_age = max(self.max_observation_age_ms, PAUSED_MIN_VALIDITY_MS) if getattr(getattr(backend, "clock", None), "mode", None) == "paused" else self.max_observation_age_ms
            if region:
                side = args[3]
                if (not isinstance(side, (int, float)) or isinstance(side, bool)
                        or not math.ceil(math.sqrt(REGION_MIN_PIXELS)) <= side <= REGION_MAX_SIDE_PX or not float(side).is_integer()
                        or not u_val.is_integer() or not v_val.is_integer()):
                    raise MotionError("invalid_arguments")
                cal = self._checked_camera(observation, cam_name, u_val, v_val, max_age)
                data = measure_region(observation, cal, cam_name, int(u_val), int(v_val),
                                      int(side), finger_mask(observation))
                return {"note": data["status"], "regionMeasurement": data, "_readOnly": True}
            try:
                measurement = self.deproject_pixel(
                    u_val,
                    v_val,
                    observation,
                    current_tcp_cm=current,
                    max_observation_age_ms=max_age,
                    camera=cam_name,
                )
                return {"note": "MEASURED", "measurement": measurement, "_readOnly": True}
            except MotionError as error:
                if error.reason == "depth_invalid":
                    return {
                        "note": "UNKNOWN",
                        "measurement": {
                            "camera": cam_name,
                            "u": round(u_val, 1),
                            "v": round(v_val, 1),
                            "xCm": None,
                            "yCm": None,
                            "surfaceZCm": None,
                            "tcpZCm": round(float(current[2]), 2),
                            "verticalGapCm": None,
                            "confidence": "unknown",
                        },
                        "_readOnly": True,
                    }
                raise

        if operation == "insert":
            if len(args) not in (3, 4):
                raise MotionError("invalid_arguments")
            nums = validate_numbers(args)
            dx, dy, dz = float(nums[0]), float(nums[1]), float(nums[2])
            if not all(-12.0 <= v <= 12.0 for v in (dx, dy, dz)):
                raise MotionError("invalid_arguments")
            target_depth = math.hypot(dx, dy, dz)
            if not (0.5 <= target_depth <= 12.0):
                raise MotionError("invalid_arguments")
            search_radius = float(nums[3]) if len(nums) == 4 else 1.0
            if not (0.2 <= search_radius <= 2.0):
                raise MotionError("invalid_arguments")

            u = (dx / target_depth, dy / target_depth, dz / target_depth)
            ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
            v1_raw = (
                u[1] * ref[2] - u[2] * ref[1],
                u[2] * ref[0] - u[0] * ref[2],
                u[0] * ref[1] - u[1] * ref[0],
            )
            v1_norm = math.hypot(*v1_raw)
            v1 = tuple(c / v1_norm for c in v1_raw)
            v2 = (
                u[1] * v1[2] - u[2] * v1[1],
                u[2] * v1[0] - u[0] * v1[2],
                u[0] * v1[1] - u[1] * v1[0],
            )

            origin = current
            probe_touch_n = max(1.8, min(float(reflex.touch_stop_n), 3.5))
            insert_estop_n = max(float(reflex.force_stop_n) * 3.0, 45.0)
            probe_step_cm = 0.10
            reposition_step_cm = 0.25
            backoff_cm = 0.35
            penetration_thresh_cm = 0.35
            max_insert_steps = 240
            steps_used = 0
            spiral_probes = 0
            hole_found = False
            center_o1, center_o2 = 0.0, 0.0
            feedback["requestedDeltaCm"] = [dx, dy, dz]
            feedback["boundedDeltaCm"] = [dx, dy, dz]
            feedback["targetDepthCm"] = round(target_depth, 2)
            feedback["searchRadiusCm"] = round(search_radius, 2)

            def dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
                return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

            def cur_pos() -> tuple[float, float, float]:
                return tuple(float(c) for c in backend.ee_pos_cm)

            def axial_progress(pos: tuple[float, float, float] | None = None) -> float:
                p = cur_pos() if pos is None else pos
                return dot3((p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]), u)

            def world_pt(ax: float, o1: float, o2: float) -> tuple[float, float, float]:
                return tuple(
                    origin[i] + ax * u[i] + o1 * v1[i] + o2 * v2[i]
                    for i in range(3)
                )

            def contact_detected() -> bool:
                f = getattr(backend, "contact_force_n", None)
                if f is None:
                    return False
                fv = float(f)
                if fv >= probe_touch_n * 1.5:
                    return True
                return opposing_contact_force_n(u, fv, getattr(backend, "contact_force_vector_n", None)) >= probe_touch_n

            def step_to_point(
                dest: tuple[float, float, float],
                *,
                stop_on_contact: bool = False,
                max_substeps: int = 8,
            ) -> tuple[bool, bool]:
                """Returns (reached_or_progressed, hit_contact)."""
                nonlocal steps_used
                stall_streak = 0
                cur_step_cm = probe_step_cm if stop_on_contact else reposition_step_cm
                for _ in range(max_substeps):
                    if steps_used >= max_insert_steps or backend.clock.sealed:
                        return (False, False)
                    p = cur_pos()
                    rem_vec = (dest[0] - p[0], dest[1] - p[1], dest[2] - p[2])
                    rem = math.hypot(*rem_vec)
                    if rem <= 0.08:
                        return (True, False)
                    if stop_on_contact and contact_detected():
                        return (False, True)
                    frac = min(1.0, cur_step_cm / rem)
                    nxt = (p[0] + rem_vec[0] * frac, p[1] + rem_vec[1] * frac, p[2] + rem_vec[2] * frac)
                    clamped, _ = reflex.guard_workspace(nxt)
                    ctrl = reflex.compose_control(
                        {
                            "armTargetCm": clamped,
                            "rpyDeg": start_rpy,
                            "speedScale": min(motion_speed, 0.2),
                            "gentleTouch": True,
                        }
                    )
                    before_ax = axial_progress(p)
                    run_step(
                        lambda c=clamped, ct=ctrl: backend.move_tcp(c, ct),
                        waypoint=clamped,
                        orientation=start_rpy,
                        estop_force_n=insert_estop_n,
                    )
                    steps_used += 1
                    update_hold_state()
                    if stop_on_contact:
                        if contact_detected():
                            return (False, True)
                        cmd_ax = dot3((clamped[0] - p[0], clamped[1] - p[1], clamped[2] - p[2]), u)
                        act_ax = axial_progress() - before_ax
                        if cmd_ax >= 0.06 and act_ax < 0.025:
                            stall_streak += 1
                            if stall_streak >= 2:
                                return (False, True)
                        else:
                            stall_streak = 0
                return (math.dist(cur_pos(), dest) <= 0.20, False)

            def build_spiral(radius_cm: float, pitch_cm: float = 0.22, arc_cm: float = 0.22) -> list[tuple[float, float]]:
                pts: list[tuple[float, float]] = []
                b = pitch_cm / (2.0 * math.pi)
                r = 0.18
                theta = 0.0
                while r <= radius_cm + 1e-6 and len(pts) < 40:
                    pts.append((r * math.cos(theta), r * math.sin(theta)))
                    dtheta = arc_cm / max(r, 0.18)
                    theta += dtheta
                    r = 0.18 + b * theta
                return pts

            def advance_axial() -> bool:
                """Advance straight along u at current (center_o1, center_o2). Returns True if seated."""
                nonlocal steps_used
                while steps_used < max_insert_steps and not backend.clock.sealed:
                    prog = axial_progress()
                    if prog >= target_depth - 0.30:
                        return True
                    nxt_ax = min(target_depth, prog + probe_step_cm)
                    dest = world_pt(nxt_ax, center_o1, center_o2)
                    _, hit = step_to_point(dest, stop_on_contact=True, max_substeps=2)
                    if hit:
                        return axial_progress() >= target_depth - 0.30
                return axial_progress() >= target_depth - 0.30

            seated = advance_axial()
            for search_round in range(2):
                if seated or steps_used >= max_insert_steps or backend.clock.sealed:
                    break
                contact_ax = axial_progress()
                round_radius = search_radius if search_round == 0 else min(0.35, search_radius)
                found_this_round = False
                for o1, o2 in build_spiral(round_radius):
                    if steps_used >= max_insert_steps or backend.clock.sealed:
                        break
                    spiral_probes += 1
                    try:
                        # 1. Back off slightly along -u to release faceplate friction
                        cur_p = cur_pos()
                        cur_rel = (cur_p[0] - origin[0], cur_p[1] - origin[1], cur_p[2] - origin[2])
                        cur_o1 = dot3(cur_rel, v1)
                        cur_o2 = dot3(cur_rel, v2)
                        step_to_point(world_pt(max(-0.5, contact_ax - backoff_cm), cur_o1, cur_o2), stop_on_contact=False, max_substeps=3)
                        # 2. Shift laterally to candidate spiral point
                        cand_o1 = center_o1 + o1
                        cand_o2 = center_o2 + o2
                        step_to_point(world_pt(max(-0.5, contact_ax - backoff_cm), cand_o1, cand_o2), stop_on_contact=False, max_substeps=4)
                        # 3. Probe forward past contact plane in 1 mm micro-steps
                        probe_target_ax = min(target_depth, contact_ax + 0.60)
                        step_to_point(world_pt(probe_target_ax, cand_o1, cand_o2), stop_on_contact=True, max_substeps=10)
                    except MotionError as err:
                        if str(err) in {"IK_UNREACHABLE", "JOINT_LIMIT", "WORKSPACE_REJECTED"}:
                            continue
                        raise
                    new_ax = axial_progress()
                    if new_ax >= contact_ax + penetration_thresh_cm:
                        hole_found = True
                        found_this_round = True
                        p_now = cur_pos()
                        rel_now = (p_now[0] - origin[0], p_now[1] - origin[1], p_now[2] - origin[2])
                        center_o1 = dot3(rel_now, v1)
                        center_o2 = dot3(rel_now, v2)
                        seated = advance_axial()
                        break
                if not found_this_round:
                    break

            final_depth = axial_progress()
            if not seated and steps_used < max_insert_steps and not backend.clock.sealed:
                # Leave arm cleanly backed off from faceplate (no jam, no reflex lock)
                try:
                    p_now = cur_pos()
                    rel_now = (p_now[0] - origin[0], p_now[1] - origin[1], p_now[2] - origin[2])
                    step_to_point(
                        world_pt(max(-0.5, final_depth - backoff_cm), dot3(rel_now, v1), dot3(rel_now, v2)),
                        stop_on_contact=False,
                        max_substeps=2,
                    )
                except MotionError:
                    pass
            maintain_grip_after_motion()
            feedback["insertedDepthCm"] = round(final_depth, 2)
            feedback["holeFound"] = bool(hole_found or seated)
            feedback["spiralProbes"] = int(spiral_probes)
            feedback["foundOffsetCm"] = [round(center_o1, 2), round(center_o2, 2)]
            feedback["note"] = "COMPLETED" if seated else "CONTACT_STOP"
            return {
                "note": "COMPLETED" if seated else "CONTACT_STOP",
                "deltaCm": measured_delta(),
                "insertedDepthCm": round(final_depth, 2),
                "targetDepthCm": round(target_depth, 2),
                "holeFound": bool(hole_found or seated),
                "spiralProbes": int(spiral_probes),
            }

        measurement_payload: dict[str, Any] | None = None
        if operation == "align_pixel":
            if observation is None:
                raise MotionError("calibration_missing")
            cam_name, u_val, v_val = parse_camera_and_pixel(args)
            max_age = max(self.max_observation_age_ms, PAUSED_MIN_VALIDITY_MS) if getattr(getattr(backend, "clock", None), "mode", None) == "paused" else self.max_observation_age_ms
            delta = self.align_pixel(u_val, v_val, observation, current, max_observation_age_ms=max_age, camera=cam_name)
            measurement_payload = dict(self.last_measurement) if self.last_measurement is not None else None
            if self.last_step_was_clamped:
                reflex.mark_step_clamped()
                note = "STEP_CLAMPED"
            target = tuple(current[index] + delta[index] for index in range(3))
        elif operation == "move_delta":
            delta = tuple(validate_numbers(args[:3]))
            target = tuple(current[index] + delta[index] for index in range(3))
        elif operation == "move_ee":
            local = tuple(validate_numbers(args[:3]))
            roll = math.radians(backend.ee_rpy_deg[0])
            pitch = math.radians(backend.ee_rpy_deg[1])
            yaw = math.radians(backend.ee_rpy_deg[2])
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            # Standard ZYX intrinsic Euler rotation matrix R_base_ee = Rz(yaw) * Ry(pitch) * Rx(roll)
            delta = (
                (cy * cp) * local[0] + (cy * sp * sr - sy * cr) * local[1] + (cy * sp * cr + sy * sr) * local[2],
                (sy * cp) * local[0] + (sy * sp * sr + cy * cr) * local[1] + (sy * sp * cr - cy * sr) * local[2],
                (-sp) * local[0] + (cp * sr) * local[1] + (cp * cr) * local[2],
            )
            target = tuple(current[index] + delta[index] for index in range(3))
        elif operation == "move_to":
            target = tuple(validate_numbers(args[:3]))
            delta = tuple(target[index] - current[index] for index in range(3))
        elif operation == "descend":
            if len(args) not in (1, 2):
                raise MotionError("invalid_arguments")
            descend_values = validate_numbers(args[:2])
            if not -10 <= descend_values[0] < 0:
                raise MotionError("invalid_arguments")
            if len(descend_values) == 2 and not 0 < descend_values[1] <= 20:
                raise MotionError("invalid_arguments")
            delta = (0.0, 0.0, descend_values[0])
            target = tuple(current[index] + delta[index] for index in range(3))
            threshold = reflex.touch_stop_n if len(descend_values) < 2 else min(reflex.touch_stop_n, descend_values[1])
        elif operation == "home":
            if args:
                raise MotionError("invalid_arguments")
            home_target = getattr(backend, "home_pos_cm", None)
            if isinstance(home_target, (tuple, list)) and len(home_target) >= 3:
                target = tuple(float(v) for v in home_target[:3])
            else:
                target = HOME_TARGET_CM
            delta = tuple(target[index] - current[index] for index in range(3))
            home_rpy = getattr(backend, "home_rpy_deg", None)
            if isinstance(home_rpy, (tuple, list)) and len(home_rpy) >= 3:
                control_metadata = dict(control_metadata or {})
                control_metadata["rpyDeg"] = tuple(float(v) for v in home_rpy[:3])
        elif operation == "rotate":
            if len(args) != 1:
                raise MotionError("invalid_arguments")
            yaw_delta = validate_numbers(args)[0]
            if abs(yaw_delta) > 180:
                raise MotionError("invalid_arguments")
            initial_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            feedback.update(executed=False, requestedRpyDeltaDeg=[0.,0.,yaw_delta])
            yaw_tol = tolerance(yaw_delta, ROTATION_REACHED_TOL_DEG)
            expected_yaw = ((initial_rpy[2] + yaw_delta + 180.0) % 360.0) - 180.0
            angle_step_deg = math.degrees(PD_ACTION_ROT_SCALE_RAD)
            steps = max(1, math.ceil(1.0 / motion_speed), math.ceil(abs(yaw_delta) / angle_step_deg))
            max_steps = max(steps, math.ceil(abs(yaw_delta) / YAW_TRACK_DEG_PER_STEP)) + MAX_ORIENT_SETTLE_EXTRA_STEPS
            for step_index in range(max_steps):
                current_yaw = float(backend.ee_rpy_deg[2])
                remaining = ((expected_yaw - current_yaw + 180.0) % 360.0) - 180.0
                if step_index > 0 and abs(remaining) <= min(yaw_tol, ROTATION_SETTLE_TOL_DEG):
                    break
                if step_index < steps:
                    nominal = yaw_delta / steps
                    per_step = nominal if abs(remaining) > abs(nominal) else remaining
                else:
                    per_step = max(-angle_step_deg, min(angle_step_deg, remaining))
                trajectory: dict[str, Any] = {"yawDeltaDeg": per_step, "speedScale": motion_speed}
                if reflex.keep_level:
                    trajectory["rpyDeg"] = reflex.correct_level_orientation(tuple(float(value) for value in backend.ee_rpy_deg))
                    trajectory["keepLevel"] = True
                control = reflex.compose_control(trajectory)
                run_step(
                    lambda per_step=per_step, control=control: backend.rotate_tcp(per_step, control),
                    orientation=(*control.get("rpyDeg",backend.ee_rpy_deg)[:2], current_yaw+per_step),
                    allow_sealed_completion=step_index >= steps - 1,
                )
                update_hold_state()
            maintain_grip_after_motion()
            actual_yaw = float(backend.ee_rpy_deg[2])
            if abs((actual_yaw - expected_yaw + 180.0) % 360.0 - 180.0) > yaw_tol:
                raise MotionError("orientation_not_reached")
            return {"note": "COMPLETED", "deltaCm": measured_delta(), "_completedAtSeal": bool(backend.clock.sealed)}
        elif operation == "orient":
            if len(args) != 3:
                raise MotionError("invalid_arguments")
            target_rpy = tuple(validate_numbers(args))
            current_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            if reflex.keep_level:
                target_rpy = (
                    reflex.level_reference_rpy_deg[0] if reflex.level_reference_rpy_deg is not None else current_rpy[0],
                    reflex.level_reference_rpy_deg[1] if reflex.level_reference_rpy_deg is not None else current_rpy[1],
                    target_rpy[2],
                )
            shortest_deltas = tuple(((target_rpy[axis] - current_rpy[axis] + 180.0) % 360.0) - 180.0 for axis in range(3))
            geodesic_deg = rotation_error_deg(current_rpy, target_rpy)
            feedback.update(executed=False, requestedRpyDeltaDeg=list(shortest_deltas))
            # Use exact SO(3) geodesic rotation error (gimbal-lock invariant at pitch = +/-90 deg)
            # instead of per-axis Euler angle differences, so reaching vertical pitch never falsely
            # triggers orientation_not_reached due to roll/yaw coupling.
            orient_tol = tolerance(geodesic_deg, ROTATION_REACHED_TOL_DEG) if geodesic_deg > 1e-3 else ROTATION_REACHED_TOL_DEG
            orient_settle_tol = min(orient_tol, ROTATION_SETTLE_TOL_DEG)
            angle_step_deg = math.degrees(PD_ACTION_ROT_SCALE_RAD)
            steps = max(1, math.ceil(1.0 / motion_speed), math.ceil(geodesic_deg / angle_step_deg))
            max_steps = max(steps, math.ceil(geodesic_deg / YAW_TRACK_DEG_PER_STEP)) + MAX_ORIENT_SETTLE_EXTRA_STEPS
            for index in range(1, max_steps + 1):
                if index <= steps:
                    intermediate = slerp_rpy_deg(current_rpy, target_rpy, index / steps)
                else:
                    actual_now = tuple(float(value) for value in backend.ee_rpy_deg)
                    if rotation_error_deg(actual_now, target_rpy) <= orient_settle_tol:
                        break
                    intermediate = target_rpy
                controlled_rpy = reflex.correct_level_orientation(intermediate) if reflex.keep_level else intermediate
                control = reflex.compose_control({"rpyDeg": controlled_rpy, "speedScale": motion_speed, "keepLevel": reflex.keep_level})
                run_step(
                    lambda controlled_rpy=controlled_rpy, control=control: backend.orient_tcp(controlled_rpy, control),
                    orientation=controlled_rpy, allow_sealed_completion=index >= steps,
                )
                update_hold_state()
            maintain_grip_after_motion()
            actual_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            if rotation_error_deg(actual_rpy, target_rpy) > orient_tol:
                raise MotionError("orientation_not_reached")
            return {"note": "COMPLETED", "deltaCm": measured_delta(), "_completedAtSeal": bool(backend.clock.sealed)}
        else:
            raise MotionError("unsupported_operation")

        try:
            target, workspace_note = reflex.guard_workspace(target)
            if workspace_note:
                note = workspace_note
            bounded_delta, limit_note = reflex.limit_step(tuple(target[index] - current[index] for index in range(3)))
            target = tuple(current[index] + bounded_delta[index] for index in range(3))
            if limit_note and note is None:
                note = limit_note
        except ValueError as error:
            raise MotionError(str(error)) from error

        feedback.update(executed=False, requestedDeltaCm=list(delta), boundedDeltaCm=list(bounded_delta))
        proximity = _check_peer_arm_proximity(
            backend,
            current,
            target,
            active_holding=reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"},
        )
        if proximity is not None:
            prox_reason, peer_id, peer_dist = proximity
            feedback["peerArmId"] = peer_id
            if peer_dist is not None:
                feedback["peerClearanceCm"] = round(peer_dist, 2)
            else:
                feedback["peerStateMissing"] = True
            raise MotionError(prox_reason)
        distance = math.hypot(*bounded_delta)
        reached_tol = tolerance(distance, POSITION_REACHED_TOL_CM) if distance else POSITION_REACHED_TOL_CM
        settle_tol = min(reached_tol, POSITION_SETTLE_TOL_CM)
        if hasattr(reflex, "reset_stall_tracker"):
            reflex.reset_stall_tracker()
        if (self._path_check_fn is not None and observation and bounded_delta[2] < 0 and reflex.hold_state.value == "OPEN"
                and operation in {"descend", "move_to", "move_delta", "move_ee"}
                and getattr(backend, "observation_mode", None) != "vision"):
            sensor = observation.get("sensor", {})
            grasp = sensor.get("graspDepth") or {}
            if (math.hypot(*bounded_delta[:2]) > 1e-6
                    or observation.get("physicsStep") != backend.clock.physics_steps
                    or sensor.get("holdState") != "OPEN"
                    or observation.get("_snapshotHoldState") != "OPEN"
                    or grasp.get("observationId") != observation.get("observationId")):
                grasp = {}
            self.last_path_check = self._path_check_fn(grasp, delta[2], bounded_delta[2])

        directional_touch_ops = {"descend", "move_delta", "move_ee", "move_to", "align_pixel"}
        is_seating_micro_shift = bool(control_metadata and control_metadata.get("jawAxisMicroShiftCm") is not None)
        touch_guard_enabled = (operation in directional_touch_ops) and not is_seating_micro_shift
        effective_touch_threshold = threshold if operation == "descend" else reflex.touch_stop_n

        def check_directional_touch_stop() -> float | None:
            if not touch_guard_enabled:
                return None
            force_now = getattr(backend, "contact_force_n", None)
            if force_now is None:
                return None
            force_val = float(force_now)
            if force_val >= reflex.force_stop_n:
                reflex.collision_estop(force_val)
                raise MotionError("COLLISION_ESTOP")
            vec = getattr(backend, "contact_force_vector_n", None)
            if operation == "descend":
                opposing = opposing_contact_force_n((0.0, 0.0, -1.0), force_val, vec)
            else:
                opposing = opposing_contact_force_n(bounded_delta, force_val, vec)
            if opposing >= effective_touch_threshold:
                return opposing
            return None

        pre_opposing = check_directional_touch_stop()
        if pre_opposing is not None and reflex.touch_stop(operation, pre_opposing, threshold_n=effective_touch_threshold):
            feedback["contactStopOpposingN"] = round(pre_opposing, 2)
            feedback["contactStopDir"] = contact_direction_from_vector(getattr(backend, "contact_force_vector_n", None))
            return {
                "note": "CONTACT_STOP",
                "deltaCm": measured_delta(),
                "_effectiveTouchStopN": float(effective_touch_threshold),
            }

        final_position = current
        steps = max(1, math.ceil(1.0 / motion_speed))
        settle_step_cap: float | None = None
        if operation == "descend":
            settle_step_cap = DESCEND_MAX_STEP_CM
            steps = max(steps, math.ceil(abs(bounded_delta[2]) / DESCEND_MAX_STEP_CM))
        elif touch_guard_enabled and distance > 1e-6 and motion_speed <= TOUCH_GUARD_LOW_SPEED_SCALE:
            # Fine-step tactile-probe mode is strictly opt-in via explicit low speed (<= 0.2)
            # so normal open-air and transport moves (speed > 0.2) stay fast and do not burn
            # control-step budget.
            settle_step_cap = TOUCH_GUARD_MAX_STEP_CM
            steps = max(steps, math.ceil(distance / TOUCH_GUARD_MAX_STEP_CM))
        if reflex.keep_level:
            steps = max(LEVEL_RAMP_STEPS, steps)
        if reflex.keep_level:
            ramp_steps = max(1, min(LEVEL_RAMP_STEPS, math.ceil((steps + 1) / LEVEL_RAMP_STEPS)))
            ramp = [min(1.0, (index + 1) / ramp_steps, (steps - index) / ramp_steps) for index in range(steps)]
            ramp_total = sum(ramp)
        else:
            ramp = [1.0] * steps
            ramp_total = float(steps)
        completed_fraction = 0.0
        contact_stopped = False
        for index in range(steps):
            completed_fraction = 1.0 if index == steps - 1 else (completed_fraction + ramp[index] / ramp_total)
            intermediate = tuple(current[axis] + (target[axis] - current[axis]) * completed_fraction for axis in range(3))
            if settle_step_cap is not None:
                rem = math.dist(final_position, intermediate)
                if rem > settle_step_cap:
                    ratio = settle_step_cap / rem
                    intermediate = tuple(final_position[axis] + (intermediate[axis] - final_position[axis]) * ratio for axis in range(3))
            trajectory: dict[str, Any] = {
                "armTargetCm": intermediate,
                "speedScale": motion_speed * ramp[index] if reflex.keep_level else motion_speed,
                "trajectoryVelocityScale": ramp[index],
                **({"gentleTouch": True} if settle_step_cap is not None else {}),
            }
            if reflex.keep_level:
                trajectory["rpyDeg"] = reflex.correct_level_orientation(tuple(float(value) for value in backend.ee_rpy_deg))
                trajectory["keepLevel"] = True
            if control_metadata:
                trajectory.update(control_metadata)
            control = reflex.compose_control(trajectory)
            step_start_pos = tuple(float(value) for value in backend.ee_pos_cm)
            final_position = run_step(
                lambda intermediate=intermediate, control=control: backend.move_tcp(intermediate, control),
                waypoint=intermediate, orientation=control.get("rpyDeg"),
                allow_sealed_completion=index == steps - 1,
                completion_on_seal=(
                    (lambda _position, force: force >= effective_touch_threshold)
                    if operation == "descend"
                    else None
                ),
            )
            update_hold_state()
            step_opposing = check_directional_touch_stop()
            if step_opposing is not None:
                reflex.touch_stop(operation, step_opposing, threshold_n=effective_touch_threshold)
                feedback["contactStopOpposingN"] = round(step_opposing, 2)
                feedback["contactStopDir"] = contact_direction_from_vector(getattr(backend, "contact_force_vector_n", None))
                note = "CONTACT_STOP"
                contact_stopped = True
                break
            step_cmd_cm = math.dist(step_start_pos, intermediate)
            step_act_cm = step_cmd_cm - math.dist(intermediate, final_position)
            reflex.observe_motion(step_cmd_cm, step_act_cm, backend.clock.simulation_time_ms)
            if reflex.locked:
                raise MotionError(reflex.lock_reason or "HARD_STALL")
        # Closed-loop settling tail: if a real PD backend lags behind the nominal target or
        # still carries momentum, spend a bounded number of settling steps to converge cleanly
        # and damp residual velocity (zero extra steps on ideal/mock backends).
        if not contact_stopped and not backend.clock.sealed and math.dist(final_position, target) > settle_tol:
            max_settle = MAX_TRANSLATION_SETTLE_STEPS
            if settle_step_cap is not None:
                # 20Hz PD with gentle touch gain (~0.6) advances ~20% of settle_step_cap per step.
                max_settle = max(max_settle, math.ceil(math.dist(final_position, target) / (settle_step_cap * 0.15)) + 6)
            for _ in range(max_settle):
                if backend.clock.sealed:
                    break
                pos_err = math.dist(final_position, target)
                vel = getattr(backend, "ee_vel_cm_s", (0.0, 0.0, 0.0))
                vel_mag = math.sqrt(sum(float(v) * float(v) for v in vel)) if isinstance(vel, (tuple, list)) and len(vel) >= 3 else 0.0
                if pos_err <= settle_tol and vel_mag <= VELOCITY_SETTLE_TOL_CM_S:
                    break
                settle_waypoint = target
                if settle_step_cap is not None and pos_err > settle_step_cap:
                    ratio = settle_step_cap / pos_err
                    settle_waypoint = tuple(final_position[axis] + (target[axis] - final_position[axis]) * ratio for axis in range(3))
                settle_traj: dict[str, Any] = {
                    "armTargetCm": settle_waypoint,
                    "speedScale": motion_speed,
                    **({"gentleTouch": True} if settle_step_cap is not None else {}),
                }
                if reflex.keep_level:
                    settle_traj["rpyDeg"] = reflex.correct_level_orientation(tuple(float(value) for value in backend.ee_rpy_deg))
                    settle_traj["keepLevel"] = True
                if control_metadata:
                    settle_traj.update(control_metadata)
                settle_control = reflex.compose_control(settle_traj)
                step_start_pos = tuple(float(value) for value in backend.ee_pos_cm)
                final_position = run_step(
                    lambda settle_waypoint=settle_waypoint, settle_control=settle_control: backend.move_tcp(settle_waypoint, settle_control),
                    waypoint=settle_waypoint, orientation=settle_control.get("rpyDeg"), allow_sealed_completion=True,
                )
                update_hold_state()
                settle_opposing = check_directional_touch_stop()
                if settle_opposing is not None:
                    reflex.touch_stop(operation, settle_opposing, threshold_n=effective_touch_threshold)
                    feedback["contactStopOpposingN"] = round(settle_opposing, 2)
                    feedback["contactStopDir"] = contact_direction_from_vector(getattr(backend, "contact_force_vector_n", None))
                    note = "CONTACT_STOP"
                    contact_stopped = True
                    break
                step_cmd_cm = math.dist(step_start_pos, settle_waypoint)
                step_act_cm = step_cmd_cm - math.dist(settle_waypoint, final_position)
                post_err = math.dist(final_position, target)
                cur_force = float(getattr(backend, "contact_force_n", 0.0) or 0.0)
                settle_stall_floor = (
                    max(reached_tol, POSITION_REACHED_TOL_CM)
                    if cur_force < effective_touch_threshold
                    else reached_tol
                )
                if post_err <= settle_stall_floor:
                    # Within physical PD settling accuracy (free-air) or reached tolerance:
                    # settling tail is bonus damping only, never escalate static equilibrium /
                    # gravity sag on sub-cm micro-moves into a false HARD_STALL.
                    post_vel = getattr(backend, "ee_vel_cm_s", (0.0, 0.0, 0.0))
                    post_vel_mag = (
                        math.sqrt(sum(float(v) * float(v) for v in post_vel))
                        if isinstance(post_vel, (tuple, list)) and len(post_vel) >= 3
                        else 0.0
                    )
                    if post_vel_mag <= VELOCITY_SETTLE_TOL_CM_S and abs(step_act_cm) < SETTLE_STATIC_PROGRESS_TOL_CM:
                        break
                else:
                    reflex.observe_motion(step_cmd_cm, step_act_cm, backend.clock.simulation_time_ms)
                    if reflex.locked:
                        raise MotionError(reflex.lock_reason or "HARD_STALL")
        maintain_grip_after_motion()
        # If home was requested on a backend with a reference home_rpy_deg, unwind wrist yaw
        # toward home_rpy_deg so joint7 limit lockouts are cleared cleanly.
        if operation == "home":
            home_rpy = getattr(backend, "home_rpy_deg", None)
            if isinstance(home_rpy, (tuple, list)) and len(home_rpy) >= 3:
                target_home_rpy = tuple(float(v) for v in home_rpy[:3])
                for _ in range(HOME_UNWIND_MAX_STEPS):
                    if backend.clock.sealed:
                        break
                    cur_rpy = tuple(float(v) for v in backend.ee_rpy_deg)
                    if all(abs(((target_home_rpy[i] - cur_rpy[i] + 180.0) % 360.0) - 180.0) <= ROTATION_REACHED_TOL_DEG for i in range(3)):
                        break
                    ctrl = reflex.compose_control({"rpyDeg": target_home_rpy, "speedScale": motion_speed})
                    run_step(lambda: backend.orient_tcp(target_home_rpy, ctrl), orientation=target_home_rpy, allow_sealed_completion=True)
                    update_hold_state()
                if any(abs((backend.ee_rpy_deg[i] - target_home_rpy[i] + 180) % 360 - 180) > ROTATION_REACHED_TOL_DEG
                       for i in range(3)):
                    raise MotionError("orientation_not_reached")
                for _ in range(HOME_POS_RESETTLE_STEPS):
                    if backend.clock.sealed or math.dist(backend.ee_pos_cm, target) <= settle_tol:
                        break
                    pos_ctrl = reflex.compose_control({"armTargetCm": target, "rpyDeg": target_home_rpy, "speedScale": motion_speed})
                    run_step(lambda target=target, pos_ctrl=pos_ctrl: backend.move_tcp(target, pos_ctrl), waypoint=target, orientation=target_home_rpy, allow_sealed_completion=True)
                    update_hold_state()
        if not contact_stopped and math.dist(backend.ee_pos_cm, target) > reached_tol:
            raise MotionError("position_not_reached")
        output: dict[str, Any] = {
            "note": note or "COMPLETED",
            "deltaCm": measured_delta(),
            "_completedAtSeal": bool(backend.clock.sealed),
        }
        if operation == "descend" or contact_stopped:
            output["_effectiveTouchStopN"] = float(effective_touch_threshold)
        if measurement_payload is not None and getattr(backend, "observation_mode", None) != "vision":
            output["measurement"] = measurement_payload
        return output
