"""Workspace checked motion primitives and wrist camera projection."""

from __future__ import annotations

import math
import time
from typing import Any

from .maniskill_env import CameraCalibration
from .reflex_engine import ReflexEngine


class MotionError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class MotionController:
    def __init__(
        self,
        max_step_cm: float = 8.0,
        clock_ms: Any = None,
        max_observation_age_ms: float = 1500.0,
        grasp_offset_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.max_step_cm = min(10.0, float(max_step_cm))
        self.clock_ms = clock_ms or (lambda: time.monotonic() * 1000.0)
        self.max_observation_age_ms = float(max_observation_age_ms)
        self.grasp_offset_cm = tuple(float(value) for value in grasp_offset_cm)
        self.last_step_was_clamped = False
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
        if not isinstance(calibration, CameraCalibration) or calibration.T_base_cam is None:
            return (None, None)
        depth_at = getattr(calibration, "depth_at", None)
        project = getattr(calibration, "project_base_point", None)
        if not callable(depth_at) or not callable(project):
            return (None, None)
        try:
            ee_x, ee_y, ee_z = float(ee_pos_cm[0]), float(ee_pos_cm[1]), float(ee_pos_cm[2])
            if not (math.isfinite(ee_x) and math.isfinite(ee_y) and math.isfinite(ee_z)) or ee_z <= 0.5:
                return (None, None)
            t_base_cam = calibration.T_base_cam
            tx, ty, tz = float(t_base_cam[0][3]), float(t_base_cam[1][3]), float(t_base_cam[2][3])
            r02, r12, r22 = float(t_base_cam[0][2]), float(t_base_cam[1][2]), float(t_base_cam[2][2])
            cal_w = float(calibration.width)
            cal_h = float(calibration.height)
            steps = max(1, int(round(ee_z / 0.5)))
            for idx in range(steps + 1):
                z_cand = max(0.0, ee_z - 0.5 * idx)
                cam_z_cand = r02 * (ee_x - tx) + r12 * (ee_y - ty) + r22 * (z_cand - tz)
                if cam_z_cand <= 0.5:
                    continue
                try:
                    u_cand, v_cand = project((ee_x, ee_y, z_cand))
                except (TypeError, ValueError):
                    continue
                if not (0.0 <= float(u_cand) < cal_w and 0.0 <= float(v_cand) < cal_h):
                    continue
                d_img = depth_at(float(u_cand), float(v_cand))
                if isinstance(d_img, (int, float)) and math.isfinite(float(d_img)) and float(d_img) > 0.5:
                    if cam_z_cand >= float(d_img) - 0.3:
                        surface_z = round(z_cand, 2)
                        clearance = round(max(0.0, ee_z - z_cand), 2)
                        return (surface_z, clearance)
        except (TypeError, ValueError, IndexError):
            pass
        return (None, None)

    def deproject_pixel(
        self,
        u: float,
        v: float,
        observation: dict[str, Any],
        current_tcp_cm: tuple[float, float, float] | None = None,
        max_observation_age_ms: float | None = None,
    ) -> dict[str, Any]:
        calibration = observation.get("calibration")
        if not isinstance(calibration, CameraCalibration):
            raise MotionError("calibration_missing")
        if calibration.T_base_cam is None or calibration.fx <= 0 or calibration.fy <= 0:
            raise MotionError("calibration_missing")
        if not (0 <= float(u) < calibration.width and 0 <= float(v) < calibration.height):
            raise MotionError("pixel_out_of_bounds")
        capture_ms = observation.get("captureMonoMs")
        if capture_ms is None:
            raise MotionError("observation_timestamp_missing")
        max_age = self.max_observation_age_ms if max_observation_age_ms is None else float(max_observation_age_ms)
        if self.clock_ms() - float(capture_ms) > max_age:
            raise MotionError("observation_stale")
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
        if len(neighbors) >= 7 and spread <= 1.0:
            confidence = "high"
        elif len(neighbors) >= 4 and spread <= 3.0:
            confidence = "medium"
        else:
            confidence = "low"

        full_u = float(u) / calibration.scale_x + calibration.crop_x
        full_v = float(v) / calibration.scale_y + calibration.crop_y
        camera_point = (
            (full_u - calibration.cx) * float(depth) / calibration.fx,
            (full_v - calibration.cy) * float(depth) / calibration.fy,
            float(depth),
            1.0,
        )
        base_point = tuple(
            sum(calibration.T_base_cam[row][column] * camera_point[column] for column in range(4))
            for row in range(3)
        )
        if current_tcp_cm is None:
            sensor = observation.get("sensor", {})
            current_tcp_cm = tuple(float(value) for value in sensor.get("eePosCm", (0.0, 0.0, 0.0)))
        tcp_z = float(current_tcp_cm[2])
        surface_z = float(base_point[2])
        if surface_z >= tcp_z - 0.5:
            confidence = "self_occluded"
        return {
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
    ) -> tuple[float, float, float]:
        self.last_step_was_clamped = False
        self.last_measurement = None
        measurement = self.deproject_pixel(
            u,
            v,
            observation,
            current_tcp_cm=current_tcp_cm,
            max_observation_age_ms=max_observation_age_ms,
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
    ) -> dict[str, Any]:
        args = list(arguments)
        current = tuple(float(value) for value in backend.ee_pos_cm)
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

        def run_step(
            apply_step: Any,
            allow_sealed_completion: bool = False,
            completion_on_seal: Any = None,
        ) -> tuple[float, float, float]:
            if cancel_event is not None and cancel_event.is_set():
                reflex.cancel_arm_trajectory()
                raise MotionError("preempted")
            if reflex.locked:
                raise MotionError("reflex_locked")
            if backend.clock.sealed:
                raise MotionError("episode_sealed")
            previous_position = tuple(float(value) for value in backend.ee_pos_cm)
            if not apply_step():
                raise MotionError("budget_exhausted")
            actual_position = tuple(float(value) for value in backend.ee_pos_cm)
            force_value = getattr(backend, "contact_force_n", 0.0)
            force = 0.0 if force_value is None else float(force_value)
            if force >= reflex.force_stop_n:
                residual_displacement = tuple(
                    actual_position[axis] - previous_position[axis] for axis in range(3)
                )
                reflex.collision_estop(force, residual_displacement)
                raise MotionError("COLLISION_ESTOP")
            if backend.clock.sealed and not allow_sealed_completion and not (
                completion_on_seal is not None and completion_on_seal(actual_position, force)
            ):
                raise MotionError("episode_sealed")
            return actual_position

        def update_hold_state() -> None:
            if reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}:
                left_force = getattr(backend, "left_finger_contact_force_n", None)
                right_force = getattr(backend, "right_finger_contact_force_n", None)
                if (
                    (
                        not bool(getattr(backend, "grasped", False))
                        or (
                            left_force is not None
                            and right_force is not None
                            and float(left_force) + float(right_force) == 0.0
                            and getattr(backend, "_slip_started_ms", None) is None
                        )
                    )
                    and (left_force is None or right_force is None or float(left_force) + float(right_force) < 0.5)
                ):
                    left_force = None
                    right_force = None
                reflex.update_hold_feedback(
                    bool(getattr(backend, "grasped", False)),
                    float(getattr(backend, "grip_width_cm", 0.0)),
                    backend.clock.simulation_time_ms,
                    left_force_n=None if left_force is None else float(left_force),
                    right_force_n=None if right_force is None else float(right_force),
                    width_contraction_rate_cm_s=float(getattr(backend, "width_contraction_rate_cm_s", 0.0)),
                )
                squeeze_setter = getattr(backend, "set_squeeze_target_n", None)
                if reflex.force_calibration_verified and callable(squeeze_setter):
                    squeeze_setter(reflex.commanded_squeeze_target_n)
                if reflex.locked:
                    raise MotionError(reflex.lock_reason or "reflex_locked")

        def maintain_grip_after_motion() -> None:
            if reflex.hold_state.value != "SLIP_COMPENSATING":
                return
            for _ in range(5):
                if not backend.step_control():
                    break
                update_hold_state()
                if reflex.hold_state.value != "SLIP_COMPENSATING":
                    break

        if operation == "measure_pixel":
            if observation is None or len(args) != 2:
                raise MotionError("invalid_arguments")
            pixel_values = validate_numbers(args[:2])
            max_age = max(self.max_observation_age_ms, 15000.0) if getattr(getattr(backend, "clock", None), "mode", None) == "paused" else self.max_observation_age_ms
            try:
                measurement = self.deproject_pixel(
                    pixel_values[0],
                    pixel_values[1],
                    observation,
                    current_tcp_cm=current,
                    max_observation_age_ms=max_age,
                )
                return {"note": "MEASURED", "measurement": measurement, "_readOnly": True}
            except MotionError as error:
                if error.reason == "depth_invalid":
                    return {
                        "note": "UNKNOWN",
                        "measurement": {
                            "u": round(pixel_values[0], 1),
                            "v": round(pixel_values[1], 1),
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

        measurement_payload: dict[str, Any] | None = None
        if operation == "align_pixel":
            if observation is None or len(args) != 2:
                raise MotionError("calibration_missing")
            max_age = max(self.max_observation_age_ms, 15000.0) if getattr(getattr(backend, "clock", None), "mode", None) == "paused" else self.max_observation_age_ms
            delta = self.align_pixel(float(args[0]), float(args[1]), observation, current, max_observation_age_ms=max_age)
            measurement_payload = dict(self.last_measurement) if self.last_measurement is not None else None
            if self.last_step_was_clamped:
                reflex.mark_step_clamped()
                note = "STEP_CLAMPED"
            target = tuple(current[index] + delta[index] for index in range(3))
        elif operation == "move_delta":
            if len(args) < 3:
                raise MotionError("invalid_arguments")
            delta = tuple(validate_numbers(args[:3]))
            if len(args) > 3:
                motion_speed = min(motion_speed, max(0.01, validate_numbers(args[3:4])[0]))
            target = tuple(current[index] + delta[index] for index in range(3))
        elif operation == "move_ee":
            if len(args) < 3:
                raise MotionError("invalid_arguments")
            local = tuple(validate_numbers(args[:3]))
            if len(args) > 3:
                motion_speed = min(motion_speed, max(0.01, validate_numbers(args[3:4])[0]))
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
            if len(args) < 3:
                raise MotionError("invalid_arguments")
            target = tuple(validate_numbers(args[:3]))
            if len(args) > 3:
                motion_speed = min(motion_speed, max(0.01, validate_numbers(args[3:4])[0]))
            delta = tuple(target[index] - current[index] for index in range(3))
        elif operation == "descend":
            if not args:
                raise MotionError("invalid_arguments")
            descend_values = validate_numbers(args[:2])
            if len(descend_values) >= 2 and descend_values[1] <= 0:
                raise MotionError("invalid_arguments")
            delta = (0.0, 0.0, descend_values[0])
            target = tuple(current[index] + delta[index] for index in range(3))
            threshold = reflex.touch_stop_n if len(descend_values) < 2 else min(reflex.touch_stop_n, descend_values[1])
        elif operation == "home":
            target = (0.0, 0.0, 20.0)
            delta = tuple(target[index] - current[index] for index in range(3))
            home_rpy = getattr(backend, "home_rpy_deg", None)
            if isinstance(home_rpy, (tuple, list)) and len(home_rpy) >= 3:
                control_metadata = dict(control_metadata or {})
                control_metadata["rpyDeg"] = tuple(float(v) for v in home_rpy[:3])
        elif operation == "rotate":
            if len(args) != 1:
                raise MotionError("invalid_arguments")
            yaw_delta = validate_numbers(args)[0]
            initial_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            expected_yaw = ((initial_rpy[2] + yaw_delta + 180.0) % 360.0) - 180.0
            angle_step_deg = math.degrees(0.1)
            steps = max(1, math.ceil(1.0 / motion_speed), math.ceil(abs(yaw_delta) / angle_step_deg))
            max_steps = max(steps + 6, math.ceil(abs(yaw_delta) / 2.0) + 8)
            for step_index in range(max_steps):
                current_yaw = float(backend.ee_rpy_deg[2])
                remaining = ((expected_yaw - current_yaw + 180.0) % 360.0) - 180.0
                if step_index > 0 and abs(remaining) <= 0.8:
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
                    allow_sealed_completion=step_index >= steps - 1,
                )
                update_hold_state()
            maintain_grip_after_motion()
            actual_yaw = float(backend.ee_rpy_deg[2])
            if abs((actual_yaw - expected_yaw + 180.0) % 360.0 - 180.0) > 3.0:
                raise MotionError("orientation_not_reached")
            return {"note": "COMPLETED", "deltaCm": [0.0, 0.0, 0.0], "_completedAtSeal": bool(backend.clock.sealed)}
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
            maximum_axis_delta = max(abs(value) for value in shortest_deltas)
            angle_step_deg = math.degrees(0.1)
            steps = max(1, math.ceil(1.0 / motion_speed), math.ceil(maximum_axis_delta / angle_step_deg))
            for index in range(1, steps + 9):
                if index <= steps:
                    intermediate = tuple(current_rpy[axis] + shortest_deltas[axis] * index / steps for axis in range(3))
                else:
                    actual_now = tuple(float(value) for value in backend.ee_rpy_deg)
                    if all(abs((actual_now[axis] - target_rpy[axis] + 180.0) % 360.0 - 180.0) <= 0.8 for axis in range(3)):
                        break
                    intermediate = target_rpy
                controlled_rpy = reflex.correct_level_orientation(intermediate) if reflex.keep_level else intermediate
                control = reflex.compose_control({"rpyDeg": controlled_rpy, "speedScale": motion_speed, "keepLevel": reflex.keep_level})
                run_step(
                    lambda controlled_rpy=controlled_rpy, control=control: backend.orient_tcp(controlled_rpy, control),
                    allow_sealed_completion=index >= steps,
                )
                update_hold_state()
            maintain_grip_after_motion()
            actual_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            if any(abs((actual_rpy[axis] - target_rpy[axis] + 180.0) % 360.0 - 180.0) > 3.0 for axis in range(3)):
                raise MotionError("orientation_not_reached")
            return {"note": "COMPLETED", "deltaCm": [0.0, 0.0, 0.0], "_completedAtSeal": bool(backend.clock.sealed)}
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

        if operation == "descend":
            contact_force = backend.contact_force_at(target[2])
            if target[2] <= backend.z_table_cm + 0.5 and contact_force >= threshold:
                target = (target[0], target[1], backend.z_table_cm + 0.5)
                bounded_delta = tuple(target[index] - current[index] for index in range(3))
                note = "CONTACT_STOP"

        margin = getattr(backend, "min_joint_margin_deg", None)
        if margin is not None:
            is_retreat = operation == "home" or (
                bounded_delta[2] > 0.5 and math.hypot(bounded_delta[0], bounded_delta[1]) <= bounded_delta[2]
            )
            if not is_retreat:
                try:
                    reflex.guard_joint_margin(float(margin))
                except ValueError as error:
                    raise MotionError(str(error)) from error
        final_position = current
        steps = max(1, math.ceil(1.0 / motion_speed))
        if operation == "descend":
            steps = max(steps, math.ceil(abs(bounded_delta[2]) / 1.5))
        if reflex.keep_level:
            steps = max(3, steps)
        if reflex.keep_level:
            ramp_steps = max(1, min(3, math.ceil((steps + 1) / 3.0)))
            ramp = [min(1.0, (index + 1) / ramp_steps, (steps - index) / ramp_steps) for index in range(steps)]
            ramp_total = sum(ramp)
        else:
            ramp = [1.0] * steps
            ramp_total = float(steps)
        completed_fraction = 0.0
        contact_stopped = False
        for index in range(steps):
            completed_fraction += ramp[index] / ramp_total
            intermediate = tuple(current[axis] + (target[axis] - current[axis]) * completed_fraction for axis in range(3))
            trajectory: dict[str, Any] = {
                "armTargetCm": intermediate,
                "speedScale": motion_speed * ramp[index] if reflex.keep_level else motion_speed,
                "trajectoryVelocityScale": ramp[index],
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
                allow_sealed_completion=index == steps - 1,
                completion_on_seal=(
                    (lambda _position, force: force >= threshold)
                    if operation == "descend"
                    else None
                ),
            )
            step_cmd_cm = math.dist(step_start_pos, intermediate)
            step_act_cm = math.dist(step_start_pos, final_position)
            reflex.observe_motion(step_cmd_cm, step_act_cm, backend.clock.simulation_time_ms)
            if reflex.locked:
                raise MotionError(reflex.lock_reason or "HARD_STALL")
            update_hold_state()
            force_value = getattr(backend, "contact_force_n", 0.0)
            contact_force = 0.0 if force_value is None else float(force_value)
            if operation == "descend" and contact_force >= threshold:
                reflex.touch_stop("descend", backend.contact_force_n, threshold_n=threshold)
                note = "CONTACT_STOP"
                contact_stopped = True
                break
        # Closed-loop settling tail: if a real PD backend lags behind the nominal target or
        # still carries momentum, spend a bounded number of settling steps to converge cleanly
        # and damp residual velocity (zero extra steps on ideal/mock backends).
        if not contact_stopped and not backend.clock.sealed and math.dist(final_position, target) > 0.35:
            for _ in range(8):
                if backend.clock.sealed:
                    break
                pos_err = math.dist(final_position, target)
                vel = getattr(backend, "ee_vel_cm_s", (0.0, 0.0, 0.0))
                vel_mag = math.sqrt(sum(float(v) * float(v) for v in vel)) if isinstance(vel, (tuple, list)) and len(vel) >= 3 else 0.0
                if pos_err <= 0.35 and vel_mag <= 3.0:
                    break
                settle_traj: dict[str, Any] = {"armTargetCm": target, "speedScale": motion_speed}
                if reflex.keep_level:
                    settle_traj["rpyDeg"] = reflex.correct_level_orientation(tuple(float(value) for value in backend.ee_rpy_deg))
                    settle_traj["keepLevel"] = True
                if control_metadata:
                    settle_traj.update(control_metadata)
                settle_control = reflex.compose_control(settle_traj)
                step_start_pos = tuple(float(value) for value in backend.ee_pos_cm)
                final_position = run_step(
                    lambda target=target, settle_control=settle_control: backend.move_tcp(target, settle_control),
                    allow_sealed_completion=True,
                )
                step_cmd_cm = math.dist(step_start_pos, target)
                step_act_cm = math.dist(step_start_pos, final_position)
                reflex.observe_motion(step_cmd_cm, step_act_cm, backend.clock.simulation_time_ms)
                if reflex.locked:
                    raise MotionError(reflex.lock_reason or "HARD_STALL")
                update_hold_state()
                force_value = getattr(backend, "contact_force_n", 0.0)
                contact_force = 0.0 if force_value is None else float(force_value)
                if operation == "descend" and contact_force >= threshold:
                    reflex.touch_stop("descend", backend.contact_force_n, threshold_n=threshold)
                    note = "CONTACT_STOP"
                    break
        maintain_grip_after_motion()
        # If home was requested on a backend with a reference home_rpy_deg, unwind wrist yaw
        # toward home_rpy_deg so joint7 limit lockouts are cleared cleanly.
        if operation == "home" and not backend.clock.sealed:
            home_rpy = getattr(backend, "home_rpy_deg", None)
            if isinstance(home_rpy, (tuple, list)) and len(home_rpy) >= 3:
                target_home_rpy = tuple(float(v) for v in home_rpy[:3])
                for _ in range(45):
                    if backend.clock.sealed:
                        break
                    cur_rpy = tuple(float(v) for v in backend.ee_rpy_deg)
                    if all(abs(((target_home_rpy[i] - cur_rpy[i] + 180.0) % 360.0) - 180.0) <= 3.0 for i in range(3)):
                        break
                    ctrl = reflex.compose_control({"rpyDeg": target_home_rpy, "speedScale": motion_speed})
                    if not backend.orient_tcp(target_home_rpy, ctrl):
                        break
        actual_delta = tuple(final_position[index] - current[index] for index in range(3))
        output: dict[str, Any] = {
            "note": note or "COMPLETED",
            "deltaCm": list(actual_delta),
            "_completedAtSeal": bool(backend.clock.sealed),
        }
        if measurement_payload is not None:
            output["measurement"] = measurement_payload
        return output
