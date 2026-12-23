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
        offset = self.grasp_offset_cm if grasp_offset_cm is None else tuple(float(value) for value in grasp_offset_cm)
        delta = (base_point[0] - current_tcp_cm[0] + offset[0], base_point[1] - current_tcp_cm[1] + offset[1], 0.0)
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

        if operation == "align_pixel":
            if observation is None or len(args) != 2:
                raise MotionError("calibration_missing")
            max_age = max(self.max_observation_age_ms, 15000.0) if getattr(getattr(backend, "clock", None), "mode", None) == "paused" else self.max_observation_age_ms
            delta = self.align_pixel(float(args[0]), float(args[1]), observation, current, max_observation_age_ms=max_age)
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
            delta = (0.0, 0.0, descend_values[0])
            target = tuple(current[index] + delta[index] for index in range(3))
            threshold = reflex.touch_stop_n if len(descend_values) < 2 else min(reflex.touch_stop_n, descend_values[1])
            contact_force = backend.contact_force_at(target[2])
            if target[2] <= backend.z_table_cm + 0.5 and contact_force >= threshold:
                target = (target[0], target[1], backend.z_table_cm + 0.5)
                note = "CONTACT_STOP"
        elif operation == "home":
            target = (0.0, 0.0, 20.0)
            delta = tuple(target[index] - current[index] for index in range(3))
        elif operation == "rotate":
            if len(args) != 1:
                raise MotionError("invalid_arguments")
            yaw_delta = validate_numbers(args)[0]
            initial_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            angle_step_deg = math.degrees(0.1)
            steps = max(1, math.ceil(1.0 / motion_speed), math.ceil(abs(yaw_delta) / angle_step_deg))
            per_step = yaw_delta / steps
            for step_index in range(steps):
                trajectory: dict[str, Any] = {"yawDeltaDeg": per_step, "speedScale": motion_speed}
                if reflex.keep_level:
                    trajectory["rpyDeg"] = reflex.correct_level_orientation(tuple(float(value) for value in backend.ee_rpy_deg))
                    trajectory["keepLevel"] = True
                control = reflex.compose_control(trajectory)
                run_step(
                    lambda per_step=per_step, control=control: backend.rotate_tcp(per_step, control),
                    allow_sealed_completion=step_index == steps - 1,
                )
                update_hold_state()
            maintain_grip_after_motion()
            expected_yaw = initial_rpy[2] + yaw_delta
            actual_yaw = float(backend.ee_rpy_deg[2])
            if abs((actual_yaw - expected_yaw + 180.0) % 360.0 - 180.0) > 1.0:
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
            for index in range(1, steps + 1):
                intermediate = tuple(current_rpy[axis] + shortest_deltas[axis] * index / steps for axis in range(3))
                controlled_rpy = reflex.correct_level_orientation(intermediate) if reflex.keep_level else intermediate
                control = reflex.compose_control({"rpyDeg": controlled_rpy, "speedScale": motion_speed, "keepLevel": reflex.keep_level})
                run_step(
                    lambda controlled_rpy=controlled_rpy, control=control: backend.orient_tcp(controlled_rpy, control),
                    allow_sealed_completion=index == steps,
                )
                update_hold_state()
            maintain_grip_after_motion()
            actual_rpy = tuple(float(value) for value in backend.ee_rpy_deg)
            if any(abs((actual_rpy[axis] - target_rpy[axis] + 180.0) % 360.0 - 180.0) > 1.0 for axis in range(3)):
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

        margin = getattr(backend, "min_joint_margin_deg", None)
        if margin is not None:
            is_retreat = operation == "home" or (
                delta[2] > 0.5 and math.hypot(delta[0], delta[1]) <= delta[2]
            )
            if not is_retreat:
                try:
                    reflex.guard_joint_margin(float(margin))
                except ValueError as error:
                    raise MotionError(str(error)) from error
        final_position = current
        steps = max(1, math.ceil(1.0 / motion_speed))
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
                break
        maintain_grip_after_motion()
        actual_delta = tuple(final_position[index] - current[index] for index in range(3))
        return {"note": note or "COMPLETED", "deltaCm": list(actual_delta), "_completedAtSeal": bool(backend.clock.sealed)}
