"""Deterministic local grip and protective reflexes."""

from __future__ import annotations

import math
import time
from enum import Enum
from typing import Any, Callable

from ..config.motion import DEFAULT_MAX_STEP_CM, HARD_MAX_STEP_CM
from ..config.motion import STALL_PROGRESS_FRACTION, STALL_WINDOW_MS, STALL_WINDOWS_TO_LOCK
from ..config.perception import (GRIP_SIGNAL_FLOOR_N, GRASP_MIN_WIDTH_CM, GRASP_MAX_WIDTH_CM, SEAT_CONTACT_N, SEAT_FREE_N, SLIP_CONTRACTION_CM_S)
from ..config.safety import (
    DEFAULT_FORCE_STOP_N,
    DEFAULT_GRIP_FORCE_CAP_N,
    DEFAULT_TOUCH_STOP_N,
    RECOVERY_FORCE_FLOOR_N,
    RECOVERY_FORCE_HYSTERESIS_RATIO,
    TABLE_CLEARANCE_FLOOR_CM,
    WORKSPACE_CLAMP_TOLERANCE_CM,
)
from ..config.timing import DEFAULT_WATCHDOG_TIMEOUT_MS


HOLD_PROFILE_BOUNDS: dict[str, dict[str, float]] = {
    "fragile": {"F_min": 0.8, "F_target": 1.5, "F_max": 3.0, "max_seat_shift_cm": 1.0},
    "normal": {"F_min": 1.5, "F_target": 3.5, "F_max": 8.0, "max_seat_shift_cm": 1.5},
    "firm": {"F_min": 3.0, "F_target": 6.0, "F_max": 14.0, "max_seat_shift_cm": 1.5},
}

SEAT_MICRO_SHIFT_CM = 0.15
SEAT_STEP_BUDGET = 12
SLIP_FORCE_DROP_RATIO = 0.75
SLIP_LOSS_TIMEOUT_MS = 150.0
SLIP_SQUEEZE_STEP_N = 0.35


class HoldState(str, Enum):
    OPEN = "OPEN"
    CLOSING = "CLOSING"
    COMPLIANT_SEAT = "COMPLIANT_SEAT"
    HOLDING = "HOLDING"
    SLIP_COMPENSATING = "SLIP_COMPENSATING"
    RELEASING = "RELEASING"
    EMPTY = "EMPTY"
    LOST = "LOST"


class ReflexEngine:
    def __init__(
        self,
        max_step_cm: float = DEFAULT_MAX_STEP_CM,
        speed_scale: float = 1.0,
        force_stop_n: float = DEFAULT_FORCE_STOP_N,
        touch_stop_n: float = DEFAULT_TOUCH_STOP_N,
        workspace: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            (-50.0, 50.0), (-50.0, 50.0), (TABLE_CLEARANCE_FLOOR_CM, 60.0)
        ),
        z_table_cm: float = 0.0,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        clock_ms: Callable[[], float] | None = None,
        force_calibration_verified: bool = False,
        local_grip_force_cap_n: float = DEFAULT_GRIP_FORCE_CAP_N,
    ) -> None:
        self.local_max_step_cm = min(HARD_MAX_STEP_CM, float(max_step_cm))
        self.local_speed_scale = min(1.0, float(speed_scale))
        self.local_force_stop_n = float(force_stop_n)
        self.local_grip_force_cap_n = max(0.0, float(local_grip_force_cap_n))
        self.local_touch_stop_n = float(touch_stop_n)
        self.workspace = workspace
        self.z_table_cm = float(z_table_cm)
        self.max_step_cm = self.local_max_step_cm
        self.speed_scale = self.local_speed_scale
        self.force_stop_n = self.local_force_stop_n
        self.touch_stop_n = self.local_touch_stop_n
        self.hold_state = HoldState.OPEN
        self.hold_profile = "off"
        self.locked = False
        self.lock_id: str | None = None
        self.lock_reason: str | None = None
        self.active_lock_causes: set[str] = set()
        self.lock_cleared = False
        self.lock_mono_ms: float | None = None
        self.residual_displacement_cm = (0.0, 0.0, 0.0)
        self._lock_sequence = 0
        self._lock_id_allocator: Callable[[], str] | None = None
        self._event_metadata_provider: Callable[[], dict[str, Any]] | None = None
        self._event_sink = event_sink
        self._clock_ms = clock_ms or (lambda: time.monotonic() * 1000.0)
        self.events: list[dict[str, Any]] = []
        self._hold_loss_since_ms: float | None = None
        self._last_heartbeat_ms = 0.0
        self.watchdog_timeout_ms = DEFAULT_WATCHDOG_TIMEOUT_MS
        self._last_watchdog_lock: str | None = None
        self._stall_count = 0
        self._stall_started_ms: float | None = None
        self.force_calibration_verified = bool(force_calibration_verified)
        self.degraded_mode: str | None = None
        self.keep_level = False
        self.level_reference_rpy_deg: tuple[float, float] | None = None
        self.seat_shift_cm = 0.0
        self.seat_shift_total_cm = 0.0
        self.seating_steps = 0
        self.latched_grip_force_n = 0.0
        self.current_grip_force_n = 0.0
        self.commanded_squeeze_target_n = 0.0
        self._slip_started_ms: float | None = None
        self._compensation_force_drop_detected = False
        self._last_compensation_detection_ms: float | None = None
        self._last_grip_width_cm: float | None = None
        self._last_width_sample_ms: float | None = None
        self.metrics = self._new_metrics()
        self._refresh_degraded_mode()

    @staticmethod
    def _new_metrics() -> dict[str, int | float | str | None]:
        return {
            "compensationSuccessCount": 0,
            "falseCompensationCount": 0,
            "dropCount": 0,
            "responseLatencyMs": None,
            "degradedMode": None,
        }

    def _refresh_degraded_mode(self) -> None:
        self.degraded_mode = None if self.force_calibration_verified else "position_hold_baseline"
        if hasattr(self, "metrics"):
            self.metrics["degradedMode"] = self.degraded_mode

    @property
    def force_calibration_verified(self) -> bool:
        return self._force_calibration_verified

    @force_calibration_verified.setter
    def force_calibration_verified(self, verified: bool) -> None:
        self._force_calibration_verified = bool(verified)
        if hasattr(self, "degraded_mode"):
            self.degraded_mode = None if self._force_calibration_verified else "position_hold_baseline"
        if hasattr(self, "metrics"):
            self.metrics["degradedMode"] = self.degraded_mode

    def bounds_for_profile(self, profile_name: str) -> dict[str, float]:
        profile = HOLD_PROFILE_BOUNDS.get(profile_name)
        if profile is None:
            return {}
        maximum = min(profile["F_max"], self.local_grip_force_cap_n, self.force_stop_n)
        minimum = min(profile["F_min"], maximum)
        return {
            "F_min": minimum,
            "F_target": min(profile["F_target"], maximum),
            "F_max": maximum,
            "max_seat_shift_cm": profile["max_seat_shift_cm"],
        }

    @property
    def hold_bounds(self) -> dict[str, float]:
        return self.bounds_for_profile(self.hold_profile)

    def set_force_calibration_verified(self, verified: bool) -> None:
        self.force_calibration_verified = bool(verified)
        self._refresh_degraded_mode()

    def set_level_reference(self, rpy_deg: tuple[float, float, float] | list[float] | None) -> None:
        self.keep_level = rpy_deg is not None
        self.level_reference_rpy_deg = None if rpy_deg is None else (float(rpy_deg[0]), float(rpy_deg[1]))

    def correct_level_orientation(self, current_rpy_deg: tuple[float, float, float]) -> tuple[float, float, float]:
        if not self.keep_level or self.level_reference_rpy_deg is None:
            return tuple(float(value) for value in current_rpy_deg)
        return (self.level_reference_rpy_deg[0], self.level_reference_rpy_deg[1], float(current_rpy_deg[2]))

    def get_state(self) -> dict[str, Any]:
        return {
            "holdState": self.hold_state.value,
            "holdProfile": self.hold_profile,
            "forceCalibrationVerified": self.force_calibration_verified,
            "degradedMode": self.degraded_mode,
            "holdBounds": dict(self.hold_bounds),
            "seatShiftCm": self.seat_shift_cm,
            "seatShiftTotalCm": self.seat_shift_total_cm,
            "latchedGripForceN": self.latched_grip_force_n,
            "currentGripForceN": self.current_grip_force_n,
            "commandedSqueezeTargetN": self.commanded_squeeze_target_n,
            "keepLevel": self.keep_level,
            "levelReferenceRpyDeg": None if self.level_reference_rpy_deg is None else list(self.level_reference_rpy_deg),
            "locked": self.locked,
            "lockId": self.lock_id,
        }

    def get_metrics(self) -> dict[str, int | float | str | None]:
        return dict(self.metrics)

    def reset_episode(self) -> None:
        """Clear episode state while retaining process-wide lock ID numbering."""
        self.max_step_cm = self.local_max_step_cm
        self.speed_scale = self.local_speed_scale
        self.force_stop_n = self.local_force_stop_n
        self.touch_stop_n = self.local_touch_stop_n
        self.hold_state = HoldState.OPEN
        self.hold_profile = "off"
        self.locked = False
        self.lock_id = None
        self.lock_reason = None
        self.active_lock_causes.clear()
        self.lock_cleared = False
        self.lock_mono_ms = None
        self.residual_displacement_cm = (0.0, 0.0, 0.0)
        self._hold_loss_since_ms = None
        self._last_watchdog_lock = None
        self._stall_count = 0
        self._stall_started_ms = None
        self.seat_shift_cm = 0.0
        self.seat_shift_total_cm = 0.0
        self.seating_steps = 0
        self.latched_grip_force_n = 0.0
        self.current_grip_force_n = 0.0
        self.commanded_squeeze_target_n = 0.0
        self._slip_started_ms = None
        self._compensation_force_drop_detected = False
        self._last_compensation_detection_ms = None
        self._last_grip_width_cm = None
        self._last_width_sample_ms = None
        self.metrics = self._new_metrics()
        self.keep_level = False
        self.level_reference_rpy_deg = None
        self._refresh_degraded_mode()
        self.events.clear()

    def set_clock(self, clock_ms: Callable[[], float]) -> None:
        self._clock_ms = clock_ms

    def set_lock_id_allocator(self, allocator: Callable[[], str] | None) -> None:
        self._lock_id_allocator = allocator

    def set_event_metadata_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        self._event_metadata_provider = provider

    def _emit(self, code: str, severity: str = "MINOR", **details: Any) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if self._event_metadata_provider is not None:
            provided = self._event_metadata_provider()
            if isinstance(provided, dict):
                meta.update(provided)
        event = {**meta, "type": "reflex_event", "code": code, "severity": severity, **details}
        self.events.append(event)
        if self._event_sink is not None:
            self._event_sink(event)
        return event

    def apply_goal_constraints(self, constraints: dict[str, Any] | None) -> dict[str, float | str | bool]:
        constraints = constraints or {}
        def get_positive_number(name: str, default: float) -> float:
            try:
                value = float(constraints.get(name, default))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid_constraint:{name}") from error
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid_constraint:{name}")
            return value

        max_step = min(self.local_max_step_cm, HARD_MAX_STEP_CM, get_positive_number("maxStepCm", self.local_max_step_cm))
        speed_scale = min(self.local_speed_scale, get_positive_number("speedScale", self.local_speed_scale))
        force_stop = min(self.local_force_stop_n, get_positive_number("forceStopN", self.local_force_stop_n))
        touch_stop = min(self.local_touch_stop_n, get_positive_number("touchStopN", self.local_touch_stop_n))
        profile = constraints.get("holdProfile")
        if profile is not None and profile not in {"off", "fragile", "normal", "firm"}:
            raise ValueError("invalid_constraint:holdProfile")
        self.max_step_cm = max_step
        self.speed_scale = speed_scale
        self.force_stop_n = force_stop
        self.touch_stop_n = touch_stop
        self.keep_level = bool(constraints.get("keepLevel", False))
        if not self.keep_level:
            self.level_reference_rpy_deg = None
        if profile is not None and self.hold_state in {HoldState.OPEN, HoldState.EMPTY}:
            self.hold_profile = str(profile)
        return {
            "maxStepCm": self.max_step_cm,
            "speedScale": self.speed_scale,
            "forceStopN": self.force_stop_n,
            "touchStopN": self.touch_stop_n,
            "holdProfile": self.hold_profile,
            "keepLevel": self.keep_level,
        }

    @staticmethod
    def finger_forces(backend) -> tuple[float | None, float | None]:
        getter = getattr(backend, "get_finger_contact_forces", None)
        if callable(getter):
            values = getter()
            if isinstance(values, (tuple, list)) and len(values) >= 2:
                return (
                    None if values[0] is None else float(values[0]),
                    None if values[1] is None else float(values[1]),
                )
        left = getattr(backend, "left_finger_contact_force_n", None)
        right = getattr(backend, "right_finger_contact_force_n", None)
        return (
            None if left is None else float(left),
            None if right is None else float(right),
        )

    def update_from_backend(self, backend) -> HoldState:
        left_force, right_force = self.finger_forces(backend)
        if (
            (
                not bool(getattr(backend, "grasped", False))
                or (
                    left_force is not None
                    and right_force is not None
                    and left_force + right_force == 0.0
                    and getattr(backend, "_slip_started_ms", None) is None
                )
            )
            and (left_force is None or right_force is None or left_force + right_force < GRIP_SIGNAL_FLOOR_N)
        ):
            left_force = None
            right_force = None
        state = self.update_hold_feedback(
            bool(getattr(backend, "grasped", False)),
            float(getattr(backend, "grip_width_cm", 0.0)),
            backend.clock.simulation_time_ms,
            left_force_n=left_force,
            right_force_n=right_force,
            width_contraction_rate_cm_s=float(getattr(backend, "width_contraction_rate_cm_s", 0.0)),
        )
        setter = getattr(backend, "set_squeeze_target_n", None)
        if self.force_calibration_verified and callable(setter):
            setter(self.commanded_squeeze_target_n)
        return state

    def activate_hold(
        self,
        profile: str,
        grip_width_cm: float,
        contact_confirmed: bool,
        *,
        left_force_n: float | None = None,
        right_force_n: float | None = None,
        simulation_time_ms: float = 0.0,
    ) -> HoldState:
        if self.locked:
            raise RuntimeError("reflex lock prevents grip state changes")
        if profile not in HOLD_PROFILE_BOUNDS:
            raise ValueError("hold profile must be fragile, normal, or firm")
        self.hold_profile = profile
        self.hold_state = HoldState.CLOSING
        self._hold_loss_since_ms = None
        self.seat_shift_cm = 0.0
        self.seat_shift_total_cm = 0.0
        self.seating_steps = 0
        self._slip_started_ms = None
        self.commanded_squeeze_target_n = self.hold_bounds["F_target"]
        self._last_grip_width_cm = float(grip_width_cm)
        self._last_width_sample_ms = float(simulation_time_ms)
        if not self.force_calibration_verified:
            self.hold_state = HoldState.HOLDING if contact_confirmed and GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM else HoldState.EMPTY
            return self.hold_state

        if left_force_n is None and right_force_n is None and contact_confirmed and GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM:
            left_force_n = right_force_n = self.hold_bounds["F_target"] / 2.0
        left = max(0.0, float(left_force_n or 0.0))
        right = max(0.0, float(right_force_n or 0.0))
        self.current_grip_force_n = left + right
        if (left >= SEAT_CONTACT_N and right < SEAT_FREE_N) or (right >= SEAT_CONTACT_N and left < SEAT_FREE_N):
            self.hold_state = HoldState.COMPLIANT_SEAT
            self._emit(
                "COMPLIANT_SEAT",
                "MINOR",
                contactingFinger="left" if left >= SEAT_CONTACT_N else "right",
                profile=profile,
            )
        elif contact_confirmed and GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM and self._bilateral_contact(left, right):
            self._latch_hold(left + right)
        else:
            self.hold_state = HoldState.EMPTY
        return self.hold_state

    def _bilateral_contact(self, left_force_n: float, right_force_n: float) -> bool:
        minimum = self.hold_bounds.get("F_min", 0.0)
        return (
            left_force_n >= minimum / 2.0
            and right_force_n >= minimum / 2.0
            and left_force_n + right_force_n >= minimum
        )

    def _latch_hold(self, grip_force_n: float) -> None:
        self.hold_state = HoldState.HOLDING
        self.latched_grip_force_n = max(0.0, float(grip_force_n))
        self.current_grip_force_n = self.latched_grip_force_n
        self.commanded_squeeze_target_n = min(self.hold_bounds["F_target"], self.hold_bounds["F_max"])
        self._slip_started_ms = None

    def update_seating_feedback(
        self,
        left_force_n: float,
        right_force_n: float,
        grip_width_cm: float,
        simulation_time_ms: float,
    ) -> dict[str, Any]:
        if self.hold_state != HoldState.COMPLIANT_SEAT:
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        left = max(0.0, float(left_force_n))
        right = max(0.0, float(right_force_n))
        self.current_grip_force_n = left + right
        if not self.force_calibration_verified:
            if GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM and self.current_grip_force_n > 0.0:
                self._latch_hold(self.current_grip_force_n)
            else:
                self.hold_state = HoldState.EMPTY
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        if GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM and self._bilateral_contact(left, right):
            self._latch_hold(left + right)
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        if self.seating_steps >= SEAT_STEP_BUDGET:
            self.hold_state = HoldState.EMPTY
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        maximum_shift = self.hold_bounds["max_seat_shift_cm"]
        if self.seat_shift_total_cm + SEAT_MICRO_SHIFT_CM > maximum_shift + 1e-9:
            self.hold_state = HoldState.EMPTY
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        if left >= SEAT_CONTACT_N and right < SEAT_FREE_N:
            shift = SEAT_MICRO_SHIFT_CM
        elif right >= SEAT_CONTACT_N and left < SEAT_FREE_N:
            shift = -SEAT_MICRO_SHIFT_CM
        else:
            self.seating_steps += 1
            if self.seating_steps >= SEAT_STEP_BUDGET:
                self.hold_state = HoldState.EMPTY
            return {"state": self.hold_state.value, "shiftCm": 0.0}
        self.seating_steps += 1
        self.seat_shift_cm += shift
        self.seat_shift_total_cm += abs(shift)
        return {"state": self.hold_state.value, "shiftCm": shift, "simulationTimeMs": float(simulation_time_ms)}

    def update_hold_feedback(
        self,
        contact_confirmed: bool,
        grip_width_cm: float,
        simulation_time_ms: float,
        *,
        left_force_n: float | None = None,
        right_force_n: float | None = None,
        width_contraction_rate_cm_s: float = 0.0,
    ) -> HoldState:
        if self.hold_state not in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}:
            return self.hold_state
        if not self.force_calibration_verified:
            if contact_confirmed and GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM:
                self._hold_loss_since_ms = None
                return self.hold_state
            if self._hold_loss_since_ms is None:
                self._hold_loss_since_ms = float(simulation_time_ms)
            if simulation_time_ms - self._hold_loss_since_ms >= SLIP_LOSS_TIMEOUT_MS:
                self.hold_state = HoldState.LOST
                self.metrics["dropCount"] = int(self.metrics["dropCount"]) + 1
                self._lock("GRIP_LOST", "CRITICAL")
            return self.hold_state

        if left_force_n is None and right_force_n is None:
            if contact_confirmed and GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM:
                self._hold_loss_since_ms = None
                if self.hold_state == HoldState.SLIP_COMPENSATING:
                    if self._slip_started_ms is None:
                        self._slip_started_ms = float(simulation_time_ms)
                    if self.commanded_squeeze_target_n < self.hold_bounds["F_max"]:
                        self.commanded_squeeze_target_n = min(
                            self.hold_bounds["F_max"],
                            self.commanded_squeeze_target_n + SLIP_SQUEEZE_STEP_N,
                        )
                    elapsed_ms = float(simulation_time_ms) - self._slip_started_ms
                    if elapsed_ms > SLIP_LOSS_TIMEOUT_MS or self.commanded_squeeze_target_n >= self.hold_bounds["F_max"]:
                        self.hold_state = HoldState.LOST
                        self.metrics["dropCount"] = int(self.metrics["dropCount"]) + 1
                        self._lock(
                            "GRIP_LOST",
                            "CRITICAL",
                            slipDurationMs=elapsed_ms,
                            commandedForceN=self.commanded_squeeze_target_n,
                        )
                return self.hold_state
            if self._hold_loss_since_ms is None:
                self._hold_loss_since_ms = float(simulation_time_ms)
            if simulation_time_ms - self._hold_loss_since_ms >= SLIP_LOSS_TIMEOUT_MS:
                self.hold_state = HoldState.LOST
                self.metrics["dropCount"] = int(self.metrics["dropCount"]) + 1
                self._lock("GRIP_LOST", "CRITICAL")
            return self.hold_state

        total_force = max(0.0, float(left_force_n or 0.0)) + max(0.0, float(right_force_n or 0.0))
        self.current_grip_force_n = total_force
        below_baseline = self.latched_grip_force_n > 0.0 and total_force < self.latched_grip_force_n * SLIP_FORCE_DROP_RATIO
        measured_contraction_rate = float(width_contraction_rate_cm_s)
        if self._last_grip_width_cm is not None and self._last_width_sample_ms is not None:
            elapsed_seconds = (float(simulation_time_ms) - self._last_width_sample_ms) / 1000.0
            if elapsed_seconds > 0.0:
                measured_contraction_rate = max(
                    measured_contraction_rate,
                    (self._last_grip_width_cm - float(grip_width_cm)) / elapsed_seconds,
                )
        self._last_grip_width_cm = float(grip_width_cm)
        self._last_width_sample_ms = float(simulation_time_ms)
        abnormal_contraction = measured_contraction_rate > SLIP_CONTRACTION_CM_S
        if not GRASP_MIN_WIDTH_CM <= grip_width_cm <= GRASP_MAX_WIDTH_CM:
            self.hold_state = HoldState.LOST
            self.metrics["dropCount"] = int(self.metrics["dropCount"]) + 1
            self._lock("GRIP_LOST", "CRITICAL")
            return self.hold_state

        if self.hold_state == HoldState.HOLDING and (below_baseline or abnormal_contraction):
            self.hold_state = HoldState.SLIP_COMPENSATING
            self._slip_started_ms = float(simulation_time_ms)
            self._last_compensation_detection_ms = float(simulation_time_ms)
            self._compensation_force_drop_detected = below_baseline
            self.commanded_squeeze_target_n = min(
                self.hold_bounds["F_max"],
                max(self.commanded_squeeze_target_n, self.hold_bounds["F_target"]) + SLIP_SQUEEZE_STEP_N,
            )
            return self.hold_state

        if self.hold_state == HoldState.SLIP_COMPENSATING:
            if self._slip_started_ms is None:
                self._slip_started_ms = float(simulation_time_ms)
            recovery_force_threshold = max(
                self.hold_bounds["F_min"],
                SLIP_FORCE_DROP_RATIO * self.latched_grip_force_n,
            )
            slip_indicators_cleared = not below_baseline and not abnormal_contraction
            if total_force >= recovery_force_threshold and slip_indicators_cleared:
                metric = "compensationSuccessCount" if self._compensation_force_drop_detected else "falseCompensationCount"
                self.metrics[metric] = int(self.metrics[metric]) + 1
                if self._compensation_force_drop_detected:
                    self.metrics["responseLatencyMs"] = max(0.0, float(simulation_time_ms) - self._slip_started_ms)
                self.hold_state = HoldState.HOLDING
                self._slip_started_ms = None
                self._hold_loss_since_ms = None
                return self.hold_state
            if self.commanded_squeeze_target_n < self.hold_bounds["F_max"]:
                self.commanded_squeeze_target_n = min(
                    self.hold_bounds["F_max"], self.commanded_squeeze_target_n + SLIP_SQUEEZE_STEP_N
                )
            elapsed_ms = float(simulation_time_ms) - self._slip_started_ms
            saturated_without_recovery = (
                self.commanded_squeeze_target_n >= self.hold_bounds["F_max"]
                and not (total_force >= recovery_force_threshold and slip_indicators_cleared)
            )
            if elapsed_ms > SLIP_LOSS_TIMEOUT_MS or saturated_without_recovery:
                self.hold_state = HoldState.LOST
                self.metrics["dropCount"] = int(self.metrics["dropCount"]) + 1
                self._lock(
                    "GRIP_LOST",
                    "CRITICAL",
                    slipDurationMs=elapsed_ms,
                    commandedForceN=self.commanded_squeeze_target_n,
                )
        return self.hold_state

    def release_hold(self) -> HoldState:
        if self.locked:
            raise RuntimeError("locked reflex state requires approved recovery before release")
        self.hold_state = HoldState.RELEASING
        self.hold_profile = "off"
        self._hold_loss_since_ms = None
        self.hold_state = HoldState.OPEN
        self.latched_grip_force_n = 0.0
        self.current_grip_force_n = 0.0
        self.commanded_squeeze_target_n = 0.0
        self._slip_started_ms = None
        return self.hold_state

    def compose_control(self, trajectory: dict[str, Any] | None) -> dict[str, Any]:
        """Produce the one final actuator vector for a control step."""
        if self.locked:
            return {
                "arm": "hold",
                "gripper": "hold" if self.hold_state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING} else "hold_position",
                "writer": "reflex_lock",
            }
        control = {"arm": "hold"} if trajectory is None else dict(trajectory)
        if self.hold_state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}:
            control["gripper"] = "hold"
            if self.force_calibration_verified:
                control["gripperForceTargetN"] = self.commanded_squeeze_target_n
        elif self.hold_state == HoldState.OPEN:
            control.setdefault("gripper", "open")
        control["writer"] = "reflex_engine"
        return control

    def cancel_arm_trajectory(self) -> None:
        """Cancel arm movement while retaining the independent grip state."""
        return None

    def check_workspace_readonly(self, target_cm: tuple[float, float, float]) -> tuple[tuple[float, float, float], str | None]:
        """Pure read-only workspace check (never emits reflex events or mutates state)."""
        low_z = max(self.workspace[2][0], self.z_table_cm + TABLE_CLEARANCE_FLOOR_CM)
        limits = (self.workspace[0], self.workspace[1], (low_z, self.workspace[2][1]))
        target = tuple(float(value) for value in target_cm)
        clamped = tuple(min(max(value, limits[index][0]), limits[index][1]) for index, value in enumerate(target))
        excess = math.sqrt(sum((target[index] - clamped[index]) ** 2 for index in range(3)))
        if excess == 0:
            return clamped, None
        if excess <= WORKSPACE_CLAMP_TOLERANCE_CM:
            return clamped, "WORKSPACE_CLAMPED"
        raise ValueError("WORKSPACE_REJECTED")

    def guard_workspace(self, target_cm: tuple[float, float, float]) -> tuple[tuple[float, float, float], str | None]:
        clamped, status = self.check_workspace_readonly(target_cm)
        if status == "WORKSPACE_CLAMPED":
            self._emit("WORKSPACE_CLAMPED")
        return clamped, status

    def limit_step(self, delta_cm: tuple[float, float, float]) -> tuple[tuple[float, float, float], str | None]:
        delta = tuple(float(value) for value in delta_cm)
        length = math.sqrt(sum(value * value for value in delta))
        cap = min(self.max_step_cm, HARD_MAX_STEP_CM)
        if length <= cap + 1e-9 or length == 0:
            return delta, None
        ratio = cap / length
        result = tuple(value * ratio for value in delta)
        self.mark_step_clamped()
        return result, "STEP_CLAMPED"

    def mark_step_clamped(self) -> dict[str, Any]:
        return self._emit("STEP_CLAMPED")

    def report_motion_refusal(self, reason, joint):
        self._emit(reason, "MINOR", joint=joint)

    def touch_stop(self, operation: str, contact_force_n: float, threshold_n: float | None = None) -> bool:
        threshold = self.touch_stop_n if threshold_n is None else min(self.touch_stop_n, float(threshold_n))
        if operation in {"descend", "move_delta", "move_ee", "move_to", "align_pixel"} and contact_force_n >= threshold:
            self._emit("CONTACT_STOP", operation=operation, opposingForceN=round(float(contact_force_n), 2))
            return True
        return False

    def _new_lock_id(self) -> str:
        if self._lock_id_allocator is not None:
            return str(self._lock_id_allocator())
        self._lock_sequence += 1
        return f"l{self._lock_sequence}"

    def _lock(self, reason: str, severity: str, **details: Any) -> str:
        lock_id = self._new_lock_id()
        self.locked = True
        self.lock_id = lock_id
        self.lock_reason = reason
        self.active_lock_causes.add(reason)
        self.lock_cleared = False
        self.lock_mono_ms = float(self._clock_ms())
        self._emit(reason, severity, lockId=lock_id, locked=True, **details)
        self._emit("REFLEX_LOCKED", "CRITICAL", lockId=lock_id, locked=True, reason=reason)
        return lock_id

    def collision_estop(self, contact_force_n: float, residual_displacement: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str | None:
        if contact_force_n < self.force_stop_n:
            return None
        self.residual_displacement_cm = tuple(float(value) for value in residual_displacement)
        return self._lock("COLLISION_ESTOP", "CRITICAL", contactForceN=float(contact_force_n), residualDisplacementCm=self.residual_displacement_cm)

    def reset_stall_tracker(self) -> None:
        self._stall_started_ms = None
        self._stall_count = 0

    def observe_motion(self, commanded_cm: float, actual_cm: float, simulation_time_ms: float) -> dict[str, Any] | None:
        stalled = abs(commanded_cm) > 0 and actual_cm < abs(commanded_cm) * STALL_PROGRESS_FRACTION
        if not stalled:
            self._stall_started_ms = None
            self._stall_count = 0
            return None
        if self._stall_started_ms is None:
            self._stall_started_ms = simulation_time_ms
            return None
        if simulation_time_ms - self._stall_started_ms < STALL_WINDOW_MS:
            return None
        self._stall_started_ms = simulation_time_ms
        self._stall_count += 1
        if self._stall_count >= STALL_WINDOWS_TO_LOCK:
            self._lock("HARD_STALL", "CRITICAL", commandedCm=commanded_cm, actualCm=actual_cm)
            return self.events[-2]
        return self._emit("MOTION_STALL", "MINOR", commandedCm=commanded_cm, actualCm=actual_cm)

    def heartbeat(self, capture_mono_ms: float | None = None) -> None:
        self._last_heartbeat_ms = float(capture_mono_ms) if capture_mono_ms is not None else self._last_heartbeat_ms
        self._last_watchdog_lock = None

    def check_watchdog(self, now_mono_ms: float, session_active: bool) -> dict[str, Any] | None:
        if not session_active or self.lock_reason == "WATCHDOG_STOP":
            return None
        if now_mono_ms - self._last_heartbeat_ms <= self.watchdog_timeout_ms:
            return None
        lock_id = self._lock("WATCHDOG_STOP", "CRITICAL", elapsedMs=now_mono_ms - self._last_heartbeat_ms)
        self.lock_mono_ms = float(now_mono_ms)
        self._last_watchdog_lock = lock_id
        return self.events[-2]

    def lock_explore_recovery(self, return_result: str, **details: Any) -> str:
        """Synchronize ReflexEngine lock when EXPLORE enters RECOVERY_REQUIRED so recovery handshake can clear both."""
        if self.locked and self.lock_id is not None:
            self.active_lock_causes.add("EXPLORE_RETURN_FAILED")
            return self.lock_id
        return self._lock("EXPLORE_RETURN_FAILED", "CRITICAL", returnResult=str(return_result), **details)

    def evaluate_recovery(
        self,
        lock_id: str | None,
        fresh_obs_ok: bool,
        comms_ok: bool,
        pending_motion: bool,
        contact_force_n: float | None = None,
    ) -> dict[str, Any]:
        if not self.locked or lock_id is None or lock_id != self.lock_id:
            return {"approved": False, "locked": self.locked, "reason": "stale_lock_id"}
        if not fresh_obs_ok:
            return {"approved": False, "locked": True, "reason": "state_unverified"}
        if not comms_ok:
            return {"approved": False, "locked": True, "reason": "comms_unavailable"}
        if pending_motion:
            return {"approved": False, "locked": True, "reason": "pending_motion"}
        recovery_force_limit = max(
            self.force_stop_n * RECOVERY_FORCE_HYSTERESIS_RATIO,
            min(self.local_force_stop_n * RECOVERY_FORCE_HYSTERESIS_RATIO, RECOVERY_FORCE_FLOOR_N),
        )
        if (
            "COLLISION_ESTOP" in self.active_lock_causes
            and contact_force_n is not None
            and float(contact_force_n) >= recovery_force_limit
        ):
            return {"approved": False, "locked": True, "reason": "collision_force_still_high"}
        self.locked = False
        self.lock_cleared = True
        self.lock_reason = None
        self.active_lock_causes.clear()
        return {"approved": True, "locked": False, "reason": "approved"}
