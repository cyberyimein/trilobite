"""Deterministic dual-clock and episode-budget accounting."""

from __future__ import annotations

import math
import time
from typing import Callable


class SimulationClock:
    MODES = {"paused", "real_time", "scaled_time"}

    def __init__(
        self,
        mode: str = "paused",
        scale: float = 1.0,
        control_hz: float = 20.0,
        physics_hz: float = 100.0,
        substeps_per_control: int = 5,
        max_control_steps: int = 50,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError("clock mode must be paused, real_time, or scaled_time")
        if control_hz <= 0 or physics_hz <= 0 or substeps_per_control <= 0:
            raise ValueError("clock frequencies and substeps must be positive")
        if max_control_steps <= 0:
            raise ValueError("max_control_steps must be positive")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be a finite positive number")
        if mode == "real_time":
            scale = 1.0

        self.mode = mode
        self.scale = float(scale)
        self.control_hz = float(control_hz)
        self.physics_hz = float(physics_hz)
        self.substeps_per_control = int(substeps_per_control)
        self.max_control_steps = int(max_control_steps)
        self._monotonic_fn = monotonic_fn or time.monotonic
        self._wall_origin_ms = self._raw_mono_ms()
        self._wall_offset_ms = 0.0
        self._idle_fractional_steps = 0.0
        self._evaluated = True
        self._clear_episode_state()

    def _raw_mono_ms(self) -> float:
        return float(self._monotonic_fn()) * 1000.0

    def _clear_episode_state(self) -> None:
        self.physics_steps = 0
        self.control_steps = 0
        self.simulation_time_ms = 0.0
        self.termination_reason: str | None = None
        self.sealed = False
        self._evaluated = True
        self._idle_fractional_steps = 0.0
        self._measured_wall_start_ms = self.wall_time_ms
        self._measured_sim_start_ms = 0.0

    @property
    def wall_time_ms(self) -> float:
        return max(0.0, self._raw_mono_ms() + self._wall_offset_ms - self._wall_origin_ms)

    @property
    def measured_rate(self) -> float:
        wall_elapsed = self.wall_time_ms - self._measured_wall_start_ms
        sim_elapsed = self.simulation_time_ms - self._measured_sim_start_ms
        if wall_elapsed <= 0:
            return 0.0
        return sim_elapsed / wall_elapsed

    def capture_mono_ms(self) -> float:
        """Return a local monotonic millisecond timestamp suitable for observations."""
        return self._raw_mono_ms() + self._wall_offset_ms

    def reset(self, mode: str | None = None, scale: float | None = None) -> None:
        if self.sealed and not self._evaluated:
            raise RuntimeError("evaluate the sealed episode before resetting")
        next_mode = self.mode if mode is None else mode
        next_scale = self.scale if scale is None else scale
        if next_mode not in self.MODES:
            raise ValueError("clock mode must be paused, real_time, or scaled_time")
        if not math.isfinite(next_scale) or next_scale <= 0:
            raise ValueError("scale must be a finite positive number")
        if next_mode == "real_time":
            next_scale = 1.0
        self.mode = next_mode
        self.scale = float(next_scale)
        self._wall_origin_ms = self._raw_mono_ms() + self._wall_offset_ms
        self._clear_episode_state()

    def _record_control_step(self, seal_budget: bool = True) -> bool:
        if self.sealed:
            return False
        self.control_steps += 1
        self.physics_steps += self.substeps_per_control
        self.simulation_time_ms += 1000.0 / self.control_hz
        if seal_budget and self.control_steps >= self.max_control_steps:
            self._seal("budget_exhausted")
        return True

    def step_control(self, terminated: bool = False, truncated: bool = False) -> bool:
        """Advance one control step and seal the episode on a terminal result."""
        if not self._record_control_step(seal_budget=False):
            return False
        if terminated:
            self._seal("terminated")
        elif truncated:
            self._seal("truncated")
        elif self.control_steps >= self.max_control_steps:
            self._seal("budget_exhausted")
        return True

    def advance_wall_time(
        self,
        elapsed_ms: float,
        on_control_step: Callable[[], bool | None] | None = None,
        update_wall: bool = True,
    ) -> int:
        """Advance deterministic wall time and any due idle control steps."""
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("elapsed_ms must be finite and non-negative")
        if update_wall:
            self._wall_offset_ms += elapsed_ms
        if self.mode == "paused" or self.sealed:
            return 0
        due = elapsed_ms * self.scale * self.control_hz / 1000.0
        self._idle_fractional_steps += due
        steps = int(self._idle_fractional_steps)
        self._idle_fractional_steps -= steps
        advanced = 0
        for _ in range(steps):
            if not self._record_control_step(seal_budget=False):
                break
            advanced += 1
            step_ok = True
            if on_control_step is not None:
                step_ok = on_control_step() is not False
            if self.control_steps >= self.max_control_steps:
                self._seal("budget_exhausted")
            if not step_ok or self.sealed:
                break
        return advanced

    def _seal(self, reason: str) -> None:
        if not self.sealed:
            self.sealed = True
            self.termination_reason = reason
            self._evaluated = False
        elif self.termination_reason == "budget_exhausted" and reason in {"terminated", "truncated"}:
            self.termination_reason = reason

    def evaluate(self, result: object = None) -> object:
        self._evaluated = True
        return result

    def snapshot(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "scale": self.scale,
            "wallTimeMs": self.wall_time_ms,
            "simulationTimeMs": self.simulation_time_ms,
            "physicsSteps": self.physics_steps,
            "controlSteps": self.control_steps,
            "maxControlSteps": self.max_control_steps,
            "controlHz": self.control_hz,
            "physicsHz": self.physics_hz,
            "substepsPerControl": self.substeps_per_control,
            "measuredRate": self.measured_rate,
            "terminationReason": self.termination_reason,
        }
