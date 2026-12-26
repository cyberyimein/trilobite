"""Per-arm runtime state container isolated from shared world state.

Single-arm mode instantiates one ArmRuntime ("arm"); dual-arm mode instantiates
one ArmRuntime per arm ("left", "right") while sharing WorldRuntime state
(episode clock, DynamicSpatialMemory, global safety lock, env.step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .memory.body import BodyMemory
from .motion.controller import MotionController
from .reflex.engine import ReflexEngine


@dataclass
class ArmRuntime:
    """Isolated control, reflex, motion, and proprioceptive state for a single arm."""

    arm_id: str
    reflex: ReflexEngine
    motion: MotionController
    body_memory: BodyMemory = field(default_factory=BodyMemory)
    active_constraints: dict[str, Any] = field(default_factory=dict)
    last_touch_threshold_n: float | None = None
    last_contact_stop_active: bool = False
    published_event_cursor: int = 0

    def reset_episode(
        self,
        *,
        force_calibration_verified: bool | None,
        force_calibration_explicit: bool,
        now_ms: float,
    ) -> None:
        self.active_constraints = {}
        self.last_touch_threshold_n = None
        self.last_contact_stop_active = False
        self.published_event_cursor = 0
        self.body_memory.reset()
        self.reflex.reset_episode()
        if force_calibration_verified is not None and not force_calibration_explicit:
            self.reflex.set_force_calibration_verified(bool(force_calibration_verified))
        self.reflex.heartbeat(now_ms)
        self.motion.max_step_cm = self.reflex.max_step_cm
        self.motion.last_feedback = {}
        self.motion.last_path_check = None
        self.motion.last_measurement = None
        self.motion.last_step_was_clamped = False
