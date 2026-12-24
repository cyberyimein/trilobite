"""Motion control convergence tolerances, stepping limits, and PD controller gains."""

from __future__ import annotations

# Step & workspace limits (cm)
DEFAULT_MAX_STEP_CM: float = 8.0
HARD_MAX_STEP_CM: float = 10.0
DESCEND_MAX_STEP_CM: float = 0.5
HOME_TARGET_CM: tuple[float, float, float] = (0.0, 0.0, 20.0)

# Translation settling & completion tolerances
POSITION_REACHED_TOL_CM: float = 0.35
POSITION_SETTLE_TOL_CM: float = 0.15
VELOCITY_SETTLE_TOL_CM_S: float = 2.5
MAX_TRANSLATION_SETTLE_STEPS: int = 10

# Rotation settling & completion tolerances (degrees)
ROTATION_REACHED_TOL_DEG: float = 3.0
ROTATION_SETTLE_TOL_DEG: float = 0.8
MAX_ORIENT_SETTLE_EXTRA_STEPS: int = 8
HOME_UNWIND_MAX_STEPS: int = 95
HOME_POS_RESETTLE_STEPS: int = 8

# ManiSkill3 20Hz PD controller scaling & proportional gains
PD_ACTION_POS_SCALE_CM: float = 10.0
PD_ACTION_ROT_SCALE_RAD: float = 0.1
PD_POS_GAIN: float = 2.8
PD_ROT_GAIN: float = 2.6
PD_LOW_DESCENT_Z_CM: float = 7.0
PD_LOW_DESCENT_GAIN: float = 1.0
