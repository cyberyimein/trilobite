"""Motion control convergence tolerances, stepping limits, and PD controller gains."""

from __future__ import annotations

# Step & workspace limits (cm)
DEFAULT_MAX_STEP_CM: float = 8.0
HARD_MAX_STEP_CM: float = 10.0
# Calibrated against ManiSkill3 20Hz PD rigid-contact stiffness so first-contact force stays
# cleanly below DEFAULT_FORCE_STOP_N (15 N) and triggers compliant CONTACT_STOP without locking.
DESCEND_MAX_STEP_CM: float = 0.3
TOUCH_GUARD_MAX_STEP_CM: float = 0.3
TOUCH_GUARD_LOW_SPEED_SCALE: float = 0.2
# Controlled approach / holding speed ceiling that also engages 0.3 cm fine-step compliant
# touch protection when HOLDING an object or running on the real ManiSkill3 PD backend.
TOUCH_GUARD_HOLD_SPEED_SCALE: float = 0.5
HOME_TARGET_CM: tuple[float, float, float] = (0.0, 0.0, 20.0)

# Translation settling & completion tolerances
POSITION_REACHED_TOL_CM: float = 0.35
POSITION_SETTLE_TOL_CM: float = 0.15
VELOCITY_SETTLE_TOL_CM_S: float = 2.5
# Per-step displacement floor below which a stationary arm inside POSITION_REACHED_TOL_CM
# is treated as settled in static equilibrium.
SETTLE_STATIC_PROGRESS_TOL_CM: float = 0.02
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
PD_LOW_DESCENT_GAIN: float = 0.6
# Soft proportional gain used during gentle tactile-probe moves (horizontal / +Z) so first
# rigid-wall contact stays cleanly in the 2.5-8 N CONTACT_STOP band without spiking past 15 N.
PD_GENTLE_TOUCH_GAIN: float = 1.0

# Relative error ceiling for commands smaller than absolute tolerances.
# Initial simulation policy: require at least 75% of requested progress.
MAX_REMAINING_FRACTION = 0.25
STALL_PROGRESS_FRACTION = 0.1
STALL_WINDOW_MS = 500.0
STALL_WINDOWS_TO_LOCK = 2
# Gripper convergence and bounded control budget, pending hardware calibration.
GRIP_SETTLE_CM = 0.02
GRIP_STABLE_SAMPLES = 2
GRIP_CONTROL_BUDGET = 12

# Nominal yaw tracking budget at the simulation control rate (degrees per step).
YAW_TRACK_DEG_PER_STEP = 2.0
LEVEL_RAMP_STEPS = 3

# Read-only multi-step kinematic motion preview (PREVIEW_MOTION)
PREVIEW_MAX_CANDIDATES: int = 4
PREVIEW_MAX_STEPS_PER_CANDIDATE: int = 8
PREVIEW_MAX_SUBSTEPS_PER_CANDIDATE: int = 80
PREVIEW_POS_STEP_CM: float = 2.0
PREVIEW_ROT_STEP_DEG: float = 5.0
PREVIEW_ALLOWED_OPS: frozenset[str] = frozenset(
    {"move_delta", "move_to", "move_ee", "descend", "rotate", "orient"}
)
