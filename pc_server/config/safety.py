"""Safety protection thresholds and recovery guardrails (local hard limits)."""

from __future__ import annotations

# Contact & collision force thresholds (Newtons)
DEFAULT_FORCE_STOP_N: float = 15.0
DEFAULT_TOUCH_STOP_N: float = 2.5
DEFAULT_GRIP_FORCE_CAP_N: float = 14.0

# Recovery release hysteresis (Newtons / ratio)
RECOVERY_FORCE_HYSTERESIS_RATIO: float = 0.5
RECOVERY_FORCE_FLOOR_N: float = 5.0

# Compliant L0 backoff parameters on COLLISION_ESTOP recovery
BACKOFF_STEP_CM: float = 1.5
BACKOFF_MAX_STEPS: int = 2
BACKOFF_LOW_Z_CM: float = 6.0
BACKOFF_MIN_UPWARD_Z_COMPONENT: float = 0.6

# Joint margin & workspace guardrails
MIN_JOINT_MARGIN_DEG: float = 3.0
WORKSPACE_CLAMP_TOLERANCE_CM: float = 3.0
TABLE_CLEARANCE_FLOOR_CM: float = 0.5

# Dual-arm safety guardrails: minimum TCP-to-TCP clearance (cm) when approaching a peer arm,
# additional held-object buffer when either arm holds an object, and in-place rotation clearance.
INTER_ARM_MIN_TCP_CLEARANCE_CM: float = 6.0
INTER_ARM_HELD_OBJECT_EXTRA_CM: float = 3.0
INTER_ARM_ROTATION_CLEARANCE_CM: float = 8.0

# Holding force tare upper bound (Newtons) for gripper assembly (fingers + palm)
HOLD_ASSEMBLY_TARE_MAX_N: float = 35.0
