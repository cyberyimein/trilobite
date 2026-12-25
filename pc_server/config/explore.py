"""Centralized configuration for EXPLORE (Brain takeover & reverse return)."""

from __future__ import annotations

# Resolution modes
NORMAL_IMAGE_SIZE: int = 256
EXPLORE_IMAGE_SIZE: int = 512

# Budgets (steps, wall time, trajectory buffer)
EXPLORE_MAX_ACTIONS: int = 12
EXPLORE_MAX_WALL_TIME_MS: float = 240_000.0
EXPLORE_MAX_TRAJECTORY_POINTS: int = 400
EXPLORE_RETURN_STEP_MARGIN: int = 25
EXPLORE_RETURN_STEP_MULTIPLIER: float = 1.35

# Stillness & empty-hand acquisition preconditions
EXPLORE_MAX_START_SPEED_CM_S: float = 1.5
EXPLORE_MAX_START_JOINT_VEL_RAD_S: float = 0.25
EXPLORE_MAX_START_CONTACT_N: float = 1.5
EXPLORE_MIN_OPEN_GRIP_WIDTH_CM: float = 5.0
EXPLORE_START_SETTLE_STEPS: int = 5

# Reverse-path tracking & start-pose verification tolerances
EXPLORE_MAX_PATH_JOINT_ERR_DEG: float = 8.0
EXPLORE_FINAL_JOINT_ERR_DEG: float = 2.5
EXPLORE_FINAL_POS_ERR_CM: float = 0.5
EXPLORE_FINAL_ROT_ERR_DEG: float = 2.5
EXPLORE_FINAL_GRIP_DIFF_CM: float = 1.0
EXPLORE_RETURN_SETTLE_STEPS: int = 15

# Allowed opcodes during EXPLORE (Stage A read-only vs Stage C bounded motion)
EXPLORE_READONLY_OPS = frozenset({"measure_pixel", "preview_motion"})
EXPLORE_MOTION_OPS = frozenset({"move_delta", "move_ee", "move_to", "orient", "rotate", "align_pixel"})
EXPLORE_FORBIDDEN_OPS = frozenset({"grip", "descend", "home"})
