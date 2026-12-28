"""Communication, freshness windows, and watchdog timing parameters."""

from __future__ import annotations

# Watchdog timeouts (ms)
DEFAULT_WATCHDOG_TIMEOUT_MS: float = 1500.0
MANISKILL_WATCHDOG_TIMEOUT_MS: float = 5000.0
DUAL_ARM_MANISKILL_WATCHDOG_TIMEOUT_MS: float = 10000.0

# Dual-arm default control-step budget (3-LLM handover + stacking)
DUAL_ARM_DEFAULT_MAX_CONTROL_STEPS: int = 2000

# Action freshness validity windows (ms)
DEFAULT_OBSERVATION_AGE_MS: float = 1500.0
PAUSED_MIN_VALIDITY_MS: float = 15000.0
DUAL_ARM_PAUSED_MIN_VALIDITY_MS: float = 30000.0
RECOVERY_OBS_MAX_AGE_MS: float = 1500.0
MAX_PHYSICS_STEP_AGE: int = 200

MAX_VALID_FOR_MS_BY_OP: dict[str, float] = {
    "move_delta": 2000.0,
    "move_ee": 2000.0,
    "move_to": 2000.0,
    "align_pixel": 2000.0,
    "rotate": 2000.0,
    "orient": 2000.0,
    "descend": 2000.0,
    "home": 5000.0,
    "grip": 2000.0,
    "measure_pixel": 5000.0,
}

# WebSocket & telemetry streaming
WS_IDLE_TIMEOUT_S: float = 0.5
DEFAULT_FAST_FPS: float = 3.0
