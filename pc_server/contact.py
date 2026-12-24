"""Single source of truth for contact state and direction estimation."""

from __future__ import annotations

import math
from typing import Any

from .config.safety import DEFAULT_FORCE_STOP_N, DEFAULT_TOUCH_STOP_N

CONTACT_STATES = frozenset({
    "FREE",
    "SOFT_TOUCH",
    "HARD_CONTACT",
    "SIDE_BRUSH",
    "BLOCKED",
    "COLLISION",
    "unknown",
})

CONTACT_DIRS = frozenset({
    "none",
    "bottom",
    "top",
    "left",
    "right",
    "front",
    "back",
    "unknown",
})


def contact_direction_from_vector(force_vector_n: Any) -> str:
    """Resolve principal contact direction from a 3D base-frame force vector."""
    if not isinstance(force_vector_n, (list, tuple)) or len(force_vector_n) < 3:
        return "none"
    try:
        fx, fy, fz = float(force_vector_n[0]), float(force_vector_n[1]), float(force_vector_n[2])
    except (TypeError, ValueError):
        return "none"
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
        return "none"
    ax, ay, az = abs(fx), abs(fy), abs(fz)
    if max(ax, ay, az) <= 1e-9:
        return "none"
    if az >= ax and az >= ay:
        return "bottom" if fz >= 0 else "top"
    if ax >= ay:
        return "front" if fx < 0 else "back"
    return "left" if fy < 0 else "right"


def estimate_contact(
    contact_force_n: Any,
    contact_force_vector_n: Any = None,
    *,
    touch_stop_n: float = DEFAULT_TOUCH_STOP_N,
    force_stop_n: float = DEFAULT_FORCE_STOP_N,
    default_surface: str = "none",
) -> dict[str, Any]:
    """Single source of truth for discrete contact state/direction from continuous force."""
    if not isinstance(contact_force_n, (int, float)) or isinstance(contact_force_n, bool):
        return {
            "contactState": "unknown",
            "contactForceN": None,
            "contactDir": "unknown",
            "contactSurface": "unknown",
        }
    force_val = float(contact_force_n)
    if not math.isfinite(force_val) or force_val < 0.0:
        return {
            "contactState": "unknown",
            "contactForceN": None,
            "contactDir": "unknown",
            "contactSurface": "unknown",
        }
    eff_force_stop = max(0.0, float(force_stop_n))
    eff_touch_stop = max(0.0, min(float(touch_stop_n), eff_force_stop))
    if force_val >= eff_force_stop:
        state = "HARD_CONTACT"
    elif force_val >= eff_touch_stop:
        state = "SOFT_TOUCH"
    else:
        state = "FREE"
    if state in {"SOFT_TOUCH", "HARD_CONTACT"}:
        direction = contact_direction_from_vector(contact_force_vector_n)
        surface = default_surface
    else:
        direction = "none"
        surface = "none"
    return {
        "contactState": state,
        "contactForceN": round(force_val, 2),
        "contactDir": direction,
        "contactSurface": surface,
    }
