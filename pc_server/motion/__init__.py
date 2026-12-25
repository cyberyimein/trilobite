"""PC motion control, kinematic preview, and rotation utilities."""

from .controller import MotionController, MotionError
from .preview import preview_motion_candidates
from .rotation import (
    rotation_error_deg,
    rpy_to_matrix,
    slerp_rpy_deg,
    wrap_angle_deg,
)

__all__ = [
    "MotionController",
    "MotionError",
    "preview_motion_candidates",
    "rotation_error_deg",
    "rpy_to_matrix",
    "slerp_rpy_deg",
    "wrap_angle_deg",
]
