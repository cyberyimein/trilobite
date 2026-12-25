"""Compatibility re-export for advisory grasp depth geometry (moved to pc_server.body.grasp_depth)."""

from .body.grasp_depth import (
    _column,
    _finger_samples,
    _frame,
    _line,
    _project_depth,
    _views,
    finger_mask,
    grasp_depth,
    path_check,
)

__all__ = [
    "_column",
    "_finger_samples",
    "_frame",
    "_line",
    "_project_depth",
    "_views",
    "finger_mask",
    "grasp_depth",
    "path_check",
]
