"""Depth perception, heightmap, self-occlusion, and grasp estimation parameters."""

from __future__ import annotations

# Local TCP-centered base-frame heightmap
HEIGHTMAP_DEFAULT_SIZE: int = 7
HEIGHTMAP_DEFAULT_CELL_CM: float = 1.5
HEIGHTMAP_PIXEL_STRIDE: int = 4
HEIGHTMAP_FINGER_CLEARANCE_CM: float = 1.5
HEIGHTMAP_MIN_Z_CM: float = -2.0

# Self-occlusion & depth validity thresholds
CLOSED_GRIPPER_WIDTH_CM: float = 2.0
SELF_OCCLUSION_MARGIN_CM: float = 0.5
MIN_VALID_DEPTH_CM: float = 0.5

# 3x3 depth consistency confidence bands (cm spread & neighbor count)
DEPTH_HIGH_MIN_NEIGHBORS: int = 7
DEPTH_HIGH_MAX_SPREAD_CM: float = 1.0
DEPTH_MED_MIN_NEIGHBORS: int = 4
DEPTH_MED_MAX_SPREAD_CM: float = 3.0

# Bilateral opposing-squeeze grasp estimator
GRASP_MIN_WIDTH_CM: float = 0.3
GRASP_MAX_WIDTH_CM: float = 7.5
GRASP_MIN_FINGER_FORCE_N: float = 1.0
OPPOSING_SQUEEZE_COS_MAX: float = 0.5

# Observation cache retention
MAX_CACHED_OBSERVATIONS: int = 30
