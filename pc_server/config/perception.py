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

# Dynamic Spatial Memory parameters (cm)
SPATIAL_DEPTH_MATCH_TOL_CM: float = 1.5
SPATIAL_OCCLUSION_MARGIN_CM: float = 1.5
SPATIAL_DISTURB_CLEAR_MARGIN_CM: float = 2.0
SPATIAL_CONTACT_DISTURB_RADIUS_CM: float = 8.0
SPATIAL_SWEEP_DISTURB_RADIUS_CM: float = 3.0
SPATIAL_SWEEP_NEAR_RADIUS_CM: float = 6.0
SPATIAL_BASE_UNCERTAINTY_CM: float = 0.4
SPATIAL_VISIBLE_UNCERTAINTY_CM: float = 0.25
SPATIAL_SWEEP_UNCERTAINTY_ADD_CM: float = 0.5
SPATIAL_MAX_UNCERTAINTY_CM: float = 5.0
SPATIAL_DEFAULT_ANCHOR_RADIUS_CM: float = 2.0
SPATIAL_HELD_OBJECT_EXTRA_RADIUS_CM: float = 2.0
SPATIAL_MAX_ANCHORS: int = 16
