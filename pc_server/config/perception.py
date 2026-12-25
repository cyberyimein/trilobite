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

# Observation cache retention (covers > 25s at 3 Hz, exceeding PAUSED_MIN_VALIDITY_MS=15s)
MAX_CACHED_OBSERVATIONS: int = 90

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

# Read-only depth diagnostics. Initial simulator settings, not collision limits.
REGION_MAX_SIDE_PX = 128
REGION_MAX_SURFACES = 6
REGION_MIN_PIXELS = 4
REGION_EDGE_CM = 0.35
REGION_MAX_SLOPE_STEP_CM = 4.0
REGION_AXIS_MIN_VARIANCE_RATIO = 3.0
REGION_PLANAR_RMS_CM = 0.12
# Fixed base-camera on-demand height map (Z in base frame, cm)
BASE_HEIGHT_MIN_CM: float = 0.0
BASE_HEIGHT_MAX_CM: float = 20.0
BASE_HEIGHT_CONTOUR_STEP_CM: float = 4.0
# Approximate parallel finger envelope in wrist-image axes, pending calibration.
FINGER_BELOW_TCP_CM = 1.2
FINGER_THICKNESS_CM = 1.0
FINGER_HALF_LENGTH_CM = 1.0
FINGER_SAMPLE_PITCH_CM = 0.5
GRIP_MAX_OPEN_CM = 8.0
GRASP_LEVEL_TOL_DEG = 5.0
DEPTH_MATCH_CM = 0.2
DEPTH_PATH_MARGIN_CM = 0.25
DEPTH_RAY_STEP_CM = 0.5

# Calibrated finger contact and loss-of-signal thresholds (N, cm/s).
SEAT_CONTACT_N = 0.6
SEAT_FREE_N = 0.2
GRIP_SIGNAL_FLOOR_N = 0.5
SLIP_CONTRACTION_CM_S = 2.0

# Body Memory (Body Schema) & grasp-time RGB-D held-object estimation parameters
BODY_PREGRASP_BUFFER_SIZE: int = 6
BODY_GRASP_BIND_RADIUS_CM: float = 8.0
BODY_RGBD_TABLE_MARGIN_CM: float = 0.8
BODY_RGBD_MAX_ABOVE_TCP_CM: float = 5.5
BODY_RGBD_SEARCH_WINDOW_FRAC: float = 1.0
BODY_RGBD_STEP_PX: int = 2
BODY_RGBD_MATCH_TCP_RADIUS_CM: float = 7.0
BODY_RGBD_MIN_COMPONENT_POINTS: int = 12
BODY_RGBD_MIN_HALF_WINDOW_PX: int = 24
BODY_RGBD_ELONGATED_BONUS: float = 8.0
BODY_RGBD_SAMPLE_SCORE_CAP: float = 5.0
BODY_RGBD_SAMPLE_SCORE_DIVISOR: float = 40.0
BODY_ELONGATED_MIN_RATIO: float = 2.2
BODY_ELONGATED_MIN_LENGTH_CM: float = 4.0
