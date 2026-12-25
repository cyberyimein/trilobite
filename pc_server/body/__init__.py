"""Pure body sensing, geometric computation, and telemetry display modules."""

from .config import (
    BodyAdvisoryConfig,
    BodyConfig,
    get_body_config,
    load_body_config,
    parse_body_config,
)
from .display import (
    TINY_JPEG_B64,
    draw_base_axes_hud,
    draw_base_height_legend,
    encode_snapshot_view,
    height_colormap_rgb,
    mosaic_jpeg_b64,
    project_tcp_crosshair,
    render_base_height_jpeg_b64,
    render_base_height_tile,
    snapshot_camera_fields,
)
from .grasp_depth import finger_mask, grasp_depth, grasp_depth_center_only, path_check
from .region import measure_region, point_at

__all__ = [
    "BodyAdvisoryConfig",
    "BodyConfig",
    "TINY_JPEG_B64",
    "draw_base_axes_hud",
    "draw_base_height_legend",
    "encode_snapshot_view",
    "finger_mask",
    "get_body_config",
    "grasp_depth",
    "grasp_depth_center_only",
    "height_colormap_rgb",
    "load_body_config",
    "measure_region",
    "mosaic_jpeg_b64",
    "parse_body_config",
    "path_check",
    "point_at",
    "project_tcp_crosshair",
    "render_base_height_jpeg_b64",
    "render_base_height_tile",
    "snapshot_camera_fields",
]
