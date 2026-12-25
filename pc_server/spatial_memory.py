"""Compatibility re-export for Dynamic Spatial Memory (moved to pc_server.memory.spatial)."""

from .memory.spatial import (
    DynamicSpatialMemory,
    SPATIAL_STATES,
    SpatialAnchor,
)

__all__ = [
    "DynamicSpatialMemory",
    "SPATIAL_STATES",
    "SpatialAnchor",
]
