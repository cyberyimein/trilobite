"""Compatibility re-export for read-only depth region measurement (moved to pc_server.body.region)."""

from .body.region import (
    _canonical_axis,
    _interior_sample,
    _jacobi_eigen_3x3,
    _neighbors,
    _shape,
    measure_region,
    point_at,
)

__all__ = [
    "_canonical_axis",
    "_interior_sample",
    "_jacobi_eigen_3x3",
    "_neighbors",
    "_shape",
    "measure_region",
    "point_at",
]
