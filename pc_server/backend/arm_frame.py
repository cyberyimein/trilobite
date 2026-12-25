"""Coordinate frame descriptor for single-arm and multi-arm (WORLD <-> BASE_i) transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass


def quat_wxyz_to_matrix(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _mat3_vec(m: tuple[tuple[float, float, float], ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_transpose(m: tuple[tuple[float, float, float], ...]) -> tuple[tuple[float, float, float], ...]:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


@dataclass(frozen=True)
class ArmDescriptor:
    arm_id: str
    agent_uid: str
    wrist_camera_uid: str | None
    base_pos_cm: tuple[float, float, float]
    base_quat_wxyz: tuple[float, float, float, float]

    @property
    def rot_world_base(self) -> tuple[tuple[float, float, float], ...]:
        return quat_wxyz_to_matrix(self.base_quat_wxyz)

    @property
    def rot_base_world(self) -> tuple[tuple[float, float, float], ...]:
        return _mat3_transpose(self.rot_world_base)

    def point_base_to_world_cm(self, p_base_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        r = _mat3_vec(self.rot_world_base, p_base_cm)
        return (r[0] + self.base_pos_cm[0], r[1] + self.base_pos_cm[1], r[2] + self.base_pos_cm[2])

    def point_world_to_base_cm(self, p_world_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        shifted = (
            p_world_cm[0] - self.base_pos_cm[0],
            p_world_cm[1] - self.base_pos_cm[1],
            p_world_cm[2] - self.base_pos_cm[2],
        )
        return _mat3_vec(self.rot_base_world, shifted)

    def delta_base_to_world_cm(self, d_base_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        return _mat3_vec(self.rot_world_base, d_base_cm)

    def delta_world_to_base_cm(self, d_world_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        return _mat3_vec(self.rot_base_world, d_world_cm)
