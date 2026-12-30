"""Protocol constants, 7-DoF discrete action validation, and coordinate helpers.

Verified against EmbodiedBench commit 9be4e980:
- embodiedbench/envs/eb_manipulation/EBManEnv.py
- embodiedbench/envs/eb_manipulation/eb_man_utils.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, Tuple

SCENE_BOUNDS: Tuple[float, float, float, float, float, float] = (
    -0.3,
    -0.5,
    0.6,
    0.7,
    0.5,
    1.6,
)
VOXEL_SIZE: int = 100
POS_MIN_INDEX: int = 0
POS_MAX_INDEX: int = VOXEL_SIZE - 1  # 99

ROTATION_RESOLUTION_DEG: int = 3
ROT_MIN_INDEX: int = 0
ROT_MAX_INDEX: int = 120  # 0 -> -180 deg, 60 -> 0 deg, 120 -> +180 deg

GRIPPER_CLOSED: int = 0
GRIPPER_OPEN: int = 1
GRIPPER_VALID_VALUES: Tuple[int, int] = (GRIPPER_CLOSED, GRIPPER_OPEN)

MAX_EPISODE_STEPS: int = 15
DEFAULT_RESOLUTION: int = 500
SUPPORTED_RESOLUTIONS: Tuple[int, int, int] = (300, 500, 700)

VALID_EVAL_SETS: Tuple[str, ...] = (
    "base",
    "common_sense",
    "complex",
    "spatial",
    "visual",
)

EB_PROTOCOL_VERSION: str = "eb-man-v1"
EB_UPSTREAM_COMMIT: str = "9be4e980"


class EbProtocolError(ValueError):
    """Structured error raised on invalid EB protocol inputs."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class DiscreteAction7D:
    x: int
    y: int
    z: int
    roll: int
    pitch: int
    yaw: int
    gripper: int

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.z, self.roll, self.pitch, self.yaw, self.gripper]

    def world_position_m(self) -> Tuple[float, float, float]:
        """Map discrete voxel indices [0..99] to cell-center world meters."""
        mins = SCENE_BOUNDS[:3]
        maxs = SCENE_BOUNDS[3:]
        res = [(maxs[i] - mins[i]) / VOXEL_SIZE for i in range(3)]
        return (
            mins[0] + res[0] * self.x + res[0] / 2.0,
            mins[1] + res[1] * self.y + res[1] / 2.0,
            mins[2] + res[2] * self.z + res[2] / 2.0,
        )

    def euler_xyz_deg(self) -> Tuple[int, int, int]:
        """Map discrete rotation indices [0..120] to extrinsic xyz Euler degrees."""
        return (
            self.roll * ROTATION_RESOLUTION_DEG - 180,
            self.pitch * ROTATION_RESOLUTION_DEG - 180,
            self.yaw * ROTATION_RESOLUTION_DEG - 180,
        )

    @property
    def gripper_state(self) -> str:
        return "OPEN" if self.gripper == GRIPPER_OPEN else "CLOSED"


def _require_strict_int(value: Any, name: str) -> int:
    # In Python, isinstance(True, int) is True; explicitly reject booleans.
    if isinstance(value, bool) or not isinstance(value, int):
        raise EbProtocolError(
            "INVALID_ACTION_TYPE",
            f"Action component '{name}' must be an integer, got {type(value).__name__} ({value!r}).",
        )
    return value


def validate_discrete_action(raw: Any) -> DiscreteAction7D:
    """Strictly validate a 7-DoF EB-Manipulation discrete action vector."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 7:
        raise EbProtocolError(
            "INVALID_ACTION_LENGTH",
            f"Discrete action must be a 7-element integer array [X, Y, Z, Roll, Pitch, Yaw, Gripper], got {raw!r}.",
        )
    names = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
    vals = [_require_strict_int(raw[i], names[i]) for i in range(7)]

    for i in range(3):
        if not (POS_MIN_INDEX <= vals[i] <= POS_MAX_INDEX):
            raise EbProtocolError(
                "POSITION_INDEX_OUT_OF_RANGE",
                f"Position index '{names[i]}'={vals[i]} out of range [{POS_MIN_INDEX}, {POS_MAX_INDEX}].",
            )
    for i in range(3, 6):
        if not (ROT_MIN_INDEX <= vals[i] <= ROT_MAX_INDEX):
            raise EbProtocolError(
                "ROTATION_INDEX_OUT_OF_RANGE",
                f"Rotation index '{names[i]}'={vals[i]} out of range [{ROT_MIN_INDEX}, {ROT_MAX_INDEX}].",
            )
    if vals[6] not in GRIPPER_VALID_VALUES:
        raise EbProtocolError(
            "INVALID_GRIPPER_VALUE",
            f"Gripper value {vals[6]} must be 0 (CLOSED) or 1 (OPEN).",
        )
    return DiscreteAction7D(*vals)


def validate_eval_set(eval_set: Any) -> str:
    if not isinstance(eval_set, str) or eval_set not in VALID_EVAL_SETS:
        raise EbProtocolError(
            "INVALID_EVAL_SET",
            f"evalSet must be one of {list(VALID_EVAL_SETS)}, got {eval_set!r}.",
        )
    return eval_set


def validate_episode_index(episode_index: Any) -> int:
    if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
        raise EbProtocolError(
            "INVALID_EPISODE_INDEX",
            f"episodeIndex must be a non-negative integer, got {episode_index!r}.",
        )
    return episode_index


def world_point_to_voxel(point: Sequence[float]) -> Tuple[int, int, int]:
    """Matches upstream eb_man_utils.point_to_voxel_index for a 3D world point (meters)."""
    if len(point) != 3:
        raise EbProtocolError("INVALID_POINT", "World point must have 3 coordinates.")
    out: list[int] = []
    for i in range(3):
        v = float(point[i])
        if not math.isfinite(v):
            raise EbProtocolError("INVALID_POINT", f"Non-finite coordinate at axis {i}.")
        res = (SCENE_BOUNDS[i + 3] - SCENE_BOUNDS[i]) / (VOXEL_SIZE + 1e-12)
        idx = int(math.floor((v - SCENE_BOUNDS[i]) / (res + 1e-12)))
        idx = max(POS_MIN_INDEX, min(POS_MAX_INDEX, idx))
        out.append(idx)
    return (out[0], out[1], out[2])
