"""Allowlist-only observation sanitizer and evaluator isolation boundary.

Core invariant (docs/RUA_EMBODIMENT_ADAPTATION.md §1 & §3):
- Agent-facing payloads are constructed exclusively from an explicit allowlist.
- Hidden simulator fields (*_depth, *_mask, *_point_cloud, misc, object_informations,
  joint_positions, gripper_pose, state, wrist_rgb/shoulder/overhead when multiview=False,
  task_success, reward) NEVER enter agent-facing responses.
- Mutating any hidden field while holding public fields constant MUST produce
  an identical public payload.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from .protocol import (
    EB_PROTOCOL_VERSION,
    EB_UPSTREAM_COMMIT,
    EbProtocolError,
    POS_MAX_INDEX,
    POS_MIN_INDEX,
)

# Explicit documentation of forbidden raw simulator keys for audit & tests.
FORBIDDEN_DECISION_KEYS: Tuple[str, ...] = (
    "front_depth",
    "wrist_depth",
    "left_shoulder_depth",
    "right_shoulder_depth",
    "overhead_depth",
    "front_mask",
    "wrist_mask",
    "left_shoulder_mask",
    "right_shoulder_mask",
    "overhead_mask",
    "front_point_cloud",
    "wrist_point_cloud",
    "misc",
    "object_informations",
    "object_information",
    "joint_positions",
    "joint_velocities",
    "joint_forces",
    "gripper_pose",
    "gripper_open",
    "gripper_joint_positions",
    "gripper_touch_forces",
    "state",
    "task_success",
    "taskSuccess",
    "reward",
    "oracle",
    "hidden",
)


@dataclass(frozen=True)
class RawPublicObservationInput:
    """Strictly the fields permitted to cross into the agent-facing observation."""

    episode_id: str
    observation_id: int
    step: int
    max_steps: int
    eval_set: str
    episode_index: int
    task_variation: str
    instruction: str
    resolution: int
    front_rgb_b64: str
    image_format: str
    xyz_axes_drawn: bool
    detection_boxes_drawn: bool
    avg_obj_coord: Mapping[str, Any]
    capture_mono_ms: float
    terminated: bool
    truncated: bool
    action_success: Optional[bool] = None
    env_feedback: Optional[str] = None
    multiview: bool = False


def sanitize_avg_obj_coord(raw: Any) -> Dict[str, list[int]]:
    """Return a clean dict of {"object k": [x, y, z]} with integer voxel coords."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise EbProtocolError("INVALID_AVG_OBJ_COORD", "avg_obj_coord must be a mapping.")
    clean: Dict[str, list[int]] = {}
    for key, coord in raw.items():
        if not isinstance(key, str):
            continue
        if not isinstance(coord, (list, tuple)) or len(coord) != 3:
            raise EbProtocolError(
                "INVALID_AVG_OBJ_COORD",
                f"Object coordinate for {key!r} must be a 3-element sequence.",
            )
        xyz: list[int] = []
        for c in coord:
            if isinstance(c, bool) or isinstance(c, float):
                raise EbProtocolError("INVALID_AVG_OBJ_COORD", f"Non-integer coordinate {c!r} for {key!r}.")
            try:
                iv = int(c)
            except (TypeError, ValueError) as exc:
                raise EbProtocolError(
                    "INVALID_AVG_OBJ_COORD",
                    f"Non-integer coordinate {c!r} for {key!r}.",
                ) from exc
            # Observed object voxel projections may legitimately fall outside [0, 99]
            # (e.g. an object knocked past the workspace edge); keep strict [0, 99]
            # validation on commanded actions only.
            xyz.append(iv)
        clean[key] = xyz
    return clean


_REWARD_SENTENCE_RE = re.compile(
    r"\s*The current reward obtained is\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?\.?",
    re.IGNORECASE,
)


def sanitize_env_feedback(raw: str) -> str:
    """Strip reward score text from upstream env_feedback while preserving step & validity diagnostics."""
    return _REWARD_SENTENCE_RE.sub("", str(raw)).strip()


def build_public_observation(data: RawPublicObservationInput) -> Dict[str, Any]:
    """Construct an allowlist-only public observation dict for the agent."""
    obs: Dict[str, Any] = {
        "protocolVersion": EB_PROTOCOL_VERSION,
        "upstreamCommit": EB_UPSTREAM_COMMIT,
        "episodeId": str(data.episode_id),
        "observationId": int(data.observation_id),
        "step": int(data.step),
        "maxSteps": int(data.max_steps),
        "evalSet": str(data.eval_set),
        "episodeIndex": int(data.episode_index),
        "taskVariation": str(data.task_variation),
        "instruction": str(data.instruction),
        "resolution": int(data.resolution),
        "frontRgbB64": str(data.front_rgb_b64),
        "imageFormat": str(data.image_format),
        "annotations": {
            "xyzAxes": bool(data.xyz_axes_drawn),
            "detectionBoxes": bool(data.detection_boxes_drawn),
        },
        "avgObjCoord": sanitize_avg_obj_coord(data.avg_obj_coord),
        "coordMeta": {
            "frame": "eb_voxel",
            "unit": "cell",
            "source": "native",
            "numberingScope": "single_frame_sorted_by_y",
        },
        "captureMonoMs": float(data.capture_mono_ms),
        "terminated": bool(data.terminated),
        "truncated": bool(data.truncated),
    }
    if data.multiview:
        obs["multiview"] = True
    if data.action_success is not None:
        obs["actionSuccess"] = bool(data.action_success)
    if data.env_feedback is not None:
        obs["envFeedback"] = sanitize_env_feedback(data.env_feedback)
    return obs


def build_evaluator_result(
    *,
    episode_id: str,
    eval_set: str,
    episode_index: int,
    task_variation: str,
    instruction: str,
    steps: int,
    max_steps: int,
    task_success: bool,
    terminated: bool,
    truncated: bool,
    termination_reason: Optional[str],
    action_successes: list[bool],
) -> Dict[str, Any]:
    """Build the evaluator-only result payload returned exclusively by POST /evaluate."""
    return {
        "episodeId": str(episode_id),
        "evalSet": str(eval_set),
        "episodeIndex": int(episode_index),
        "taskVariation": str(task_variation),
        "instruction": str(instruction),
        "success": bool(task_success),
        "score": 1.0 if task_success else 0.0,
        "steps": int(steps),
        "maxSteps": int(max_steps),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "terminationReason": termination_reason,
        "validActionCount": sum(1 for ok in action_successes if ok),
        "invalidActionCount": sum(1 for ok in action_successes if not ok),
    }
