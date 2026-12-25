"""Read-only multi-step chained IK kinematic preview (PREVIEW_MOTION).

Evaluates candidate multi-step motion trajectories strictly from the robot's own
current joint configuration, workspace geofence, and kinematics solver.
Never steps physics, never mutates simulator/reflex/explore state, and never reads
environment object ground truth or obstacle geometry (collisionChecked is always False).
"""

from __future__ import annotations

import math
from typing import Any

from ..config.motion import (
    PREVIEW_ALLOWED_OPS,
    PREVIEW_MAX_CANDIDATES,
    PREVIEW_MAX_STEPS_PER_CANDIDATE,
    PREVIEW_MAX_SUBSTEPS_PER_CANDIDATE,
    PREVIEW_POS_STEP_CM,
    PREVIEW_ROT_STEP_DEG,
)
from ..reflex.joint_guard import check_margins
from .rotation import rotation_error_deg, rpy_to_matrix, slerp_rpy_deg, wrap_angle_deg


def _wrap_angle_deg(angle_deg: float) -> float:
    wrapped = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return 180.0 if abs(wrapped + 180.0) < 1e-9 else wrapped


def _angle_diff_deg(target_deg: float, current_deg: float) -> float:
    return ((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0


def _rpy_to_matrix(rpy_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    roll, pitch, yaw = (math.radians(float(v)) for v in rpy_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _tightest_joint(margins: list[tuple[float, float]]) -> tuple[float, dict[str, Any]]:
    best_val = math.inf
    best_row: dict[str, Any] = {}
    for idx, (lo, hi) in enumerate(margins, start=1):
        for side, val in (("lower", float(lo)), ("upper", float(hi))):
            if val < best_val:
                best_val = val
                best_row = {"joint": idx, "side": side, "marginDeg": round(val, 2)}
    return (round(best_val, 2) if math.isfinite(best_val) else 0.0, best_row)


def _validate_numbers(values: list[Any], *, expected_min: int, expected_max: int, op: str) -> list[float]:
    if not (expected_min <= len(values) <= expected_max):
        raise ValueError(f"invalid_preview_args:{op}")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"invalid_preview_args:{op}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"invalid_preview_args:{op}")
        out.append(fv)
    return out


def validate_preview_candidates(candidates: Any) -> list[dict[str, Any]]:
    if not isinstance(candidates, list) or not (1 <= len(candidates) <= PREVIEW_MAX_CANDIDATES):
        raise ValueError(f"preview_candidates_count_must_be_1_to_{PREVIEW_MAX_CANDIDATES}")
    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            raise ValueError(f"invalid_preview_candidate:{idx}")
        cid = str(cand.get("id", "")).strip()
        if not cid or len(cid) > 64:
            raise ValueError(f"invalid_preview_candidate_id:{idx}")
        if cid in seen_ids:
            raise ValueError(f"duplicate_preview_candidate_id:{cid}")
        seen_ids.add(cid)
        raw_steps = cand.get("steps")
        if not isinstance(raw_steps, list) or not (1 <= len(raw_steps) <= PREVIEW_MAX_STEPS_PER_CANDIDATE):
            raise ValueError(f"preview_steps_count_must_be_1_to_{PREVIEW_MAX_STEPS_PER_CANDIDATE}:{cid}")
        steps: list[dict[str, Any]] = []
        for s_idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                raise ValueError(f"invalid_preview_step:{cid}[{s_idx}]")
            op = str(step.get("op", "")).strip()
            if op not in PREVIEW_ALLOWED_OPS:
                raise ValueError(f"preview_op_not_allowed:{op}")
            raw_args = step.get("args")
            if not isinstance(raw_args, list):
                raise ValueError(f"invalid_preview_args:{op}")
            if op in {"move_delta", "move_to", "move_ee"}:
                nums = _validate_numbers(raw_args, expected_min=3, expected_max=4, op=op)
                if len(nums) == 4 and not (0.05 <= nums[3] <= 1.0):
                    raise ValueError(f"invalid_preview_args:{op}")
            elif op == "descend":
                nums = _validate_numbers(raw_args, expected_min=1, expected_max=2, op=op)
                if not (-30.0 <= nums[0] < 0.0):
                    raise ValueError("invalid_preview_args:descend")
                if len(nums) == 2 and not (0.0 < nums[1] <= 20.0):
                    raise ValueError("invalid_preview_args:descend")
            elif op == "rotate":
                nums = _validate_numbers(raw_args, expected_min=1, expected_max=1, op=op)
                if abs(nums[0]) > 180.0:
                    raise ValueError("invalid_preview_args:rotate")
            elif op == "orient":
                nums = _validate_numbers(raw_args, expected_min=3, expected_max=3, op=op)
                if any(abs(v) > 360.0 for v in nums):
                    raise ValueError("invalid_preview_args:orient")
            else:
                raise ValueError(f"preview_op_not_allowed:{op}")
            steps.append({"op": op, "args": nums})
        validated.append({"id": cid, "steps": steps})
    return validated


def _resolve_segment_target(
    op: str,
    args: list[float],
    cur_pos: tuple[float, float, float],
    cur_rpy: tuple[float, float, float],
    *,
    keep_level: bool,
    level_ref: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], bool]:
    """Return (target_pos, target_rpy, is_translation)."""
    if op == "move_delta":
        return (
            (cur_pos[0] + args[0], cur_pos[1] + args[1], cur_pos[2] + args[2]),
            cur_rpy,
            True,
        )
    if op == "move_to":
        return ((args[0], args[1], args[2]), cur_rpy, True)
    if op == "move_ee":
        rot = _rpy_to_matrix(cur_rpy)
        dx = rot[0][0] * args[0] + rot[0][1] * args[1] + rot[0][2] * args[2]
        dy = rot[1][0] * args[0] + rot[1][1] * args[1] + rot[1][2] * args[2]
        dz = rot[2][0] * args[0] + rot[2][1] * args[1] + rot[2][2] * args[2]
        return ((cur_pos[0] + dx, cur_pos[1] + dy, cur_pos[2] + dz), cur_rpy, True)
    if op == "descend":
        return ((cur_pos[0], cur_pos[1], cur_pos[2] + args[0]), cur_rpy, True)
    if op == "rotate":
        ref_roll = level_ref[0] if (keep_level and level_ref is not None) else cur_rpy[0]
        ref_pitch = level_ref[1] if (keep_level and level_ref is not None) else cur_rpy[1]
        return (cur_pos, (ref_roll, ref_pitch, _wrap_angle_deg(cur_rpy[2] + args[0])), False)
    if op == "orient":
        if keep_level:
            ref_roll = level_ref[0] if level_ref is not None else cur_rpy[0]
            ref_pitch = level_ref[1] if level_ref is not None else cur_rpy[1]
            return (cur_pos, (ref_roll, ref_pitch, _wrap_angle_deg(args[2])), False)
        return (cur_pos, (_wrap_angle_deg(args[0]), _wrap_angle_deg(args[1]), _wrap_angle_deg(args[2])), False)
    raise ValueError(f"preview_op_not_allowed:{op}")


def _preview_one_candidate(
    candidate: dict[str, Any],
    backend: Any,
    reflex: Any,
    start_pos: tuple[float, float, float],
    start_rpy: tuple[float, float, float],
    *,
    keep_level: bool,
) -> dict[str, Any]:
    v_state = backend.begin_kinematic_preview()
    prev_margins = list(v_state["margins"])
    cur_pos = start_pos
    cur_rpy = start_rpy
    min_margin_val, limiting_joint = _tightest_joint(prev_margins)
    level_ref = getattr(reflex, "level_reference_rpy_deg", None)
    if keep_level and level_ref is None:
        level_ref = start_rpy

    steps = candidate["steps"]
    total_steps = len(steps)
    completed_steps = 0
    total_substeps = 0
    workspace_clamped = False
    blocked_reason: str | None = None
    failed_step_index: int | None = None
    blocked_joint_info: dict[str, Any] | None = None
    reached_fraction = 1.0

    for step_idx, step in enumerate(steps):
        op = step["op"]
        args = step["args"]
        target_pos, target_rpy, is_translation = _resolve_segment_target(
            op, args, cur_pos, cur_rpy, keep_level=keep_level, level_ref=level_ref
        )
        if is_translation:
            try:
                checked_pos, ws_note = reflex.check_workspace_readonly(target_pos)
                if ws_note == "WORKSPACE_CLAMPED":
                    workspace_clamped = True
                target_pos = checked_pos
            except ValueError:
                blocked_reason = "WORKSPACE_REJECTED"
                failed_step_index = step_idx
                reached_fraction = round(completed_steps / total_steps, 3)
                break

        pos_dist = math.dist(cur_pos, target_pos)
        if op == "orient":
            max_rot = rotation_error_deg(cur_rpy, target_rpy)
            rot_deltas = (0.0, 0.0, 0.0)
        else:
            rot_deltas = tuple(_angle_diff_deg(target_rpy[i], cur_rpy[i]) for i in range(3))
            max_rot = max(abs(d) for d in rot_deltas)
        n_sub = max(
            1,
            math.ceil(pos_dist / PREVIEW_POS_STEP_CM) if pos_dist > 1e-6 else 1,
            math.ceil(max_rot / PREVIEW_ROT_STEP_DEG) if max_rot > 1e-6 else 1,
        )
        if total_substeps + n_sub > PREVIEW_MAX_SUBSTEPS_PER_CANDIDATE:
            blocked_reason = "SUBSTEP_BUDGET_EXCEEDED"
            failed_step_index = step_idx
            reached_fraction = round(completed_steps / total_steps, 3)
            break

        seg_start_pos = cur_pos
        seg_start_rpy = cur_rpy
        seg_blocked = False
        for k in range(1, n_sub + 1):
            frac = k / n_sub
            sub_pos = tuple(seg_start_pos[i] + (target_pos[i] - seg_start_pos[i]) * frac for i in range(3))
            sub_rpy = (
                slerp_rpy_deg(seg_start_rpy, target_rpy, frac)
                if op == "orient"
                else tuple(_wrap_angle_deg(seg_start_rpy[i] + rot_deltas[i] * frac) for i in range(3))
            )
            step_out = backend.step_kinematic_preview(v_state, cur_pos, cur_rpy, sub_pos, sub_rpy)
            total_substeps += 1
            if step_out is None:
                blocked_reason = "IK_UNREACHABLE"
                failed_step_index = step_idx
                reached_fraction = round((completed_steps + (k - 1) / n_sub) / total_steps, 3)
                seg_blocked = True
                break
            next_v_state, next_margins = step_out
            step_fb: dict[str, Any] = {}
            try:
                check_margins(prev_margins, next_margins, step_fb)
            except ValueError as err:
                blocked_reason = str(err)
                failed_step_index = step_idx
                if isinstance(step_fb.get("joint"), dict):
                    j = step_fb["joint"]
                    blocked_joint_info = {
                        k_j: (round(v_j, 2) if isinstance(v_j, float) else v_j)
                        for k_j, v_j in j.items()
                    }
                reached_fraction = round((completed_steps + (k - 1) / n_sub) / total_steps, 3)
                seg_blocked = True
                break

            v_state = next_v_state
            prev_margins = next_margins
            cur_pos = sub_pos
            cur_rpy = sub_rpy
            step_min, step_tight = _tightest_joint(next_margins)
            if step_min < min_margin_val:
                min_margin_val = step_min
                limiting_joint = step_tight

        if seg_blocked:
            break
        completed_steps += 1

    reachable = blocked_reason is None
    if reachable:
        reached_fraction = 1.0
    final_limiting = blocked_joint_info or limiting_joint or None
    return {
        "id": candidate["id"],
        "reachable": reachable,
        "completedSteps": completed_steps,
        "totalSteps": total_steps,
        "failedStepIndex": failed_step_index,
        "blockedReason": blocked_reason,
        "reachedPosCm": [round(v, 2) for v in cur_pos],
        "reachedRpyDeg": [round(v, 1) for v in cur_rpy],
        "reachedFraction": reached_fraction,
        "minJointMarginDeg": round(min_margin_val, 2),
        "limitingJoint": final_limiting,
        "workspaceClamped": workspace_clamped,
    }


def preview_motion_candidates(
    backend: Any,
    reflex: Any,
    candidates: Any,
    *,
    keep_level: bool = False,
    episode_id: str | None = None,
    observation_id: int | None = None,
) -> dict[str, Any]:
    """Run read-only multi-step chained IK preview across up to 4 candidate trajectories."""
    if getattr(backend, "observation_mode", "sensors") == "vision":
        raise ValueError("vision_mode_disabled")
    if not all(math.isfinite(float(v)) for v in (*backend.ee_pos_cm[:3], *backend.ee_rpy_deg[:3])):
        raise ValueError("invalid_feedback")
    if not callable(getattr(backend, "begin_kinematic_preview", None)) or not callable(
        getattr(backend, "step_kinematic_preview", None)
    ):
        raise ValueError("kinematic_preview_unavailable")

    validated = validate_preview_candidates(candidates)
    start_pos = tuple(float(v) for v in backend.ee_pos_cm[:3])
    start_rpy = tuple(float(v) for v in backend.ee_rpy_deg[:3])
    start_state = backend.begin_kinematic_preview()
    start_min_margin, _ = _tightest_joint(list(start_state["margins"]))

    results = [
        _preview_one_candidate(
            cand,
            backend,
            reflex,
            start_pos,
            start_rpy,
            keep_level=bool(keep_level),
        )
        for cand in validated
    ]
    return {
        "type": "preview_motion_result",
        "ok": True,
        "episodeId": str(episode_id or getattr(backend, "episode_id", "") or ""),
        "observationId": int(observation_id or 0),
        "physicsStep": int(backend.clock.physics_steps),
        "startPosCm": [round(v, 2) for v in start_pos],
        "startRpyDeg": [round(v, 1) for v in start_rpy],
        "startMinJointMarginDeg": round(start_min_margin, 2),
        "collisionChecked": False,
        "results": results,
    }
