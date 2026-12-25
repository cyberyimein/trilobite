"""Advisory, sampled vertical clearances. Never authorize motion from these estimates."""

from __future__ import annotations

import math
from statistics import median

from ..config import perception as cfg
from .region import point_at


def _frame(obs):
    """Use the calibrated wrist image right axis (parallel to jaw travel)."""
    sensor = obs.get("sensor", {})
    wrist = obs.get("calibrations", {}).get("wrist")
    if not wrist or not wrist.valid_geometry():
        return None
    pos = sensor.get("eePosCm")
    rpy = sensor.get("eeRpyDeg")
    width = sensor.get("gripWidthCm")
    if not pos or len(pos) != 3 or not rpy or len(rpy) != 3:
        return None
    if not all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in (*pos, *rpy, width)
    ):
        return None
    if width < 0 or width > cfg.GRIP_MAX_OPEN_CM:
        return None
    if (
        abs(abs(rpy[0]) - 180) > cfg.GRASP_LEVEL_TOL_DEG
        or abs(rpy[1]) > cfg.GRASP_LEVEL_TOL_DEG
    ):
        return None
    m = wrist.T_base_cam
    norm = math.hypot(m[0][0], m[1][0])
    if norm < math.cos(math.radians(cfg.GRASP_LEVEL_TOL_DEG)):
        return None
    return pos, width, m[0][0] / norm, m[1][0] / norm


def finger_mask(obs):
    frame = _frame(obs)
    if not frame:
        return None
    (x, y, z), width, c, s = frame

    def inside(point):
        dx, dy = point[0] - x, point[1] - y
        lateral = abs(dx * c + dy * s)
        return (
            point[2] >= z - cfg.FINGER_BELOW_TCP_CM
            and width / 2 <= lateral <= width / 2 + cfg.FINGER_THICKNESS_CM
            and abs(dy * c - dx * s) <= cfg.FINGER_HALF_LENGTH_CM
        )

    return inside


def _views(obs):
    return [
        cal
        for cal in obs.get("calibrations", {}).values()
        if cal and cal.valid_geometry()
    ]


def _project_depth(cal, x, y, z):
    m = cal.T_base_cam
    a, b, c = x - m[0][3], y - m[1][3], z - m[2][3]
    d = a * m[0][2] + b * m[1][2] + c * m[2][2]
    if d <= cfg.MIN_VALID_DEPTH_CM:
        return None
    u = (
        cal.fx * (a * m[0][0] + b * m[1][0] + c * m[2][0]) / d + cal.cx - cal.crop_x
    ) * cal.scale_x
    v = (
        cal.fy * (a * m[0][1] + b * m[1][1] + c * m[2][1]) / d + cal.cy - cal.crop_y
    ) * cal.scale_y
    if not (0 <= u < cal.width and 0 <= v < cal.height):
        return None
    depth = cal.depth_at(u, v)
    if depth is None or not math.isfinite(depth) or depth <= cfg.MIN_VALID_DEPTH_CM:
        return None
    return u, v, d, depth


def _column(views, x, y, start):
    """Require line-of-sight along the descent, never extrapolate behind a foreground."""
    if start < 0:
        return None
    steps = math.ceil(start / cfg.DEPTH_RAY_STEP_CM)
    for i in range(steps + 1):
        z = max(0, start - i * cfg.DEPTH_RAY_STEP_CM)
        free = False
        hits = []
        for cal in views:
            sample = _project_depth(cal, x, y, z)
            if not sample:
                continue
            _, _, expected, depth = sample
            dz = cal.T_base_cam[2][2]
            if depth > expected + cfg.DEPTH_MATCH_CM:
                free = True
            if dz >= -1e-6:
                continue
            surface = z + (depth - expected) / dz
            if (
                surface > start + cfg.DEPTH_MATCH_CM
                or abs(z - surface) > cfg.DEPTH_RAY_STEP_CM
            ):
                continue
            check = _project_depth(cal, x, y, surface)
            if check and abs(check[3] - check[2]) <= cfg.DEPTH_MATCH_CM:
                hits.append(surface)
        if hits:
            h = max(hits)
            if h - min(hits) > cfg.DEPTH_MATCH_CM:
                return None
            # A second ray passing *through* the candidate contradicts the hit.
            # A nearer return may just occlude it and is not a contradiction.
            for cal in views:
                check = _project_depth(cal, x, y, h)
                if check and check[3] - check[2] > cfg.DEPTH_MATCH_CM:
                    return None
            return h
        if not free:
            return None
    return None


def _line(lo, hi, pitch):
    count = max(1, math.ceil((hi - lo) / pitch))
    return [lo + (hi - lo) * i / count for i in range(count + 1)]


def _finger_samples(frame, views, sign):
    (x, y, z), width, c, s = frame
    tip = z - cfg.FINGER_BELOW_TCP_CM
    for a in _line(
        width / 2, width / 2 + cfg.FINGER_THICKNESS_CM, cfg.FINGER_SAMPLE_PITCH_CM
    ):
        for b in _line(
            -cfg.FINGER_HALF_LENGTH_CM,
            cfg.FINGER_HALF_LENGTH_CM,
            cfg.FINGER_SAMPLE_PITCH_CM,
        ):
            h = _column(views, x + sign * a * c - b * s, y + sign * a * s + b * c, tip)
            yield None if h is None else max(0, tip - h)


def grasp_depth(obs, *, include_finger_clearance: bool = True):
    frame = _frame(obs)
    result = dict(
        observationId=obs["observationId"],
        leftClearanceCm=None,
        rightClearanceCm=None,
        centerSurfaceZCm=None,
    )
    if not frame:
        return {**result, "reason": "geometry_unavailable"}
    (x, y, z), width, c, s = frame
    views = _views(obs)
    radius = min(width / 4, cfg.FINGER_SAMPLE_PITCH_CM)
    center = [
        _column(views, x + a * c - b * s, y + a * s + b * c, z)
        for a in (-radius, 0, radius)
        for b in (-radius, 0, radius)
    ]
    # Keep the central surface separate from neighboring table samples.
    if obs.get("_snapshotHoldState", "OPEN") == "OPEN" and center[4] is not None:
        near = [
            h
            for h in center
            if h is not None and abs(h - center[4]) <= cfg.DEPTH_MATCH_CM
        ]
        if len(near) >= cfg.REGION_MIN_PIXELS:
            result["centerSurfaceZCm"] = round(median(near), 3)
    if include_finger_clearance:
        for side, sign in (("left", -1), ("right", 1)):
            distances = list(_finger_samples(frame, views, sign))
            valid = [d for d in distances if d is not None]
            result[side + "Coverage"] = round(len(valid) / len(distances), 3)
            if valid:
                result[side + "ObservedMinCm"] = round(min(valid), 3)
                if len(valid) == len(distances):
                    result[side + "ClearanceCm"] = round(min(valid), 3)
    return result


def grasp_depth_center_only(obs):
    """Static variant used when advisory.fingerDescentClearance is disabled."""
    return grasp_depth(obs, include_finger_clearance=False)


def path_check(grasp, requested, bounded):
    result = dict(
        observationId=grasp.get("observationId"),
        requestedDzCm=requested,
        boundedDzCm=bounded,
        advisory=True,
    )
    for side in ("left", "right"):
        distance = grasp.get(side + "ObservedMinCm")
        if distance is not None and distance <= abs(bounded) + cfg.DEPTH_PATH_MARGIN_CM:
            result[side] = "BLOCKED"
        elif grasp.get(side + "ClearanceCm") is None:
            result[side] = "UNKNOWN"
        else:
            result[side] = "CLEAR"
    states = [result["left"], result["right"]]
    result["result"] = next(k for k in ("BLOCKED", "UNKNOWN", "CLEAR") if k in states)
    return result
