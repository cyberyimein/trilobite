"""Read-only surface samples in a single calibrated RGB-D frame."""

from __future__ import annotations

import math
from collections import deque

from .config import perception as cfg


def point_at(cal, u, v, depth):
    x = (u / cal.scale_x + cal.crop_x - cal.cx) * depth / cal.fx
    y = (v / cal.scale_y + cal.crop_y - cal.cy) * depth / cal.fy
    return tuple(
        row[0] * x + row[1] * y + row[2] * depth + row[3] for row in cal.T_base_cam[:3]
    )


def _shape(points):
    """Fit a normal from the best-conditioned pair of covariance rows."""
    n = len(points)
    center = [sum(axis) / n for axis in zip(*points)]
    centered = [(x - center[0], y - center[1], z - center[2]) for x, y, z in points]
    cov = [[sum(p[i] * p[j] for p in centered) / n for j in range(3)] for i in range(3)]
    xx, xy, _ = cov[0]
    yy = cov[1][1]
    spread = math.hypot(xx - yy, 2 * xy)
    angle = None
    if spread > 0 and xx + yy + spread >= cfg.REGION_AXIS_MIN_VARIANCE_RATIO * (
        xx + yy - spread
    ):
        angle = round(math.degrees(math.atan2(2 * xy, xx - yy)) / 2, 2)

    def cross(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    normals = [cross(cov[i], cov[i - 1]) for i in range(3)]
    normal = max(normals, key=lambda v: math.hypot(*v))
    length = math.hypot(*normal)
    if length <= 1e-12:
        return angle, None, None
    unit = [v / length for v in normal]
    rms = math.sqrt(sum(sum(a * b for a, b in zip(unit, p)) ** 2 for p in centered) / n)
    return (
        angle,
        [round(v, 5) for v in unit] if rms <= cfg.REGION_PLANAR_RMS_CM else None,
        round(rms, 4),
    )


def _neighbors(uv):
    u, v = uv
    return ((u - 1, v), (u + 1, v), (u, v - 1), (u, v + 1))


def _interior_sample(component):
    # A distance transform keeps the representative off edges and out of holes.
    us, vs = zip(*component)
    cx, cy = sum(us) / len(us), sum(vs) / len(vs)
    edge = [p for p in component if any(q not in component for q in _neighbors(p))]
    distances = dict.fromkeys(edge, 0)
    queue = deque(edge)
    while queue:
        p = queue.popleft()
        for q in _neighbors(p):
            if q in component and q not in distances:
                distances[q] = distances[p] + 1
                queue.append(q)
    return min(
        component, key=lambda p: (-distances[p], (p[0] - cx) ** 2 + (p[1] - cy) ** 2, p)
    )


def measure_region(obs, cal, camera, u, v, side, mask=None):
    start_x, start_y = u - side // 2, v - side // 2
    x0, y0 = max(0, start_x), max(0, start_y)
    x1, y1 = min(cal.width, start_x + side), min(cal.height, start_y + side)
    area = (x1 - x0) * (y1 - y0)
    depths = {}
    for y in range(y0, y1):
        for x in range(x0, x1):
            d = cal.depth_at(x, y)
            if d is None or not math.isfinite(d) or d <= cfg.MIN_VALID_DEPTH_CM:
                continue
            if mask and mask(point_at(cal, x, y, d)):
                continue
            depths[x, y] = d

    def _connected(p, q):
        dp, dq = depths[p], depths[q]
        if abs(dq - dp) <= cfg.REGION_EDGE_CM:
            return True
        if abs(dq - dp) > cfg.REGION_MAX_SLOPE_STEP_CM:
            return False
        # On any 3D plane viewed through a pinhole camera, inverse depth (1/d) is strictly
        # linear in pixel coordinates (u, v). Checking second-order continuity in 1/d keeps
        # oblique planes intact while rejecting step edges and sharp creases symmetrically.
        r = (2 * p[0] - q[0], 2 * p[1] - q[1])
        s = (2 * q[0] - p[0], 2 * q[1] - p[1])
        has_r = r in depths
        has_s = s in depths
        if not has_r and not has_s:
            return False
        if has_r:
            w_pred_q = 2.0 / dp - 1.0 / depths[r]
            if w_pred_q <= 1e-6 or abs(dq - 1.0 / w_pred_q) > cfg.REGION_EDGE_CM:
                return False
        if has_s:
            w_pred_p = 2.0 / dq - 1.0 / depths[s]
            if w_pred_p <= 1e-6 or abs(dp - 1.0 / w_pred_p) > cfg.REGION_EDGE_CM:
                return False
        return True

    remaining = set(depths)
    components = []
    for seed in depths:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        stack = [seed]
        group = {seed}
        while stack:
            p = stack.pop()
            for q in _neighbors(p):
                if q in remaining and _connected(p, q):
                    remaining.remove(q)
                    stack.append(q)
                    group.add(q)
        if len(group) >= cfg.REGION_MIN_PIXELS:
            components.append(group)
    components.sort(key=lambda c: ((u, v) not in c, -len(c)))
    center = None
    surfaces = []
    used = 0
    for i, group in enumerate(components[: cfg.REGION_MAX_SURFACES]):
        sid = f"s{i + 1}"
        if (u, v) in group:
            center = sid
        used += len(group)
        sample = _interior_sample(group)
        points = [point_at(cal, *p, depths[p]) for p in group]
        angle, normal, rms = _shape(points)
        xyz = point_at(cal, *sample, depths[sample])
        surfaces.append(
            {
                "id": sid,
                "sampleUV": list(sample),
                "posCm": [round(a, 3) for a in xyz],
                "cameraDepthCm": round(depths[sample], 3),
                "coverage": round(len(group) / area, 5),
                "axisDeg": angle,
                "normalBase": normal,
                "planeResidualCm": rms,
                "touchesBoundary": any(
                    x in (x0, x1 - 1) or y in (y0, y1 - 1) for x, y in group
                ),
            }
        )
    return {
        "episodeId": obs.get("episodeId"),
        "observationId": obs["observationId"],
        "captureMonoMs": obs["captureMonoMs"],
        "calibrationVersion": cal.calibration_version,
        "camera": camera,
        "imageSize": [cal.width, cal.height],
        "windowXYWH": [x0, y0, x1 - x0, y1 - y0],
        "clippedFraction": round(1 - area / (side * side), 5),
        "unknownFraction": round(1 - used / area, 5),
        "status": "UNKNOWN"
        if not surfaces
        else "SINGLE"
        if len(surfaces) == 1
        else "MULTIPLE",
        "centerSurfaceId": center,
        "centerDepthCm": depths.get((u, v)),
        "surfaces": surfaces,
        "omittedSurfaces": len(components) - len(surfaces),
    }
