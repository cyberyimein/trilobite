"""System-native read-only Body Memory (Body Schema / Proprioception + Held Object Tracking).

Strictly zero-cheating:
- Layer 1 (Proprioception): TCP pose, empirically calibrated Panda jaw closing axis (R_col1)
  and fingertip approach axis (R_col2), grip width, holding state, and tightest joint margin
  from forward kinematics + joint encoders.
- Layer 2 (Held Object Extension): Established automatically upon grasp either by migrating
  the grasped World Memory anchor or by segmenting the pre-grasp RGB-D depth cloud around TCP
  via 3D PCA (no simulator object ground truth). Automatically rotated and translated with TCP
  rigid-body kinematics on every step; confidence downgrades on slip/hard contact; releases back
  to World Memory when gripper opens.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

from ..config.perception import (
    BODY_ELONGATED_MIN_LENGTH_CM,
    BODY_ELONGATED_MIN_RATIO,
    BODY_GRASP_BIND_RADIUS_CM,
    BODY_PREGRASP_BUFFER_SIZE,
    BODY_RGBD_ELONGATED_BONUS,
    BODY_RGBD_MATCH_TCP_RADIUS_CM,
    BODY_RGBD_MAX_ABOVE_TCP_CM,
    BODY_RGBD_MIN_COMPONENT_POINTS,
    BODY_RGBD_MIN_HALF_WINDOW_PX,
    BODY_RGBD_SAMPLE_SCORE_CAP,
    BODY_RGBD_SAMPLE_SCORE_DIVISOR,
    BODY_RGBD_SEARCH_WINDOW_FRAC,
    BODY_RGBD_STEP_PX,
    BODY_RGBD_TABLE_MARGIN_CM,
    MIN_VALID_DEPTH_CM,
    REGION_EDGE_CM,
    REGION_MAX_SLOPE_STEP_CM,
)
from ..body.grasp_depth import finger_mask
from ..body.region import _jacobi_eigen_3x3, point_at
from ..rotation_utils import rotation_error_deg, rpy_to_matrix
from .spatial import DynamicSpatialMemory, SpatialAnchor


def _mat_vec(rot: tuple[tuple[float, float, float], ...], vec: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        rot[0][0] * vec[0] + rot[0][1] * vec[1] + rot[0][2] * vec[2],
        rot[1][0] * vec[0] + rot[1][1] * vec[1] + rot[1][2] * vec[2],
        rot[2][0] * vec[0] + rot[2][1] * vec[1] + rot[2][2] * vec[2],
    )


def _mat_t_vec(rot: tuple[tuple[float, float, float], ...], vec: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        rot[0][0] * vec[0] + rot[1][0] * vec[1] + rot[2][0] * vec[2],
        rot[0][1] * vec[0] + rot[1][1] * vec[1] + rot[2][1] * vec[2],
        rot[0][2] * vec[0] + rot[1][2] * vec[1] + rot[2][2] * vec[2],
    )


def _tightest_joint_info(joint_margins_deg: Any) -> tuple[float | None, dict[str, Any] | None]:
    if not isinstance(joint_margins_deg, (list, tuple)) or not joint_margins_deg:
        return (None, None)
    best_val = math.inf
    best_row: dict[str, Any] | None = None
    for idx, pair in enumerate(joint_margins_deg, start=1):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        for side, raw in (("lower", pair[0]), ("upper", pair[1])):
            val = float(raw)
            if math.isfinite(val) and val < best_val:
                best_val = val
                best_row = {"joint": idx, "side": side, "marginDeg": round(val, 2)}
    return (round(best_val, 2) if math.isfinite(best_val) else None, best_row)


def _estimate_held_geometry_from_rgbd(
    observations: list[dict[str, Any]],
    tcp_pos_cm: tuple[float, float, float],
    z_table_cm: float = 0.0,
) -> dict[str, Any] | None:
    """Estimate held object 3D axis & endpoints strictly from pre-grasp RGB-D depth around TCP."""
    best_candidate: dict[str, Any] | None = None
    best_score = -math.inf

    # Prefer most recent pre-grasp observations (newest first), checking both base & wrist cameras.
    for obs in reversed(observations):
        if not isinstance(obs, dict):
            continue
        calibrations = obs.get("calibrations")
        cam_entries: list[tuple[str, Any]] = []
        if isinstance(calibrations, dict):
            for cam_name in ("base", "wrist"):
                cal = calibrations.get(cam_name)
                if cal is not None:
                    cam_entries.append((cam_name, cal))
        elif obs.get("calibration") is not None:
            cam_entries.append(("wrist", obs["calibration"]))

        fmask = finger_mask(obs)
        for cam_name, cal in cam_entries:
            valid_geom = getattr(cal, "valid_geometry", None)
            project = getattr(cal, "project_base_point", None)
            depth_at = getattr(cal, "depth_at", None)
            if not (callable(project) and callable(depth_at)):
                continue
            if callable(valid_geom) and not valid_geom():
                continue
            try:
                proj = project(tcp_pos_cm)
            except (TypeError, ValueError):
                continue
            if proj is None:
                continue
            pu, pv = float(proj[0]), float(proj[1])
            width, height = int(cal.width), int(cal.height)
            if not (0.0 <= pu < width and 0.0 <= pv < height):
                continue

            half_w = max(BODY_RGBD_MIN_HALF_WINDOW_PX, int(width * BODY_RGBD_SEARCH_WINDOW_FRAC * 0.5))
            half_h = max(BODY_RGBD_MIN_HALF_WINDOW_PX, int(height * BODY_RGBD_SEARCH_WINDOW_FRAC * 0.5))
            x0 = max(0, int(round(pu)) - half_w)
            x1 = min(width, int(round(pu)) + half_w)
            y0 = max(0, int(round(pv)) - half_h)
            y1 = min(height, int(round(pv)) + half_h)
            step = max(1, BODY_RGBD_STEP_PX)

            # Sample 3D points above tabletop and below upper robot arm within window
            grid_pts: dict[tuple[int, int], tuple[float, tuple[float, float, float]]] = {}
            max_z = tcp_pos_cm[2] + BODY_RGBD_MAX_ABOVE_TCP_CM
            min_z = z_table_cm + BODY_RGBD_TABLE_MARGIN_CM
            for gy, y in enumerate(range(y0, y1, step)):
                for gx, x in enumerate(range(x0, x1, step)):
                    d = depth_at(x, y)
                    if d is None or not math.isfinite(float(d)) or float(d) <= MIN_VALID_DEPTH_CM:
                        continue
                    pt = point_at(cal, x, y, float(d))
                    if pt[2] < min_z or pt[2] > max_z:
                        continue
                    if cam_name == "wrist" and fmask and fmask(pt):
                        continue
                    grid_pts[(gx, gy)] = (float(d), pt)

            if len(grid_pts) < BODY_RGBD_MIN_COMPONENT_POINTS:
                continue

            # Connected components on sampled grid using depth continuity
            remaining = set(grid_pts)
            components: list[list[tuple[int, int]]] = []
            max_gx = max(0, (x1 - x0 - 1) // step)
            max_gy = max(0, (y1 - y0 - 1) // step)
            edge_tol = max(REGION_EDGE_CM * step, 1.0)
            while remaining:
                seed = next(iter(remaining))
                remaining.remove(seed)
                stack = [seed]
                comp = [seed]
                while stack:
                    cx, cy = stack.pop()
                    d0 = grid_pts[(cx, cy)][0]
                    for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                        if (nx, ny) not in remaining:
                            continue
                        d1 = grid_pts[(nx, ny)][0]
                        if abs(d1 - d0) <= edge_tol or abs(d1 - d0) <= REGION_MAX_SLOPE_STEP_CM:
                            # Also enforce 3D spatial continuity (<= 2.0 cm between adjacent sampled pixels)
                            if math.dist(grid_pts[(cx, cy)][1], grid_pts[(nx, ny)][1]) <= 2.2:
                                remaining.remove((nx, ny))
                                stack.append((nx, ny))
                                comp.append((nx, ny))
                if len(comp) >= BODY_RGBD_MIN_COMPONENT_POINTS:
                    components.append(comp)

            for comp in components:
                pts = [grid_pts[g][1] for g in comp]
                min_tcp_dist = min(math.dist(p, tcp_pos_cm) for p in pts)
                if min_tcp_dist > BODY_RGBD_MATCH_TCP_RADIUS_CM:
                    continue
                n = len(pts)
                mx = sum(p[0] for p in pts) / n
                my = sum(p[1] for p in pts) / n
                mz = sum(p[2] for p in pts) / n
                centered = [(p[0] - mx, p[1] - my, p[2] - mz) for p in pts]
                sxx = sum(p[0] * p[0] for p in centered) / n
                sxy = sum(p[0] * p[1] for p in centered) / n
                sxz = sum(p[0] * p[2] for p in centered) / n
                syy = sum(p[1] * p[1] for p in centered) / n
                syz = sum(p[1] * p[2] for p in centered) / n
                szz = sum(p[2] * p[2] for p in centered) / n
                (l1, v1), (l2, _v2), (_l3, _v3) = _jacobi_eigen_3x3(((sxx, sxy, sxz), (sxy, syy, syz), (sxz, syz, szz)))
                touches_boundary = any(
                    gx == 0 or gy == 0 or gx >= max_gx or gy >= max_gy for gx, gy in comp
                )
                clipped_at_image_edge = any(
                    (x0 + gx * step <= step)
                    or (y0 + gy * step <= step)
                    or (x0 + gx * step >= width - step - 1)
                    or (y0 + gy * step >= height - step - 1)
                    for gx, gy in comp
                )
                axis_base: tuple[float, float, float] | None = None
                endpoints: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
                length_cm: float | None = None
                shape = "compact"
                if l1 > 1e-6 and l1 >= BODY_ELONGATED_MIN_RATIO * max(l2, 1e-9):
                    # Canonicalize axis direction (+X, then +Y, then +Z)
                    ax = (float(v1[0]), float(v1[1]), float(v1[2]))
                    if (ax[0] < -1e-6) or (abs(ax[0]) <= 1e-6 and ax[1] < -1e-6) or (abs(ax[0]) <= 1e-6 and abs(ax[1]) <= 1e-6 and ax[2] < 0):
                        ax = (-ax[0], -ax[1], -ax[2])
                    projs = [c[0] * ax[0] + c[1] * ax[1] + c[2] * ax[2] for c in centered]
                    p_min, p_max = min(projs), max(projs)
                    span = p_max - p_min
                    if span >= BODY_ELONGATED_MIN_LENGTH_CM:
                        shape = "elongated"
                        axis_base = ax
                        end_a = (mx + ax[0] * p_max, my + ax[1] * p_max, mz + ax[2] * p_max)
                        end_b = (mx + ax[0] * p_min, my + ax[1] * p_min, mz + ax[2] * p_min)
                        endpoints = (end_a, end_b)
                        length_cm = round(span, 2)

                # Score prefers closer to TCP, unclipped, elongated, larger point count
                score = (
                    -min_tcp_dist * 3.0
                    + (BODY_RGBD_ELONGATED_BONUS if shape == "elongated" else 0.0)
                    + (4.0 if not clipped_at_image_edge else -3.0)
                    + min(BODY_RGBD_SAMPLE_SCORE_CAP, n / BODY_RGBD_SAMPLE_SCORE_DIVISOR)
                )
                if score > best_score:
                    best_score = score
                    best_candidate = {
                        "source": f"auto_{cam_name}_rgbd",
                        "centerBase": (mx, my, mz),
                        "axisBase": axis_base,
                        "endpointsBase": endpoints,
                        "lengthCm": length_cm,
                        "shape": shape,
                        "clipped": bool(clipped_at_image_edge or touches_boundary),
                        "confidence": "MEDIUM" if clipped_at_image_edge else "HIGH",
                    }
    return best_candidate


@dataclass
class HeldObjectState:
    id: str
    source: str
    origin_world_anchor: SpatialAnchor | None
    grasp_obs_id: int
    grasp_tcp_pos_cm: tuple[float, float, float]
    grasp_tcp_rpy_deg: tuple[float, float, float]
    local_center_cm: tuple[float, float, float] | None = None
    local_axis: tuple[float, float, float] | None = None
    local_end_a_cm: tuple[float, float, float] | None = None
    local_end_b_cm: tuple[float, float, float] | None = None
    length_cm: float | None = None
    shape: str = "unknown"
    clipped: bool = False
    confidence: str = "HIGH"
    disturbed: bool = False
    notes: str | None = None


class BodyMemory:
    """System-native read-only Body Schema maintained automatically from kinematics + grasp RGB-D."""

    def __init__(self) -> None:
        self._pregrasp_obs: deque[dict[str, Any]] = deque(maxlen=BODY_PREGRASP_BUFFER_SIZE)
        self._held: HeldObjectState | None = None
        self._latest: dict[str, Any] = {}

    def reset(self) -> None:
        self._pregrasp_obs.clear()
        self._held = None
        self._latest = {}

    @property
    def held_object(self) -> HeldObjectState | None:
        return self._held

    def record_pregrasp_observation(self, observation: dict[str, Any], *, holding: bool) -> None:
        """Retain recent unobstructed OPEN-gripper observations for automatic grasp-time estimation."""
        if holding or not isinstance(observation, dict):
            return
        if observation.get("calibrations") or observation.get("calibration") is not None:
            self._pregrasp_obs.append(observation)

    def on_grasp_established(
        self,
        *,
        tcp_pos_cm: tuple[float, float, float],
        tcp_rpy_deg: tuple[float, float, float],
        grip_width_cm: float,
        observation_id: int,
        world_memory: DynamicSpatialMemory,
        z_table_cm: float = 0.0,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind grasped object into Body Memory (World Memory migration + auto RGB-D PCA fallback)."""
        r_tcp = rpy_to_matrix(tcp_rpy_deg)
        migrated = world_memory.pop_nearest_for_grasp(tcp_pos_cm, max_dist_cm=BODY_GRASP_BIND_RADIUS_CM, arm_id=arm_id)
        rgbd_est = _estimate_held_geometry_from_rgbd(list(self._pregrasp_obs), tcp_pos_cm, z_table_cm=z_table_cm)

        obj_id = migrated.id if migrated is not None else "held_object"
        notes = migrated.notes if migrated is not None else None
        center_base: tuple[float, float, float] | None = None
        axis_base: tuple[float, float, float] | None = None
        end_a_base: tuple[float, float, float] | None = None
        end_b_base: tuple[float, float, float] | None = None
        length_cm: float | None = None
        shape = "unknown"
        clipped = False
        confidence = "MEDIUM"
        source = "grasp_kinematics"

        if migrated is not None:
            source = "world_memory_migrated"
            center_base = migrated.pos_cm
            axis_base = migrated.axis3d
            if migrated.endpoints_cm is not None:
                end_a_base, end_b_base = migrated.endpoints_cm
                length_cm = round(math.dist(end_a_base, end_b_base), 2)
                if axis_base is None and length_cm > 1e-3:
                    dx = end_a_base[0] - end_b_base[0]
                    dy = end_a_base[1] - end_b_base[1]
                    dz = end_a_base[2] - end_b_base[2]
                    axis_base = (dx / length_cm, dy / length_cm, dz / length_cm)
                shape = "elongated" if length_cm >= BODY_ELONGATED_MIN_LENGTH_CM else "compact"
            confidence = "HIGH" if migrated.state in {"VISIBLE", "ATTACHED"} else "MEDIUM"

        # Enrich missing axis/endpoints automatically from pre-grasp RGB-D if available
        if rgbd_est is not None and (axis_base is None or end_a_base is None):
            if center_base is None:
                center_base = rgbd_est["centerBase"]
            if axis_base is None and rgbd_est["axisBase"] is not None:
                axis_base = rgbd_est["axisBase"]
            if end_a_base is None and rgbd_est["endpointsBase"] is not None:
                end_a_base, end_b_base = rgbd_est["endpointsBase"]
                length_cm = rgbd_est["lengthCm"]
            if shape == "unknown":
                shape = rgbd_est["shape"]
            clipped = bool(rgbd_est["clipped"])
            if migrated is None:
                source = rgbd_est["source"]
                confidence = rgbd_est["confidence"]
            else:
                source = f"world_memory+{rgbd_est['source']}"

        def to_local_pt(pt: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
            if pt is None:
                return None
            rel = (pt[0] - tcp_pos_cm[0], pt[1] - tcp_pos_cm[1], pt[2] - tcp_pos_cm[2])
            return _mat_t_vec(r_tcp, rel)

        local_axis = _mat_t_vec(r_tcp, axis_base) if axis_base is not None else None
        self._held = HeldObjectState(
            id=obj_id,
            source=source,
            origin_world_anchor=migrated,
            grasp_obs_id=int(observation_id),
            grasp_tcp_pos_cm=tcp_pos_cm,
            grasp_tcp_rpy_deg=tcp_rpy_deg,
            local_center_cm=to_local_pt(center_base),
            local_axis=local_axis,
            local_end_a_cm=to_local_pt(end_a_base),
            local_end_b_cm=to_local_pt(end_b_base),
            length_cm=length_cm,
            shape=shape,
            clipped=clipped,
            confidence=confidence,
            disturbed=False,
            notes=notes,
        )
        return self.build_snapshot(
            tcp_pos_cm=tcp_pos_cm,
            tcp_rpy_deg=tcp_rpy_deg,
            grip_width_cm=grip_width_cm,
            holding=True,
            hold_state="HOLDING",
            contact_state="FREE",
            joint_margins_deg=None,
            observation_id=observation_id,
            world_memory=world_memory,
        )

    def enrich_held_from_patch(
        self,
        patch: dict[str, Any],
        *,
        tcp_pos_cm: tuple[float, float, float],
        tcp_rpy_deg: tuple[float, float, float],
        holding: bool,
        observation_id: int,
    ) -> None:
        """Allow Brain's attached spatial_memory_patch to enrich held_object with semantic endpoints/axis."""
        if not holding or not isinstance(patch, dict):
            return
        upserts = patch.get("upsert")
        if not isinstance(upserts, list):
            return
        r_tcp = rpy_to_matrix(tcp_rpy_deg)
        for entry in upserts:
            if not isinstance(entry, dict) or not entry.get("attached"):
                continue
            pos = DynamicSpatialMemory._parse_vec3(entry.get("posCm"))
            axis = DynamicSpatialMemory._parse_unit_vec3(entry.get("axis3D"))
            ends = DynamicSpatialMemory._parse_endpoints(entry.get("endpointsCm"))
            if pos is None and ends is None and axis is None:
                continue
            aid = str(entry.get("id") or "held_object").strip()[:64] or "held_object"
            notes = str(entry["notes"]).strip()[:160] if isinstance(entry.get("notes"), str) and entry["notes"].strip() else None

            def to_local_pt(pt: tuple[float, float, float] | None) -> tuple[float, float, float] | None:
                if pt is None:
                    return None
                rel = (pt[0] - tcp_pos_cm[0], pt[1] - tcp_pos_cm[1], pt[2] - tcp_pos_cm[2])
                return _mat_t_vec(r_tcp, rel)

            end_a = ends[0] if ends is not None else None
            end_b = ends[1] if ends is not None else None
            length_cm = round(math.dist(end_a, end_b), 2) if (end_a is not None and end_b is not None) else None
            if axis is None and end_a is not None and end_b is not None and (length_cm or 0.0) > 1e-3:
                axis = ((end_a[0] - end_b[0]) / length_cm, (end_a[1] - end_b[1]) / length_cm, (end_a[2] - end_b[2]) / length_cm)
            self._held = HeldObjectState(
                id=aid,
                source="brain_attached",
                origin_world_anchor=self._held.origin_world_anchor if self._held is not None else None,
                grasp_obs_id=int(observation_id),
                grasp_tcp_pos_cm=self._held.grasp_tcp_pos_cm if self._held is not None else tcp_pos_cm,
                grasp_tcp_rpy_deg=self._held.grasp_tcp_rpy_deg if self._held is not None else tcp_rpy_deg,
                local_center_cm=to_local_pt(pos) if pos is not None else (self._held.local_center_cm if self._held else None),
                local_axis=_mat_t_vec(r_tcp, axis) if axis is not None else (self._held.local_axis if self._held else None),
                local_end_a_cm=to_local_pt(end_a) if end_a is not None else (self._held.local_end_a_cm if self._held else None),
                local_end_b_cm=to_local_pt(end_b) if end_b is not None else (self._held.local_end_b_cm if self._held else None),
                length_cm=length_cm if length_cm is not None else (self._held.length_cm if self._held else None),
                shape="elongated" if (length_cm or 0.0) >= BODY_ELONGATED_MIN_LENGTH_CM else (self._held.shape if self._held else "unknown"),
                clipped=False,
                confidence="HIGH",
                disturbed=False,
                notes=notes or (self._held.notes if self._held else None),
            )
            break

    def build_snapshot(
        self,
        *,
        tcp_pos_cm: tuple[float, float, float],
        tcp_rpy_deg: tuple[float, float, float],
        grip_width_cm: float,
        holding: bool,
        hold_state: str,
        contact_state: str,
        joint_margins_deg: Any,
        observation_id: int,
        world_memory: DynamicSpatialMemory | None = None,
    ) -> dict[str, Any]:
        """Compute immutable Body Memory snapshot from current kinematics + rigid-body held object."""
        r_tcp = rpy_to_matrix(tcp_rpy_deg)
        # Empirically calibrated Panda TCP axes: col1 (+Y_ee) = jaw closing axis, col2 (+Z_ee) = fingertip approach
        jaw_axis = [round(r_tcp[row][1], 4) for row in range(3)]
        approach_axis = [round(r_tcp[row][2], 4) for row in range(3)]
        min_margin, tightest = _tightest_joint_info(joint_margins_deg)

        held_wire: dict[str, Any] | None = None
        if self._held is not None:
            if not holding or hold_state in {"OPEN", "EMPTY", "LOST"}:
                # Release held object back to World Memory if it came from a named World Memory anchor
                released = self._held
                self._held = None
                if world_memory is not None and released.origin_world_anchor is not None:
                    rel_pos = (
                        tuple(tcp_pos_cm[i] + _mat_vec(r_tcp, released.local_center_cm)[i] for i in range(3))
                        if released.local_center_cm is not None
                        else tcp_pos_cm
                    )
                    rel_axis = _mat_vec(r_tcp, released.local_axis) if released.local_axis is not None else None
                    rel_ends = None
                    if released.local_end_a_cm is not None and released.local_end_b_cm is not None:
                        ea = tuple(tcp_pos_cm[i] + _mat_vec(r_tcp, released.local_end_a_cm)[i] for i in range(3))
                        eb = tuple(tcp_pos_cm[i] + _mat_vec(r_tcp, released.local_end_b_cm)[i] for i in range(3))
                        rel_ends = (ea, eb)
                    world_memory.restore_released_anchor(
                        anchor_id=released.origin_world_anchor.id,
                        pos_cm=rel_pos,
                        observation_id=observation_id,
                        axis3d=rel_axis,
                        endpoints_cm=rel_ends,
                        radius_cm=released.origin_world_anchor.radius_cm,
                        notes=released.notes,
                    )
            else:
                h = self._held
                if hold_state == "SLIP_COMPENSATING" or contact_state in {"HARD_CONTACT", "COLLISION"}:
                    if not h.disturbed:
                        h.disturbed = True
                        h.confidence = "MEDIUM" if h.confidence == "HIGH" else "LOW"
                center_world = (
                    [round(tcp_pos_cm[i] + _mat_vec(r_tcp, h.local_center_cm)[i], 2) for i in range(3)]
                    if h.local_center_cm is not None
                    else None
                )
                axis_world = _mat_vec(r_tcp, h.local_axis) if h.local_axis is not None else None
                end_a_world = (
                    [round(tcp_pos_cm[i] + _mat_vec(r_tcp, h.local_end_a_cm)[i], 2) for i in range(3)]
                    if h.local_end_a_cm is not None
                    else None
                )
                end_b_world = (
                    [round(tcp_pos_cm[i] + _mat_vec(r_tcp, h.local_end_b_cm)[i], 2) for i in range(3)]
                    if h.local_end_b_cm is not None
                    else None
                )
                axis_yaw_deg = (
                    round(math.degrees(math.atan2(axis_world[1], axis_world[0])), 1)
                    if axis_world is not None
                    else None
                )
                inclination_deg = (
                    round(math.degrees(math.asin(min(1.0, abs(axis_world[2])))), 1)
                    if axis_world is not None
                    else None
                )
                held_wire = {
                    "id": h.id,
                    "source": h.source,
                    "shape": h.shape,
                    "confidence": h.confidence,
                    "disturbed": bool(h.disturbed),
                    "clipped": bool(h.clipped),
                    "graspObsId": h.grasp_obs_id,
                    "rotSinceGraspDeg": round(rotation_error_deg(h.grasp_tcp_rpy_deg, tcp_rpy_deg), 1),
                    "tcpDeltaSinceGraspCm": [round(tcp_pos_cm[i] - h.grasp_tcp_pos_cm[i], 2) for i in range(3)],
                    **({"centerCm": center_world} if center_world is not None else {}),
                    **({"longAxisBase": [round(v, 4) for v in axis_world]} if axis_world is not None else {}),
                    **({"axisYawDeg": axis_yaw_deg} if axis_yaw_deg is not None else {}),
                    **({"inclinationDeg": inclination_deg} if inclination_deg is not None else {}),
                    **({"endpointACm": end_a_world} if end_a_world is not None else {}),
                    **({"endpointBCm": end_b_world} if end_b_world is not None else {}),
                    **({"lengthCm": h.length_cm} if h.length_cm is not None else {}),
                    **({"notes": h.notes} if h.notes else {}),
                }

        snapshot: dict[str, Any] = {
            "tcpPosCm": [round(float(v), 2) for v in tcp_pos_cm],
            "tcpRpyDeg": [round(float(v), 1) for v in tcp_rpy_deg],
            "jawAxisBase": jaw_axis,
            "approachAxisBase": approach_axis,
            "holding": bool(holding),
            "gripWidthCm": round(float(grip_width_cm), 2),
            "minJointMarginDeg": min_margin,
            "tightestJoint": tightest,
            "heldObject": held_wire,
        }
        self._latest = snapshot
        return snapshot
