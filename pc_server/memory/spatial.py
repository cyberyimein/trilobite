"""Dynamic Spatial Memory maintained physically on PC from Brain-committed anchors.

Zero-cheating design:
- Anchors are ONLY written/updated/deleted by Brain semantic commits (from real RGB-D measurements).
- Between Brain wakes, PC maintains physical validity strictly via:
  1. Dual-camera (base + wrist) ray-depth consistency (VISIBLE / OCCLUDED / DISTURBED),
  2. Unexpected contact proximity invalidation (DISTURBED),
  3. Swept-volume motion proximity risk (uncertainty growth / DISTURBED),
  4. Rigid-body forward kinematics for ATTACHED objects/tool keypoints (Phase 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..config.perception import (
    MIN_VALID_DEPTH_CM,
    SPATIAL_BASE_UNCERTAINTY_CM,
    SPATIAL_CONTACT_DISTURB_RADIUS_CM,
    SPATIAL_DEFAULT_ANCHOR_RADIUS_CM,
    SPATIAL_DEPTH_MATCH_TOL_CM,
    SPATIAL_DISTURB_CLEAR_MARGIN_CM,
    SPATIAL_HELD_OBJECT_EXTRA_RADIUS_CM,
    SPATIAL_MAX_ANCHORS,
    SPATIAL_MAX_UNCERTAINTY_CM,
    SPATIAL_OCCLUSION_MARGIN_CM,
    SPATIAL_SWEEP_DISTURB_RADIUS_CM,
    SPATIAL_SWEEP_NEAR_RADIUS_CM,
    SPATIAL_SWEEP_UNCERTAINTY_ADD_CM,
    SPATIAL_VISIBLE_UNCERTAINTY_CM,
)

SPATIAL_STATES = frozenset({
    "VISIBLE",
    "PARTIAL",
    "OCCLUDED",
    "ATTACHED",
    "DISTURBED",
    "LOST",
})


def _point_to_segment_distance_cm(
    point: tuple[float, float, float],
    seg_a: tuple[float, float, float],
    seg_b: tuple[float, float, float],
) -> float:
    ab = (seg_b[0] - seg_a[0], seg_b[1] - seg_a[1], seg_b[2] - seg_a[2])
    ap = (point[0] - seg_a[0], point[1] - seg_a[1], point[2] - seg_a[2])
    ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
    if ab_len_sq <= 1e-12:
        return math.dist(point, seg_a)
    t = max(0.0, min(1.0, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len_sq))
    closest = (seg_a[0] + ab[0] * t, seg_a[1] + ab[1] * t, seg_a[2] + ab[2] * t)
    return math.dist(point, closest)


def _rpy_deg_to_matrix(rpy_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    roll = math.radians(float(rpy_deg[0]))
    pitch = math.radians(float(rpy_deg[1]))
    yaw = math.radians(float(rpy_deg[2]))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


@dataclass
class SpatialAnchor:
    id: str
    pos_cm: tuple[float, float, float]
    state: str = "VISIBLE"
    source: str = "brain_recorded"
    last_seen_obs_id: int = 0
    uncertainty_cm: float = SPATIAL_BASE_UNCERTAINTY_CM
    radius_cm: float = SPATIAL_DEFAULT_ANCHOR_RADIUS_CM
    attached: bool = False
    attached_arm_id: str | None = None
    tcp_local_offset_cm: tuple[float, float, float] | None = None
    axis3d: tuple[float, float, float] | None = None
    normal_base: tuple[float, float, float] | None = None
    endpoints_cm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    size_cm: tuple[float, float, float] | None = None
    notes: str | None = None

    def to_wire(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "posCm": [round(self.pos_cm[0], 2), round(self.pos_cm[1], 2), round(self.pos_cm[2], 2)],
            "state": self.state,
            "source": self.source,
            "lastSeenObsId": int(self.last_seen_obs_id),
            "uncertaintyCm": round(float(self.uncertainty_cm), 2),
            "radiusCm": round(float(self.radius_cm), 2),
            "attached": bool(self.attached),
        }
        if self.attached and self.attached_arm_id is not None:
            payload["attachedArmId"] = self.attached_arm_id
            payload["holders"] = [self.attached_arm_id]
        if self.axis3d is not None:
            payload["axis3D"] = [round(v, 4) for v in self.axis3d]
        if self.normal_base is not None:
            payload["normalBase"] = [round(v, 4) for v in self.normal_base]
        if self.endpoints_cm is not None:
            payload["endpointsCm"] = [
                [round(v, 2) for v in self.endpoints_cm[0]],
                [round(v, 2) for v in self.endpoints_cm[1]],
            ]
        if self.size_cm is not None:
            payload["sizeCm"] = [round(v, 2) for v in self.size_cm]
        if self.notes:
            payload["notes"] = self.notes
        return payload


class DynamicSpatialMemory:
    """Physically grounded spatial memory shared between Brain and Cerebellum."""

    def __init__(self) -> None:
        self._anchors: dict[str, SpatialAnchor] = {}

    def reset(self) -> None:
        self._anchors.clear()

    def apply_patch(
        self,
        patch: dict[str, Any],
        *,
        observation_id: int = 0,
        tcp_pos_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
        tcp_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        holding: bool = False,
        arm_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(patch, dict):
            return self.snapshot()
        deletes = patch.get("delete")
        if isinstance(deletes, list):
            for anchor_id in deletes:
                if isinstance(anchor_id, str):
                    self._anchors.pop(anchor_id.strip(), None)
        upserts = patch.get("upsert")
        if isinstance(upserts, list):
            for entry in upserts:
                if not isinstance(entry, dict):
                    continue
                raw_id = entry.get("id")
                raw_pos = entry.get("posCm")
                if not isinstance(raw_id, str) or not raw_id.strip():
                    continue
                if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 3:
                    continue
                try:
                    pos = (float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2]))
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in pos):
                    continue
                anchor_id = raw_id.strip()[:64]
                if anchor_id not in self._anchors and len(self._anchors) >= SPATIAL_MAX_ANCHORS:
                    # Evict oldest non-attached entry to keep memory bounded.
                    oldest = next((k for k, a in self._anchors.items() if not a.attached), None)
                    if oldest is not None:
                        del self._anchors[oldest]
                raw_radius = entry.get("radiusCm", SPATIAL_DEFAULT_ANCHOR_RADIUS_CM)
                try:
                    radius = max(0.5, min(15.0, float(raw_radius)))
                except (TypeError, ValueError):
                    radius = SPATIAL_DEFAULT_ANCHOR_RADIUS_CM
                source = str(entry.get("source") or "brain_recorded").strip()[:48] or "brain_recorded"
                notes_val = entry.get("notes")
                notes = str(notes_val).strip()[:160] if isinstance(notes_val, str) and notes_val.strip() else None
                axis3d = self._parse_unit_vec3(entry.get("axis3D"))
                normal_base = self._parse_unit_vec3(entry.get("normalBase"))
                size_cm = self._parse_vec3(entry.get("sizeCm"))
                endpoints_cm = self._parse_endpoints(entry.get("endpointsCm"))
                attached = bool(entry.get("attached", False))
                attached_arm_id: str | None = None
                tcp_local: tuple[float, float, float] | None = None
                state = "VISIBLE"
                if attached:
                    if holding:
                        r_tcp = _rpy_deg_to_matrix(tcp_rpy_deg)
                        rel = (pos[0] - float(tcp_pos_cm[0]), pos[1] - float(tcp_pos_cm[1]), pos[2] - float(tcp_pos_cm[2]))
                        # R_tcp^T @ rel
                        tcp_local = tuple(
                            sum(r_tcp[row][col] * rel[row] for row in range(3))
                            for col in range(3)
                        )
                        attached_arm_id = str(arm_id) if arm_id is not None else None
                        state = "ATTACHED"
                        if source == "brain_recorded":
                            source = "tracked_from_grasp"
                    else:
                        attached = False
                        state = "DISTURBED"
                self._anchors[anchor_id] = SpatialAnchor(
                    id=anchor_id,
                    pos_cm=pos,
                    state=state,
                    source=source,
                    last_seen_obs_id=int(observation_id),
                    uncertainty_cm=SPATIAL_BASE_UNCERTAINTY_CM,
                    radius_cm=radius,
                    attached=attached,
                    attached_arm_id=attached_arm_id,
                    tcp_local_offset_cm=tcp_local,
                    axis3d=axis3d,
                    normal_base=normal_base,
                    endpoints_cm=endpoints_cm,
                    size_cm=size_cm,
                    notes=notes,
                )
        return self.snapshot()

    @staticmethod
    def _parse_vec3(raw: Any) -> tuple[float, float, float] | None:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            return None
        try:
            vals = (float(raw[0]), float(raw[1]), float(raw[2]))
        except (TypeError, ValueError):
            return None
        return vals if all(math.isfinite(v) for v in vals) else None

    @classmethod
    def _parse_unit_vec3(cls, raw: Any) -> tuple[float, float, float] | None:
        vec = cls._parse_vec3(raw)
        if vec is None:
            return None
        norm = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
        if norm <= 1e-6:
            return None
        return (vec[0] / norm, vec[1] / norm, vec[2] / norm)

    @classmethod
    def _parse_endpoints(cls, raw: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            return None
        a = cls._parse_vec3(raw[0])
        b = cls._parse_vec3(raw[1])
        return (a, b) if (a is not None and b is not None) else None

    def pop_nearest_for_grasp(
        self,
        tcp_pos_cm: tuple[float, float, float],
        max_dist_cm: float = 8.0,
        arm_id: str | None = None,
    ) -> SpatialAnchor | None:
        """Migrate the closest World Memory anchor near TCP into Body Memory on grasp."""
        best_id: str | None = None
        best_dist = float("inf")
        for aid, anchor in self._anchors.items():
            if anchor.attached:
                if anchor.attached_arm_id is None or arm_id is None or anchor.attached_arm_id == arm_id:
                    return self._anchors.pop(aid)
                continue
            if anchor.endpoints_cm is not None:
                dist = _point_to_segment_distance_cm(tcp_pos_cm, anchor.endpoints_cm[0], anchor.endpoints_cm[1])
            else:
                dist = math.dist(tcp_pos_cm, anchor.pos_cm)
            limit = max(max_dist_cm, anchor.radius_cm + 2.0)
            if dist <= limit and dist < best_dist:
                best_dist = dist
                best_id = aid
        return self._anchors.pop(best_id) if best_id is not None else None

    def restore_released_anchor(
        self,
        *,
        anchor_id: str,
        pos_cm: tuple[float, float, float],
        observation_id: int,
        axis3d: tuple[float, float, float] | None = None,
        endpoints_cm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        radius_cm: float = SPATIAL_DEFAULT_ANCHOR_RADIUS_CM,
        notes: str | None = None,
    ) -> None:
        """Return a released held object back to World Memory at its last estimated base pose."""
        self._anchors[anchor_id] = SpatialAnchor(
            id=anchor_id,
            pos_cm=pos_cm,
            state="PARTIAL",
            source="released_from_grasp",
            last_seen_obs_id=int(observation_id),
            uncertainty_cm=1.2,
            radius_cm=radius_cm,
            attached=False,
            tcp_local_offset_cm=None,
            axis3d=axis3d,
            endpoints_cm=endpoints_cm,
            notes=notes,
        )

    def observe_motion_segment(
        self,
        prev_tcp_cm: tuple[float, float, float],
        cur_tcp_cm: tuple[float, float, float],
        *,
        holding: bool = False,
    ) -> None:
        if math.dist(prev_tcp_cm, cur_tcp_cm) <= 1e-3:
            return
        extra_radius = SPATIAL_HELD_OBJECT_EXTRA_RADIUS_CM if holding else 0.0
        for anchor in self._anchors.values():
            if anchor.attached:
                continue
            dist = _point_to_segment_distance_cm(anchor.pos_cm, prev_tcp_cm, cur_tcp_cm)
            clearance = dist - anchor.radius_cm - extra_radius
            if clearance < SPATIAL_SWEEP_DISTURB_RADIUS_CM:
                anchor.state = "DISTURBED"
                anchor.uncertainty_cm = min(
                    SPATIAL_MAX_UNCERTAINTY_CM,
                    max(anchor.uncertainty_cm + SPATIAL_SWEEP_UNCERTAINTY_ADD_CM, 1.5),
                )
            elif clearance < SPATIAL_SWEEP_NEAR_RADIUS_CM:
                anchor.uncertainty_cm = min(
                    SPATIAL_MAX_UNCERTAINTY_CM,
                    anchor.uncertainty_cm + SPATIAL_SWEEP_UNCERTAINTY_ADD_CM,
                )

    def observe_contact(
        self,
        tcp_pos_cm: tuple[float, float, float],
        contact_state: str,
    ) -> None:
        if contact_state not in {"SOFT_TOUCH", "HARD_CONTACT", "COLLISION"}:
            return
        for anchor in self._anchors.values():
            if anchor.attached:
                continue
            dist = math.dist(anchor.pos_cm, tcp_pos_cm)
            if dist <= SPATIAL_CONTACT_DISTURB_RADIUS_CM + anchor.radius_cm:
                anchor.state = "DISTURBED"
                anchor.uncertainty_cm = min(
                    SPATIAL_MAX_UNCERTAINTY_CM,
                    max(anchor.uncertainty_cm, 2.0),
                )

    @staticmethod
    def _camera_ray_vote(anchor: SpatialAnchor, calibration: Any) -> str | None:
        project = getattr(calibration, "project_base_point", None)
        depth_at = getattr(calibration, "depth_at", None)
        t_mat = getattr(calibration, "T_base_cam", None)
        valid_geom = getattr(calibration, "valid_geometry", None)
        if not (callable(project) and callable(depth_at) and t_mat is not None):
            return None
        if callable(valid_geom) and not valid_geom():
            return None
        try:
            u, v = project(anchor.pos_cm)
            width = float(getattr(calibration, "width", 0))
            height = float(getattr(calibration, "height", 0))
            if not (0.0 <= u < width and 0.0 <= v < height):
                return None
            # Expected depth along camera optical axis (+Z_cam):
            # p_cam_z = r02*(px - tx) + r12*(py - ty) + r22*(pz - tz)
            px, py, pz = anchor.pos_cm
            tx, ty, tz = float(t_mat[0][3]), float(t_mat[1][3]), float(t_mat[2][3])
            d_exp = (
                float(t_mat[0][2]) * (px - tx)
                + float(t_mat[1][2]) * (py - ty)
                + float(t_mat[2][2]) * (pz - tz)
            )
            if not math.isfinite(d_exp) or d_exp <= MIN_VALID_DEPTH_CM:
                return None
            d_meas = depth_at(u, v)
            if d_meas is None or not math.isfinite(float(d_meas)) or float(d_meas) <= MIN_VALID_DEPTH_CM:
                return None
            diff = float(d_meas) - d_exp
            if abs(diff) <= SPATIAL_DEPTH_MATCH_TOL_CM:
                return "VISIBLE"
            if diff < -SPATIAL_OCCLUSION_MARGIN_CM:
                return "OCCLUDED"
            if diff > SPATIAL_DISTURB_CLEAR_MARGIN_CM:
                return "DISTURBED"
            return "PARTIAL"
        except (TypeError, ValueError, IndexError):
            return None

    def update_from_observation(
        self,
        observation: dict[str, Any],
        *,
        tcp_pos_cm: tuple[float, float, float],
        tcp_rpy_deg: tuple[float, float, float],
        holding: bool,
        hold_state: str,
        contact_state: str,
        arm_id: str | None = None,
        arm_states: dict[str, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        if not self._anchors:
            return []
        obs_id = int(observation.get("observationId", 0) or 0)
        self.observe_contact(tcp_pos_cm, contact_state)
        calibrations = observation.get("calibrations")
        cam_list: list[Any] = []
        if isinstance(calibrations, dict):
            for cam_name in ("base", "wrist"):
                cal = calibrations.get(cam_name)
                if cal is not None:
                    cam_list.append(cal)
        elif observation.get("calibration") is not None:
            cam_list.append(observation.get("calibration"))

        for anchor in self._anchors.values():
            if anchor.attached:
                owner = anchor.attached_arm_id
                if owner is not None and arm_id is not None and owner != arm_id:
                    owner_state = arm_states.get(owner) if isinstance(arm_states, dict) else None
                    if not isinstance(owner_state, dict):
                        continue
                    a_tcp_pos = owner_state.get("tcp_pos_cm")
                    a_tcp_rpy = owner_state.get("tcp_rpy_deg")
                    a_holding = bool(owner_state.get("holding", False))
                    a_hold_state = str(owner_state.get("hold_state", "OPEN"))
                    a_contact_state = str(owner_state.get("contact_state", "FREE"))
                else:
                    a_tcp_pos = tcp_pos_cm
                    a_tcp_rpy = tcp_rpy_deg
                    a_holding = holding
                    a_hold_state = hold_state
                    a_contact_state = contact_state
                if not a_holding or a_hold_state in {"OPEN", "EMPTY", "LOST"}:
                    anchor.attached = False
                    anchor.attached_arm_id = None
                    anchor.tcp_local_offset_cm = None
                    anchor.state = "DISTURBED"
                    anchor.uncertainty_cm = min(SPATIAL_MAX_UNCERTAINTY_CM, max(anchor.uncertainty_cm, 2.0))
                    continue
                if anchor.tcp_local_offset_cm is not None and a_tcp_pos is not None and a_tcp_rpy is not None:
                    r_tcp = _rpy_deg_to_matrix(a_tcp_rpy)
                    lx, ly, lz = anchor.tcp_local_offset_cm
                    anchor.pos_cm = (
                        float(a_tcp_pos[0]) + r_tcp[0][0] * lx + r_tcp[0][1] * ly + r_tcp[0][2] * lz,
                        float(a_tcp_pos[1]) + r_tcp[1][0] * lx + r_tcp[1][1] * ly + r_tcp[1][2] * lz,
                        float(a_tcp_pos[2]) + r_tcp[2][0] * lx + r_tcp[2][1] * ly + r_tcp[2][2] * lz,
                    )
                if a_hold_state == "SLIP_COMPENSATING" or a_contact_state in {"HARD_CONTACT", "COLLISION"}:
                    anchor.state = "DISTURBED"
                    anchor.uncertainty_cm = min(SPATIAL_MAX_UNCERTAINTY_CM, anchor.uncertainty_cm + 1.0)
                else:
                    anchor.state = "ATTACHED"
                    anchor.last_seen_obs_id = obs_id
                continue

            if anchor.state == "DISTURBED":
                continue

            votes = [v for cal in cam_list if (v := self._camera_ray_vote(anchor, cal)) is not None]
            if not votes:
                continue
            if "DISTURBED" in votes:
                anchor.state = "DISTURBED"
                anchor.uncertainty_cm = min(SPATIAL_MAX_UNCERTAINTY_CM, max(anchor.uncertainty_cm, 2.0))
            elif "VISIBLE" in votes:
                anchor.state = "VISIBLE"
                anchor.last_seen_obs_id = obs_id
                anchor.uncertainty_cm = min(anchor.uncertainty_cm, SPATIAL_VISIBLE_UNCERTAINTY_CM)
            elif "PARTIAL" in votes:
                anchor.state = "PARTIAL"
                anchor.last_seen_obs_id = obs_id
            elif "OCCLUDED" in votes:
                anchor.state = "OCCLUDED"
        return self.snapshot()

    def snapshot(self) -> list[dict[str, Any]]:
        return [anchor.to_wire() for anchor in self._anchors.values()]
