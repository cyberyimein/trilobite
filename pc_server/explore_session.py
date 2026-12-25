"""PC-side EXPLORE session state machine, trajectory recorder, reverse return, and verified summary."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .joint_guard import guarded_move
from .config.motion import POSITION_SETTLE_TOL_CM, ROTATION_SETTLE_TOL_DEG
from .config.explore import (
    EXPLORE_FINAL_GRIP_DIFF_CM,
    EXPLORE_FINAL_JOINT_ERR_DEG,
    EXPLORE_FINAL_POS_ERR_CM,
    EXPLORE_FINAL_ROT_ERR_DEG,
    EXPLORE_FORBIDDEN_OPS,
    EXPLORE_IMAGE_SIZE,
    EXPLORE_MAX_ACTIONS,
    EXPLORE_MAX_PATH_JOINT_ERR_DEG,
    EXPLORE_MAX_START_CONTACT_N,
    EXPLORE_MAX_START_JOINT_VEL_RAD_S,
    EXPLORE_MAX_START_SPEED_CM_S,
    EXPLORE_MAX_TRAJECTORY_POINTS,
    EXPLORE_MAX_WALL_TIME_MS,
    EXPLORE_MIN_OPEN_GRIP_WIDTH_CM,
    EXPLORE_MOTION_OPS,
    EXPLORE_READONLY_OPS,
    EXPLORE_RETURN_SETTLE_STEPS,
    EXPLORE_RETURN_STEP_MARGIN,
    EXPLORE_RETURN_STEP_MULTIPLIER,
    EXPLORE_START_SETTLE_STEPS,
)


def _rpy_to_matrix(rpy_deg: tuple[float, float, float]) -> tuple[tuple[float, float, float], ...]:
    r, p, y = (math.radians(float(v)) for v in rpy_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def rotation_error_deg(rpy_a: tuple[float, float, float], rpy_b: tuple[float, float, float]) -> float:
    """Exact geodesic SO(3) rotation angle error in degrees (avoids Euler wrap artifacts)."""
    ra = _rpy_to_matrix(rpy_a)
    rb = _rpy_to_matrix(rpy_b)
    # tr(Ra^T Rb) = sum_{i,j} Ra[i][j] * Rb[i][j]
    trace = sum(ra[i][j] * rb[i][j] for i in range(3) for j in range(3))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    return math.degrees(math.acos(cos_theta))


@dataclass
class TrajectoryPoint:
    mono_ms: float
    control_step: int
    action_id: int
    q7_rad: tuple[float, ...]
    qvel7_rad_s: tuple[float, ...]
    tcp_pos_cm: tuple[float, float, float]
    tcp_rpy_deg: tuple[float, float, float]
    grip_width_cm: float
    contact_force_n: float


@dataclass
class ExploreSession:
    session_id: str
    request_id: str
    episode_id: str
    epoch: int
    goal_id: str
    objective: str
    allow_motion: bool
    started_mono_ms: float
    start_obs_id: int
    start_point: TrajectoryPoint
    current_obs: dict[str, Any] | None = None
    current_obs_id: int = 0
    trajectory: list[TrajectoryPoint] = field(default_factory=list)
    measurements: dict[int, dict[str, Any]] = field(default_factory=dict)
    action_records: dict[int, dict[str, Any]] = field(default_factory=dict)
    action_receipts: dict[int, dict[str, Any]] = field(default_factory=dict)
    action_payloads: dict[int, str] = field(default_factory=dict)
    end_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    actions_executed: int = 0
    last_result: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None


class ExploreSessionManager:
    """Manages exclusive Brain EXPLORE takeover, trajectory recording, reverse return, and verified summaries."""

    def __init__(self) -> None:
        self.state: str = "NORMAL"
        self.session: ExploreSession | None = None
        self._start_requests: dict[str, dict[str, Any]] = {}
        self._next_measurement_id: int = 1
        self._episode_summaries: list[dict[str, Any]] = []
        self._summary_by_session: dict[str, dict[str, Any]] = {}

    @property
    def active(self) -> bool:
        return self.state != "NORMAL"

    @property
    def session_id(self) -> str | None:
        return self.session.session_id if self.session is not None else None

    @property
    def summaries(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._episode_summaries]

    def reset(self) -> None:
        self.state = "NORMAL"
        self.session = None
        self._start_requests.clear()
        self._next_measurement_id = 1
        self._episode_summaries.clear()
        self._summary_by_session.clear()

    def clear_recovery(self) -> None:
        if self.state == "RECOVERY_REQUIRED":
            self.state = "NORMAL"
            self.session = None

    def mark_recovery_required(self, reason: str) -> None:
        if self.state != "NORMAL":
            self.state = "RECOVERY_REQUIRED"
            if self.session is not None and self.session.last_result is not None:
                self.session.last_result["recoveryReason"] = reason

    @staticmethod
    def _read_joint_state(backend: Any) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        reader = getattr(backend, "read_joint_state", None)
        if callable(reader):
            res = reader()
            if isinstance(res, tuple) and len(res) == 2:
                q, qv = res
                if isinstance(q, (list, tuple)) and len(q) >= 7 and all(math.isfinite(float(v)) for v in q[:7]):
                    q7 = tuple(float(v) for v in q[:7])
                    qv7 = tuple(float(v) for v in qv[:7]) if isinstance(qv, (list, tuple)) and len(qv) >= 7 else (0.0,) * 7
                    return (q7, qv7)
        return None

    @staticmethod
    def _ee_speed_cm_s(backend: Any) -> float:
        vel = getattr(backend, "ee_vel_cm_s", (0.0, 0.0, 0.0))
        if isinstance(vel, (list, tuple)) and len(vel) >= 3:
            return math.sqrt(sum(float(v) * float(v) for v in vel[:3]))
        return 0.0

    @classmethod
    def _is_stationary(cls, backend: Any) -> tuple[bool, bool, tuple[tuple[float, ...], tuple[float, ...]] | None]:
        speed_ok = cls._ee_speed_cm_s(backend) <= EXPLORE_MAX_START_SPEED_CM_S
        joint_state = cls._read_joint_state(backend)
        if joint_state is None:
            return (speed_ok, False, None)
        _, qvel7 = joint_state
        joints_ok = max(abs(v) for v in qvel7) <= EXPLORE_MAX_START_JOINT_VEL_RAD_S
        return (speed_ok, joints_ok, joint_state)

    def start_session(
        self,
        *,
        request_id: str,
        episode_id: str,
        epoch: int,
        goal_id: str,
        objective: str,
        allow_motion: bool,
        backend: Any,
        reflex: Any,
        active_action: bool,
        queued_actions: int,
        capture_hd_obs: Any,
    ) -> dict[str, Any]:
        req_id = str(request_id)
        if req_id in self._start_requests:
            return dict(self._start_requests[req_id])

        def reject(reason: str) -> dict[str, Any]:
            ack = {
                "type": "explore_start_ack",
                "requestId": req_id,
                "episodeId": str(episode_id),
                "ok": False,
                "state": self.state,
                "reason": reason,
            }
            return ack

        if self.state != "NORMAL":
            return reject(f"explore_state_{self.state.lower()}")
        if active_action or queued_actions > 0:
            return reject("motion_in_flight")
        if reflex.locked:
            return reject("reflex_locked")
        if getattr(backend, "clock", None) is not None and backend.clock.sealed:
            return reject("episode_sealed")
        if reflex.hold_state.value != "OPEN" or bool(getattr(backend, "grasped", False)):
            return reject("gripper_not_empty")
        grip_w = float(getattr(backend, "grip_width_cm", 0.0))
        if grip_w < EXPLORE_MIN_OPEN_GRIP_WIDTH_CM:
            return reject("gripper_not_open")
        contact_force = getattr(backend, "contact_force_n", 0.0)
        if contact_force is not None and float(contact_force) >= reflex.force_stop_n:
            return reject("unexpected_contact")
        speed_ok, joints_ok, joint_state = self._is_stationary(backend)
        if joint_state is None:
            return reject("joint_feedback_unavailable")
        clock = getattr(backend, "clock", None)
        idle_step = getattr(backend, "idle_control_step", None)
        if (
            (not speed_ok or not joints_ok)
            and clock is not None
            and getattr(clock, "mode", None) == "paused"
            and callable(idle_step)
        ):
            for _ in range(EXPLORE_START_SETTLE_STEPS):
                if clock.sealed or reflex.locked:
                    break
                cf_now = getattr(backend, "contact_force_n", 0.0)
                if cf_now is not None and float(cf_now) > EXPLORE_MAX_START_CONTACT_N:
                    break
                if not clock.step_control():
                    break
                if not idle_step(reflex.compose_control(None)):
                    break
                speed_ok, joints_ok, joint_state = self._is_stationary(backend)
                if speed_ok and joints_ok:
                    break
            if clock.sealed:
                return reject("episode_sealed")
            if reflex.locked:
                return reject("reflex_locked")
            if reflex.hold_state.value != "OPEN" or bool(getattr(backend, "grasped", False)):
                return reject("gripper_not_empty")
            grip_w = float(getattr(backend, "grip_width_cm", 0.0))
            if grip_w < EXPLORE_MIN_OPEN_GRIP_WIDTH_CM:
                return reject("gripper_not_open")
            contact_force = getattr(backend, "contact_force_n", 0.0)
        if not speed_ok:
            return reject("arm_not_stationary")
        if contact_force is not None and float(contact_force) > EXPLORE_MAX_START_CONTACT_N:
            return reject("unexpected_contact")
        if joint_state is None:
            return reject("joint_feedback_unavailable")
        q7, qvel7 = joint_state
        if not joints_ok:
            return reject("joints_not_stationary")

        self.state = "ACQUIRING"
        hd_obs = capture_hd_obs()
        cals = hd_obs.get("calibrations") if isinstance(hd_obs, dict) else None
        if not isinstance(cals, dict) or not cals:
            if not (isinstance(hd_obs, dict) and hd_obs.get("calibration") is not None):
                self.state = "NORMAL"
                return reject("calibration_missing")

        now_ms = float(backend.clock.capture_mono_ms())
        start_pt = TrajectoryPoint(
            mono_ms=now_ms,
            control_step=int(backend.clock.control_steps),
            action_id=0,
            q7_rad=q7,
            qvel7_rad_s=qvel7,
            tcp_pos_cm=tuple(float(v) for v in backend.ee_pos_cm[:3]),
            tcp_rpy_deg=tuple(float(v) for v in backend.ee_rpy_deg[:3]),
            grip_width_cm=grip_w,
            contact_force_n=0.0 if contact_force is None else float(contact_force),
        )
        session_id = f"exp-{req_id}"
        self.session = ExploreSession(
            session_id=session_id,
            request_id=req_id,
            episode_id=str(episode_id),
            epoch=int(epoch),
            goal_id=str(goal_id),
            objective=str(objective),
            allow_motion=bool(allow_motion),
            started_mono_ms=now_ms,
            start_obs_id=int(hd_obs.get("observationId", 0)),
            start_point=start_pt,
            current_obs=hd_obs,
            current_obs_id=int(hd_obs.get("observationId", 0)),
            trajectory=[start_pt],
        )
        self.state = "EXPLORING"
        ack = {
            "type": "explore_start_ack",
            "requestId": req_id,
            "sessionId": session_id,
            "episodeId": str(episode_id),
            "epoch": int(epoch),
            "goalId": str(goal_id),
            "ok": True,
            "state": self.state,
            "imageSize": int(hd_obs.get("imageSize", EXPLORE_IMAGE_SIZE)),
            "canMove": bool(allow_motion),
            "startObservationId": int(hd_obs.get("observationId", 0)),
            "observation": hd_obs,
        }
        self._start_requests[req_id] = dict(ack)
        return ack

    def record_point(self, backend: Any, action_id: int) -> bool:
        if self.session is None or self.state != "EXPLORING":
            return False
        if len(self.session.trajectory) >= EXPLORE_MAX_TRAJECTORY_POINTS:
            return False
        joint_state = self._read_joint_state(backend)
        if joint_state is None:
            return False
        q7, qvel7 = joint_state
        cf = getattr(backend, "contact_force_n", 0.0)
        self.session.trajectory.append(
            TrajectoryPoint(
                mono_ms=float(backend.clock.capture_mono_ms()),
                control_step=int(backend.clock.control_steps),
                action_id=int(action_id),
                q7_rad=q7,
                qvel7_rad_s=qvel7,
                tcp_pos_cm=tuple(float(v) for v in backend.ee_pos_cm[:3]),
                tcp_rpy_deg=tuple(float(v) for v in backend.ee_rpy_deg[:3]),
                grip_width_cm=float(getattr(backend, "grip_width_cm", 0.0)),
                contact_force_n=0.0 if cf is None else float(cf),
            )
        )
        return True

    @staticmethod
    def estimate_forward_steps(
        op_name: str,
        args: list[Any],
        *,
        max_step_cm: float,
        speed_scale: float,
        current_pos_cm: tuple[float, float, float],
        current_rpy_deg: tuple[float, float, float],
    ) -> int:
        eff_speed = max(0.1, min(1.0, float(speed_scale)))
        cm_per_step = max(0.3, 3.0 * eff_speed)
        deg_per_step = max(3.0, 15.0 * eff_speed)
        est = 6
        try:
            if op_name in {"move_delta", "move_ee"} and len(args) >= 3:
                dist = math.sqrt(float(args[0]) ** 2 + float(args[1]) ** 2 + float(args[2]) ** 2)
                dist = min(dist, max(1.0, float(max_step_cm)))
                est = int(math.ceil(dist / cm_per_step)) + 4
            elif op_name == "move_to" and len(args) >= 3:
                target = (float(args[0]), float(args[1]), float(args[2]))
                dist = min(math.dist(current_pos_cm, target), max(1.0, float(max_step_cm)))
                est = int(math.ceil(dist / cm_per_step)) + 4
            elif op_name == "rotate" and len(args) >= 1:
                est = int(math.ceil(abs(float(args[0])) / deg_per_step)) + 4
            elif op_name == "orient" and len(args) >= 3:
                target_rpy = (float(args[0]), float(args[1]), float(args[2]))
                err = rotation_error_deg(current_rpy_deg, target_rpy)
                est = int(math.ceil(err / deg_per_step)) + 4
            elif op_name == "align_pixel":
                est = int(math.ceil(max(1.0, float(max_step_cm)) / cm_per_step)) + 4
        except (TypeError, ValueError):
            est = 12
        return max(4, est)

    def can_afford_next_step(self, backend: Any) -> tuple[bool, str | None]:
        if self.session is None:
            return (False, "no_active_session")
        if len(self.session.trajectory) + 1 >= EXPLORE_MAX_TRAJECTORY_POINTS:
            return (False, "explore_trajectory_capacity_exhausted")
        max_steps = getattr(backend.clock, "max_control_steps", None)
        if max_steps is not None:
            remaining = int(max_steps) - int(backend.clock.control_steps)
            next_traj = len(self.session.trajectory) + 1
            return_steps = int(math.ceil(next_traj * EXPLORE_RETURN_STEP_MULTIPLIER))
            if remaining < 1 + return_steps + EXPLORE_RETURN_STEP_MARGIN:
                return (False, "explore_step_budget_reserved_for_return")
        return (True, None)

    def can_afford_motion(self, backend: Any, estimated_forward_steps: int = 12) -> tuple[bool, str | None]:
        if self.session is None:
            return (False, "no_active_session")
        if not self.session.allow_motion:
            return (False, "explore_motion_disabled")
        if self.session.actions_executed >= EXPLORE_MAX_ACTIONS:
            return (False, "explore_action_budget_exhausted")
        elapsed_ms = float(backend.clock.capture_mono_ms()) - self.session.started_mono_ms
        if elapsed_ms >= EXPLORE_MAX_WALL_TIME_MS:
            return (False, "explore_time_budget_exhausted")
        if len(self.session.trajectory) + estimated_forward_steps >= EXPLORE_MAX_TRAJECTORY_POINTS:
            return (False, "explore_trajectory_capacity_exhausted")
        max_steps = getattr(backend.clock, "max_control_steps", None)
        if max_steps is not None:
            remaining = int(max_steps) - int(backend.clock.control_steps)
            return_steps = int(math.ceil((len(self.session.trajectory) + estimated_forward_steps) * EXPLORE_RETURN_STEP_MULTIPLIER))
            needed = estimated_forward_steps + return_steps + EXPLORE_RETURN_STEP_MARGIN
            if remaining < needed:
                return (False, "explore_step_budget_reserved_for_return")
        return (True, None)

    def register_measurement(self, measurement: dict[str, Any], observation_id: int) -> int:
        mid = self._next_measurement_id
        self._next_measurement_id += 1
        if self.session is not None:
            record = dict(measurement)
            record["measurementId"] = mid
            record["observationId"] = int(observation_id)
            self.session.measurements[mid] = record
        return mid

    def register_action_record(self, action_id: int, record: dict[str, Any]) -> None:
        if self.session is not None:
            self.session.action_records[int(action_id)] = dict(record)

    def end_and_return(
        self,
        *,
        session_id: str,
        request_id: str,
        reason: str,
        backend: Any,
        reflex: Any,
        capture_normal_obs: Any,
    ) -> dict[str, Any]:
        req_id = str(request_id)
        sid = str(session_id)
        if self.session is None or sid != self.session.session_id:
            return {
                "type": "explore_result",
                "requestId": req_id,
                "sessionId": sid,
                "ok": False,
                "state": self.state,
                "reason": "session_already_closed" if sid in self._summary_by_session else "session_mismatch",
            }
        if req_id in self.session.end_results:
            return dict(self.session.end_results[req_id])
        if self.state != "EXPLORING":
            if self.session.last_result is not None:
                reply = dict(self.session.last_result)
                reply["requestId"] = req_id
                self.session.end_results[req_id] = dict(reply)
                return reply
            return {
                "type": "explore_result",
                "requestId": req_id,
                "sessionId": sid,
                "ok": False,
                "state": self.state,
                "reason": f"invalid_state_{self.state.lower()}",
            }

        session = self.session
        self.state = "RETURNING"
        max_path_q_err_deg = 0.0
        max_path_pos_err_cm = 0.0
        return_blocked_reason: str | None = None
        blocked_segment: int | None = None
        moved = len(session.trajectory) > 1

        if moved:
            for idx in range(len(session.trajectory) - 2, -1, -1):
                if reflex.locked:
                    return_blocked_reason = reflex.lock_reason or "reflex_locked"
                    blocked_segment = idx
                    break
                if backend.clock.sealed:
                    return_blocked_reason = "episode_sealed"
                    blocked_segment = idx
                    break
                wp = session.trajectory[idx]
                try:
                    ok = guarded_move(backend, wp.tcp_pos_cm, {"rpyDeg": wp.tcp_rpy_deg, "gripper": "open"})
                except ValueError as error:
                    return_blocked_reason = str(error)
                    blocked_segment = idx
                    break
                if not ok:
                    return_blocked_reason = "budget_exhausted"
                    blocked_segment = idx
                    break
                cf = getattr(backend, "contact_force_n", 0.0)
                if cf is not None and float(cf) >= reflex.force_stop_n:
                    reflex.collision_estop(float(cf))
                    return_blocked_reason = "COLLISION_ESTOP"
                    blocked_segment = idx
                    break
                if cf is not None and float(cf) >= reflex.touch_stop_n:
                    return_blocked_reason = "return_path_contact"
                    blocked_segment = idx
                    break
                js = self._read_joint_state(backend)
                if js is None:
                    return_blocked_reason = "joint_feedback_unavailable"
                    blocked_segment = idx
                    break
                q_cur, _ = js
                q_err = max(abs(math.degrees(q_cur[j] - wp.q7_rad[j])) for j in range(7))
                p_err = math.dist(backend.ee_pos_cm, wp.tcp_pos_cm)
                max_path_q_err_deg = max(max_path_q_err_deg, q_err)
                max_path_pos_err_cm = max(max_path_pos_err_cm, p_err)
                if q_err > EXPLORE_MAX_PATH_JOINT_ERR_DEG:
                    return_blocked_reason = f"path_joint_deviation_{q_err:.1f}deg"
                    blocked_segment = idx
                    break

            if return_blocked_reason is None:
                start = session.start_point
                for _ in range(EXPLORE_RETURN_SETTLE_STEPS):
                    if backend.clock.sealed or reflex.locked:
                        break
                    pos_err = math.dist(backend.ee_pos_cm, start.tcp_pos_cm)
                    rot_err = rotation_error_deg(tuple(float(v) for v in backend.ee_rpy_deg[:3]), start.tcp_rpy_deg)
                    speed_ok, joints_ok, _ = self._is_stationary(backend)
                    if pos_err <= POSITION_SETTLE_TOL_CM and rot_err <= ROTATION_SETTLE_TOL_DEG and speed_ok and joints_ok:
                        break
                    try:
                        if not guarded_move(backend, start.tcp_pos_cm, {"rpyDeg": start.tcp_rpy_deg, "gripper": "open"}):
                            return_blocked_reason = "budget_exhausted"
                            break
                    except ValueError as error:
                        return_blocked_reason = str(error)
                        break
                    cf = getattr(backend, "contact_force_n", 0.0)
                    if cf is not None and float(cf) >= reflex.touch_stop_n:
                        return_blocked_reason = "return_settle_contact"
                        break

        self.state = "VERIFYING"
        start = session.start_point
        js_final = self._read_joint_state(backend)
        final_pos_err = math.dist(backend.ee_pos_cm, start.tcp_pos_cm)
        final_rot_err = rotation_error_deg(tuple(float(v) for v in backend.ee_rpy_deg[:3]), start.tcp_rpy_deg)
        final_grip_diff = abs(float(getattr(backend, "grip_width_cm", start.grip_width_cm)) - start.grip_width_cm)
        final_q_err = (
            max(abs(math.degrees(js_final[0][j] - start.q7_rad[j])) for j in range(7))
            if js_final is not None
            else float("inf")
        )
        verified = (
            return_blocked_reason is None
            and not reflex.locked
            and not backend.clock.sealed
            and final_q_err <= EXPLORE_FINAL_JOINT_ERR_DEG
            and final_pos_err <= EXPLORE_FINAL_POS_ERR_CM
            and final_rot_err <= EXPLORE_FINAL_ROT_ERR_DEG
            and final_grip_diff <= EXPLORE_FINAL_GRIP_DIFF_CM
        )

        obs_result = "EVIDENCE_COLLECTED" if session.measurements else "NO_MEASUREMENTS"
        if verified:
            # Release high-frequency return trajectory buffer after verified return (Section 7.3)
            session.trajectory = [start]
            self.state = "REVIEWING"
            resume_obs = capture_normal_obs()
            return_result = "VERIFIED"
            scene_check = "UNVERIFIED"
        else:
            self.state = "RECOVERY_REQUIRED"
            return_result = "BLOCKED" if return_blocked_reason else "VERIFICATION_FAILED"
            scene_check = "UNVERIFIED"
            lock_fn = getattr(reflex, "lock_explore_recovery", None)
            if callable(lock_fn):
                lock_fn(
                    return_result,
                    finalPosErrCm=round(final_pos_err, 2),
                    finalJointErrDeg=round(final_q_err, 2) if math.isfinite(final_q_err) else None,
                    blockedReason=return_blocked_reason,
                )
            resume_obs = capture_normal_obs()

        result = {
            "type": "explore_result",
            "requestId": req_id,
            "sessionId": session.session_id,
            "episodeId": session.episode_id,
            "ok": verified,
            "state": self.state,
            "endReason": str(reason),
            "observationResult": obs_result,
            "returnResult": return_result,
            "sceneCheck": scene_check,
            "resumeObservationId": int(resume_obs.get("observationId", 0)),
            "measurementIds": sorted(session.measurements.keys()),
            "returnMetrics": {
                "moved": moved,
                "maxPathJointErrDeg": round(max_path_q_err_deg, 2),
                "maxPathPosErrCm": round(max_path_pos_err_cm, 2),
                "finalJointErrDeg": round(final_q_err, 2) if math.isfinite(final_q_err) else None,
                "finalPosErrCm": round(final_pos_err, 2),
                "finalRotErrDeg": round(final_rot_err, 2),
                "finalGripDiffCm": round(final_grip_diff, 2),
                **({"blockedReason": return_blocked_reason} if return_blocked_reason else {}),
                **({"blockedSegment": blocked_segment} if blocked_segment is not None else {}),
            },
            "observation": resume_obs,
        }
        session.last_result = dict(result)
        session.end_results[req_id] = dict(result)
        return result

    def submit_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("sessionId", ""))
        if session_id in self._summary_by_session:
            return dict(self._summary_by_session[session_id])
        if self.session is None or session_id != self.session.session_id:
            return {
                "type": "explore_summary_ack",
                "sessionId": session_id,
                "ok": False,
                "state": self.state,
                "reason": "session_mismatch",
            }
        if self.state != "REVIEWING":
            return {
                "type": "explore_summary_ack",
                "sessionId": session_id,
                "ok": False,
                "state": self.state,
                "reason": f"invalid_state_{self.state.lower()}",
            }

        session = self.session
        verified_obs: list[dict[str, Any]] = []
        rejected_obs: list[str] = []
        for item in payload.get("observations") or []:
            if not isinstance(item, dict):
                continue
            mid = item.get("measurementId")
            ref = session.measurements.get(int(mid)) if isinstance(mid, int) and not isinstance(mid, bool) else None
            if ref is None or ref.get("xCm") is None:
                rejected_obs.append(f"missing_measurement:{mid}")
                continue
            # System enforces exact measured coordinates from PC record (Section 7.3)
            verified_obs.append({
                "object": str(item.get("object") or f"measured_{mid}")[:64],
                "measurementId": int(mid),
                "frame": "base",
                "camera": ref.get("camera", "wrist"),
                **({"surfaceId": ref["surfaceId"]} if "surfaceId" in ref else {}),
                "posCm": [ref["xCm"], ref["yCm"], ref["surfaceZCm"]],
                "confidence": ref.get("confidence", "unknown"),
                **({"coverage": ref["coverage"]} if ref.get("coverage") is not None else {}),
                **({"planeResidualCm": ref["planeResidualCm"]} if ref.get("planeResidualCm") is not None else {}),
                **({"zRangeCm": ref["zRangeCm"]} if ref.get("zRangeCm") is not None else {}),
                "observationId": ref.get("observationId"),
            })

        verified_viewpoints: list[dict[str, Any]] = []
        for vp in payload.get("viewpoints") or []:
            if not isinstance(vp, dict):
                continue
            aid = vp.get("actionId")
            act_ref = session.action_records.get(int(aid)) if isinstance(aid, int) and not isinstance(aid, bool) else None
            entry: dict[str, Any] = {
                "observationId": int(vp.get("observationId", session.start_obs_id)),
                "purpose": str(vp.get("purpose") or "")[:160],
            }
            if act_ref is not None:
                entry["actionId"] = int(aid)
                if "actualYawDeltaDeg" in act_ref:
                    entry["actualYawDeltaDeg"] = act_ref["actualYawDeltaDeg"]
                if "tcpPosCm" in act_ref:
                    entry["tcpPosCm"] = act_ref["tcpPosCm"]
            verified_viewpoints.append(entry)

        readiness_raw = str(payload.get("readiness") or "").upper()
        readiness = readiness_raw if readiness_raw in {"COMPLETE", "INCOMPLETE"} else None
        unresolved = [str(x)[:120] for x in (payload.get("unresolved") or [])[:8]]
        summary_record = {
            "episodeId": session.episode_id,
            "sessionId": session.session_id,
            "objective": session.objective,
            **({"readiness": readiness} if readiness else {}),
            **({"unresolved": unresolved} if unresolved else {}),
            "observations": verified_obs,
            "rejectedObservations": rejected_obs,
            "viewpoints": verified_viewpoints,
            "inferences": [str(x)[:200] for x in (payload.get("inferences") or [])[:8]],
            "experience": [str(x)[:200] for x in (payload.get("experience") or [])[:8]],
            "nextSteps": [str(x)[:200] for x in (payload.get("nextSteps") or [])[:8]],
        }
        session.summary = summary_record
        self._episode_summaries.append(summary_record)
        self.state = "NORMAL"
        self.session = None
        ack = {
            "type": "explore_summary_ack",
            "sessionId": session_id,
            "episodeId": summary_record["episodeId"],
            "ok": True,
            "state": self.state,
            "summary": summary_record,
        }
        self._summary_by_session[session_id] = dict(ack)
        return ack
