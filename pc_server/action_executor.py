"""Serialized episode, goal, freshness, idempotency, and action gates."""

from __future__ import annotations

import json
import math
import uuid
import threading
from typing import Any

from .config.explore import (
    EXPLORE_FORBIDDEN_OPS,
    EXPLORE_IMAGE_SIZE,
    EXPLORE_MOTION_OPS,
    EXPLORE_READONLY_OPS,
    NORMAL_IMAGE_SIZE,
)
from .config.safety import (
    BACKOFF_LOW_Z_CM,
    BACKOFF_MAX_STEPS,
    BACKOFF_MIN_UPWARD_Z_COMPONENT,
    BACKOFF_STEP_CM,
    RECOVERY_FORCE_FLOOR_N,
    RECOVERY_FORCE_HYSTERESIS_RATIO,
    TABLE_CLEARANCE_FLOOR_CM,
)
from .config.timing import (
    DUAL_ARM_PAUSED_MIN_VALIDITY_MS,
    MAX_PHYSICS_STEP_AGE,
    MAX_VALID_FOR_MS_BY_OP,
    PAUSED_MIN_VALIDITY_MS,
    RECOVERY_OBS_MAX_AGE_MS,
)
from .arm_runtime import ArmRuntime
from .backend.maniskill import MockSimBackend, SimBackend
from .body.config import BodyConfig, get_body_config
from .body.grasp_depth import grasp_depth, grasp_depth_center_only
from .explore_session import ExploreSessionManager
from .memory.body import BodyMemory
from .memory.spatial import DynamicSpatialMemory
from .motion.controller import MotionController, MotionError
from .motion.preview import preview_motion_candidates
from .reflex.contact import estimate_contact
from .reflex.engine import HoldState, ReflexEngine
from .reflex.joint_guard import guarded_move


TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED", "STALE"}
MOTION_OPERATIONS = {"move_delta", "move_ee", "move_to", "align_pixel", "rotate", "orient", "descend", "insert", "home"}


class ActionExecutor:
    def __init__(
        self,
        backend: SimBackend | None = None,
        reflex: ReflexEngine | None = None,
        motion: MotionController | None = None,
        body_config: BodyConfig | None = None,
    ) -> None:
        self.backend = backend or MockSimBackend()
        self.body_config = body_config if body_config is not None else get_body_config()
        self._grasp_depth_fn = (
            grasp_depth if self.body_config.advisory.finger_descent_clearance else grasp_depth_center_only
        )
        self._force_calibration_explicit = reflex is not None
        self._injected_reflex = reflex
        self._injected_motion = motion
        self._lock = threading.RLock()
        self._session_lock = threading.Lock()
        self._active_session_ids: set[str] = set()
        self._pending_motion_lock = threading.Lock()
        self._pending_motion_count = 0
        self._used_episode_ids: set[str] = set()
        self._episode_id: str | None = None
        self.active_epoch = -1
        self.active_goal_seq = -1
        self.active_goal_id: str | None = None
        self.actions: dict[tuple[str, int], dict[str, Any]] = {}
        self._action_payloads: dict[tuple[str, int], str] = {}
        self._sync_requests: dict[str, tuple[str, dict[str, Any]]] = {}
        self._recovery_requests: dict[str, tuple[str, dict[str, Any]]] = {}
        self._queued_actions: list[dict[str, Any]] = []
        self._queued_payloads: dict[tuple[str, int], str] = {}
        self._active_action_context: tuple[str, int, str, str, bool, threading.Event] | None = None
        self._post_lock_id: str | None = None
        self._post_lock_observation_id: int | None = None
        self.max_valid_for_ms_by_op = dict(MAX_VALID_FOR_MS_BY_OP)
        self.max_physics_step_age = MAX_PHYSICS_STEP_AGE
        self.last_observation: dict[str, Any] | None = None
        self.idle_ready = False
        self.spatial_memory = DynamicSpatialMemory()
        self.active_arm_id: str = str(getattr(self.backend, "active_arm_id", "arm"))
        self._world_lock_seq: int = 0
        self._lock_registry: dict[str, dict[str, Any]] = {}
        self._watchdog_timeout_ms: float | None = None
        self._arms: dict[str, ArmRuntime] = {}
        self._ensure_arms()
        self.world_revision: int = 0
        self.explore = ExploreSessionManager()
        self._last_heartbeat_ms = self.backend.clock.capture_mono_ms()
        self._last_client_heartbeat_ms: float | None = None
        self._heartbeat_after_lock_id: str | None = None
        for arm in self._arms.values():
            arm.reflex.heartbeat(self._last_heartbeat_ms)

    def _allocate_world_lock_id(self, arm_id: str) -> str:
        self._world_lock_seq += 1
        lock_id = f"l{self._world_lock_seq}"
        self._lock_registry[lock_id] = {
            "episodeId": self._episode_id,
            "armId": str(arm_id),
            "seq": self._world_lock_seq,
        }
        return lock_id

    def _event_metadata_for_arm(self, arm_id: str) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "episodeId": self._episode_id,
            "epoch": self.active_epoch,
            "goalId": self.active_goal_id,
        }
        if getattr(self.backend, "is_dual_arm", False):
            meta["armId"] = str(arm_id)
        return meta

    def _backend_arm_ids(self) -> tuple[str, ...]:
        if getattr(self.backend, "is_dual_arm", False) is True:
            arm_ids = tuple(getattr(self.backend, "arm_ids", ("left", "right")))
            if not arm_ids or len(set(arm_ids)) != len(arm_ids) or any(not str(a) for a in arm_ids):
                raise ValueError(f"invalid_dual_arm_ids:{arm_ids}")
            return arm_ids
        active = getattr(self.backend, "active_arm_id", "arm")
        return (active if isinstance(active, str) and active else "arm",)

    def _create_arm_runtime(self, arm_id: str, *, use_injected: bool = False) -> ArmRuntime:
        if use_injected and self._injected_reflex is not None:
            reflex_engine = self._injected_reflex
        elif self._injected_reflex is not None:
            tpl = self._injected_reflex
            reflex_engine = ReflexEngine(
                max_step_cm=tpl.local_max_step_cm,
                speed_scale=tpl.local_speed_scale,
                force_stop_n=tpl.local_force_stop_n,
                touch_stop_n=tpl.local_touch_stop_n,
                workspace=tpl.workspace,
                z_table_cm=tpl.z_table_cm,
                force_calibration_verified=tpl.force_calibration_verified,
                local_grip_force_cap_n=tpl.local_grip_force_cap_n,
            )
        else:
            ws_fn = getattr(self.backend, "get_arm_workspace_bounds", None)
            ws_bounds = ws_fn(arm_id) if callable(ws_fn) else None
            reflex_engine = ReflexEngine(
                force_calibration_verified=bool(getattr(self.backend, "force_calibration_verified", False)),
                **({"workspace": ws_bounds} if ws_bounds is not None else {}),
            )
        reflex_engine.set_clock(self.backend.clock.capture_mono_ms)
        reflex_engine.set_lock_id_allocator(lambda aid=arm_id: self._allocate_world_lock_id(aid))
        reflex_engine.set_event_metadata_provider(lambda aid=arm_id: self._event_metadata_for_arm(aid))
        if self._watchdog_timeout_ms is not None:
            reflex_engine.watchdog_timeout_ms = float(self._watchdog_timeout_ms)
        if use_injected and self._injected_motion is not None:
            motion_ctrl = self._injected_motion
        else:
            motion_ctrl = MotionController(
                clock_ms=self.backend.clock.capture_mono_ms,
                body_config=self.body_config,
            )
        return ArmRuntime(arm_id=arm_id, reflex=reflex_engine, motion=motion_ctrl)

    def _ensure_arms(self, *, prune_stale: bool = False) -> None:
        arm_ids = self._backend_arm_ids()
        if prune_stale:
            valid = set(arm_ids)
            for stale_aid in [aid for aid in self._arms if aid not in valid]:
                self._arms.pop(stale_aid, None)
        if self.active_arm_id not in arm_ids:
            self.active_arm_id = arm_ids[0]
        for idx, aid in enumerate(arm_ids):
            if aid not in self._arms:
                use_injected = (idx == 0 and not self._arms)
                self._arms[aid] = self._create_arm_runtime(aid, use_injected=use_injected)

    def get_arm(self, arm_id: str) -> ArmRuntime:
        self._ensure_arms()
        if arm_id not in self._arms:
            raise ValueError(f"unknown_arm_id:{arm_id}")
        return self._arms[arm_id]

    @property
    def active_arm(self) -> ArmRuntime:
        self._ensure_arms()
        return self._arms[self.active_arm_id]

    @property
    def reflex(self) -> ReflexEngine:
        return self.active_arm.reflex

    @reflex.setter
    def reflex(self, value: ReflexEngine) -> None:
        self.active_arm.reflex = value

    @property
    def motion(self) -> MotionController:
        return self.active_arm.motion

    @motion.setter
    def motion(self, value: MotionController) -> None:
        self.active_arm.motion = value

    @property
    def body_memory(self) -> BodyMemory:
        return self.active_arm.body_memory

    @body_memory.setter
    def body_memory(self, value: BodyMemory) -> None:
        self.active_arm.body_memory = value

    @property
    def active_constraints(self) -> dict[str, Any]:
        return self.active_arm.active_constraints

    @active_constraints.setter
    def active_constraints(self, value: dict[str, Any]) -> None:
        self.active_arm.active_constraints = value

    @property
    def last_touch_threshold_n(self) -> float | None:
        return self.active_arm.last_touch_threshold_n

    @last_touch_threshold_n.setter
    def last_touch_threshold_n(self, value: float | None) -> None:
        self.active_arm.last_touch_threshold_n = value

    @property
    def last_contact_stop_active(self) -> bool:
        return self.active_arm.last_contact_stop_active

    @last_contact_stop_active.setter
    def last_contact_stop_active(self, value: bool) -> None:
        self.active_arm.last_contact_stop_active = value

    def _locked_arm(self, lock_id: str | None = None) -> ArmRuntime | None:
        if lock_id is not None:
            reg = self._lock_registry.get(str(lock_id))
            if reg is not None and reg.get("episodeId") not in (None, self._episode_id):
                return None
            for arm in self._arms.values():
                if arm.reflex.locked and arm.reflex.lock_id == lock_id:
                    return arm
            return None
        if self.active_arm.reflex.locked:
            return self.active_arm
        for arm in self._arms.values():
            if arm.reflex.locked:
                return arm
        return None

    def _mid_step_world_guard(self) -> None:
        """Per-step safety guard: detect inactive-arm drops/locks immediately during multi-step motion."""
        self._sync_inactive_arms_hold_feedback()
        if self._is_world_locked():
            raise MotionError(self._world_lock_reason() or "reflex_locked")

    def _is_world_locked(self) -> bool:
        return self._locked_arm() is not None

    def _world_lock_id(self) -> str | None:
        arm = self._locked_arm()
        return arm.reflex.lock_id if arm is not None else None

    def _world_lock_reason(self) -> str | None:
        arm = self._locked_arm()
        return arm.reflex.lock_reason if arm is not None else None

    def _sync_inactive_arms_hold_feedback(self) -> None:
        """Refresh live hold/drop state for every inactive arm without switching active_arm_id."""
        if not getattr(self.backend, "is_dual_arm", False):
            return
        live_getter = getattr(self.backend, "get_arm_live_state", None)
        if not callable(live_getter):
            return
        sim_ms = float(self.backend.clock.simulation_time_ms)
        for aid, arm in self._arms.items():
            if aid == self.active_arm_id:
                continue
            if arm.reflex.hold_state not in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}:
                continue
            live = live_getter(aid)
            if not isinstance(live, dict):
                continue
            width_val = live.get("gripWidthCm")
            grip_w = float(width_val) if isinstance(width_val, (int, float)) and math.isfinite(float(width_val)) else 0.0
            left_f = live.get("leftFingerForceN")
            right_f = live.get("rightFingerForceN")
            arm.reflex.update_hold_feedback(
                bool(live.get("grasped", False)),
                grip_w,
                sim_ms,
                left_force_n=None if left_f is None else float(left_f),
                right_force_n=None if right_f is None else float(right_f),
            )

    def _collect_arm_spatial_states(self) -> dict[str, dict[str, Any]]:
        """Collect per-arm live pose and hold state for shared spatial memory updates."""
        if not getattr(self.backend, "is_dual_arm", False):
            return {}
        live_getter = getattr(self.backend, "get_arm_live_state", None)
        states: dict[str, dict[str, Any]] = {}
        for aid, arm in self._arms.items():
            if aid == self.active_arm_id:
                tcp_pos = tuple(float(v) for v in self.backend.ee_pos_cm)
                tcp_rpy = tuple(float(v) for v in self.backend.ee_rpy_deg)
                contact_state = "COLLISION" if arm.reflex.locked else "FREE"
            elif callable(live_getter):
                live = live_getter(aid)
                tcp_pos = live.get("tcpWorldCm") if isinstance(live, dict) else None
                tcp_rpy = live.get("tcpRpyDeg") if isinstance(live, dict) else None
                contact_state = "COLLISION" if arm.reflex.locked else "FREE"
            else:
                tcp_pos = None
                tcp_rpy = None
                contact_state = "COLLISION" if arm.reflex.locked else "FREE"
            hold_state = arm.reflex.hold_state.value
            states[aid] = {
                "tcp_pos_cm": tcp_pos,
                "tcp_rpy_deg": tcp_rpy,
                "holding": hold_state in {"HOLDING", "SLIP_COMPENSATING"},
                "hold_state": hold_state,
                "contact_state": contact_state,
            }
        return states

    def get_arms_snapshot(self) -> dict[str, dict[str, Any]]:
        """Build read-only per-arm snapshot merging backend sensors with ArmRuntime state.

        Strictly side-effect-free: never triggers reflex feedback updates or state mutations.
        """
        if not getattr(self.backend, "is_dual_arm", False):
            return {}
        self._ensure_arms()
        raw_summary = self.backend.get_arms_summary() if callable(getattr(self.backend, "get_arms_summary", None)) else {}
        snapshot: dict[str, dict[str, Any]] = {}
        for aid, arm in self._arms.items():
            entry = dict(raw_summary.get(aid, {"armId": aid, "agentUid": aid}))
            is_active = (aid == self.active_arm_id)
            entry["armId"] = aid
            entry["holdState"] = arm.reflex.hold_state.value
            entry["holdProfile"] = arm.reflex.hold_profile
            entry["locked"] = bool(arm.reflex.locked)
            entry["epoch"] = self.active_epoch if is_active else -1
            entry["goalId"] = self.active_goal_id if is_active else None
            entry["includeBaseDepth"] = bool(arm.active_constraints.get("includeBaseDepth", False))
            if is_active and self._active_action_context is not None:
                intent_state = "executing"
            elif arm.reflex.hold_state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}:
                intent_state = "holding_position"
            else:
                intent_state = "idle"
            entry["intent"] = {"state": intent_state}
            snapshot[aid] = entry
        return snapshot

    @property
    def episode_id(self) -> str | None:
        return self._episode_id

    @property
    def session_active(self) -> bool:
        with self._session_lock:
            return bool(self._active_session_ids)

    def register_session(self, connection_id: str) -> None:
        if not connection_id:
            raise ValueError("connection_id must not be empty")
        with self._session_lock:
            was_empty = not self._active_session_ids
            self._active_session_ids.add(str(connection_id))
        if was_empty:
            now_ms = self.backend.clock.capture_mono_ms()
            self._last_heartbeat_ms = now_ms
            self.reflex.heartbeat(now_ms)

    def unregister_session(self, connection_id: str) -> None:
        with self._session_lock:
            self._active_session_ids.discard(str(connection_id))

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def reset(self, episode_id: str | None = None, seed: int | None = None, **options: Any) -> dict[str, Any]:
        with self._lock:
            if self.backend.clock.sealed and not getattr(self.backend.clock, "_evaluated", True):
                raise RuntimeError("sealed episode must be evaluated before reset")
            next_episode_id = f"episode-{uuid.uuid4().hex}"
            while next_episode_id in self._used_episode_ids:
                next_episode_id = f"episode-{uuid.uuid4().hex}"
            clock_mode = options.get("mode")
            clock_scale = options.get("scale")
            task = options.get("task")
            observation_mode = options.get("observationMode")
            if task is not None and hasattr(self.backend, "set_task"):
                self.backend.set_task(str(task))  # type: ignore[attr-defined]
            elif task is not None and hasattr(self.backend, "task"):
                self.backend.task = str(task)  # type: ignore[attr-defined]
            if observation_mode is not None and hasattr(self.backend, "set_observation_mode"):
                self.backend.set_observation_mode(str(observation_mode))  # type: ignore[attr-defined]
            if clock_mode is not None or clock_scale is not None:
                self.backend.clock.reset(mode=clock_mode, scale=clock_scale)
            result = self.backend.reset(next_episode_id, seed=seed)
            self._used_episode_ids.add(next_episode_id)
            self._episode_id = next_episode_id
            self.active_epoch = -1
            self.active_goal_seq = -1
            self.active_goal_id = None
            self.actions.clear()
            self._action_payloads.clear()
            self._sync_requests.clear()
            self._recovery_requests.clear()
            self._queued_actions.clear()
            self._queued_payloads.clear()
            self._active_action_context = None
            self._post_lock_id = None
            self._post_lock_observation_id = None
            self.idle_ready = False
            self.spatial_memory.reset()
            self.active_arm_id = str(getattr(self.backend, "active_arm_id", "arm"))
            self._ensure_arms(prune_stale=True)
            self.world_revision = 0
            self.explore.reset()
            calibration_verified = getattr(self.backend, "force_calibration_verified", None)
            now_ms = self.backend.clock.capture_mono_ms()
            ws_fn = getattr(self.backend, "get_arm_workspace_bounds", None) if self._injected_reflex is None else None
            for arm in self._arms.values():
                if callable(ws_fn):
                    ws_bounds = ws_fn(arm.arm_id)
                    if ws_bounds is not None:
                        arm.reflex.workspace = ws_bounds
                arm.reset_episode(
                    force_calibration_verified=calibration_verified,
                    force_calibration_explicit=self._force_calibration_explicit,
                    now_ms=now_ms,
                )
            self.last_observation = result.get("observation")
            # Reset precedes goal synchronization. Leave its epoch and reflex metadata live,
            # while tagging arm identity and worldRevision so cross-arm reuse is impossible.
            if isinstance(self.last_observation, dict):
                if getattr(self.backend, "is_dual_arm", False):
                    self.last_observation["_snapshotArmId"] = self.active_arm_id
                    self.last_observation["_snapshotWorldRevision"] = self.world_revision
                if getattr(self.backend, "observation_mode", None) != "vision":
                    self.last_observation["sensor"]["graspDepth"] = self._grasp_depth_fn(self.last_observation)
                    self.body_memory.record_pregrasp_observation(self.last_observation, holding=False)
                    init_body = self.body_memory.build_snapshot(
                        tcp_pos_cm=tuple(float(v) for v in self.backend.ee_pos_cm),
                        tcp_rpy_deg=tuple(float(v) for v in self.backend.ee_rpy_deg),
                        grip_width_cm=float(getattr(self.backend, "grip_width_cm", 0.0)),
                        holding=False,
                        hold_state=self.reflex.hold_state.value,
                        contact_state="FREE",
                        joint_margins_deg=getattr(self.backend, "joint_margins_deg", None),
                        observation_id=int(self.last_observation.get("observationId", 0) or 0),
                        world_memory=self.spatial_memory,
                    )
                    self.last_observation["_snapshotBodyMemory"] = init_body
                    self.last_observation["sensor"]["bodyMemory"] = init_body
                    if getattr(self.backend, "is_dual_arm", False):
                        arms_snap = self.get_arms_snapshot()
                        self.last_observation["_snapshotArms"] = arms_snap
                        self.last_observation["sensor"]["activeArmId"] = self.active_arm_id
                        self.last_observation["sensor"]["arms"] = arms_snap
            self._last_heartbeat_ms = now_ms
            self._last_client_heartbeat_ms = None
            self._heartbeat_after_lock_id = None
            return {
                "episodeId": self._episode_id,
                "task": getattr(self.backend, "task", task or "PickCube-v1"),
                "clock": self.backend.clock.snapshot(),
                "observation": self.last_observation,
                "backend": self.backend_mode,
                "reflexMode": "control_step_baseline",
                "degradedMode": self.reflex.degraded_mode,
                "reflexState": self.reflex.get_state(),
                "reflexMetrics": self.reflex.get_metrics(),
                **({"taskGoalCm": result["taskGoalCm"]} if "taskGoalCm" in result else {}),
                **({"arms": list(self.backend.arm_ids)} if getattr(self.backend, "is_dual_arm", False) else {}),
                **({"armDescriptors": result["armDescriptors"]} if "armDescriptors" in result else {}),
                **{key: value for key, value in options.items() if key in {"mode", "scale"}},
            }

    @property
    def backend_mode(self) -> str:
        return "mock" if isinstance(self.backend, MockSimBackend) else "maniskill"

    @staticmethod
    def _is_strict_integer(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def _select_arm(self, target_arm: str) -> None:
        self._ensure_arms()
        if target_arm not in self._arms:
            raise ValueError(f"unknown_arm_id:{target_arm}")
        if target_arm != self.active_arm_id:
            self.active_arm_id = target_arm
            self.backend.select_active_arm(target_arm)  # type: ignore[attr-defined]

    def sync_goal(
        self,
        request_id: str,
        episode_id: str,
        epoch: int,
        goal_seq: int,
        goal_id: str,
        constraints: dict[str, Any] | None = None,
        arm_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            request_id = str(request_id)
            if not self._is_strict_integer(epoch) or not self._is_strict_integer(goal_seq):
                return {
                    "type": "goal_ack",
                    "requestId": request_id,
                    "episodeId": str(episode_id),
                    "epoch": epoch,
                    "goalSeq": goal_seq,
                    "goalId": str(goal_id),
                    "locked": self.reflex.locked,
                    "status": "FAILED",
                    "note": "invalid_goal_version",
                }
            parsed_epoch = epoch
            parsed_goal_seq = goal_seq
            if constraints is not None and not isinstance(constraints, dict):
                return {
                    "type": "goal_ack",
                    "requestId": request_id,
                    "episodeId": str(episode_id),
                    "epoch": parsed_epoch,
                    "goalSeq": parsed_goal_seq,
                    "goalId": str(goal_id),
                    "locked": self.reflex.locked,
                    "status": "FAILED",
                    "note": "invalid_constraints",
                }
            payload = {
                "episodeId": str(episode_id),
                "epoch": parsed_epoch,
                "goalSeq": parsed_goal_seq,
                "goalId": str(goal_id),
                "constraints": constraints or {},
                **({"armId": str(arm_id)} if getattr(self.backend, "is_dual_arm", False) else {}),
            }
            signature = self._canonical(payload)
            if request_id in self._sync_requests:
                old_signature, ack = self._sync_requests[request_id]
                if old_signature == signature:
                    return dict(ack)
                return {"type": "goal_ack", "requestId": request_id, "status": "FAILED", "note": "request_conflict"}
            if str(episode_id) != self._episode_id:
                return {"type": "goal_ack", "requestId": request_id, "status": "STALE", "note": "episode_mismatch"}
            if self.explore.active:
                return {
                    "type": "goal_ack",
                    "requestId": request_id,
                    "episodeId": self._episode_id,
                    "epoch": parsed_epoch,
                    "goalSeq": parsed_goal_seq,
                    "goalId": str(goal_id),
                    "locked": self.reflex.locked,
                    "status": "FAILED",
                    "note": "explore_session_active",
                }
            if parsed_epoch < self.active_epoch or (parsed_epoch == self.active_epoch and parsed_goal_seq < self.active_goal_seq):
                return {"type": "goal_ack", "requestId": request_id, "status": "STALE", "note": "stale_goal_version"}
            if parsed_epoch == self.active_epoch and parsed_goal_seq == self.active_goal_seq and str(goal_id) != self.active_goal_id:
                return {"type": "goal_ack", "requestId": request_id, "status": "FAILED", "note": "goal_version_conflict"}
            dual_arm = getattr(self.backend, "is_dual_arm", False)
            if dual_arm and arm_id not in self.backend.arm_ids:
                return {"type": "goal_ack", "requestId": request_id, "status": "FAILED", "note": "missing_or_invalid_arm_id"}
            target_arm_id = str(arm_id) if (dual_arm and arm_id is not None) else self.active_arm_id
            target_arm = self.get_arm(target_arm_id)
            try:
                applied = target_arm.reflex.apply_goal_constraints(constraints or {})
            except (TypeError, ValueError) as error:
                return {"type": "goal_ack", "requestId": request_id, "status": "FAILED", "note": str(error)}
            if dual_arm and arm_id is not None:
                self._select_arm(target_arm_id)
            self._cancel_queued_for_replaced_goal(parsed_epoch, str(goal_id))
            self.active_epoch = parsed_epoch
            self.active_goal_seq = parsed_goal_seq
            self.active_goal_id = str(goal_id)
            target_arm.active_constraints = dict(constraints or {})
            target_arm.motion.max_step_cm = float(applied["maxStepCm"])
            if target_arm.reflex.keep_level:
                target_arm.reflex.set_level_reference(tuple(float(value) for value in self.backend.ee_rpy_deg))
            self.idle_ready = False
            target_arm.last_touch_threshold_n = None
            target_arm.last_contact_stop_active = False
            ack = {
                "type": "goal_ack",
                "requestId": request_id,
                "episodeId": self._episode_id,
                "epoch": self.active_epoch,
                "goalSeq": self.active_goal_seq,
                "goalId": self.active_goal_id,
                "constraints": applied,
                "workspace": {
                    "xCm": list(target_arm.reflex.workspace[0]),
                    "yCm": list(target_arm.reflex.workspace[1]),
                    "zCm": [max(target_arm.reflex.workspace[2][0], target_arm.reflex.z_table_cm + TABLE_CLEARANCE_FLOOR_CM), target_arm.reflex.workspace[2][1]],
                },
                "locked": self._is_world_locked(),
                **({"armId": self.active_arm_id} if getattr(self.backend, "is_dual_arm", False) else {}),
            }
            self._sync_requests[request_id] = (signature, ack)
            return dict(ack)

    def inject_perturbation(self, kind: str, **parameters: Any) -> None:
        """Install a deterministic mock perturbation used by Phase 4 benchmarks."""
        injector_names = {
            "eccentric_alignment": "inject_eccentric_alignment",
            "transient_slip": "inject_transient_slip",
            "severe_slip": "inject_severe_slip",
            "roll_pitch_drift": "inject_roll_pitch_drift",
            "force_calibration_failure": "set_force_calibration_verified",
        }
        method_name = injector_names.get(str(kind))
        injector = getattr(self.backend, method_name, None) if method_name else None
        if not callable(injector):
            raise ValueError("unsupported_perturbation")
        if kind == "force_calibration_failure":
            self.set_force_calibration_verified(False)
            return
        injector(**parameters)

    def set_force_calibration_verified(self, verified: bool) -> None:
        self._force_calibration_explicit = True
        backend_setter = getattr(self.backend, "set_force_calibration_verified", None)
        if callable(backend_setter):
            backend_setter(bool(verified))
        for arm in self._arms.values():
            arm.reflex.set_force_calibration_verified(bool(verified))

    def set_watchdog_timeout_ms(self, timeout_ms: float) -> None:
        self._watchdog_timeout_ms = float(timeout_ms)
        for arm in self._arms.values():
            arm.reflex.watchdog_timeout_ms = float(timeout_ms)

    def _max_validity_for_op(self, op: str) -> float:
        base = self.max_valid_for_ms_by_op.get(str(op), 2000.0)
        if self.backend.clock.mode == "paused":
            paused_floor = (
                DUAL_ARM_PAUSED_MIN_VALIDITY_MS
                if getattr(self.backend, "is_dual_arm", False) is True
                else PAUSED_MIN_VALIDITY_MS
            )
            return max(base, paused_floor)
        return base

    def _receipt(self, command: dict[str, Any], status: str, note: str | None = None, **fields: Any) -> dict[str, Any]:
        try:
            requested_validity = float(command.get("validForMs", 0))
        except (TypeError, ValueError):
            requested_validity = 0.0
        maximum_validity = self._max_validity_for_op(str(command.get("op", "")))
        effective_validity = min(requested_validity, maximum_validity) if math.isfinite(requested_validity) else 0.0
        receipt = {
            "type": "receipt",
            "episodeId": command.get("episodeId"),
            "epoch": command.get("epoch"),
            "goalId": command.get("goalId"),
            **({"armId": command["armId"]} if command.get("armId") in ("left", "right") else {}),
            **({"worldRevision": self.world_revision} if getattr(self.backend, "is_dual_arm", False) else {}),
            "id": command.get("id"),
            "status": status,
            "actionObservationId": command.get("observationId"),
            "validForMs": effective_validity,
            "completedMonoMs": self.backend.clock.capture_mono_ms(),
        }
        if note:
            receipt["note"] = note
        receipt.update(fields)
        return receipt

    def _validate_freshness(self, command: dict[str, Any]) -> tuple[bool, str | None, dict[str, Any] | None]:
        try:
            observation_id = command["observationId"]
            if not self._is_strict_integer(observation_id):
                return False, "observation_unknown", None
            valid_for_ms = float(command["validForMs"])
        except (KeyError, TypeError, ValueError):
            return False, "observation_unknown", None
        maximum_validity = self._max_validity_for_op(str(command.get("op", "")))
        if not math.isfinite(valid_for_ms) or valid_for_ms < 0 or valid_for_ms > maximum_validity:
            return False, "validity_window_exceeded", None
        observation = self.backend.get_observation(observation_id)
        if observation is None or observation.get("episodeId") != self._episode_id:
            return False, "observation_unknown", None
        if getattr(self.backend, "is_dual_arm", False):
            obs_arm = observation.get("_snapshotArmId") or observation.get("armId")
            cmd_arm = command.get("armId")
            if not obs_arm or str(obs_arm) != str(cmd_arm) or str(obs_arm) != self.active_arm_id:
                return False, "observation_arm_mismatch", observation
        start_mono_ms = self.backend.clock.capture_mono_ms()
        age_ms = start_mono_ms - float(observation["captureMonoMs"])
        physics_step_diff = self.backend.clock.physics_steps - int(observation["physicsStep"])
        if age_ms < 0 or age_ms > valid_for_ms or physics_step_diff < 0 or physics_step_diff > self.max_physics_step_age:
            return False, "observation_stale", observation
        return True, None, observation

    def submit_opcode(self, command: dict[str, Any]) -> dict[str, Any]:
        tracks_motion = str(command.get("op", "")) in MOTION_OPERATIONS
        if tracks_motion:
            with self._pending_motion_lock:
                self._pending_motion_count += 1
        try:
            return self._submit_opcode_serial(command)
        finally:
            if tracks_motion:
                with self._pending_motion_lock:
                    self._pending_motion_count -= 1

    def _submit_opcode_serial(self, command: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if str(command.get("episodeId")) != self._episode_id:
                return self._receipt(command, "STALE", "episode_mismatch")
            try:
                action_id = command["id"]
                epoch = command["epoch"]
                observation_id = command["observationId"]
                if not all(self._is_strict_integer(value) for value in (action_id, epoch, observation_id)):
                    raise ValueError("opcode versions and IDs must be strict integers")
                valid_for_ms = float(command["validForMs"])
                if not command.get("goalId") or not command.get("batchId") or not command.get("op"):
                    raise ValueError("required opcode fields are missing")
                if not isinstance(command.get("args"), list) or not isinstance(command.get("dependsOn"), list):
                    raise ValueError("opcode args and dependsOn must be lists")
                if any(not self._is_strict_integer(dependency) for dependency in command["dependsOn"]):
                    raise ValueError("dependsOn values must be integer action IDs")
                if valid_for_ms < 0 or not math.isfinite(valid_for_ms):
                    raise ValueError("validForMs must be finite and non-negative")
                if not isinstance(command.get("requires", {}), dict):
                    raise ValueError("requires must be an object")
                signature = self._canonical(command)
            except (KeyError, TypeError, ValueError, OverflowError):
                return self._receipt(command, "FAILED", "malformed_opcode")
            key = (str(command["episodeId"]), action_id)
            if key in self._action_payloads:
                if self._action_payloads[key] != signature:
                    return self._receipt(command, "FAILED", "payload_conflict")
                return dict(self.actions[key])
            if self.backend.clock.sealed:
                self._fail_queued_for_seal()
                if key in self._action_payloads:
                    if self._action_payloads[key] != signature:
                        return self._receipt(command, "FAILED", "payload_conflict")
                    return dict(self.actions[key])
                return self._store_receipt(key, signature, command, "FAILED", "episode_sealed")
            if key in self._queued_payloads:
                if self._queued_payloads[key] != signature:
                    return self._receipt(command, "FAILED", "payload_conflict")
                return self._receipt(command, "QUEUED")

            if epoch != self.active_epoch or str(command.get("goalId")) != self.active_goal_id:
                return self._store_receipt(key, signature, command, "STALE", "goal_version_mismatch")
            if getattr(self.backend, "is_dual_arm", False):
                cmd_arm = command.get("armId")
                valid_arms = tuple(getattr(self.backend, "arm_ids", ("left", "right")))
                if not cmd_arm or str(cmd_arm) not in valid_arms:
                    return self._store_receipt(key, signature, command, "FAILED", "missing_or_invalid_arm_id")
                if str(cmd_arm) != self.active_arm_id:
                    return self._store_receipt(key, signature, command, "STALE", "arm_mismatch")
            if self.idle_ready:
                return self._store_receipt(key, signature, command, "STALE", "goal_ack_required")

            fresh, freshness_reason, observation = self._validate_freshness(command)
            if not fresh:
                return self._store_receipt(key, signature, command, "STALE", freshness_reason or "observation_stale")

            for dependency_id in command.get("dependsOn", []):
                dependency = self.actions.get((self._episode_id or "", int(dependency_id)))
                if dependency is None or dependency.get("status") != "COMPLETED":
                    return self._store_receipt(key, signature, command, "CANCELLED", "dependency_not_completed")
                is_release = str(command.get("op", "")) == "grip" and bool(command.get("args")) and str(command["args"][0]) == "release"
                if is_release and dependency.get("note") in {"STEP_CLAMPED", "WORKSPACE_CLAMPED", "CONTACT_STOP"}:
                    return self._store_receipt(key, signature, command, "CANCELLED", "dependency_clipped")

            if self.explore.active:
                return self._store_receipt(key, signature, command, "FAILED", "explore_session_active")

            if self._is_world_locked():
                return self._store_receipt(key, signature, command, "FAILED", "reflex_locked", lockId=self._world_lock_id())

            required_hold = (command.get("requires") or {}).get("holdState")
            if required_hold is not None and required_hold not in {"HOLDING", "OPEN"}:
                return self._store_receipt(key, signature, command, "FAILED", "invalid_precondition")
            if required_hold is not None and str(required_hold) != self.reflex.hold_state.value:
                return self._store_receipt(key, signature, command, "FAILED", "precondition_failed", holdState=self.reflex.hold_state.value)

            cancel_event = threading.Event()
            self._active_action_context = (
                key[0], epoch, str(command["goalId"]), str(command["batchId"]),
                bool(command.get("interruptible", True)), cancel_event,
            )
            started_mono_ms = self.backend.clock.capture_mono_ms()
            prev_tcp_cm = tuple(float(v) for v in self.backend.ee_pos_cm)
            prev_physics_steps = int(self.backend.clock.physics_steps)
            self.motion.last_feedback = {}
            self.motion.last_path_check = None
            try:
                result = self._execute(command, observation, cancel_event)
                if int(self.backend.clock.physics_steps) != prev_physics_steps:
                    self.world_revision += 1
                self._sync_inactive_arms_hold_feedback()
                if command.get("op") in MOTION_OPERATIONS and self.motion.last_feedback and getattr(self.backend, "observation_mode", None) != "vision":
                    result["motionFeedback"] = self.motion.last_feedback
                if "regionMeasurement" in result:
                    result["regionMeasurement"]["actionId"] = command["id"]
                if self.motion.last_path_check:
                    result["pathCheck"] = self.motion.last_path_check
            except (MotionError, ValueError, RuntimeError, TypeError) as error:
                reason = error.reason if isinstance(error, MotionError) else str(error)
                status = "CANCELLED" if reason == "preempted" else "FAILED"
                if int(self.backend.clock.physics_steps) != prev_physics_steps:
                    self.world_revision += 1
                self._sync_inactive_arms_hold_feedback()
                cur_tcp_cm = tuple(float(v) for v in self.backend.ee_pos_cm)
                self.spatial_memory.observe_motion_segment(
                    prev_tcp_cm,
                    cur_tcp_cm,
                    holding=self.reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"},
                )
                if str(command.get("op", "")) in MOTION_OPERATIONS:
                    self.last_touch_threshold_n = None
                    self.last_contact_stop_active = False
                if self._is_world_locked():
                    self._record_post_lock_observation()
                else:
                    self.last_observation = self._freeze_observation(self.backend.capture_observation())
                receipt = self._store_receipt(
                    key, signature, command, status, reason,
                    **({"motionFeedback": self.motion.last_feedback,
                        "deltaCm": [v-u for v,u in zip(cur_tcp_cm,prev_tcp_cm)]}
                        if command.get("op") in MOTION_OPERATIONS and getattr(self.backend,"observation_mode",None) != "vision" else {}),
                    **({"pathCheck": self.motion.last_path_check} if self.motion.last_path_check else {}),
                    actionObservationId=command["observationId"],
                    actionCaptureMonoMs=float(observation["captureMonoMs"]),
                    startedMonoMs=started_mono_ms,
                    completedMonoMs=self.backend.clock.capture_mono_ms(),
                    validForMs=min(valid_for_ms, self._max_validity_for_op(str(command.get("op", "")))),
                    completionObservationId=(self.last_observation or {}).get("observationId"),
                    **({"lockId": self._world_lock_id()} if self._is_world_locked() else {}),
                )
                self._cancel_queued_dependents(action_id)
                return receipt
            finally:
                self._active_action_context = None
            cur_tcp_cm = tuple(float(v) for v in self.backend.ee_pos_cm)
            self.spatial_memory.observe_motion_segment(
                prev_tcp_cm,
                cur_tcp_cm,
                holding=self.reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"},
            )
            if self.backend.clock.sealed:
                self._fail_queued_for_seal()
                if not result.get("_completedAtSeal", False):
                    receipt = self._store_receipt(key, signature, command, "FAILED", "episode_sealed")
                    self._cancel_queued_dependents(action_id)
                    return receipt
            if self._is_world_locked():
                self._record_post_lock_observation()
                receipt = self._store_receipt(
                    key, signature, command, "FAILED", self._world_lock_reason() or "reflex_locked",
                    actionObservationId=command["observationId"],
                    actionCaptureMonoMs=float(observation["captureMonoMs"]),
                    startedMonoMs=started_mono_ms,
                    completedMonoMs=self.backend.clock.capture_mono_ms(),
                    validForMs=min(valid_for_ms, self._max_validity_for_op(str(command.get("op", "")))),
                    completionObservationId=(self.last_observation or {}).get("observationId"),
                    lockId=self._world_lock_id(),
                )
                self._cancel_queued_dependents(action_id)
                return receipt
            op_name = str(command.get("op", ""))
            if op_name == "descend":
                eff_touch = result.get("_effectiveTouchStopN")
                self.last_touch_threshold_n = float(eff_touch) if isinstance(eff_touch, (int, float)) else self.reflex.touch_stop_n
                self.last_contact_stop_active = result.get("note") == "CONTACT_STOP"
            elif op_name in MOTION_OPERATIONS:
                self.last_touch_threshold_n = None
                self.last_contact_stop_active = False
            self.last_observation = self._freeze_observation(self.backend.capture_observation())
            return self._store_receipt(
                key,
                signature,
                command,
                "COMPLETED",
                result.get("note"),
                actionObservationId=command["observationId"],
                actionCaptureMonoMs=float(observation["captureMonoMs"]),
                startedMonoMs=started_mono_ms,
                completedMonoMs=float(self.last_observation["captureMonoMs"]),
                validForMs=min(valid_for_ms, self._max_validity_for_op(str(command.get("op", "")))),
                completionObservationId=self.last_observation["observationId"],
                observationId=self.last_observation["observationId"],
                **{key: value for key, value in result.items() if key not in {"note", "_completedAtSeal", "_readOnly", "_effectiveTouchStopN"}},
            )

    def _cancel_queued_dependents(self, failed_action_id: int) -> None:
        failed_ids = {failed_action_id}
        changed = True
        while changed:
            changed = False
            for queued in self._queued_actions:
                dependencies = queued.get("dependsOn", [])
                action_id = queued.get("id")
                if not self._is_strict_integer(action_id) or action_id in failed_ids:
                    continue
                if any(dependency_id in failed_ids for dependency_id in dependencies):
                    failed_ids.add(action_id)
                    key = (str(queued.get("episodeId", "")), action_id)
                    if key not in self._action_payloads:
                        signature = self._queued_payloads.pop(key, self._canonical(queued))
                        self._store_receipt(key, signature, queued, "CANCELLED", "dependency_not_completed")
                    changed = True

    def _fail_queued_for_seal(self) -> list[dict[str, Any]]:
        receipts = []
        for queued in self._queued_actions:
            action_id = queued.get("id")
            if not self._is_strict_integer(action_id):
                continue
            key = (str(queued.get("episodeId", "")), action_id)
            if key in self._action_payloads:
                receipts.append(dict(self.actions[key]))
                continue
            signature = self._queued_payloads.get(key, self._canonical(queued))
            receipts.append(self._store_receipt(key, signature, queued, "FAILED", "episode_sealed"))
        self._queued_actions.clear()
        self._queued_payloads.clear()
        return receipts

    def capture_observation(self) -> dict[str, Any]:
        with self._lock:
            observation = self._freeze_observation(self.backend.capture_observation())
            self.last_observation = observation
            lock_id = self._world_lock_id()
            if lock_id is not None:
                self._post_lock_id = lock_id
                self._post_lock_observation_id = observation["observationId"]
            return observation

    def evaluate(self) -> dict[str, Any]:
        with self._lock:
            return self.backend.evaluate()

    def queue_opcode(self, command: dict[str, Any]) -> dict[str, Any]:
        """Queue an opcode for a later interruptible execution boundary."""
        with self._lock:
            if str(command.get("episodeId")) != self._episode_id:
                return self._receipt(command, "STALE", "episode_mismatch")
            if self.backend.clock.sealed:
                self._fail_queued_for_seal()
                return self._receipt(command, "FAILED", "episode_sealed")
            try:
                action_id = command["id"]
                epoch = command["epoch"]
                observation_id = command["observationId"]
                if not all(self._is_strict_integer(value) for value in (action_id, epoch, observation_id)):
                    raise ValueError("opcode versions and IDs must be strict integers")
                if not command.get("goalId") or not command.get("batchId") or not command.get("op"):
                    raise ValueError("required opcode fields are missing")
                if not isinstance(command.get("args"), list) or not isinstance(command.get("dependsOn"), list):
                    raise ValueError("opcode args and dependsOn must be lists")
                if any(not self._is_strict_integer(dependency) for dependency in command["dependsOn"]):
                    raise ValueError("dependsOn values must be integer action IDs")
                if not isinstance(command.get("requires", {}), dict):
                    raise ValueError("requires must be an object")
                signature = self._canonical(command)
            except (KeyError, TypeError, ValueError, OverflowError):
                return self._receipt(command, "FAILED", "malformed_opcode")
            key = (self._episode_id or "", action_id)
            if key in self._action_payloads:
                if self._action_payloads[key] != signature:
                    return self._receipt(command, "FAILED", "payload_conflict")
                return dict(self.actions[key])
            if key in self._queued_payloads:
                if self._queued_payloads[key] != signature:
                    return self._receipt(command, "FAILED", "payload_conflict")
                return self._receipt(command, "QUEUED")
            if epoch != self.active_epoch or str(command.get("goalId")) != self.active_goal_id:
                return self._store_receipt(key, signature, command, "STALE", "goal_version_mismatch")
            if getattr(self.backend, "is_dual_arm", False):
                cmd_arm = command.get("armId")
                valid_arms = tuple(getattr(self.backend, "arm_ids", ("left", "right")))
                if not cmd_arm or str(cmd_arm) not in valid_arms:
                    return self._store_receipt(key, signature, command, "FAILED", "missing_or_invalid_arm_id")
                if str(cmd_arm) != self.active_arm_id:
                    return self._store_receipt(key, signature, command, "STALE", "arm_mismatch")
            if self.explore.active:
                return self._store_receipt(key, signature, command, "FAILED", "explore_session_active")
            if self._is_world_locked():
                return self._store_receipt(key, signature, command, "FAILED", "reflex_locked", lockId=self._world_lock_id())
            fresh, reason, _observation = self._validate_freshness(command)
            if not fresh:
                return self._store_receipt(key, signature, command, "STALE", reason or "observation_stale")
            queued_ids = {item.get("id") for item in self._queued_actions}
            for dependency_id in command.get("dependsOn", []):
                dependency = self.actions.get((self._episode_id or "", dependency_id))
                if (dependency is None and dependency_id not in queued_ids) or (dependency is not None and dependency.get("status") != "COMPLETED"):
                    return self._store_receipt(key, signature, command, "CANCELLED", "dependency_not_completed")
            required_hold = (command.get("requires") or {}).get("holdState")
            queued_dependencies = any(dependency_id in queued_ids for dependency_id in command.get("dependsOn", []))
            if required_hold is not None and required_hold not in {"HOLDING", "OPEN"}:
                return self._store_receipt(key, signature, command, "FAILED", "invalid_precondition")
            if required_hold is not None and not queued_dependencies and str(required_hold) != self.reflex.hold_state.value:
                return self._store_receipt(key, signature, command, "FAILED", "precondition_failed", holdState=self.reflex.hold_state.value)
            self._queued_actions.append(dict(command))
            self._queued_payloads[key] = signature
            return self._receipt(command, "QUEUED")

    def drain_queued_actions(self) -> list[dict[str, Any]]:
        receipts = []
        while True:
            with self._lock:
                if self.backend.clock.sealed:
                    return self._fail_queued_for_seal()
                if not self._queued_actions:
                    return receipts
                command = self._queued_actions.pop(0)
                key = (str(command.get("episodeId", "")), command.get("id"))
                self._queued_payloads.pop(key, None)
                receipts.append(self.submit_opcode(command))

    def _cancel_queued_for_replaced_goal(self, next_epoch: int, next_goal_id: str) -> None:
        remaining = []
        for command in self._queued_actions:
            same_goal = command.get("epoch") == next_epoch and str(command.get("goalId")) == next_goal_id
            if same_goal:
                remaining.append(command)
                continue
            key = (str(command.get("episodeId", "")), command.get("id"))
            signature = self._queued_payloads.pop(key, self._canonical(command))
            self._store_receipt(key, signature, command, "CANCELLED", "goal_replaced")
        self._queued_actions = remaining

    def _store_receipt(
        self,
        key: tuple[str, int],
        signature: str,
        command: dict[str, Any],
        status: str,
        note: str | None,
        **fields: Any,
    ) -> dict[str, Any]:
        if status not in TERMINAL_STATUSES:
            raise ValueError("actions may only be stored in a terminal state")
        receipt = self._receipt(command, status, note, **fields)
        self._action_payloads[key] = signature
        self.actions[key] = receipt
        return dict(receipt)

    def _execute(
        self,
        command: dict[str, Any],
        observation: dict[str, Any] | None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        operation = str(command.get("op", ""))
        args = command.get("args", [])
        if not isinstance(args, list):
            raise MotionError("invalid_arguments")
        if operation == "measure_pixel":
            if getattr(self.backend, "observation_mode", "sensors") == "vision":
                raise MotionError("vision_mode_disabled")
            return self.motion.execute(operation, args, self.backend, self.reflex, observation, cancel_event)
        if operation == "grip":
            if len(args) < 1:
                raise MotionError("invalid_arguments")
            verb = str(args[0])
            if verb == "hold":
                profile = str(args[1]) if len(args) > 1 else "normal"
                if len(args) < 2:
                    requested = str(self.active_constraints.get("holdProfile", profile))
                    profile = requested if requested in {"fragile", "normal", "firm"} else "normal"
                if profile not in {"fragile", "normal", "firm"}:
                    raise MotionError("invalid_arguments")
                cap_setter = getattr(self.backend, "set_hold_force_cap_n", None)
                if callable(cap_setter):
                    profile_bounds = self.reflex.bounds_for_profile(profile)
                    profile_max = profile_bounds.get("F_max", 14.0)
                    cap_setter(min(profile_max, self.reflex.local_grip_force_cap_n, self.reflex.force_stop_n))
                width, contact = self.backend.hold_object(profile)  # type: ignore[attr-defined]
                if self.backend.clock.sealed:
                    raise MotionError("episode_sealed")
                calibration_verified = getattr(self.backend, "force_calibration_verified", None)
                if calibration_verified is not None and not self._force_calibration_explicit:
                    self.reflex.set_force_calibration_verified(bool(calibration_verified))
                left_force, right_force = self.reflex.finger_forces(self.backend)
                state = self.reflex.activate_hold(
                    profile,
                    width,
                    contact,
                    left_force_n=left_force,
                    right_force_n=right_force,
                    simulation_time_ms=self.backend.clock.simulation_time_ms,
                )
                squeeze_setter = getattr(self.backend, "set_squeeze_target_n", None)
                if self.reflex.force_calibration_verified and callable(squeeze_setter):
                    squeeze_setter(self.reflex.commanded_squeeze_target_n)
                while state == HoldState.COMPLIANT_SEAT:
                    feedback = self.reflex.update_seating_feedback(
                        left_force,
                        right_force,
                        width,
                        self.backend.clock.simulation_time_ms,
                    )
                    shift = float(feedback.get("shiftCm", 0.0))
                    if shift == 0.0:
                        state = self.reflex.hold_state
                        break
                    try:
                        self.motion.execute_compliant_seating_step(shift, self.backend, self.reflex)
                    except MotionError as error:
                        if error.reason == "WORKSPACE_REJECTED":
                            self.reflex.hold_state = HoldState.EMPTY
                        cancel_seating = getattr(self.backend, "cancel_seating_micro_shift", None)
                        if callable(cancel_seating):
                            cancel_seating()
                        raise
                    finish_seating = getattr(self.backend, "finish_seating_micro_shift", None)
                    if callable(finish_seating):
                        finish_seating(shift)
                    if self.backend.clock.sealed:
                        self.reflex.hold_state = HoldState.EMPTY
                        state = HoldState.EMPTY
                        break
                    width = float(getattr(self.backend, "grip_width_cm", width))
                    left_force, right_force = self.reflex.finger_forces(self.backend)
                    state = self.reflex.hold_state
                if (
                    state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}
                    and getattr(self.backend, "observation_mode", "sensors") != "vision"
                ):
                    self.body_memory.on_grasp_established(
                        tcp_pos_cm=tuple(float(v) for v in self.backend.ee_pos_cm),
                        tcp_rpy_deg=tuple(float(v) for v in self.backend.ee_rpy_deg),
                        grip_width_cm=float(getattr(self.backend, "grip_width_cm", width)),
                        observation_id=int((observation or {}).get("observationId", 0) or 0),
                        world_memory=self.spatial_memory,
                        z_table_cm=float(self.reflex.z_table_cm),
                        arm_id=self.active_arm_id if getattr(self.backend, "is_dual_arm", False) else None,
                    )
                return {"note": state.value}
            if verb == "release":
                if len(args) != 1:
                    raise MotionError("invalid_arguments")
                release_note = self.backend.release_object()  # type: ignore[attr-defined]
                self.reflex.release_hold()
                return {"note": release_note or "OPEN", "_completedAtSeal": bool(self.backend.clock.sealed)}
            if verb == "set":
                if len(args) != 2 or not 0.0 <= float(args[1]) <= 1.0:
                    raise MotionError("invalid_arguments")
                if self.reflex.hold_state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING, HoldState.CLOSING, HoldState.COMPLIANT_SEAT, HoldState.LOST}:
                    raise MotionError("precondition_failed")
                self.backend.set_gripper(float(args[1]))  # type: ignore[attr-defined]
                return {"note": "COMPLETED"}
            raise MotionError("invalid_arguments")
        return self.motion.execute(
            operation,
            args,
            self.backend,
            self.reflex,
            observation,
            cancel_event,
            step_guard=self._mid_step_world_guard,
        )  # type: ignore[arg-type]

    def update_hold_feedback(self) -> HoldState:
        return self.reflex.update_from_backend(self.backend)

    def preempt(self, episode_id: str, epoch: int, goal_id: str, batch_id: str | None = None) -> bool:
        if not self._is_strict_integer(epoch):
            return False
        parsed_epoch = epoch
        active = self._active_action_context
        cancelled = False
        if active is not None:
            active_episode, active_epoch, active_goal, active_batch, interruptible, active_event = active
            if (
                interruptible
                and active_episode == str(episode_id)
                and active_epoch == parsed_epoch
                and active_goal == str(goal_id)
                and (batch_id is None or active_batch == str(batch_id))
            ):
                active_event.set()
                cancelled = True
        with self._lock:
            if str(episode_id) != self._episode_id or parsed_epoch != self.active_epoch or str(goal_id) != self.active_goal_id:
                return False
            remaining = []
            for action in self._queued_actions:
                if (
                    str(action.get("episodeId")) == str(episode_id)
                    and action.get("epoch") == parsed_epoch
                    and str(action.get("goalId")) == str(goal_id)
                    and (batch_id is None or str(action.get("batchId")) == str(batch_id))
                    and action.get("interruptible", True)
                ):
                    key = (str(action.get("episodeId", "")), action.get("id"))
                    signature = self._queued_payloads.pop(key, self._canonical(action))
                    self._store_receipt(key, signature, action, "CANCELLED", "preempted")
                    cancelled = True
                else:
                    remaining.append(action)
            self._queued_actions = remaining
            return cancelled

    def cancel_unstarted_opcode(self, command: dict[str, Any], note: str = "preempted") -> dict[str, Any]:
        """Store a terminal cancellation for an opcode held by an outer worker queue."""
        with self._lock:
            if str(command.get("episodeId")) != self._episode_id:
                return self._receipt(command, "STALE", "episode_mismatch")
            action_id = command.get("id")
            epoch = command.get("epoch")
            observation_id = command.get("observationId")
            if not all(self._is_strict_integer(value) for value in (action_id, epoch, observation_id)):
                return self._receipt(command, "FAILED", "malformed_opcode")
            try:
                signature = self._canonical(command)
            except (TypeError, ValueError):
                return self._receipt(command, "FAILED", "malformed_opcode")
            key = (self._episode_id or "", action_id)
            if key in self._action_payloads:
                if self._action_payloads[key] != signature:
                    return self._receipt(command, "FAILED", "payload_conflict")
                return dict(self.actions[key])
            self._queued_actions = [
                queued for queued in self._queued_actions
                if not (str(queued.get("episodeId")) == key[0] and queued.get("id") == action_id)
            ]
            self._queued_payloads.pop(key, None)
            receipt = self._store_receipt(key, signature, command, "CANCELLED", note)
            self._cancel_queued_dependents(action_id)
            return receipt

    def request_recovery(
        self,
        episode_id: str,
        request_id: str,
        lock_id: str,
    ) -> dict[str, Any]:
        with self._lock:
            request_id = str(request_id)
            payload = {"episodeId": str(episode_id), "lockId": str(lock_id)}
            signature = self._canonical(payload)
            if request_id in self._recovery_requests:
                old_signature, ack = self._recovery_requests[request_id]
                if old_signature == signature:
                    return dict(ack)
                return {"type": "recovery_ack", "requestId": request_id, "lockId": lock_id, "approved": False, "locked": self._is_world_locked(), "reason": "request_conflict"}
            locked_arm = self._locked_arm(lock_id)
            is_dual = bool(getattr(self.backend, "is_dual_arm", False))
            if str(episode_id) != self._episode_id:
                result = {"approved": False, "locked": self._is_world_locked(), "reason": "episode_mismatch"}
            elif locked_arm is None:
                result = {"approved": False, "locked": self._is_world_locked(), "reason": "stale_lock_id"}
            else:
                target_reflex = locked_arm.reflex
                locked_arm_id = locked_arm.arm_id
                now_ms = self.backend.clock.capture_mono_ms()

                def _obs_matches_arm(obs: dict[str, Any] | None) -> bool:
                    if not isinstance(obs, dict):
                        return False
                    if not is_dual:
                        return True
                    obs_arm = obs.get("_snapshotArmId") or obs.get("armId")
                    return obs_arm is not None and str(obs_arm) == locked_arm_id

                observation = None
                if self._post_lock_id == lock_id and self._post_lock_observation_id is not None:
                    cand = self.backend.get_observation(self._post_lock_observation_id)
                    if _obs_matches_arm(cand):
                        observation = cand
                if (
                    self.last_observation is not None
                    and target_reflex.lock_mono_ms is not None
                    and self.last_observation.get("episodeId") == self._episode_id
                    and _obs_matches_arm(self.last_observation)
                ):
                    try:
                        last_cap = float(self.last_observation["captureMonoMs"])
                        if last_cap >= target_reflex.lock_mono_ms and 0.0 <= now_ms - last_cap <= RECOVERY_OBS_MAX_AGE_MS:
                            observation = self.last_observation
                    except (KeyError, TypeError, ValueError, OverflowError):
                        pass
                fresh_obs_ok = False
                if observation is not None and target_reflex.lock_mono_ms is not None and _obs_matches_arm(observation):
                    try:
                        capture_mono_ms = float(observation["captureMonoMs"])
                        physics_step_diff = self.backend.clock.physics_steps - int(observation["physicsStep"])
                        fresh_obs_ok = bool(
                            observation.get("episodeId") == self._episode_id
                            and capture_mono_ms >= target_reflex.lock_mono_ms
                            and 0.0 <= now_ms - capture_mono_ms <= RECOVERY_OBS_MAX_AGE_MS
                            and 0 <= physics_step_diff <= self.max_physics_step_age
                        )
                    except (KeyError, TypeError, ValueError, OverflowError):
                        fresh_obs_ok = False
                heartbeat_age_ms = (
                    float("inf")
                    if self._last_client_heartbeat_ms is None
                    else now_ms - self._last_client_heartbeat_ms
                )
                comms_ok = bool(
                    0.0 <= heartbeat_age_ms <= target_reflex.watchdog_timeout_ms
                    and (
                        target_reflex.lock_reason != "WATCHDOG_STOP"
                        or self._heartbeat_after_lock_id == lock_id
                    )
                )
                pending_motion = bool(
                    any(
                        str(action.get("op")) in MOTION_OPERATIONS
                        and (str(action.get("episodeId", "")), action.get("id")) not in self._action_payloads
                        for action in self._queued_actions
                    )
                    or self._pending_motion_count > 0
                    or (self._active_action_context is not None and str(self._active_action_context[0]) == self._episode_id)
                )

                # Read contact force & vector strictly from the locked arm (never the peer arm).
                live_getter = getattr(self.backend, "get_arm_live_state", None)
                if is_dual and callable(live_getter):
                    live_locked = live_getter(locked_arm_id)
                    if not isinstance(live_locked, dict) or live_locked.get("sensorValid") is False:
                        fresh_obs_ok = False
                        contact_force = None
                        force_vec = None
                    else:
                        contact_force = live_locked.get("contactForceN")
                        force_vec = live_locked.get("contactForceVectorN")
                        if "COLLISION_ESTOP" in target_reflex.active_lock_causes and (
                            contact_force is None or not math.isfinite(float(contact_force))
                        ):
                            fresh_obs_ok = False
                else:
                    contact_force = getattr(self.backend, "contact_force_n", None)
                    force_vec = getattr(self.backend, "contact_force_vector_n", None)

                # When the Brain explicitly requests recovery from a static COLLISION_ESTOP
                # press/pin and all safety preconditions are met, attempt a short L0 compliant
                # backoff along the contact reaction normal strictly on the locked arm so
                # static contact force can drop below the release hysteresis; persistent
                # external hazards still fail the check.
                if (
                    target_reflex.locked
                    and lock_id == target_reflex.lock_id
                    and fresh_obs_ok
                    and comms_ok
                    and not pending_motion
                    and not self.backend.clock.sealed
                    and "COLLISION_ESTOP" in target_reflex.active_lock_causes
                    and contact_force is not None
                    and float(contact_force) >= target_reflex.force_stop_n * RECOVERY_FORCE_HYSTERESIS_RATIO
                ):
                    backoff_dir: tuple[float, float, float] | None = None
                    if isinstance(force_vec, (tuple, list)) and len(force_vec) >= 3:
                        fx, fy, fz = float(force_vec[0]), float(force_vec[1]), float(force_vec[2])
                        mag = math.sqrt(fx * fx + fy * fy + fz * fz)
                        if mag > 1e-6:
                            backoff_dir = (fx / mag, fy / mag, fz / mag)
                    if backoff_dir is None:
                        residual = getattr(target_reflex, "residual_displacement_cm", (0.0, 0.0, 0.0))
                        if isinstance(residual, (tuple, list)) and len(residual) >= 3:
                            rx, ry, rz = -float(residual[0]), -float(residual[1]), -float(residual[2])
                            rmag = math.sqrt(rx * rx + ry * ry + rz * rz)
                            if rmag > 1e-6:
                                backoff_dir = (rx / rmag, ry / rmag, rz / rmag)
                    if backoff_dir is not None:
                        orig_arm_id = self.active_arm_id
                        switched_for_backoff = is_dual and orig_arm_id != locked_arm_id
                        if switched_for_backoff:
                            self._select_arm(locked_arm_id)
                        try:
                            # When pinned low near the table or while holding an object, ensure
                            # compliant backoff includes an upward (+Z) lift component so the held
                            # object clears the table instead of scraping laterally under SOFT_TOUCH.
                            cur_z = float(self.backend.ee_pos_cm[2])
                            holding_now = target_reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}
                            if (cur_z < BACKOFF_LOW_Z_CM or holding_now) and backoff_dir[2] < BACKOFF_MIN_UPWARD_Z_COMPONENT:
                                bx, by, bz = backoff_dir[0], backoff_dir[1], BACKOFF_MIN_UPWARD_Z_COMPONENT
                                bnorm = math.sqrt(bx * bx + by * by + bz * bz)
                                if bnorm > 1e-6:
                                    backoff_dir = (bx / bnorm, by / bnorm, bz / bnorm)
                            prev_backoff_steps = int(self.backend.clock.physics_steps)
                            for _ in range(BACKOFF_MAX_STEPS):
                                if self.backend.clock.sealed:
                                    break
                                cur_pos = tuple(float(value) for value in self.backend.ee_pos_cm)
                                raw_target = tuple(cur_pos[axis] + backoff_dir[axis] * BACKOFF_STEP_CM for axis in range(3))
                                low_z = max(target_reflex.workspace[2][0], target_reflex.z_table_cm + TABLE_CLEARANCE_FLOOR_CM)
                                limits = (target_reflex.workspace[0], target_reflex.workspace[1], (low_z, target_reflex.workspace[2][1]))
                                safe_target = tuple(
                                    min(max(raw_target[axis], limits[axis][0]), limits[axis][1])
                                    for axis in range(3)
                                )
                                backoff_control = {
                                    "targetCm": list(safe_target),
                                    "gripper": "hold" if holding_now else "open",
                                    "backoff": True,
                                    "writer": "reflex_engine",
                                }
                                try:
                                    if not guarded_move(self.backend, safe_target, backoff_control):
                                        break
                                except ValueError as error:
                                    target_reflex.report_motion_refusal(str(error), None)
                                    fresh_obs_ok = False
                                    break
                                contact_force = getattr(self.backend, "contact_force_n", None)
                                recovery_limit = max(
                                    target_reflex.force_stop_n * RECOVERY_FORCE_HYSTERESIS_RATIO,
                                    min(target_reflex.local_force_stop_n * RECOVERY_FORCE_HYSTERESIS_RATIO, RECOVERY_FORCE_FLOOR_N),
                                )
                                if contact_force is None or float(contact_force) < recovery_limit:
                                    break
                            if int(self.backend.clock.physics_steps) != prev_backoff_steps:
                                self.world_revision += 1
                            self.last_observation = self._freeze_observation(self.backend.capture_observation())
                            contact_force = getattr(self.backend, "contact_force_n", None)
                        finally:
                            if switched_for_backoff:
                                self._select_arm(orig_arm_id)
                if self.backend.clock.sealed:
                    result = {"approved": False, "locked": self._is_world_locked(), "reason": "episode_sealed"}
                else:
                    result = target_reflex.evaluate_recovery(
                        lock_id,
                        fresh_obs_ok,
                        comms_ok,
                        pending_motion,
                        contact_force_n=contact_force,
                    )
                    result["locked"] = self._is_world_locked()
            ack = {"type": "recovery_ack", "episodeId": str(episode_id), "requestId": str(request_id), "lockId": str(lock_id), **result}
            if result["approved"]:
                self.active_goal_id = None
                self.idle_ready = True
                now_ms = self.backend.clock.capture_mono_ms()
                for arm in self._arms.values():
                    arm.reflex.heartbeat(now_ms)
                self._post_lock_id = None
                self._post_lock_observation_id = None
                self.explore.clear_recovery()
                ack["idleReady"] = True
            self._recovery_requests[str(request_id)] = (signature, ack)
            return dict(ack)

    def heartbeat(self) -> dict[str, Any]:
        self._last_heartbeat_ms = self.backend.clock.capture_mono_ms()
        self._last_client_heartbeat_ms = self._last_heartbeat_ms
        lock_id = self._world_lock_id()
        if lock_id is not None:
            self._heartbeat_after_lock_id = lock_id
        for arm in self._arms.values():
            arm.reflex.heartbeat(self._last_heartbeat_ms)
        return {"type": "heartbeat_ack", "captureMonoMs": self._last_heartbeat_ms}

    def drain_reflex_events(self) -> list[dict[str, Any]]:
        with self._lock:
            is_dual = bool(getattr(self.backend, "is_dual_arm", False))
            drained: list[dict[str, Any]] = []
            for arm in self._arms.values():
                total = len(arm.reflex.events)
                cursor = min(arm.published_event_cursor, total)
                pending = arm.reflex.events[cursor:total]
                arm.published_event_cursor = total
                for event in pending:
                    drained.append({
                        "episodeId": self._episode_id,
                        "epoch": self.active_epoch,
                        "goalId": self.active_goal_id,
                        **({"armId": arm.arm_id} if is_dual else {}),
                        **event,
                    })
            return drained

    def check_watchdog(self, session_active: bool | None = None) -> dict[str, Any] | None:
        with self._lock:
            if self._active_action_context is not None:
                return None
            active = self.session_active if session_active is None else bool(session_active)
            event = self.reflex.check_watchdog(self.backend.clock.capture_mono_ms(), active)
            if event is not None:
                self._record_post_lock_observation()
            return event

    def sync_spatial_memory(
        self,
        request_id: str,
        episode_id: str,
        patch: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Apply a Brain-committed spatial memory patch under the executor lock."""
        with self._lock:
            req_id = str(request_id)
            if str(episode_id) != self._episode_id:
                return {
                    "type": "spatial_memory_ack",
                    "requestId": req_id,
                    "episodeId": str(episode_id),
                    "ok": False,
                    "reason": "episode_mismatch",
                    "spatialMemory": [],
                }
            if getattr(self.backend, "observation_mode", "sensors") == "vision":
                return {
                    "type": "spatial_memory_ack",
                    "requestId": req_id,
                    "episodeId": str(episode_id),
                    "ok": False,
                    "reason": "vision_mode_disabled",
                    "spatialMemory": [],
                }
            obs_id = int((self.last_observation or {}).get("observationId", 0) or 0)
            tcp_pos = tuple(float(v) for v in self.backend.ee_pos_cm)
            tcp_rpy = tuple(float(v) for v in self.backend.ee_rpy_deg)
            holding = self.reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}
            is_dual = bool(getattr(self.backend, "is_dual_arm", False))
            before_snapshot = self.spatial_memory.snapshot()
            snapshot = self.spatial_memory.apply_patch(
                patch or {},
                observation_id=obs_id,
                tcp_pos_cm=tcp_pos,
                tcp_rpy_deg=tcp_rpy,
                holding=holding,
                arm_id=self.active_arm_id if is_dual else None,
            )
            if snapshot != before_snapshot:
                self.world_revision += 1
            self.body_memory.enrich_held_from_patch(
                patch or {},
                tcp_pos_cm=tcp_pos,
                tcp_rpy_deg=tcp_rpy,
                holding=holding,
                observation_id=obs_id,
            )
            return {
                "type": "spatial_memory_ack",
                "requestId": req_id,
                "episodeId": str(episode_id),
                "ok": True,
                "spatialMemory": snapshot,
            }

    def effective_touch_stop_n(self) -> float:
        """Single source of truth for the currently active touch-stop threshold."""
        if self.last_touch_threshold_n is not None:
            return min(self.reflex.touch_stop_n, float(self.last_touch_threshold_n))
        return float(self.reflex.touch_stop_n)

    def _freeze_observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Freeze epoch, reflex, and contact estimation onto an observation snapshot immutably."""
        if not isinstance(observation, dict):
            return observation
        self._sync_inactive_arms_hold_feedback()
        is_dual = bool(getattr(self.backend, "is_dual_arm", False))
        obs_mode = getattr(self.backend, "observation_mode", "sensors")
        observation["_snapshotEpoch"] = self.active_epoch
        observation["_snapshotGoalId"] = self.active_goal_id or ""
        if is_dual:
            observation["_snapshotArmId"] = self.active_arm_id
            observation["_snapshotWorldRevision"] = self.world_revision
            if obs_mode != "vision":
                observation["_snapshotArms"] = self.get_arms_snapshot()
        world_locked = self._is_world_locked()
        world_lock_id = self._world_lock_id()
        observation["_snapshotHoldState"] = self.reflex.hold_state.value
        observation["_snapshotHoldProfile"] = self.reflex.hold_profile
        observation["_snapshotLocked"] = bool(world_locked)
        observation["_snapshotLockId"] = world_lock_id
        observation["_snapshotContactStopActive"] = bool(self.last_contact_stop_active)
        eff_touch = self.effective_touch_stop_n()
        eff_force = float(self.reflex.force_stop_n)
        observation["_snapshotEffectiveTouchStopN"] = eff_touch
        observation["_snapshotEffectiveForceStopN"] = eff_force
        raw_summary = observation.get("rawSummary") if isinstance(observation.get("rawSummary"), dict) else {}
        sensor = observation.get("sensor") if isinstance(observation.get("sensor"), dict) else {}
        raw_force = raw_summary.get("contactForceN")
        raw_vec = raw_summary.get("contactForceVectorN")
        default_surface = str(sensor.get("contactSurface", "none")) if sensor.get("contactSurface") not in {None, "unknown"} else "none"
        contact = estimate_contact(
            raw_force,
            raw_vec,
            touch_stop_n=eff_touch,
            force_stop_n=eff_force,
            default_surface=default_surface,
        )
        observation["_snapshotContactState"] = contact["contactState"]
        observation["_snapshotContactForceN"] = contact["contactForceN"]
        observation["_snapshotContactDir"] = contact["contactDir"]
        observation["_snapshotContactSurface"] = contact["contactSurface"]
        if obs_mode != "vision":
            tcp_pos = tuple(float(v) for v in self.backend.ee_pos_cm)
            tcp_rpy = tuple(float(v) for v in self.backend.ee_rpy_deg)
            holding = self.reflex.hold_state.value in {"HOLDING", "SLIP_COMPENSATING"}
            eff_contact_state = "COLLISION" if world_locked else contact["contactState"]
            self.body_memory.record_pregrasp_observation(observation, holding=holding)
            body_snapshot = self.body_memory.build_snapshot(
                tcp_pos_cm=tcp_pos,
                tcp_rpy_deg=tcp_rpy,
                grip_width_cm=float(getattr(self.backend, "grip_width_cm", 0.0)),
                holding=holding,
                hold_state=self.reflex.hold_state.value,
                contact_state=eff_contact_state,
                joint_margins_deg=getattr(self.backend, "joint_margins_deg", None),
                observation_id=int(observation.get("observationId", 0) or 0),
                world_memory=self.spatial_memory,
            )
            observation["_snapshotBodyMemory"] = body_snapshot
            spatial_snapshot = self.spatial_memory.update_from_observation(
                observation,
                tcp_pos_cm=tcp_pos,
                tcp_rpy_deg=tcp_rpy,
                holding=holding,
                hold_state=self.reflex.hold_state.value,
                contact_state=eff_contact_state,
                arm_id=self.active_arm_id if is_dual else None,
                arm_states=self._collect_arm_spatial_states() if is_dual else None,
            )
            observation["_snapshotSpatialMemory"] = spatial_snapshot
            if holding or self.reflex.hold_state == HoldState.OPEN:
                sensor["graspDepth"] = self._grasp_depth_fn(observation)
        else:
            observation["_snapshotBodyMemory"] = None
            observation["_snapshotSpatialMemory"] = None
        if isinstance(observation.get("sensor"), dict):
            observation["sensor"]["contactState"] = contact["contactState"]
            observation["sensor"]["contactForceN"] = contact["contactForceN"]
            observation["sensor"]["contactDir"] = contact["contactDir"]
            observation["sensor"]["contactSurface"] = contact["contactSurface"]
            if observation["_snapshotBodyMemory"] is not None:
                observation["sensor"]["bodyMemory"] = observation["_snapshotBodyMemory"]
            if observation["_snapshotSpatialMemory"] is not None:
                observation["sensor"]["spatialMemory"] = observation["_snapshotSpatialMemory"]
            if is_dual and obs_mode != "vision" and "_snapshotArms" in observation:
                observation["sensor"]["activeArmId"] = self.active_arm_id
                observation["sensor"]["arms"] = observation["_snapshotArms"]
        return observation

    def _record_post_lock_observation(self) -> None:
        observation = self._freeze_observation(self.backend.capture_observation())
        self.last_observation = observation
        self._post_lock_id = self._world_lock_id()
        self._post_lock_observation_id = observation["observationId"]

    def advance_idle_wall_time(self, elapsed_ms: float, update_wall: bool = False) -> int:
        with self._lock:
            prev_physics_steps = int(self.backend.clock.physics_steps)

            def step_reflex() -> bool:
                if self.reflex.hold_state in {HoldState.HOLDING, HoldState.SLIP_COMPENSATING}:
                    self.update_hold_feedback()
                self._sync_inactive_arms_hold_feedback()
                control = self.reflex.compose_control(None)
                return bool(self.backend.idle_control_step(control))  # type: ignore[attr-defined]

            steps = self.backend.clock.advance_wall_time(elapsed_ms, on_control_step=step_reflex, update_wall=update_wall)
            if int(self.backend.clock.physics_steps) != prev_physics_steps:
                self.world_revision += 1
            return steps

    def _capture_with_size(self, image_size: int) -> dict[str, Any]:
        try:
            raw = self.backend.capture_observation(image_size=image_size)  # type: ignore[call-arg]
        except TypeError:
            raw = self.backend.capture_observation()
        obs = self._freeze_observation(raw)
        self.last_observation = obs
        return obs

    def explore_start(
        self,
        request_id: str,
        episode_id: str,
        epoch: int,
        goal_id: str,
        objective: str = "",
        allow_motion: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if str(episode_id) != self._episode_id:
                return {
                    "type": "explore_start_ack",
                    "requestId": str(request_id),
                    "episodeId": str(episode_id),
                    "ok": False,
                    "state": self.explore.state,
                    "reason": "episode_mismatch",
                }
            if not self._is_strict_integer(epoch):
                return {
                    "type": "explore_start_ack",
                    "requestId": str(request_id),
                    "episodeId": str(episode_id),
                    "ok": False,
                    "state": self.explore.state,
                    "reason": "invalid_goal_version",
                }
            parsed_goal_id = str(goal_id)
            if self.active_epoch < 0 and self.active_goal_id is None:
                if epoch not in (-1, 0) or parsed_goal_id != "":
                    return {
                        "type": "explore_start_ack",
                        "requestId": str(request_id),
                        "episodeId": str(episode_id),
                        "ok": False,
                        "state": self.explore.state,
                        "reason": "goal_version_mismatch",
                    }
            else:
                if epoch < self.active_epoch:
                    return {
                        "type": "explore_start_ack",
                        "requestId": str(request_id),
                        "episodeId": str(episode_id),
                        "ok": False,
                        "state": self.explore.state,
                        "reason": "stale_goal_version",
                    }
                if epoch > self.active_epoch:
                    return {
                        "type": "explore_start_ack",
                        "requestId": str(request_id),
                        "episodeId": str(episode_id),
                        "ok": False,
                        "state": self.explore.state,
                        "reason": "future_goal_version",
                    }
                if parsed_goal_id and parsed_goal_id != self.active_goal_id:
                    return {
                        "type": "explore_start_ack",
                        "requestId": str(request_id),
                        "episodeId": str(episode_id),
                        "ok": False,
                        "state": self.explore.state,
                        "reason": "goal_version_mismatch",
                    }
            if self._is_world_locked():
                return {
                    "type": "explore_start_ack",
                    "requestId": str(request_id),
                    "episodeId": str(episode_id),
                    "ok": False,
                    "state": self.explore.state,
                    "reason": "reflex_locked",
                    "lockId": self._world_lock_id(),
                }
            return self.explore.start_session(
                request_id=request_id,
                episode_id=episode_id,
                epoch=epoch,
                goal_id=goal_id,
                objective=objective,
                allow_motion=allow_motion,
                backend=self.backend,
                reflex=self.reflex,
                active_action=self._active_action_context is not None,
                queued_actions=len(self._queued_actions),
                capture_hd_obs=lambda: self._capture_with_size(EXPLORE_IMAGE_SIZE),
            )

    def explore_action(
        self,
        session_id: str,
        episode_id: str,
        epoch: int,
        action_id: int,
        observation_id: int,
        op: str,
        args: list[Any],
    ) -> dict[str, Any]:
        with self._lock:
            session = self.explore.session
            if session is None or str(session_id) != session.session_id:
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "FAILED",
                    "note": "session_mismatch",
                }
            if str(episode_id) != self._episode_id or str(episode_id) != session.episode_id or int(epoch) != session.epoch:
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "STALE",
                    "note": "session_version_mismatch",
                }
            if self.active_epoch >= 0 and (session.epoch != self.active_epoch or int(epoch) != self.active_epoch):
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "STALE",
                    "note": "stale_goal_version",
                }
            action_sig = self._canonical({
                "episodeId": str(episode_id),
                "epoch": int(epoch),
                "observationId": int(observation_id),
                "op": str(op),
                "args": list(args),
            })
            if int(action_id) in session.action_receipts:
                if session.action_payloads.get(int(action_id)) == action_sig:
                    return dict(session.action_receipts[int(action_id)])
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "FAILED",
                    "note": "action_id_conflict",
                }
            if self.explore.state != "EXPLORING":
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "FAILED",
                    "note": f"invalid_state_{self.explore.state.lower()}",
                }
            op_name = str(op)
            if op_name in EXPLORE_FORBIDDEN_OPS or op_name not in (EXPLORE_READONLY_OPS | EXPLORE_MOTION_OPS):
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "actionId": action_id,
                    "status": "FAILED",
                    "note": "opcode_forbidden_in_explore",
                }
            def _stale_with_fresh_hd(note_reason: str) -> dict[str, Any]:
                fresh_obs = self._capture_with_size(EXPLORE_IMAGE_SIZE)
                session.current_obs = fresh_obs
                session.current_obs_id = int(fresh_obs.get("observationId", 0))
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "episodeId": session.episode_id,
                    "epoch": session.epoch,
                    "actionId": int(action_id),
                    "op": op_name,
                    "status": "STALE",
                    "note": note_reason,
                    "state": self.explore.state,
                    "observationId": session.current_obs_id,
                    "observation": fresh_obs,
                }

            if int(observation_id) < session.start_obs_id:
                return _stale_with_fresh_hd("pre_explore_observation_rejected")
            obs: dict[str, Any] | None = None
            if session.current_obs is not None and int(observation_id) == session.current_obs_id:
                obs = session.current_obs
            if obs is None:
                obs = self.backend.get_observation(int(observation_id))
            if obs is None and self.last_observation is not None and self.last_observation.get("observationId") == int(observation_id):
                obs = self.last_observation
            if obs is None:
                return _stale_with_fresh_hd("observation_unknown")
            if getattr(self.backend, "is_dual_arm", False):
                obs_arm = obs.get("_snapshotArmId") or obs.get("armId")
                if not obs_arm or str(obs_arm) != self.active_arm_id:
                    return _stale_with_fresh_hd("observation_arm_mismatch")
            # Verify physical state has not changed since this HD observation was captured
            if int(obs.get("physicsStep", -1)) != int(self.backend.clock.physics_steps):
                return _stale_with_fresh_hd("physics_step_advanced")
            # Physics is confirmed identical while Brain reasoned; pass a shallow copy with current
            # captureMonoMs so MotionController's short wall-clock window does not falsely reject
            # a physically fresh pinned HD frame after 15-25s of Brain inference.
            exec_obs = dict(obs)
            exec_obs["captureMonoMs"] = self.backend.clock.capture_mono_ms()

            is_motion = op_name in EXPLORE_MOTION_OPS
            if is_motion and self._is_world_locked():
                return {
                    "type": "explore_action_ack",
                    "sessionId": str(session_id),
                    "episodeId": session.episode_id,
                    "epoch": session.epoch,
                    "actionId": int(action_id),
                    "op": op_name,
                    "status": "FAILED",
                    "note": "reflex_locked",
                    "lockId": self._world_lock_id(),
                    "state": self.explore.state,
                }
            if is_motion:
                est_steps = self.explore.estimate_forward_steps(
                    op_name,
                    list(args),
                    max_step_cm=self.motion.max_step_cm,
                    speed_scale=self.reflex.speed_scale,
                    current_pos_cm=tuple(float(v) for v in self.backend.ee_pos_cm[:3]),
                    current_rpy_deg=tuple(float(v) for v in self.backend.ee_rpy_deg[:3]),
                )
                affordable, budget_reason = self.explore.can_afford_motion(self.backend, estimated_forward_steps=est_steps)
                if not affordable:
                    return {
                        "type": "explore_action_ack",
                        "sessionId": str(session_id),
                        "actionId": action_id,
                        "status": "FAILED",
                        "note": budget_reason or "explore_budget_exhausted",
                    }

            prev_pos = tuple(float(v) for v in self.backend.ee_pos_cm[:3])
            prev_yaw = float(self.backend.ee_rpy_deg[2])
            prev_explore_steps = int(self.backend.clock.physics_steps)
            orig_env_step = getattr(self.backend, "_env_step_action", None)
            orig_move_tcp = getattr(self.backend, "move_tcp", None)
            orig_rot_tcp = getattr(self.backend, "rotate_tcp", None)
            orig_ori_tcp = getattr(self.backend, "orient_tcp", None)
            used_env_step_hook = False

            def _guard_before_step() -> None:
                ok_step, step_reason = self.explore.can_afford_next_step(self.backend)
                if not ok_step:
                    raise MotionError(step_reason or "explore_budget_exhausted")

            def _record_after_step() -> None:
                if not self.explore.record_point(self.backend, int(action_id)):
                    self.explore.mark_recovery_required("explore_trajectory_incomplete")
                    lock_fn = getattr(self.reflex, "lock_explore_recovery", None)
                    if callable(lock_fn):
                        lock_fn("TRAJECTORY_INCOMPLETE", blockedReason="explore_trajectory_incomplete")
                    raise MotionError("explore_trajectory_incomplete")

            if is_motion and callable(orig_env_step):
                used_env_step_hook = True
                def _rec_env_step(*s_args: Any, **s_kwargs: Any) -> bool:
                    _guard_before_step()
                    ok = orig_env_step(*s_args, **s_kwargs)
                    if ok:
                        _record_after_step()
                    return ok
                self.backend._env_step_action = _rec_env_step  # type: ignore[method-assign]
            elif is_motion:
                def _wrap_mock(fn: Any) -> Any:
                    def _wrapped(*m_args: Any, **m_kwargs: Any) -> Any:
                        _guard_before_step()
                        res = fn(*m_args, **m_kwargs)
                        _record_after_step()
                        return res
                    return _wrapped
                if callable(orig_move_tcp):
                    self.backend.move_tcp = _wrap_mock(orig_move_tcp)  # type: ignore[method-assign]
                if callable(orig_rot_tcp):
                    self.backend.rotate_tcp = _wrap_mock(orig_rot_tcp)  # type: ignore[method-assign]
                if callable(orig_ori_tcp):
                    self.backend.orient_tcp = _wrap_mock(orig_ori_tcp)  # type: ignore[method-assign]

            self.motion.last_feedback = {}
            self.motion.last_path_check = None
            preview_result: dict[str, Any] | None = None
            try:
                if op_name == "preview_motion":
                    preview_result = preview_motion_candidates(
                        self.backend,
                        self.reflex,
                        list(args),
                        keep_level=False,
                        episode_id=session.episode_id,
                        observation_id=int(observation_id),
                    )
                    result = {"note": "PREVIEWED", "_readOnly": True}
                    status = "COMPLETED"
                    note = "PREVIEWED"
                else:
                    result = self.motion.execute(
                        op_name,
                        list(args),
                        self.backend,
                        self.reflex,
                        exec_obs,
                        step_guard=self._mid_step_world_guard if is_motion else None,
                    )
                    status = "COMPLETED"
                    note = str(result.get("note", "COMPLETED"))
            except (MotionError, ValueError, RuntimeError, TypeError) as error:
                result = {}
                status = "FAILED"
                note = error.reason if isinstance(error, MotionError) else str(error)
                if self._is_world_locked():
                    self.explore.mark_recovery_required(self._world_lock_reason() or note)
            finally:
                if used_env_step_hook:
                    self.backend._env_step_action = orig_env_step  # type: ignore[method-assign]
                elif is_motion:
                    if callable(orig_move_tcp):
                        self.backend.move_tcp = orig_move_tcp  # type: ignore[method-assign]
                    if callable(orig_rot_tcp):
                        self.backend.rotate_tcp = orig_rot_tcp  # type: ignore[method-assign]
                    if callable(orig_ori_tcp):
                        self.backend.orient_tcp = orig_ori_tcp  # type: ignore[method-assign]

            if int(self.backend.clock.physics_steps) != prev_explore_steps:
                self.world_revision += 1
            self._sync_inactive_arms_hold_feedback()

            cur_pos = tuple(float(v) for v in self.backend.ee_pos_cm[:3])
            cur_yaw = float(self.backend.ee_rpy_deg[2])
            if is_motion:
                session.actions_executed += 1
                self.spatial_memory.observe_motion_segment(prev_pos, cur_pos, holding=False)

            new_obs = (
                session.current_obs
                if (op_name == "preview_motion" and session.current_obs is not None)
                else self._capture_with_size(EXPLORE_IMAGE_SIZE)
            )
            session.current_obs = new_obs
            session.current_obs_id = int(new_obs.get("observationId", 0))
            measurement = result.get("measurement")
            measurement_id: int | None = None
            if isinstance(measurement, dict):
                measurement_id = self.explore.register_measurement(measurement, observation_id)
                measurement = {**measurement, "measurementId": measurement_id}

            region = result.get("regionMeasurement")
            if region:
                region["captureMonoMs"] = obs["captureMonoMs"]
                region["actionId"] = int(action_id)
                unknown_frac = float(region.get("unknownFraction", 1.0))
                for surface in region["surfaces"]:
                    x, y, z = surface["posCm"]
                    cov = float(surface.get("coverage", 0.0))
                    rms = surface.get("planeResidualCm")
                    if cov >= 0.5 and unknown_frac <= 0.1 and (rms is None or float(rms) <= 0.25):
                        reg_conf = "high"
                    elif cov >= 0.25 and unknown_frac <= 0.25:
                        reg_conf = "medium"
                    else:
                        reg_conf = "low"
                    surface["measurementId"] = self.explore.register_measurement({
                        "camera": region["camera"],
                        "surfaceId": surface["id"],
                        "xCm": x,
                        "yCm": y,
                        "surfaceZCm": z,
                        "confidence": reg_conf,
                        "coverage": surface.get("coverage"),
                        "planeResidualCm": rms,
                        "zRangeCm": surface.get("zRangeCm"),
                    }, observation_id)

            actual_delta = [round(cur_pos[i] - prev_pos[i], 3) for i in range(3)]
            actual_yaw_delta = round(((cur_yaw - prev_yaw + 180.0) % 360.0) - 180.0, 2)
            self.explore.register_action_record(int(action_id), {
                "op": op_name,
                "args": list(args),
                "status": status,
                "note": note,
                "actualDeltaCm": actual_delta,
                "actualYawDeltaDeg": actual_yaw_delta,
                "tcpPosCm": [round(v, 2) for v in cur_pos],
                "observationId": int(new_obs.get("observationId", 0)),
            })

            ack: dict[str, Any] = {
                "type": "explore_action_ack",
                "sessionId": session.session_id,
                "episodeId": session.episode_id,
                "epoch": session.epoch,
                "actionId": int(action_id),
                "op": op_name,
                "status": status,
                "note": note,
                "state": self.explore.state,
                "actualDeltaCm": actual_delta,
                "actualYawDeltaDeg": actual_yaw_delta,
                "observationId": int(new_obs.get("observationId", 0)),
                "observation": new_obs,
                **({"motionFeedback": self.motion.last_feedback} if is_motion and getattr(self.backend,"observation_mode",None) != "vision" else {}),
                **({"pathCheck": self.motion.last_path_check} if is_motion and self.motion.last_path_check else {}),
                **({"regionMeasurement": region} if region else {}),
                **({"motionPreview": preview_result} if preview_result is not None else {}),
                **({"measurement": measurement, "measurementId": measurement_id} if measurement is not None else {}),
            }
            session.action_receipts[int(action_id)] = dict(ack)
            session.action_payloads[int(action_id)] = action_sig
            return ack

    def explore_end(
        self,
        session_id: str,
        request_id: str,
        reason: str = "evidence_collected",
    ) -> dict[str, Any]:
        with self._lock:
            if self._is_world_locked():
                return {
                    "type": "explore_result",
                    "requestId": str(request_id),
                    "sessionId": str(session_id),
                    "episodeId": self._episode_id,
                    "ok": False,
                    "state": self.explore.state,
                    "returnResult": "BLOCKED",
                    "reason": "reflex_locked",
                    "lockId": self._world_lock_id(),
                }
            prev_steps = int(self.backend.clock.physics_steps)
            result = self.explore.end_and_return(
                session_id=session_id,
                request_id=request_id,
                reason=reason,
                backend=self.backend,
                reflex=self.reflex,
                capture_normal_obs=lambda: self._capture_with_size(NORMAL_IMAGE_SIZE),
            )
            if int(self.backend.clock.physics_steps) != prev_steps:
                self.world_revision += 1
            return result

    def explore_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            return self.explore.submit_summary(payload)

    def preview_motion(
        self,
        episode_id: str,
        candidates: Any,
        keep_level: bool | None = None,
    ) -> dict[str, Any]:
        """Read-only multi-step kinematic preview (0 physics steps, zero state mutation)."""
        with self._lock:
            obs_id = (
                int(self.last_observation.get("observationId", 0))
                if isinstance(self.last_observation, dict)
                else 0
            )
            if episode_id and self._episode_id and str(episode_id) != self._episode_id:
                return {
                    "type": "preview_motion_result",
                    "ok": False,
                    "episodeId": str(self._episode_id),
                    "observationId": obs_id,
                    "physicsStep": int(self.backend.clock.physics_steps),
                    "collisionChecked": False,
                    "reason": "episode_mismatch",
                    "results": [],
                }
            effective_keep_level = self.reflex.keep_level if keep_level is None else bool(keep_level)
            try:
                return preview_motion_candidates(
                    self.backend,
                    self.reflex,
                    candidates,
                    keep_level=effective_keep_level,
                    episode_id=self._episode_id or str(episode_id),
                    observation_id=obs_id,
                )
            except (ValueError, RuntimeError, TypeError) as error:
                return {
                    "type": "preview_motion_result",
                    "ok": False,
                    "episodeId": str(self._episode_id or episode_id),
                    "observationId": obs_id,
                    "physicsStep": int(self.backend.clock.physics_steps),
                    "collisionChecked": False,
                    "reason": str(error),
                    "results": [],
                }

    def get_health(self) -> dict[str, Any]:
        return {
            "healthy": True,
            "episodeId": self._episode_id,
            "epoch": self.active_epoch,
            "goalId": self.active_goal_id,
            "locked": self._is_world_locked(),
            "lockId": self._world_lock_id(),
            "holdState": self.reflex.hold_state.value,
            "exploreState": self.explore.state,
            "exploreSessionId": self.explore.session_id,
            "degradedMode": self.reflex.degraded_mode,
            "reflexState": self.reflex.get_state(),
            "reflexMetrics": self.reflex.get_metrics(),
            "pendingActions": len(self._queued_actions),
            "activeAction": self._active_action_context is not None,
            "backend": self.backend_mode,
            "reflexMode": "control_step_baseline",
            **({"arms": list(getattr(self.backend, "arm_ids", ())), "activeArmId": self.active_arm_id, "worldRevision": self.world_revision} if getattr(self.backend, "is_dual_arm", False) else {}),
            "clock": self.backend.clock.snapshot(),
        }
