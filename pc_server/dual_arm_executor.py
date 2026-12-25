"""World-level dual-arm action executor (RUA_MANISKILL_DUAL_ARM.md §3-§5).

Enforces:
- Single shared SimulationClock and worldRevision; at most one env.step() per control step.
- Per-arm goal authority, deduplication (episodeId + armId + epoch + goalId + actionId),
  and independent hold maintenance while the peer arm moves.
- World-level hard lock on collision E-stop (cannot bypass lock by switching arms).
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from .backend.dual_arm import ArmControl, DualArmManiSkillBackend, DualArmMockBackend
from .reflex.engine import ReflexEngine


@dataclass
class ArmSlot:
    arm_id: str
    active_epoch: int = -1
    active_goal_seq: int = -1
    active_goal_id: str | None = None
    include_base_depth: bool = False
    reflex: ReflexEngine = field(default_factory=ReflexEngine)
    intent: dict[str, Any] = field(default_factory=lambda: {"state": "idle"})
    receipts: dict[tuple[int, str, int], dict[str, Any]] = field(default_factory=dict)
    payloads: dict[tuple[int, str, int], str] = field(default_factory=dict)


class DualArmWorldExecutor:
    """Coordinates two arms sharing one physics clock, world revision, and spatial anchor store."""

    def __init__(self, backend: DualArmMockBackend | DualArmManiSkillBackend) -> None:
        self.backend = backend
        self._lock = threading.RLock()
        self._episode_id: str = ""
        self.world_revision: int = 0
        self.world_locked: bool = False
        self.world_lock_id: str | None = None
        self.world_lock_reason: str | None = None
        self.arms: dict[str, ArmSlot] = {aid: ArmSlot(arm_id=aid) for aid in backend.arm_ids}

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def reset(self, episode_id: str | None = None, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            ep = str(episode_id) if episode_id else f"dual-ep-{uuid.uuid4().hex[:10]}"
            self._episode_id = ep
            self.world_revision = 0
            self.world_locked = False
            self.world_lock_id = None
            self.world_lock_reason = None
            for slot in self.arms.values():
                slot.active_epoch = -1
                slot.active_goal_seq = -1
                slot.active_goal_id = None
                slot.include_base_depth = False
                slot.reflex = ReflexEngine()
                slot.intent = {"state": "idle"}
                slot.receipts.clear()
                slot.payloads.clear()
            info = self.backend.reset(ep, seed=seed)
            return {**info, "snapshot": self.capture_world_snapshot()}

    def sync_goal(
        self,
        *,
        arm_id: str,
        request_id: str,
        episode_id: str,
        epoch: int,
        goal_seq: int,
        goal_id: str,
        constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if not arm_id or arm_id not in self.arms:
                return {"type": "goal_ack", "requestId": request_id, "armId": arm_id, "status": "FAILED", "note": "invalid_or_missing_arm_id"}
            if str(episode_id) != self._episode_id:
                return {"type": "goal_ack", "requestId": request_id, "armId": arm_id, "status": "STALE", "note": "episode_mismatch"}
            slot = self.arms[arm_id]
            if epoch < slot.active_epoch or (epoch == slot.active_epoch and goal_seq < slot.active_goal_seq):
                return {"type": "goal_ack", "requestId": request_id, "armId": arm_id, "status": "STALE", "note": "stale_goal_version"}
            if epoch == slot.active_epoch and goal_seq == slot.active_goal_seq and str(goal_id) != slot.active_goal_id:
                return {"type": "goal_ack", "requestId": request_id, "armId": arm_id, "status": "FAILED", "note": "goal_version_conflict"}
            applied = slot.reflex.apply_goal_constraints(constraints or {})
            slot.active_epoch = int(epoch)
            slot.active_goal_seq = int(goal_seq)
            slot.active_goal_id = str(goal_id)
            slot.include_base_depth = bool((constraints or {}).get("includeBaseDepth", False))
            return {
                "type": "goal_ack",
                "requestId": str(request_id),
                "episodeId": self._episode_id,
                "armId": arm_id,
                "epoch": slot.active_epoch,
                "goalSeq": slot.active_goal_seq,
                "goalId": slot.active_goal_id,
                "includeBaseDepth": slot.include_base_depth,
                "constraints": applied,
                "locked": self.world_locked or slot.reflex.locked,
            }

    def capture_world_snapshot(self, *, include_images: bool = False) -> dict[str, Any]:
        with self._lock:
            arms_data: dict[str, Any] = {}
            any_depth = False
            for aid, slot in self.arms.items():
                tel = self.backend.get_arm_telemetry(aid).to_dict()
                tel["epoch"] = slot.active_epoch
                tel["goalId"] = slot.active_goal_id
                tel["locked"] = self.world_locked or slot.reflex.locked
                tel["includeBaseDepth"] = slot.include_base_depth
                tel["intent"] = dict(slot.intent)
                if slot.include_base_depth:
                    any_depth = True
                if include_images:
                    tel["mosaicJpegB64"] = self.backend.render_arm_mosaic_b64(
                        aid, include_base_depth=slot.include_base_depth
                    )
                arms_data[aid] = tel
            objects_data = getattr(self.backend, "objects", {})
            snap: dict[str, Any] = {
                "episodeId": self._episode_id,
                "worldRevision": self.world_revision,
                "physicsStep": int(self.backend.clock.physics_steps),
                "controlStep": int(self.backend.clock.control_steps),
                "frame": "WORLD",
                "worldLocked": self.world_locked,
                "worldLockReason": self.world_lock_reason,
                "arms": arms_data,
                "objects": {k: dict(v) for k, v in objects_data.items()} if isinstance(objects_data, dict) else {},
            }
            if include_images:
                snap["brainTriViewJpegB64"] = self.backend.render_brain_triview_b64(include_base_depth=any_depth)
            return snap

    def submit_opcode(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            arm_id = str(payload.get("armId") or "")
            if not arm_id or arm_id not in self.arms:
                return {
                    "type": "action_receipt",
                    "episodeId": str(payload.get("episodeId", "")),
                    "armId": arm_id,
                    "id": payload.get("id"),
                    "status": "FAILED",
                    "note": "missing_or_invalid_arm_id",
                }
            slot = self.arms[arm_id]
            ep = str(payload.get("episodeId", ""))
            epoch = int(payload.get("epoch", -1))
            goal_id = str(payload.get("goalId", ""))
            action_id = int(payload.get("id", -1))
            op = str(payload.get("op", ""))
            args = list(payload.get("args") or [])

            if ep != self._episode_id:
                return {"type": "action_receipt", "episodeId": ep, "armId": arm_id, "id": action_id, "status": "STALE", "note": "episode_mismatch"}
            if self.world_locked or slot.reflex.locked:
                return {
                    "type": "action_receipt",
                    "episodeId": ep,
                    "armId": arm_id,
                    "epoch": epoch,
                    "goalId": goal_id,
                    "id": action_id,
                    "status": "FAILED",
                    "note": "world_reflex_locked",
                    "snapshot": self.capture_world_snapshot(),
                }
            if epoch != slot.active_epoch or goal_id != slot.active_goal_id:
                return {"type": "action_receipt", "episodeId": ep, "armId": arm_id, "epoch": epoch, "goalId": goal_id, "id": action_id, "status": "STALE", "note": "stale_goal_version"}

            key = (epoch, goal_id, action_id)
            sig = self._canonical({"ep": ep, "armId": arm_id, "epoch": epoch, "goalId": goal_id, "op": op, "args": args})
            if key in slot.receipts:
                if slot.payloads.get(key) == sig:
                    return dict(slot.receipts[key])
                return {"type": "action_receipt", "episodeId": ep, "armId": arm_id, "epoch": epoch, "goalId": goal_id, "id": action_id, "status": "FAILED", "note": "action_id_conflict"}

            # Build joint control for this arm while peer arm strictly holds position & grip
            peer_controls: dict[str, ArmControl] = {}
            for other_id, other_slot in self.arms.items():
                if other_id != arm_id:
                    peer_controls[other_id] = ArmControl(gripper="hold")
                    other_slot.intent = {"state": "holding_position", "actionId": None}

            slot.intent = {"state": op, "actionId": action_id}
            status = "COMPLETED"
            note = "COMPLETED"

            if op in {"move_delta", "move_ee"} and len(args) >= 3:
                req = (float(args[0]), float(args[1]), float(args[2]))
                steps = max(1, int(math.ceil(math.sqrt(req[0] ** 2 + req[1] ** 2 + req[2] ** 2) / 2.0)))
                per_step = (req[0] / steps, req[1] / steps, req[2] / steps)
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
                    tel = self.backend.get_arm_telemetry(arm_id)
                    if tel.contact_force_n >= slot.reflex.force_stop_n:
                        self.world_locked = True
                        self.world_lock_id = f"lock-{self.world_revision}"
                        self.world_lock_reason = "COLLISION_ESTOP"
                        slot.reflex.collision_estop(tel.contact_force_n)
                        status, note = "FAILED", "COLLISION_ESTOP"
                        break
            elif op == "descend" and len(args) >= 1:
                dz = float(args[0])
                if dz > 0:
                    dz = -dz
                steps = max(1, int(math.ceil(abs(dz) / 1.0)))
                per_step = (0.0, 0.0, dz / steps)
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
                    tel = self.backend.get_arm_telemetry(arm_id)
                    if tel.contact_force_n >= slot.reflex.touch_stop_n:
                        note = "CONTACT_STOP"
                        break
            elif op == "rotate" and len(args) >= 1:
                dyaw = float(args[0])
                steps = max(1, int(math.ceil(abs(dyaw) / 15.0)))
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_rpy_deg=(0.0, 0.0, dyaw / steps), gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
            elif op == "move_to" and len(args) >= 3:
                target_base = (float(args[0]), float(args[1]), float(args[2]))
                cur_base = self.backend.get_arm_telemetry(arm_id).tcp_base_cm
                d_base = (target_base[0] - cur_base[0], target_base[1] - cur_base[1], target_base[2] - cur_base[2])
                steps = max(1, int(math.ceil(math.sqrt(d_base[0] ** 2 + d_base[1] ** 2 + d_base[2] ** 2) / 2.0)))
                per_step = (d_base[0] / steps, d_base[1] / steps, d_base[2] / steps)
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
            elif op == "move_to_world" and len(args) >= 3:
                target_world = (float(args[0]), float(args[1]), float(args[2]))
                cur_world = self.backend.get_arm_telemetry(arm_id).tcp_world_cm
                d_world = (target_world[0] - cur_world[0], target_world[1] - cur_world[1], target_world[2] - cur_world[2])
                d_base = self.backend.arm_descriptors[arm_id].delta_world_to_base_cm(d_world)
                steps = max(1, int(math.ceil(math.sqrt(d_base[0] ** 2 + d_base[1] ** 2 + d_base[2] ** 2) / 2.0)))
                per_step = (d_base[0] / steps, d_base[1] / steps, d_base[2] / steps)
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
            elif op == "grip" and len(args) >= 1:
                mode = str(args[0]).lower()
                g_cmd = "close" if mode in {"hold", "close"} else "open"
                for _ in range(5):
                    controls = {**peer_controls, arm_id: ArmControl(gripper=g_cmd)}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
                if status == "COMPLETED":
                    note = "HOLDING" if (g_cmd == "close" and self.backend.get_arm_telemetry(arm_id).grasped) else ("OPEN" if g_cmd == "open" else "EMPTY")
            elif op == "orient" and len(args) >= 3:
                cur_rpy = self.backend.get_arm_telemetry(arm_id).tcp_rpy_deg
                dr = ((float(args[0]) - cur_rpy[0] + 180.0) % 360.0) - 180.0
                dp = ((float(args[1]) - cur_rpy[1] + 180.0) % 360.0) - 180.0
                dy = ((float(args[2]) - cur_rpy[2] + 180.0) % 360.0) - 180.0
                steps = max(1, int(math.ceil(max(abs(dr), abs(dp), abs(dy)) / 15.0)))
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_rpy_deg=(dr / steps, dp / steps, dy / steps), gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
            elif op == "measure_pixel" and len(args) >= 2:
                cam = str(args[0]) if isinstance(args[0], str) else "wrist"
                u = float(args[1] if isinstance(args[0], str) else args[0])
                v = float(args[2] if isinstance(args[0], str) else args[1])
                meas = self.backend.measure_pixel_world(arm_id, cam, u, v)
                note = "MEASURED" if meas is not None else "DEPTH_UNKNOWN"
            elif op == "align_pixel" and len(args) >= 2:
                cam = str(args[0]) if isinstance(args[0], str) else "wrist"
                u = float(args[1] if isinstance(args[0], str) else args[0])
                v = float(args[2] if isinstance(args[0], str) else args[1])
                meas = self.backend.measure_pixel_world(arm_id, cam, u, v)
                if meas is None:
                    status, note = "FAILED", "DEPTH_UNKNOWN"
                else:
                    cur_world = self.backend.get_arm_telemetry(arm_id).tcp_world_cm
                    d_world = (float(meas["xCm"]) - cur_world[0], float(meas["yCm"]) - cur_world[1], 0.0)
                    d_base = self.backend.arm_descriptors[arm_id].delta_world_to_base_cm(d_world)
                    dist = math.hypot(d_base[0], d_base[1])
                    cap = float(slot.reflex.max_step_cm)
                    if dist > cap > 0:
                        scale = cap / dist
                        d_base = (d_base[0] * scale, d_base[1] * scale, 0.0)
                    steps = max(1, int(math.ceil(math.hypot(d_base[0], d_base[1]) / 2.0)))
                    per_step = (d_base[0] / steps, d_base[1] / steps, 0.0)
                    for _ in range(steps):
                        controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                        if not self.backend.step_world(controls):
                            status, note = "FAILED", "budget_exhausted"
                            break
                        self.world_revision += 1
            elif op == "home":
                home_world = (-3.8, -12.3, 18.2) if arm_id == "left" else (3.8, 12.3, 18.2)
                cur_world = self.backend.get_arm_telemetry(arm_id).tcp_world_cm
                d_world = (home_world[0] - cur_world[0], home_world[1] - cur_world[1], home_world[2] - cur_world[2])
                d_base = self.backend.arm_descriptors[arm_id].delta_world_to_base_cm(d_world)
                steps = max(1, int(math.ceil(math.sqrt(d_base[0] ** 2 + d_base[1] ** 2 + d_base[2] ** 2) / 2.0)))
                per_step = (d_base[0] / steps, d_base[1] / steps, d_base[2] / steps)
                for _ in range(steps):
                    controls = {**peer_controls, arm_id: ArmControl(delta_pos_cm=per_step, gripper="hold")}
                    if not self.backend.step_world(controls):
                        status, note = "FAILED", "budget_exhausted"
                        break
                    self.world_revision += 1
            else:
                status, note = "FAILED", "unsupported_op"

            slot.intent = {"state": "holding_position" if self.backend.get_arm_telemetry(arm_id).grasped else "idle", "actionId": action_id}
            receipt = {
                "type": "action_receipt",
                "episodeId": ep,
                "armId": arm_id,
                "epoch": epoch,
                "goalId": goal_id,
                "id": action_id,
                "op": op,
                "status": status,
                "note": note,
                "worldRevision": self.world_revision,
                "physicsStep": int(self.backend.clock.physics_steps),
                "snapshot": self.capture_world_snapshot(include_images=bool(payload.get("includeImages", False))),
            }
            slot.receipts[key] = dict(receipt)
            slot.payloads[key] = sig
            return receipt

    def evaluate(self) -> dict[str, Any]:
        with self._lock:
            return self.backend.evaluate()
