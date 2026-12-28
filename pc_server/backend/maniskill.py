"""ManiSkill3 simulation backend adapter.

ManiSkill imports are deferred until a real backend is constructed on the
Windows simulation host. Re-exports CameraCalibration, SimBackend, MockSimBackend,
and depth_pixel_to_cm for backwards compatibility.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from ..config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from ..config.motion import (
    GRIP_CONTROL_BUDGET,
    GRIP_SETTLE_CM,
    GRIP_STABLE_SAMPLES,
    PD_ACTION_POS_SCALE_CM,
    PD_ACTION_ROT_SCALE_RAD,
    PD_GENTLE_TOUCH_GAIN,
    PD_LOW_DESCENT_GAIN,
    PD_LOW_DESCENT_Z_CM,
    PD_POS_GAIN,
    PD_ROT_GAIN,
)
from ..config.perception import (
    CLOSED_GRIPPER_WIDTH_CM,
    GRASP_MAX_WIDTH_CM,
    GRASP_MIN_FINGER_FORCE_N,
    GRASP_MIN_WIDTH_CM,
    GRIP_MAX_OPEN_CM,
    GRIP_SIGNAL_FLOOR_N,
    MAX_CACHED_OBSERVATIONS,
    MIN_VALID_DEPTH_CM,
    OPPOSING_SQUEEZE_COS_MAX,
)
from ..config.safety import HOLD_ASSEMBLY_TARE_MAX_N
from ..reflex.contact import estimate_contact
from ..reflex.engine import HOLD_PROFILE_BOUNDS
from ..reflex.joint_guard import margins_deg
from .arm_frame import ArmDescriptor
from .calibration import CameraCalibration, Matrix4, _mat_vec, depth_pixel_to_cm
from .clock import SimulationClock
from .mock import MockSimBackend, SimBackend


class ManiSkillBackend:
    """Thin adapter for a ManiSkill3 environment installed on the PC host."""

    backend_name: str = "maniskill"
    is_dual_arm: bool = False
    active_arm_id: str = "arm"
    env_step_count: int = 0

    def __init__(self, task: str = "PickCube-v1", observation_mode: str = "sensors", **env_options: Any) -> None:
        try:
            import gymnasium as gym
            import mani_skill  # noqa: F401
        except ImportError as error:
            raise RuntimeError("ManiSkillBackend requires gymnasium and mani_skill in the PC environment") from error
        self.task = task
        self._env_options = dict(env_options)
        self._env_options.setdefault("sensor_configs", {"width": EXPLORE_IMAGE_SIZE, "height": EXPLORE_IMAGE_SIZE})
        self._env_options.setdefault("max_episode_steps", 200)
        self._gym = gym
        self.env = gym.make(task, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **self._env_options)
        self.clock = self._make_clock_from_env(self.env)
        self.observation_mode = observation_mode
        self._episode_id = ""
        self._observations: dict[int, dict[str, Any]] = {}
        self._next_observation_id = 0
        self._last_obs: Any = None
        self._last_info: Any = None
        self.ee_pos_cm = (0.0, 0.0, 15.0)
        self.ee_rpy_deg = (180.0, 0.0, 0.0)
        self.ee_vel_cm_s = (0.0, 0.0, 0.0)
        self.grip_width_cm = 8.0
        self.contact_force_n: float | None = None
        self.contact_force_vector_n: tuple[float, float, float] | None = None
        self.left_finger_contact_force_n: float | None = None
        self.right_finger_contact_force_n: float | None = None
        self.min_joint_margin_deg: float | None = None
        self.grasped = False
        self.z_table_cm = 0.0
        self._has_reset = False
        self.force_calibration_verified = False
        self._hold_finger_residual_local_n: tuple[float, float, float] | None = None
        self._last_opposing_squeeze = False
        self.hold_force_cap_n = 14.0
        self.commanded_squeeze_target_n = 0.0
        self.width_contraction_rate_cm_s = 0.0
        self.is_dual_arm = False
        self.arm_descriptors: dict[str, ArmDescriptor] = {}
        self._single_arm_descriptor: ArmDescriptor | None = None
        self.active_arm_id: str = "arm"
        self._arm_grip_hold: dict[str, float] = {}
        self._arm_gripper_setpoint: dict[str, float] = {}
        self._arm_grasped: dict[str, bool] = {}
        self._arm_ee_vel: dict[str, tuple[float, float, float]] = {}
        self._arm_home_rpy_deg: dict[str, tuple[float, float, float]] = {}
        self._arm_home_pos_cm: dict[str, tuple[float, float, float]] = {}
        self.home_pos_cm: tuple[float, float, float] | None = None
        self.env_step_count = 0
        self._init_arm_descriptors()
        if observation_mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")

    def _init_arm_descriptors(self) -> None:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        agent = getattr(unwrapped, "agent", None)
        agents_dict = getattr(agent, "agents_dict", None)
        if isinstance(agents_dict, dict) and len(agents_dict) >= 2:
            entries: list[tuple[float, str, tuple[float, float, float], tuple[float, float, float, float]]] = []
            for uid, ag in agents_dict.items():
                bp = self._unbatch(getattr(getattr(ag.robot, "pose", None), "p", (0.0, 0.0, 0.0)))
                bq = self._unbatch(getattr(getattr(ag.robot, "pose", None), "q", (1.0, 0.0, 0.0, 0.0)))
                base_cm = (float(bp[0]) * 100.0, float(bp[1]) * 100.0, float(bp[2]) * 100.0)
                quat = (float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3]))
                entries.append((base_cm[1], str(uid), base_cm, quat))
            entries.sort(key=lambda item: item[0])
            uids = [entry[1] for entry in entries[:2]]
            if len(uids) < 2 or any(not u for u in uids) or len(set(uids)) != len(uids):
                raise ValueError(f"invalid_dual_arm_descriptors:{uids}")
            self.is_dual_arm = True
            self._single_arm_descriptor = None
            self.arm_descriptors = {}
            for arm_id, (_, uid, base_cm, quat) in zip(("left", "right"), entries):
                self.arm_descriptors[arm_id] = ArmDescriptor(
                    arm_id=arm_id,
                    agent_uid=uid,
                    wrist_camera_uid=f"{uid}-hand_camera",
                    base_pos_cm=base_cm,
                    base_quat_wxyz=quat,
                )
            self.active_arm_id = "left"
            self._arm_grip_hold = {aid: 1.0 for aid in self.arm_descriptors}
            self._arm_grasped = {aid: False for aid in self.arm_descriptors}
            self._arm_ee_vel = {aid: (0.0, 0.0, 0.0) for aid in self.arm_descriptors}
            self._arm_backend_state: dict[str, dict[str, Any]] = {
                aid: {
                    "hold_force_cap_n": float(getattr(self, "hold_force_cap_n", 14.0)),
                    "commanded_squeeze_target_n": 0.0,
                    "_hold_finger_residual_local_n": None,
                    "_last_opposing_squeeze": False,
                    "left_finger_contact_force_n": None,
                    "right_finger_contact_force_n": None,
                    "contact_force_n": None,
                    "contact_force_vector_n": None,
                }
                for aid in self.arm_descriptors
            }
        else:
            self.is_dual_arm = False
            self.arm_descriptors = {}
            self._single_arm_descriptor = None
            robot = getattr(agent, "robot", None)
            pose = getattr(robot, "pose", None)
            p = getattr(pose, "p", None)
            q = getattr(pose, "q", None)
            if p is not None and q is not None:
                bp = self._unbatch(p)
                bq = self._unbatch(q)
                if isinstance(bp, (list, tuple)) and len(bp) >= 3 and isinstance(bq, (list, tuple)) and len(bq) >= 4:
                    try:
                        base_cm = (float(bp[0]) * 100.0, float(bp[1]) * 100.0, float(bp[2]) * 100.0)
                        quat = (float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3]))
                        if all(math.isfinite(v) for v in (*base_cm, *quat)):
                            self._single_arm_descriptor = ArmDescriptor(
                                arm_id="arm",
                                agent_uid="arm",
                                wrist_camera_uid="hand_camera",
                                base_pos_cm=base_cm,
                                base_quat_wxyz=quat,
                            )
                    except (TypeError, ValueError, OverflowError):
                        self._single_arm_descriptor = None
            self.active_arm_id = "arm"
            self._arm_grip_hold = {}
            self._arm_grasped = {}
            self._arm_ee_vel = {}
            self._arm_backend_state = {}

    def _active_arm_descriptor(self) -> ArmDescriptor | None:
        if self.is_dual_arm:
            return self.arm_descriptors.get(self.active_arm_id)
        return getattr(self, "_single_arm_descriptor", None)

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self.arm_descriptors.keys()) if self.is_dual_arm else ("arm",)

    def get_arm_workspace_bounds(
        self, arm_id: str | None = None
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
        """Compute base-centered workspace geofence (cm) from the arm's actual base pose."""
        aid = arm_id or self.active_arm_id
        base_cm: tuple[float, float, float] | None = None
        if self.is_dual_arm and aid in self.arm_descriptors:
            base_cm = self.arm_descriptors[aid].base_pos_cm
        else:
            unwrapped = getattr(self.env, "unwrapped", self.env)
            agent = getattr(unwrapped, "agent", None)
            robot = getattr(agent, "robot", None)
            pose = getattr(robot, "pose", None)
            p = getattr(pose, "p", None)
            if p is not None:
                bp = self._unbatch(p)
                if isinstance(bp, (list, tuple)) and len(bp) >= 3:
                    vals = tuple(float(v) * 100.0 for v in bp[:3])
                    if all(math.isfinite(v) for v in vals):
                        base_cm = vals
        if base_cm is None:
            return None
        bx, by, bz = base_cm
        # Panda physical reach is ~85 cm in XY and ~95 cm in Z from the robot base.
        reach_xy = 90.0
        max_z = max(60.0, bz + 95.0)
        return ((bx - reach_xy, bx + reach_xy), (by - reach_xy, by + reach_xy), (0.5, max_z))

    def _active_agent(self) -> Any:
        unwrapped = getattr(self.env, "unwrapped", self.env)
        agent = getattr(unwrapped, "agent", None)
        if self.is_dual_arm and self.active_arm_id in self.arm_descriptors:
            agents_dict = getattr(agent, "agents_dict", None)
            if isinstance(agents_dict, dict):
                return agents_dict.get(self.arm_descriptors[self.active_arm_id].agent_uid)
        return agent

    def select_active_arm(self, arm_id: str) -> None:
        if not self.is_dual_arm:
            return
        if arm_id not in self.arm_descriptors:
            raise ValueError(f"unknown_arm_id:{arm_id}")
        arm_state_store = getattr(self, "_arm_backend_state", None)
        if not isinstance(arm_state_store, dict):
            arm_state_store = {}
            self._arm_backend_state = arm_state_store
        if self.active_arm_id in self.arm_descriptors:
            self._arm_grasped[self.active_arm_id] = bool(self.grasped)
            self._arm_ee_vel[self.active_arm_id] = self.ee_vel_cm_s
            arm_state_store[self.active_arm_id] = {
                "hold_force_cap_n": float(getattr(self, "hold_force_cap_n", 14.0)),
                "commanded_squeeze_target_n": float(getattr(self, "commanded_squeeze_target_n", 0.0)),
                "_hold_finger_residual_local_n": getattr(self, "_hold_finger_residual_local_n", None),
                "_last_opposing_squeeze": bool(getattr(self, "_last_opposing_squeeze", False)),
                "left_finger_contact_force_n": getattr(self, "left_finger_contact_force_n", None),
                "right_finger_contact_force_n": getattr(self, "right_finger_contact_force_n", None),
                "contact_force_n": getattr(self, "contact_force_n", None),
                "contact_force_vector_n": getattr(self, "contact_force_vector_n", None),
            }
        self.active_arm_id = arm_id
        self.grasped = bool(self._arm_grasped.get(arm_id, False))
        self.ee_vel_cm_s = self._arm_ee_vel.get(arm_id, (0.0, 0.0, 0.0))
        restored = arm_state_store.get(arm_id)
        if isinstance(restored, dict):
            self.hold_force_cap_n = float(restored.get("hold_force_cap_n", 14.0))
            self.commanded_squeeze_target_n = float(restored.get("commanded_squeeze_target_n", 0.0))
            self._hold_finger_residual_local_n = restored.get("_hold_finger_residual_local_n")
            self._last_opposing_squeeze = bool(restored.get("_last_opposing_squeeze", False))
            self.left_finger_contact_force_n = restored.get("left_finger_contact_force_n")
            self.right_finger_contact_force_n = restored.get("right_finger_contact_force_n")
            self.contact_force_n = restored.get("contact_force_n")
            self.contact_force_vector_n = restored.get("contact_force_vector_n")
        if arm_id in self._arm_home_rpy_deg:
            self.home_rpy_deg = self._arm_home_rpy_deg[arm_id]
        if arm_id in getattr(self, "_arm_home_pos_cm", {}):
            self.home_pos_cm = self._arm_home_pos_cm[arm_id]
        self._refresh_robot_state()

    def _read_agent_live_telemetry(self, arm_id: str, agent: Any) -> dict[str, Any]:
        """Read live pose, gripper width, finger forces, and grasp state for any ManiSkill agent."""
        desc = self.arm_descriptors.get(arm_id)
        tcp = getattr(agent, "tcp", None)
        pose = getattr(tcp, "pose", None)
        position = self._unbatch(getattr(pose, "p", None))
        quaternion = self._unbatch(getattr(pose, "q", None))
        tcp_world: tuple[float, float, float] | None = None
        if isinstance(position, (tuple, list)) and len(position) >= 3:
            try:
                cand = tuple(float(v) * 100.0 for v in position[:3])
                if all(math.isfinite(v) for v in cand):
                    tcp_world = cand
            except (TypeError, ValueError, OverflowError):
                tcp_world = None
        tcp_rpy: tuple[float, float, float] | None = None
        if isinstance(quaternion, (tuple, list)) and len(quaternion) >= 4:
            try:
                cand_rpy = self._quaternion_to_rpy(list(quaternion))
                if all(math.isfinite(v) for v in cand_rpy):
                    tcp_rpy = cand_rpy
            except (TypeError, ValueError, OverflowError):
                tcp_rpy = None
        tcp_base: tuple[float, float, float] | None = (
            desc.point_world_to_base_cm(tcp_world)
            if (tcp_world is not None and desc is not None)
            else tcp_world
        )
        grip_width: float | None = None
        min_joint_margin: float | None = None
        robot = getattr(agent, "robot", None)
        get_qpos = getattr(robot, "get_qpos", None)
        if callable(get_qpos):
            qpos = self._unbatch(get_qpos())
            if isinstance(qpos, (tuple, list)) and len(qpos) >= 2:
                try:
                    gw = abs(float(qpos[-1]) + float(qpos[-2])) * 100.0
                    if math.isfinite(gw):
                        grip_width = gw
                except (TypeError, ValueError, OverflowError):
                    grip_width = None
                get_qlimits = getattr(robot, "get_qlimits", None)
                if callable(get_qlimits):
                    limits = self._unbatch(get_qlimits())
                    count = len(qpos) - 2
                    if count and isinstance(limits, list) and len(limits) >= count:
                        try:
                            jm = margins_deg(qpos[:count], limits[:count])
                            min_joint_margin = min(map(min, jm))
                        except (TypeError, ValueError):
                            min_joint_margin = None
        left_f: float | None = None
        right_f: float | None = None
        opposing_squeeze = False
        contact_force_n: float | None = None
        contact_force_vec: tuple[float, float, float] | None = None
        robot_links = getattr(robot, "links_map", None)
        get_link_forces = getattr(robot, "get_net_contact_forces", None)
        if callable(get_link_forces) and isinstance(robot_links, dict) and robot_links:
            link_names = list(robot_links)
            try:
                raw_forces = self._plain(get_link_forces(link_names))
                while isinstance(raw_forces, list) and len(raw_forces) == 1 and isinstance(raw_forces[0], list):
                    raw_forces = raw_forces[0]
                left_vec: tuple[float, float, float] | None = None
                right_vec: tuple[float, float, float] | None = None
                max_arm_mag = 0.0
                max_arm_vec: tuple[float, float, float] = (0.0, 0.0, 0.0)
                if isinstance(raw_forces, list):
                    for idx, entry in enumerate(raw_forces[:len(link_names)]):
                        while isinstance(entry, list) and len(entry) == 1 and isinstance(entry[0], list):
                            entry = entry[0]
                        if not isinstance(entry, list) or len(entry) < 3:
                            continue
                        vec = (float(entry[0]), float(entry[1]), float(entry[2]))
                        mag = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
                        lname = str(link_names[idx]).lower()
                        if "finger" in lname and "left" in lname:
                            left_f = mag
                            left_vec = vec
                        elif "finger" in lname and "right" in lname:
                            right_f = mag
                            right_vec = vec
                        elif "finger" not in lname and "hand" not in lname:
                            if mag >= max_arm_mag:
                                max_arm_mag = mag
                                max_arm_vec = vec
                contact_force_n = max_arm_mag
                contact_force_vec = max_arm_vec
                if (
                    left_vec is not None
                    and right_vec is not None
                    and left_f is not None
                    and right_f is not None
                    and left_f >= GRASP_MIN_FINGER_FORCE_N
                    and right_f >= GRASP_MIN_FINGER_FORCE_N
                ):
                    dot = sum(left_vec[i] * right_vec[i] for i in range(3))
                    denom = left_f * right_f
                    opposing_squeeze = (dot / denom) <= OPPOSING_SQUEEZE_COS_MAX if denom > 1e-9 else False
            except Exception:
                left_f = None
                right_f = None
        grasped_live = bool(
            grip_width is not None
            and math.isfinite(grip_width)
            and GRASP_MIN_WIDTH_CM <= grip_width <= GRASP_MAX_WIDTH_CM
            and left_f is not None
            and right_f is not None
            and left_f >= GRASP_MIN_FINGER_FORCE_N
            and right_f >= GRASP_MIN_FINGER_FORCE_N
            and opposing_squeeze
        )
        return {
            "armId": arm_id,
            "agentUid": desc.agent_uid if desc is not None else arm_id,
            "tcpWorldCm": tcp_world,
            "tcpBaseCm": tcp_base,
            "tcpRpyDeg": tcp_rpy,
            "gripWidthCm": grip_width,
            "grasped": grasped_live,
            "contactForceN": contact_force_n,
            "contactForceVectorN": contact_force_vec,
            "leftFingerForceN": left_f,
            "rightFingerForceN": right_f,
            "minJointMarginDeg": min_joint_margin,
            "sensorValid": bool(tcp_world is not None and grip_width is not None),
        }

    def get_arm_live_state(self, arm_id: str) -> dict[str, Any]:
        """Return live physical telemetry for the requested arm (active or inactive)."""
        if not self.is_dual_arm:
            return {
                "armId": self.active_arm_id,
                "agentUid": self.active_arm_id,
                "tcpWorldCm": tuple(float(v) for v in self.ee_pos_cm),
                "tcpBaseCm": tuple(float(v) for v in self.ee_pos_cm),
                "tcpRpyDeg": tuple(float(v) for v in self.ee_rpy_deg),
                "gripWidthCm": float(self.grip_width_cm) if math.isfinite(self.grip_width_cm) else None,
                "grasped": bool(self.grasped),
                "contactForceN": self.contact_force_n,
                "contactForceVectorN": self.contact_force_vector_n,
                "leftFingerForceN": self.left_finger_contact_force_n,
                "rightFingerForceN": self.right_finger_contact_force_n,
                "minJointMarginDeg": self.min_joint_margin_deg,
                "sensorValid": True,
            }
        if arm_id == self.active_arm_id:
            desc = self.arm_descriptors.get(arm_id)
            tcp_world = tuple(float(v) for v in self.ee_pos_cm)
            return {
                "armId": arm_id,
                "agentUid": desc.agent_uid if desc is not None else arm_id,
                "tcpWorldCm": tcp_world,
                "tcpBaseCm": desc.point_world_to_base_cm(tcp_world) if desc is not None else tcp_world,
                "tcpRpyDeg": tuple(float(v) for v in self.ee_rpy_deg),
                "gripWidthCm": float(self.grip_width_cm) if math.isfinite(self.grip_width_cm) else None,
                "grasped": bool(self.grasped),
                "contactForceN": self.contact_force_n,
                "contactForceVectorN": self.contact_force_vector_n,
                "leftFingerForceN": self.left_finger_contact_force_n,
                "rightFingerForceN": self.right_finger_contact_force_n,
                "minJointMarginDeg": self.min_joint_margin_deg,
                "sensorValid": all(math.isfinite(v) for v in tcp_world) and math.isfinite(self.grip_width_cm),
            }
        unwrapped = getattr(self.env, "unwrapped", self.env)
        agents_dict = getattr(getattr(unwrapped, "agent", None), "agents_dict", None)
        desc = self.arm_descriptors.get(arm_id)
        if isinstance(agents_dict, dict) and desc is not None and desc.agent_uid in agents_dict:
            live = self._read_agent_live_telemetry(arm_id, agents_dict[desc.agent_uid])
            self._arm_grasped[arm_id] = bool(live["grasped"])
            return live
        return {
            "armId": arm_id,
            "agentUid": desc.agent_uid if desc is not None else arm_id,
            "tcpWorldCm": None,
            "tcpBaseCm": None,
            "tcpRpyDeg": None,
            "gripWidthCm": None,
            "grasped": False,
            "contactForceN": None,
            "contactForceVectorN": None,
            "leftFingerForceN": None,
            "rightFingerForceN": None,
            "minJointMarginDeg": None,
            "sensorValid": False,
        }

    def get_arms_summary(self) -> dict[str, dict[str, Any]]:
        if not self.is_dual_arm:
            return {}
        summary: dict[str, dict[str, Any]] = {}
        for aid in self.arm_descriptors:
            live = self.get_arm_live_state(aid)
            tcp_w = live["tcpWorldCm"]
            tcp_b = live["tcpBaseCm"]
            tcp_r = live["tcpRpyDeg"]
            gw = live["gripWidthCm"]
            cf = live["contactForceN"]
            jm = live["minJointMarginDeg"]
            summary[aid] = {
                "armId": aid,
                "agentUid": live["agentUid"],
                "tcpWorldCm": [round(float(v), 2) for v in tcp_w] if tcp_w is not None else None,
                "tcpBaseCm": [round(float(v), 2) for v in tcp_b] if tcp_b is not None else None,
                "tcpRpyDeg": [round(float(v), 2) for v in tcp_r] if tcp_r is not None else None,
                "gripWidthCm": round(float(gw), 2) if gw is not None else None,
                "grasped": bool(live["grasped"]),
                "contactForceN": round(float(cf), 3) if cf is not None and math.isfinite(float(cf)) else None,
                "minJointMarginDeg": round(float(jm), 2) if jm is not None and math.isfinite(float(jm)) else None,
                "sensorValid": bool(live["sensorValid"]),
            }
        return summary

    @staticmethod
    def _make_clock_from_env(env: Any) -> SimulationClock:
        unwrapped = getattr(env, "unwrapped", env)
        control_hz = getattr(unwrapped, "control_freq", None)
        physics_hz = getattr(unwrapped, "sim_freq", None)
        max_steps = getattr(env, "_max_episode_steps", None)
        if max_steps is None:
            spec = getattr(env, "spec", None)
            max_steps = getattr(spec, "max_episode_steps", None)
        resolved_control_hz = float(control_hz) if isinstance(control_hz, (int, float)) and control_hz > 0 else 20.0
        resolved_physics_hz = float(physics_hz) if isinstance(physics_hz, (int, float)) and physics_hz > 0 else 100.0
        substeps = max(1, int(round(resolved_physics_hz / resolved_control_hz)))
        return SimulationClock(
            control_hz=resolved_control_hz,
            physics_hz=resolved_physics_hz,
            substeps_per_control=substeps,
            max_control_steps=int(max_steps) if isinstance(max_steps, (int, float)) and max_steps > 0 else 50,
        )

    @staticmethod
    def _compute_depth_grid_and_relief(
        depth_list: Any,
        depth_dtype: str = "",
    ) -> tuple[list[float | None], float | None, float | None]:
        if not isinstance(depth_list, list) or not depth_list or not isinstance(depth_list[0], list):
            return [None] * 9, None, None
        height = len(depth_list)
        width = len(depth_list[0])
        if height <= 0 or width <= 0:
            return [None] * 9, None, None
        grid: list[float | None] = []
        for tile_row in range(3):
            r0 = (tile_row * height) // 3
            r1 = max(r0 + 1, ((tile_row + 1) * height) // 3)
            for tile_col in range(3):
                c0 = (tile_col * width) // 3
                c1 = max(c0 + 1, ((tile_col + 1) * width) // 3)
                samples: list[float] = []
                for row in range(r0, min(r1, height)):
                    row_values = depth_list[row]
                    if not isinstance(row_values, list):
                        continue
                    for col in range(c0, min(c1, len(row_values))):
                        pixel = row_values[col]
                        if isinstance(pixel, list):
                            pixel = pixel[0] if pixel else None
                        if pixel is None:
                            continue
                        cm = depth_pixel_to_cm(pixel, depth_dtype)
                        if cm is not None and cm > 0.0:
                            samples.append(cm)
                grid.append(round(float(statistics.median(samples)), 3) if samples else None)
        center = grid[4]
        outer_valid = [grid[i] for i in (0, 1, 2, 3, 5, 6, 7, 8) if grid[i] is not None]
        relief = round(float(statistics.median(outer_valid)) - center, 3) if center is not None and outer_valid else None
        return grid, center, relief

    def set_task(self, task: str) -> None:
        task = str(task)
        if task == self.task:
            return
        self.env.close()
        self.task = task
        self.env = self._gym.make(task, obs_mode="rgbd", control_mode="pd_ee_delta_pose", **self._env_options)
        self._has_reset = False
        self._init_arm_descriptors()

    def set_observation_mode(self, mode: str) -> None:
        if mode not in {"vision", "sensors", "oracle"}:
            raise ValueError("observation_mode must be vision, sensors, or oracle")
        self.observation_mode = mode

    def set_force_calibration_verified(self, verified: bool) -> None:
        self.force_calibration_verified = bool(verified)

    def set_hold_force_cap_n(self, maximum_force_n: float) -> None:
        self.hold_force_cap_n = max(0.0, float(maximum_force_n))

    def set_squeeze_target_n(self, target_force_n: float) -> None:
        self.commanded_squeeze_target_n = min(self.hold_force_cap_n, max(0.0, float(target_force_n)))

    def get_finger_contact_forces(self) -> tuple[float | None, float | None]:
        return self.left_finger_contact_force_n, self.right_finger_contact_force_n

    def apply_seating_micro_shift(self, shift_cm: float) -> bool:
        if self.clock.sealed:
            return False
        moved = self._step_action((float(shift_cm), 0.0, 0.0), -1.0)
        self._refresh_robot_state()
        return moved

    @staticmethod
    def _plain(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: ManiSkillBackend._plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [ManiSkillBackend._plain(item) for item in value]
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            try:
                value = value.numpy()
            except (TypeError, RuntimeError):
                pass
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    @classmethod
    def _unbatch(cls, value: Any) -> Any:
        value = cls._plain(value)
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
            return value[0]
        return value

    @classmethod
    def _nested(cls, value: Any, *keys: str) -> Any:
        for key in keys:
            if not isinstance(value, dict):
                return None
            value = value.get(key)
        return value

    @staticmethod
    def _quaternion_to_rpy(quaternion: list[float]) -> tuple[float, float, float]:
        if len(quaternion) < 4:
            return (0.0, 0.0, 0.0)
        w, x, y, z = (float(value) for value in quaternion[:4])
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sin_pitch)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return tuple(math.degrees(value) for value in (roll, pitch, yaw))

    @classmethod
    def _matrix4_from_extrinsic(cls, value: Any) -> Matrix4 | None:
        matrix = cls._unbatch(value)
        if not isinstance(matrix, list) or len(matrix) < 3 or any(not isinstance(row, list) or len(row) < 4 for row in matrix[:3]):
            return None
        rotation = [[float(matrix[row][column]) for column in range(3)] for row in range(3)]
        translation = [float(matrix[row][3]) for row in range(3)]
        inverse_rotation = [[rotation[column][row] for column in range(3)] for row in range(3)]
        inverse_translation = [-sum(inverse_rotation[row][column] * translation[column] for column in range(3)) * 100.0 for row in range(3)]
        return tuple(
            tuple(inverse_rotation[row][column] for column in range(3)) + (inverse_translation[row],)
            for row in range(3)
        ) + ((0.0, 0.0, 0.0, 1.0),)

    def _refresh_robot_state(self) -> None:
        self.contact_force_n = None
        self.contact_force_vector_n = None
        self.left_finger_contact_force_n = None
        self.right_finger_contact_force_n = None
        unwrapped_env = getattr(self.env, "unwrapped", self.env)
        agent = self._active_agent()
        tcp = getattr(agent, "tcp", None)
        pose = getattr(tcp, "pose", None)
        position = self._unbatch(getattr(pose, "p", (0.0, 0.0, 0.15)))
        quaternion = self._unbatch(getattr(pose, "q", (1.0, 0.0, 0.0, 0.0)))
        if isinstance(position, (tuple, list)) and len(position) >= 3:
            try:
                self.ee_pos_cm = tuple(float(value) * 100.0 for value in position[:3])
            except (TypeError, ValueError, OverflowError):
                pass
        if isinstance(quaternion, (tuple, list)) and len(quaternion) >= 4:
            try:
                self.ee_rpy_deg = self._quaternion_to_rpy(list(quaternion))
            except (TypeError, ValueError, OverflowError):
                pass
        self.joint_margins_deg = None
        self.min_joint_margin_deg = None
        robot = getattr(agent, "robot", None)
        get_qpos = getattr(robot, "get_qpos", None)
        if callable(get_qpos):
            qpos = self._unbatch(get_qpos())
            if isinstance(qpos, (tuple, list)) and len(qpos) >= 2:
                try:
                    self.grip_width_cm = abs(float(qpos[-1]) + float(qpos[-2])) * 100.0
                except (TypeError, ValueError, OverflowError):
                    pass
                get_qlimits = getattr(robot, "get_qlimits", None)
                if callable(get_qlimits):
                    limits = self._unbatch(get_qlimits())
                    # Panda qpos ends in two prismatic finger joints, excluded from angular margins.
                    count = len(qpos) - 2
                    if count and isinstance(limits, list) and len(limits) >= count:
                        self.arm_limits = limits[:count]
                        self.joint_margins_deg = margins_deg(qpos[:count], self.arm_limits)
                        self.min_joint_margin_deg = min(map(min, self.joint_margins_deg))
        extra = (self._last_obs or {}).get("extra", {}) if isinstance(self._last_obs, dict) else {}
        force = extra.get("contact_force_n") if isinstance(extra, dict) else None
        robot_links = getattr(robot, "links_map", None)
        get_link_forces = getattr(robot, "get_net_contact_forces", None)
        force_vector = extra.get("contact_force_vector_n") if isinstance(extra, dict) else None
        if callable(get_link_forces) and isinstance(robot_links, dict):
            link_names = list(robot_links)
            if link_names:
                try:
                    raw_forces = self._plain(get_link_forces(link_names))
                    while isinstance(raw_forces, list) and len(raw_forces) == 1 and isinstance(raw_forces[0], list):
                        raw_forces = raw_forces[0]
                    force_vectors: list[tuple[float, float, float]] = []
                    arm_force_vectors: list[tuple[float, float, float]] = []
                    left_finger_vec: tuple[float, float, float] | None = None
                    right_finger_vec: tuple[float, float, float] | None = None
                    hand_palm_vec: tuple[float, float, float] = (0.0, 0.0, 0.0)
                    if isinstance(raw_forces, list):
                        for index, force_entry in enumerate(raw_forces[:len(link_names)]):
                            while (
                                isinstance(force_entry, list)
                                and len(force_entry) == 1
                                and isinstance(force_entry[0], list)
                            ):
                                force_entry = force_entry[0]
                            if not isinstance(force_entry, list) or len(force_entry) < 3:
                                continue
                            try:
                                vector = tuple(float(value) for value in force_entry[:3])
                            except (TypeError, ValueError):
                                continue
                            force_vectors.append(vector)
                            magnitude = math.sqrt(sum(value * value for value in vector))
                            link_name = str(link_names[index]).lower()
                            if "finger" in link_name and "left" in link_name:
                                self.left_finger_contact_force_n = magnitude
                                left_finger_vec = vector
                            elif "finger" in link_name and "right" in link_name:
                                self.right_finger_contact_force_n = magnitude
                                right_finger_vec = vector
                            elif "hand" in link_name:
                                # Gripper palm directly contacts the held object's top face during
                                # deep grasps; combine with fingers when holding, but keep in
                                # force_vectors when open.
                                hand_palm_vec = tuple(hand_palm_vec[i] + vector[i] for i in range(3))
                            elif "finger" not in link_name:
                                arm_force_vectors.append(vector)
                    opposing_squeeze = False
                    if (
                        left_finger_vec is not None
                        and right_finger_vec is not None
                        and self.left_finger_contact_force_n is not None
                        and self.right_finger_contact_force_n is not None
                        and self.left_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
                        and self.right_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
                    ):
                        dot = sum(left_finger_vec[i] * right_finger_vec[i] for i in range(3))
                        denom = self.left_finger_contact_force_n * self.right_finger_contact_force_n
                        # Opposing jaw squeeze has negative/orthogonal dot product; common-mode table impact is parallel (cos > 0.5).
                        opposing_squeeze = (dot / denom) <= OPPOSING_SQUEEZE_COS_MAX if denom > 1e-9 else False
                    self._last_opposing_squeeze = opposing_squeeze
                    holding_now = bool(self.grasped or opposing_squeeze)
                    # Preferred exact Newton's 3rd Law wrist F/T computation via scene.get_contacts():
                    # Sum external contact forces acting on {robot links + physically gripped body} from
                    # outside bodies. By Newton's 3rd Law, internal gripper<->held-object squeeze forces
                    # cancel identically to 0N (eliminating PhysX PGS solver residuals of 5-21N in free air),
                    # while any external contact on the robot or held object is reported accurately.
                    scene_ext_vec: tuple[float, float, float] | None = None
                    unwrapped = getattr(self.env, "unwrapped", self.env)
                    scene = getattr(unwrapped, "scene", None)
                    get_scene_contacts = getattr(scene, "get_contacts", None)
                    if callable(get_scene_contacts):
                        try:
                            robot_body_names: set[str] = set()
                            left_body_names: set[str] = set()
                            right_body_names: set[str] = set()
                            for lname, link_obj in robot_links.items():
                                low = str(lname).lower()
                                objs = getattr(link_obj, "_objs", None)
                                if objs:
                                    for obj in objs:
                                        bname = getattr(obj, "name", "")
                                        if bname:
                                            robot_body_names.add(bname)
                                            if "finger" in low and "left" in low:
                                                left_body_names.add(bname)
                                            elif "finger" in low and "right" in low:
                                                right_body_names.add(bname)
                                else:
                                    bname = getattr(link_obj, "name", "") or str(lname)
                                    robot_body_names.add(bname)
                                    if "finger" in low and "left" in low:
                                        left_body_names.add(bname)
                                    elif "finger" in low and "right" in low:
                                        right_body_names.add(bname)
                            if robot_body_names:
                                physics_dt = 1.0 / max(1.0, float(self.clock.physics_hz))
                                contacts = get_scene_contacts()
                                left_touched: set[str] = set()
                                right_touched: set[str] = set()
                                if holding_now:
                                    for contact in contacts:
                                        bodies = getattr(contact, "bodies", None)
                                        if not bodies or len(bodies) < 2:
                                            continue
                                        n0 = getattr(bodies[0], "name", "")
                                        n1 = getattr(bodies[1], "name", "")
                                        pts = getattr(contact, "points", ())
                                        imp_mag = sum(
                                            math.sqrt(sum(float(v) * float(v) for v in pt.impulse[:3]))
                                            for pt in pts
                                        )
                                        if imp_mag <= 1e-6:
                                            continue
                                        if n0 in left_body_names and n1 not in robot_body_names:
                                            left_touched.add(n1)
                                        elif n1 in left_body_names and n0 not in robot_body_names:
                                            left_touched.add(n0)
                                        if n0 in right_body_names and n1 not in robot_body_names:
                                            right_touched.add(n1)
                                        elif n1 in right_body_names and n0 not in robot_body_names:
                                            right_touched.add(n0)
                                held_bodies = (left_touched & right_touched) if holding_now else set()
                                assembly = robot_body_names | held_bodies
                                ext = [0.0, 0.0, 0.0]
                                for contact in contacts:
                                    bodies = getattr(contact, "bodies", None)
                                    if not bodies or len(bodies) < 2:
                                        continue
                                    n0 = getattr(bodies[0], "name", "")
                                    n1 = getattr(bodies[1], "name", "")
                                    in0 = n0 in assembly
                                    in1 = n1 in assembly
                                    if in0 == in1:
                                        continue
                                    sign = 1.0 if in0 else -1.0
                                    for pt in getattr(contact, "points", ()):
                                        for axis in range(3):
                                            ext[axis] += sign * float(pt.impulse[axis]) / physics_dt
                                scene_ext_vec = (ext[0], ext[1], ext[2])
                        except Exception:
                            scene_ext_vec = None

                    if scene_ext_vec is not None:
                        self._hold_finger_residual_local_n = None
                        self.contact_force_vector_n = scene_ext_vec
                        if force is None:
                            force = math.sqrt(sum(value * value for value in scene_ext_vec))
                    else:
                        if holding_now:
                            collision_vectors = list(arm_force_vectors)
                            if left_finger_vec is not None and right_finger_vec is not None:
                                net_external = tuple(
                                    left_finger_vec[i] + right_finger_vec[i] + hand_palm_vec[i]
                                    for i in range(3)
                                )
                                net_mag = math.sqrt(sum(value * value for value in net_external))
                                r_ee = self._rpy_to_matrix(self.ee_rpy_deg)
                                residual_local = getattr(self, "_hold_finger_residual_local_n", None)
                                res_mag = (
                                    math.sqrt(sum(v * v for v in residual_local))
                                    if residual_local is not None
                                    else float("inf")
                                )
                                if (residual_local is None and net_mag < HOLD_ASSEMBLY_TARE_MAX_N) or (
                                    residual_local is not None and net_mag < res_mag
                                ):
                                    residual_local = tuple(
                                        sum(r_ee[row][col] * net_external[row] for row in range(3))
                                        for col in range(3)
                                    )
                                    self._hold_finger_residual_local_n = residual_local
                                if residual_local is not None:
                                    residual_base = tuple(
                                        sum(r_ee[row][col] * residual_local[col] for col in range(3))
                                        for row in range(3)
                                    )
                                    delta_external = tuple(net_external[i] - residual_base[i] for i in range(3))
                                    collision_vectors.append(delta_external)
                                else:
                                    collision_vectors.append(net_external)
                        else:
                            self._hold_finger_residual_local_n = None
                            collision_vectors = force_vectors
                        if collision_vectors:
                            self.contact_force_vector_n = max(collision_vectors, key=lambda vector: math.sqrt(sum(value * value for value in vector)))
                            if force is None:
                                force = math.sqrt(sum(value * value for value in self.contact_force_vector_n))
                        elif holding_now and force is None:
                            self.contact_force_vector_n = (0.0, 0.0, 0.0)
                            force = 0.0
                except Exception:
                    self.left_finger_contact_force_n = None
                    self.right_finger_contact_force_n = None
        if force_vector is not None:
            try:
                plain_vector = self._unbatch(force_vector)
                self.contact_force_vector_n = tuple(float(value) for value in plain_vector[:3])
            except (TypeError, ValueError):
                self.contact_force_vector_n = None
        if force is not None:
            try:
                self.contact_force_n = float(self._unbatch(force))
            except (TypeError, ValueError):
                self.contact_force_n = None
        if self.observation_mode == "oracle":
            is_grasped = self._unbatch(extra.get("is_grasped")) if isinstance(extra, dict) else None
            self.grasped = bool(is_grasped) if is_grasped is not None else False
        else:
            self.grasped = self._estimated_grasped()

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]:
        if self._has_reset or self.clock.control_steps or self.clock.sealed:
            self.clock.reset()
        self._has_reset = True
        self._episode_id = str(episode_id)
        observation, info = self.env.reset(seed=seed)
        self._last_obs = observation
        self._last_info = info
        self._observations.clear()
        self._next_observation_id = 0
        self._hold_finger_residual_local_n = None
        self._last_opposing_squeeze = False
        self._arm_gripper_setpoint = {}
        self.env_step_count = 0
        self._init_arm_descriptors()
        self._arm_home_rpy_deg = {}
        self._arm_home_pos_cm = {}
        if self.is_dual_arm:
            orig_arm = self.active_arm_id
            for aid in self.arm_descriptors:
                self.active_arm_id = aid
                self._refresh_robot_state()
                self._arm_home_rpy_deg[aid] = tuple(float(v) for v in self.ee_rpy_deg)
                self._arm_home_pos_cm[aid] = tuple(float(v) for v in self.ee_pos_cm)
            self.active_arm_id = orig_arm
        self._refresh_robot_state()
        self.home_rpy_deg = self._arm_home_rpy_deg.get(self.active_arm_id, tuple(float(v) for v in self.ee_rpy_deg))
        self.home_pos_cm = self._arm_home_pos_cm.get(self.active_arm_id, tuple(float(v) for v in self.ee_pos_cm))
        result: dict[str, Any] = {
            "episodeId": self._episode_id,
            "observation": self.capture_observation(),
            "clock": self.clock.snapshot(),
            **({"arms": list(self.arm_ids), "armDescriptors": {aid: d.agent_uid for aid, d in self.arm_descriptors.items()}} if self.is_dual_arm else {}),
        }
        extra = observation.get("extra", {}) if isinstance(observation, dict) else {}
        if isinstance(extra, dict) and "goal_pos" in extra:
            goal_pos = self._unbatch(extra.get("goal_pos"))
            if isinstance(goal_pos, (list, tuple)) and len(goal_pos) >= 3:
                try:
                    result["taskGoalCm"] = [round(float(value) * 100.0, 2) for value in goal_pos[:3]]
                except (TypeError, ValueError):
                    pass
        return result

    def read_joint_state(self) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        robot = getattr(self._active_agent(), "robot", None)
        if robot is None:
            return None
        try:
            q_raw = self._plain(robot.get_qpos())
            while isinstance(q_raw, list) and len(q_raw) == 1 and isinstance(q_raw[0], list):
                q_raw = q_raw[0]
            qv_raw = self._plain(robot.get_qvel()) if hasattr(robot, "get_qvel") else [0.0] * 7
            while isinstance(qv_raw, list) and len(qv_raw) == 1 and isinstance(qv_raw[0], list):
                qv_raw = qv_raw[0]
            if isinstance(q_raw, list) and len(q_raw) >= 7:
                q7 = tuple(float(v) for v in q_raw[:7])
                qv7 = tuple(float(v) for v in qv_raw[:7]) if isinstance(qv_raw, list) and len(qv_raw) >= 7 else (0.0,) * 7
                return (q7, qv7)
        except Exception:
            pass
        return None

    def capture_observation(self, image_size: int = NORMAL_IMAGE_SIZE) -> dict[str, Any]:
        self._next_observation_id += 1
        self._refresh_robot_state()
        position_cm = list(self.ee_pos_cm)
        observation_data = self._last_obs if isinstance(self._last_obs, dict) else {}
        camera_params = observation_data.get("sensor_param", {})
        camera_data = observation_data.get("sensor_data", {})
        if self.is_dual_arm and self.active_arm_id in self.arm_descriptors:
            active_wrist_uid = self.arm_descriptors[self.active_arm_id].wrist_camera_uid
            allowed_cams = {c for c in (active_wrist_uid, "base_camera") if c}
            camera_params = {k: v for k, v in camera_params.items() if k in allowed_cams} if isinstance(camera_params, dict) else {}
            camera_data = {k: v for k, v in camera_data.items() if k in allowed_cams} if isinstance(camera_data, dict) else {}
        camera_names = list(camera_params) if isinstance(camera_params, dict) else []
        camera_data_names = list(camera_data) if isinstance(camera_data, dict) else []
        camera_candidates = [name for name in camera_names if name in camera_data_names] or camera_names

        def camera_priority(name: str) -> tuple[int, int]:
            normalized_name = name.lower()
            if normalized_name == "hand_camera":
                return (0, camera_names.index(name))
            if "hand" in normalized_name or "wrist" in normalized_name:
                return (1, camera_names.index(name))
            if normalized_name == "base_camera":
                return (2, camera_names.index(name))
            if "base" in normalized_name:
                return (3, camera_names.index(name))
            return (4, camera_names.index(name))

        camera_name = min(camera_candidates, key=camera_priority) if camera_candidates else None
        camera_calibration = None
        calibrations: dict[str, CameraCalibration] = {}
        selected_camera_data = None
        selected_depth_list: Any = None
        selected_depth_dtype = ""
        camera_views = {}
        camera_extrinsics: dict[str, Matrix4] = {}

        def _build_view_calibration(view_name: str, view_params: Any, view_data: Any) -> CameraCalibration | None:
            if not isinstance(view_params, dict) or not isinstance(view_data, dict):
                return None
            v_intr = self._unbatch(view_params.get("intrinsic_cv"))
            v_ext = self._matrix4_from_extrinsic(view_params.get("extrinsic_cv"))
            if not (isinstance(v_intr, list) and len(v_intr) >= 3 and v_ext is not None):
                return None
            v_depth_map = view_data.get("depth")
            if v_depth_map is None:
                return None
            v_depth_dtype = str(getattr(v_depth_map, "dtype", ""))
            # Zero-copy numpy view (0.01ms vs 221ms for .tolist() at 512x512!)
            v_depth_arr: Any = None
            try:
                import numpy as np
                raw_np = v_depth_map.detach().cpu().numpy() if hasattr(v_depth_map, "detach") else np.asarray(v_depth_map)
                while raw_np.ndim > 3 and raw_np.shape[0] == 1:
                    raw_np = raw_np[0]
                if raw_np.ndim == 3 and raw_np.shape[-1] == 1:
                    raw_np = raw_np[..., 0]
                if raw_np.ndim == 2:
                    v_depth_arr = raw_np
            except Exception:
                v_depth_arr = None

            if v_depth_arr is not None:
                v_height, v_width = int(v_depth_arr.shape[0]), int(v_depth_arr.shape[1])
            else:
                v_depth_list = self._unbatch(v_depth_map)
                v_height = len(v_depth_list) if isinstance(v_depth_list, list) else 0
                v_width = len(v_depth_list[0]) if v_height and isinstance(v_depth_list[0], list) else 0
                v_depth_arr = v_depth_list
            if not (v_height and v_width):
                return None
            v_fx, v_fy = float(v_intr[0][0]), float(v_intr[1][1])
            v_cx, v_cy = float(v_intr[0][2]), float(v_intr[1][2])
            v_sub_w, v_sub_h = int(image_size), int(image_size)
            v_sx = float(v_sub_w) / float(v_width)
            v_sy = float(v_sub_h) / float(v_height)

            def _view_depth_sampler(
                u: float,
                v: float,
                values: Any = v_depth_arr,
                h: int = v_height,
                w: int = v_width,
                sx: float = v_sx,
                sy: float = v_sy,
                dtype_str: str = v_depth_dtype,
            ) -> float | None:
                column, row = int(round(u / sx)), int(round(v / sy))
                if not (0 <= row < h and 0 <= column < w):
                    return None
                pixel = values[row, column] if hasattr(values, "shape") else values[row][column]
                if isinstance(pixel, list):
                    pixel = pixel[0] if pixel else None
                if pixel is None:
                    return None
                return depth_pixel_to_cm(float(pixel), dtype_str)

            return CameraCalibration(
                fx=v_fx,
                fy=v_fy,
                cx=v_cx,
                cy=v_cy,
                width=v_sub_w,
                height=v_sub_h,
                scale_x=v_sx,
                scale_y=v_sy,
                T_base_cam=v_ext,
                depth_sampler=_view_depth_sampler,
                calibration_version=f"{self.task}:{view_name}:{v_sub_w}",
            )

        for view_name, view_data in camera_data.items() if isinstance(camera_data, dict) else []:
            if isinstance(view_data, dict):
                allowed_fields = {"rgb"} if self.observation_mode == "vision" else {"rgb", "depth"}
                if self.observation_mode == "oracle":
                    allowed_fields.update(view_data)
                camera_views[view_name] = {key: value for key, value in view_data.items() if key in allowed_fields}
            view_params = camera_params.get(view_name, {}) if isinstance(camera_params, dict) else {}
            if isinstance(view_params, dict) and "extrinsic_cv" in view_params:
                view_ext = self._matrix4_from_extrinsic(view_params.get("extrinsic_cv"))
                if view_ext is not None:
                    camera_extrinsics[view_name] = view_ext
            if self.observation_mode != "vision":
                view_cal = _build_view_calibration(view_name, view_params, view_data)
                if view_cal is not None:
                    norm_v = view_name.lower()
                    if norm_v == "hand_camera" or ("hand" in norm_v or "wrist" in norm_v) and "wrist" not in calibrations:
                        calibrations["wrist"] = view_cal
                    elif norm_v == "base_camera" or ("base" in norm_v) and "base" not in calibrations:
                        calibrations["base"] = view_cal
        if camera_name is not None:
            params = camera_params.get(camera_name, {})
            data = camera_data.get(camera_name, {}) if isinstance(camera_data, dict) else {}
            if isinstance(data, dict):
                allowed_camera_fields = {"rgb", "depth"}
                if self.observation_mode == "oracle":
                    allowed_camera_fields.update(data)
                elif self.observation_mode == "vision":
                    allowed_camera_fields = {"rgb"}
                selected_camera_data = {key: value for key, value in data.items() if key in allowed_camera_fields}
            depth_map = data.get("depth") if isinstance(data, dict) else None
            selected_depth_dtype = str(getattr(depth_map, "dtype", ""))
            camera_calibration = calibrations.get("wrist")
            if camera_calibration is None and self.observation_mode != "vision":
                camera_calibration = _build_view_calibration(camera_name, params, data)
                if camera_calibration is not None:
                    calibrations["wrist"] = camera_calibration
            if camera_calibration is None:
                selected_depth_list = self._unbatch(depth_map)
        contact_info = estimate_contact(
            self.contact_force_n,
            self.contact_force_vector_n,
            default_surface="none",
        )
        sensor = {
            "eePosCm": position_cm,
            "eeRpyDeg": list(self.ee_rpy_deg),
            "eeVelCmS": list(self.ee_vel_cm_s),
            "depthGridCm": [None] * 9,
            "centerDepthCm": None,
            "objReliefCm": None,
            "tcpSurfaceZCm": None,
            "tcpClearanceCm": None,
            "localHeightmap": None,
            "holdState": "HOLDING" if self.grasped else "OPEN",
            "holdStateSource": "oracle" if self.observation_mode == "oracle" else "estimated",
            "holdProfile": "normal" if self.grasped else "off",
            "gripWidthCm": self.grip_width_cm,
            "contactState": contact_info["contactState"],
            "contactForceN": contact_info["contactForceN"],
            "contactDir": contact_info["contactDir"],
            "contactSurface": contact_info["contactSurface"],
            "minJointMarginDeg": self.min_joint_margin_deg,
        }
        if camera_calibration is not None and self.observation_mode != "vision":
            if not self.grasped and self.grip_width_cm >= CLOSED_GRIPPER_WIDTH_CM:
                surf_z, clearance = camera_calibration.measure_tcp_clearance(position_cm)
                sensor["tcpSurfaceZCm"] = surf_z
                sensor["tcpClearanceCm"] = clearance
            sensor["localHeightmap"] = camera_calibration.build_local_heightmap(position_cm)
        grid, center_depth, obj_relief = self._compute_depth_grid_and_relief(selected_depth_list, selected_depth_dtype)
        if any(value is not None for value in grid):
            sensor["depthGridCm"] = grid
            sensor["centerDepthCm"] = center_depth
            sensor["objReliefCm"] = obj_relief
        elif camera_calibration is not None:
            center_depth = camera_calibration.depth_at(camera_calibration.cx, camera_calibration.cy)
            sensor["centerDepthCm"] = center_depth
            fallback_grid = []
            for row in (-1, 0, 1):
                for column in (-1, 0, 1):
                    fallback_grid.append(camera_calibration.depth_at(camera_calibration.cx + column * max(1, camera_calibration.width // 64), camera_calibration.cy + row * max(1, camera_calibration.height // 64)))
            sensor["depthGridCm"] = fallback_grid
            outer_valid = [fallback_grid[i] for i in (0, 1, 2, 3, 5, 6, 7, 8) if fallback_grid[i] is not None]
            if center_depth is not None and outer_valid:
                sensor["objReliefCm"] = round(float(statistics.median(outer_valid)) - center_depth, 3)
        observation = {
            "episodeId": self._episode_id,
            "observationId": self._next_observation_id,
            "captureMonoMs": self.clock.capture_mono_ms(),
            "physicsStep": self.clock.physics_steps,
            **({"armId": self.active_arm_id} if self.is_dual_arm else {}),
            "calibration": camera_calibration,
            "calibrations": calibrations,
            "imageSize": int(image_size),
            "sensor": sensor,
            "cameraName": camera_name,
            "cameraData": selected_camera_data,
            "cameraViews": camera_views,
            "cameraExtrinsics": camera_extrinsics,
            "rawSummary": {
                "source": "mani_skill_sensor",
                "contactForceN": self.contact_force_n,
                "contactForceVectorN": None if self.contact_force_vector_n is None else list(self.contact_force_vector_n),
                "contactForceAvailable": self.contact_force_n is not None,
            },
        }
        if self.observation_mode == "vision":
            observation.pop("sensor")
            observation["rawSummary"] = {"source": "mani_skill_camera", "cameraAvailable": camera_name is not None}
        if self.observation_mode == "oracle" and isinstance(observation_data.get("extra"), dict):
            observation["rawSummary"]["extra"] = self._plain(observation_data["extra"])
        self._observations[self._next_observation_id] = observation
        if len(self._observations) > MAX_CACHED_OBSERVATIONS:
            oldest = next(iter(self._observations))
            self._observations.pop(oldest, None)
        return observation

    def get_observation(self, observation_id: int) -> dict[str, Any] | None:
        return self._observations.get(int(observation_id))

    def evaluate(self) -> dict[str, Any]:
        target = getattr(self.env, "unwrapped", self.env)
        eval_fn = getattr(target, "evaluate", None)
        result = eval_fn() if callable(eval_fn) else self.env.evaluate()
        plain = self._plain(result)
        if isinstance(plain, dict):
            plain = {
                key: value[0] if isinstance(value, list) and len(value) == 1 else value
                for key, value in plain.items()
            }
        self.clock.evaluate(plain)
        return {"result": plain, "terminationReason": self.clock.termination_reason}

    def step_control(self) -> bool:
        if not self.clock.step_control():
            return False
        return self.idle_control_step({"gripper": "hold" if self.grasped else "open", "writer": "reflex_engine"})

    @staticmethod
    def _wrap_angle_deg(delta_deg: float) -> float:
        return ((float(delta_deg) + 180.0) % 360.0) - 180.0

    @staticmethod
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

    @classmethod
    def _base_rot_delta_deg(
        cls,
        current_rpy_deg: tuple[float, float, float],
        target_rpy_deg: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Compute base-frame small-angle rotation delta (deg) from current to target orientation."""
        r_cur = cls._rpy_to_matrix(current_rpy_deg)
        r_tgt = cls._rpy_to_matrix(target_rpy_deg)
        # R_err = R_tgt @ R_cur^T
        r_err = tuple(
            tuple(sum(r_tgt[i][k] * r_cur[j][k] for k in range(3)) for j in range(3))
            for i in range(3)
        )
        trace = r_err[0][0] + r_err[1][1] + r_err[2][2]
        cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
        theta = math.acos(cos_theta)
        if theta < 1e-6:
            return (0.0, 0.0, 0.0)
        if theta < 1e-3:
            scale = 0.5
        else:
            sin_theta = math.sin(theta)
            if abs(sin_theta) < 1e-6:
                # At pi the skew part vanishes. R + I = 2 axis axis^T.
                pivot = max(range(3), key=lambda i: r_err[i][i])
                axis = [r_err[i][pivot] + int(i == pivot) for i in range(3)]
                skew = (r_err[2][1] - r_err[1][2], r_err[0][2] - r_err[2][0], r_err[1][0] - r_err[0][1])
                sign = -1 if sum(a * b for a, b in zip(axis, skew)) < 0 else 1
                return tuple(sign * math.degrees(theta) * a / math.hypot(*axis) for a in axis)
            scale = theta / (2.0 * sin_theta)
        wx = (r_err[2][1] - r_err[1][2]) * scale
        wy = (r_err[0][2] - r_err[2][0]) * scale
        wz = (r_err[1][0] - r_err[0][1]) * scale
        return (math.degrees(wx), math.degrees(wy), math.degrees(wz))

    def _make_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Any:
        # pd_ee_delta_pose with stiffness=1000/damping=100 at 20Hz tracks ~35-45% of a single-step delta;
        # apply a bounded proportional gain so each control step tracks the commanded waypoint cleanly,
        # while keeping gentle tactile-probe / low downward (-Z) motion compliant to avoid impact spikes.
        gentle = bool(getattr(self, "_gentle_touch_active", False))
        desc = self._active_arm_descriptor()
        if desc is not None:
            delta_cm = desc.delta_world_to_base_cm(delta_cm)
            rpy_delta_deg = desc.delta_world_to_base_cm(rpy_delta_deg)
        pos_gain = PD_GENTLE_TOUCH_GAIN if gentle else PD_POS_GAIN
        rot_gain = PD_ROT_GAIN
        pos = []
        for axis, value in enumerate(delta_cm):
            if gentle:
                if axis == 2:
                    # Keep full anti-gravity Z stiffness when holding altitude or lifting (+Z)
                    # so gentle horizontal/slow moves do not suffer steady-state gravity sag;
                    # soften only downward (-Z) descent to prevent tabletop impact spikes.
                    gain = PD_LOW_DESCENT_GAIN if float(value) < 0.0 else PD_POS_GAIN
                else:
                    gain = PD_GENTLE_TOUCH_GAIN
            elif axis == 2 and float(value) < 0.0 and self.ee_pos_cm[2] < PD_LOW_DESCENT_Z_CM:
                gain = PD_LOW_DESCENT_GAIN
            else:
                gain = pos_gain
            pos.append(max(-1.0, min(1.0, (float(value) / PD_ACTION_POS_SCALE_CM) * gain)))
        # ManiSkill PDEEPoseController root_aligned_body_rotation applies the inverse sign on delta_rot
        # relative to right-handed base-frame RPY; negate base-frame axis-angle delta so +yaw increases yaw.
        rotation = [
            max(-1.0, min(1.0, (-math.radians(self._wrap_angle_deg(value)) / PD_ACTION_ROT_SCALE_RAD) * rot_gain))
            for value in rpy_delta_deg
        ]
        values = pos + rotation + [max(-1.0, min(1.0, float(gripper)))]
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("numpy is required by the ManiSkill action adapter") from error
        return np.asarray(values, dtype=np.float32)

    requires_joint_prediction = True

    def predict_joint_margins(self, target, rpy):
        """Mirror ManiSkill 3.0.1 PDEEPosController.set_action without setting drives or stepping."""
        try:
            import torch
            agent = self._active_agent()
            arm = agent.controller.controllers["arm"]
            delta = tuple(t - p for t, p in zip(target, self.ee_pos_cm))
            rotation = self._base_rot_delta_deg(self.ee_rpy_deg, rpy) if rpy is not None else (0., 0., 0.)
            raw = self._make_action(delta, 0., rotation)[:6]
            action = arm._preprocess_action(torch.as_tensor(raw, device=arm.device).reshape(1, -1))
            current = arm.ee_pose_at_base
            via_pose = arm.config.use_target or not arm.scene.gpu_sim_enabled
            origin = arm._target_pose if arm.config.use_target else current
            pose = arm.compute_target_pose(origin, action) if via_pose else action
            predicted = arm.kinematics.compute_ik(
                pose=pose, q0=arm.articulation.get_qpos().clone(),
                is_delta_pose=not via_pose and arm.config.use_delta,
                current_pose=current, solver_config=arm.config.delta_solver_config,
            )
            if predicted is None:
                return None
            return margins_deg(self._unbatch(predicted), self.arm_limits)
        except (ImportError, AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def begin_kinematic_preview(self) -> dict[str, Any]:
        """Capture an immutable virtual kinematic state for read-only multi-step IK preview."""
        try:
            agent = self._active_agent()
            arm = agent.controller.controllers["arm"]
            if not self.joint_margins_deg or not getattr(self, "arm_limits", None):
                raise ValueError("joint_feedback_unavailable")
            return {
                "arm": arm,
                "pose": arm.ee_pose_at_base,
                "qpos": arm.articulation.get_qpos().clone(),
                "margins": list(self.joint_margins_deg),
            }
        except (AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def step_kinematic_preview(
        self,
        state: dict[str, Any],
        cur_pos_cm: tuple[float, float, float],
        cur_rpy_deg: tuple[float, float, float],
        next_pos_cm: tuple[float, float, float],
        next_rpy_deg: tuple[float, float, float],
    ) -> tuple[dict[str, Any], list[tuple[float, float]]] | None:
        """Advance a virtual kinematic state by one unamplified geometric substep via pure IK."""
        try:
            import torch

            arm = state["arm"]
            delta_cm = tuple(float(next_pos_cm[i]) - float(cur_pos_cm[i]) for i in range(3))
            rot_delta_deg = self._base_rot_delta_deg(cur_rpy_deg, next_rpy_deg)
            desc = self._active_arm_descriptor()
            if desc is not None:
                delta_cm = desc.delta_world_to_base_cm(delta_cm)
                rot_delta_deg = desc.delta_world_to_base_cm(rot_delta_deg)
            # Construct pure geometric delta action (gain = 1.0, no PD amplification) matching
            # PDEEPoseController's root_translation:root_aligned_body_rotation sign convention.
            raw_pos = [max(-1.0, min(1.0, float(v) / PD_ACTION_POS_SCALE_CM)) for v in delta_cm]
            raw_rot = [
                max(-1.0, min(1.0, -math.radians(self._wrap_angle_deg(v)) / PD_ACTION_ROT_SCALE_RAD))
                for v in rot_delta_deg
            ]
            action = arm._preprocess_action(
                torch.as_tensor(raw_pos + raw_rot, device=arm.device, dtype=torch.float32).reshape(1, -1)
            )
            next_pose = arm.compute_target_pose(state["pose"], action)
            predicted = arm.kinematics.compute_ik(
                pose=next_pose,
                q0=state["qpos"].clone(),
                is_delta_pose=False,
                current_pose=state["pose"],
                solver_config=arm.config.delta_solver_config,
            )
            if predicted is None:
                return None
            next_margins = margins_deg(self._unbatch(predicted), self.arm_limits)
            q_next = state["qpos"].clone()
            active_idx = getattr(arm, "active_joint_indices", None)
            if active_idx is not None:
                q_next[:, active_idx] = predicted
            else:
                q_next[:, : predicted.shape[-1]] = predicted
            return (
                {"arm": arm, "pose": next_pose, "qpos": q_next, "margins": next_margins},
                next_margins,
            )
        except (ImportError, AttributeError, KeyError, TypeError, RuntimeError, ValueError) as error:
            raise ValueError("joint_prediction_unavailable") from error

    def _step_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        gentle: bool = False,
    ) -> bool:
        if not self.clock.step_control():
            return False
        return self._env_step_action(delta_cm, gripper, rpy_delta_deg, gentle=gentle)

    def _env_step_action(
        self,
        delta_cm: tuple[float, float, float],
        gripper: float,
        rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        gentle: bool = False,
    ) -> bool:
        old_position = self.ee_pos_cm
        prev_gentle = bool(getattr(self, "_gentle_touch_active", False))
        self._gentle_touch_active = bool(gentle)
        try:
            action = self._make_action(delta_cm, gripper, rpy_delta_deg)
        finally:
            self._gentle_touch_active = prev_gentle
        if self.is_dual_arm and self.active_arm_id in self.arm_descriptors:
            import numpy as np

            self._arm_grip_hold[self.active_arm_id] = float(action[-1])
            action_dict: dict[str, Any] = {}
            for aid, desc in self.arm_descriptors.items():
                if aid == self.active_arm_id:
                    action_dict[desc.agent_uid] = action
                else:
                    hold = np.zeros_like(action)
                    hold[-1] = float(self._arm_grip_hold.get(aid, 1.0))
                    action_dict[desc.agent_uid] = hold
            self._last_obs, _reward, terminated, truncated, self._last_info = self.env.step(action_dict)
        else:
            self._last_obs, _reward, terminated, truncated, self._last_info = self.env.step(action)
        self.env_step_count += 1
        self._refresh_robot_state()
        if self.is_dual_arm:
            self._arm_grasped[self.active_arm_id] = bool(self.grasped)
            self._arm_ee_vel[self.active_arm_id] = tuple((self.ee_pos_cm[index] - old_position[index]) * self.clock.control_hz for index in range(3))
            # Refresh live grasp status of inactive arms after joint env.step
            for aid in self.arm_descriptors:
                if aid != self.active_arm_id:
                    self.get_arm_live_state(aid)
        self.ee_vel_cm_s = tuple((self.ee_pos_cm[index] - old_position[index]) * self.clock.control_hz for index in range(3))
        if terminated or truncated:
            self.clock._seal("terminated" if terminated else "truncated")
        return True

    def idle_control_step(self, control: dict[str, Any]) -> bool:
        if self.clock.sealed:
            return False
        gripper = self._motion_gripper(control)
        advanced = self._env_step_action((0.0, 0.0, 0.0), gripper)
        return advanced

    def _motion_gripper(self, control: dict[str, Any]) -> float:
        force = control.get("gripperForceTargetN")
        if force is not None:
            return -min(1.0, max(0.0, float(force)) / max(self.hold_force_cap_n, 1e-6))
        if control.get("gripper") in {"hold", "hold_position"} or self.grasped:
            return -1.0
        setpoint = getattr(self, "_arm_gripper_setpoint", {}).get(self.active_arm_id)
        if setpoint is not None:
            return float(setpoint)
        return 1.0

    def move_tcp(self, target_cm: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        target = tuple(float(value) for value in target_cm)
        delta = tuple(target[index] - self.ee_pos_cm[index] for index in range(3))
        control = control or {}
        gripper = self._motion_gripper(control)
        target_rpy = control.get("rpyDeg")
        rpy_delta = (0.0, 0.0, 0.0)
        if isinstance(target_rpy, (tuple, list)) and len(target_rpy) >= 3:
            desired = (float(target_rpy[0]), float(target_rpy[1]), float(target_rpy[2]))
            rpy_delta = self._base_rot_delta_deg(self.ee_rpy_deg, desired)
        advanced = self._step_action(delta, gripper, rpy_delta, gentle=bool(control.get("gentleTouch", False)))
        return advanced

    def rotate_tcp(self, yaw_delta_deg: float, control: dict[str, Any] | None = None) -> bool:
        control = control or {}
        grip = self._motion_gripper(control)
        target_rpy = control.get("rpyDeg")
        if isinstance(target_rpy, (tuple, list)) and len(target_rpy) >= 2:
            desired_roll, desired_pitch = float(target_rpy[0]), float(target_rpy[1])
        else:
            desired_roll, desired_pitch = self.ee_rpy_deg[0], self.ee_rpy_deg[1]
        desired_yaw = self._wrap_angle_deg(self.ee_rpy_deg[2] + float(yaw_delta_deg))
        base_delta = self._base_rot_delta_deg(self.ee_rpy_deg, (desired_roll, desired_pitch, desired_yaw))
        return self._step_action((0.0, 0.0, 0.0), grip, base_delta)

    def orient_tcp(self, rpy_deg: tuple[float, float, float], control: dict[str, Any] | None = None) -> bool:
        control = control or {}
        grip = self._motion_gripper(control)
        desired = (float(rpy_deg[0]), float(rpy_deg[1]), float(rpy_deg[2]))
        base_delta = self._base_rot_delta_deg(self.ee_rpy_deg, desired)
        return self._step_action((0.0, 0.0, 0.0), grip, base_delta)

    def contact_force_at(self, z_cm: float) -> float:
        return 0.0 if self.contact_force_n is None else float(self.contact_force_n)

    def hold_object(self, profile: str) -> tuple[float, bool]:
        if self.clock.sealed:
            return self.grip_width_cm, self.grasped
        getattr(self, "_arm_gripper_setpoint", {}).pop(self.active_arm_id, None)
        self._settle_gripper(opening=False)
        grasped = self._is_grasping()
        self.grasped = grasped
        self.grip_width_cm = self._read_grip_width_cm()
        if grasped:
            # Re-latch the gripper assembly tare on the settled post-close grasp
            # rather than keeping an early mid-closing transient from step 1.
            self._hold_finger_residual_local_n = None
            self._refresh_robot_state()
        return self.grip_width_cm, grasped

    def _is_grasping(self) -> bool:
        if self.observation_mode == "oracle":
            extra = (self._last_obs or {}).get("extra", {}) if isinstance(self._last_obs, dict) else {}
            value = self._unbatch(extra.get("is_grasped")) if isinstance(extra, dict) else False
            return bool(value)
        self._refresh_robot_state()
        return self._estimated_grasped()

    def _estimated_grasped(self) -> bool:
        return (
            math.isfinite(self.grip_width_cm)
            and GRASP_MIN_WIDTH_CM <= self.grip_width_cm <= GRASP_MAX_WIDTH_CM
            and self.left_finger_contact_force_n is not None
            and self.right_finger_contact_force_n is not None
            and self.left_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
            and self.right_finger_contact_force_n >= GRASP_MIN_FINGER_FORCE_N
            and bool(getattr(self, "_last_opposing_squeeze", False))
        )

    def _read_grip_width_cm(self) -> float:
        before = self.grip_width_cm
        self._refresh_robot_state()
        return self.grip_width_cm if math.isfinite(self.grip_width_cm) else before

    def _settle_gripper(self, *, opening):
        initial_width = self.grip_width_cm
        stable = 0
        for _ in range(GRIP_CONTROL_BUDGET):
            previous = self.grip_width_cm
            if not self._step_action((0.0, 0.0, 0.0), 1.0 if opening else -1.0):
                raise RuntimeError("budget_exhausted")
            width = self.grip_width_cm
            if not math.isfinite(width):
                raise RuntimeError("invalid_feedback")
            if self.clock.sealed:
                # A successful release can end the simulation before full extension.
                forces = (self.left_finger_contact_force_n, self.right_finger_contact_force_n)
                if (opening and self.clock.termination_reason == "terminated"
                        and width > initial_width + GRIP_SETTLE_CM and not self.grasped
                        and all(f is not None and 0 <= f < GRASP_MIN_FINGER_FORCE_N for f in forces)):
                    return "RELEASED_AT_TERMINATION"
                raise RuntimeError("episode_sealed")
            if opening and width >= GRIP_MAX_OPEN_CM - GRIP_SETTLE_CM and not self.grasped:
                return "OPEN"
            stable = stable + 1 if abs(previous - width) <= GRIP_SETTLE_CM else 0
            if not opening and stable >= GRIP_STABLE_SAMPLES:
                return
        raise RuntimeError("gripper_not_open" if opening else "gripper_not_settled")

    def release_object(self) -> str:
        if self.clock.sealed:
            raise RuntimeError("episode_sealed")
        getattr(self, "_arm_gripper_setpoint", {}).pop(self.active_arm_id, None)
        return self._settle_gripper(opening=True)

    def set_gripper(self, open_fraction: float) -> None:
        if self.clock.sealed:
            return
        normalized = max(0.0, min(1.0, float(open_fraction))) * 2.0 - 1.0
        setpoints = getattr(self, "_arm_gripper_setpoint", None)
        if not isinstance(setpoints, dict):
            setpoints = {}
            self._arm_gripper_setpoint = setpoints
        setpoints[self.active_arm_id] = normalized
        stable = 0
        for _ in range(GRIP_CONTROL_BUDGET):
            previous = self.grip_width_cm
            if not self._step_action((0.0, 0.0, 0.0), normalized):
                break
            width = self.grip_width_cm
            if self.clock.sealed or not math.isfinite(width):
                break
            stable = stable + 1 if abs(previous - width) <= GRIP_SETTLE_CM else 0
            if stable >= GRIP_STABLE_SAMPLES:
                break
        self._refresh_robot_state()
