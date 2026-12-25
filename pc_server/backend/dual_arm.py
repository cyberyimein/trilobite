"""D0/D1 Dual-arm backend abstraction: coordinate transforms, DualArmMockBackend, and DualArmManiSkillBackend.

Key invariant (RUA_MANISKILL_DUAL_ARM.md §4):
Only the world backend advances the environment clock, submitting ALL arms' controls
in a single env.step(action_dict) call per control step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .clock import SimulationClock


def quat_wxyz_to_matrix(q: tuple[float, float, float, float]) -> tuple[tuple[float, float, float], ...]:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n <= 1e-12:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    w, x, y, z = w / n, x / n, y / n, z / n
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )


def _mat3_vec(m: tuple[tuple[float, float, float], ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_transpose(m: tuple[tuple[float, float, float], ...]) -> tuple[tuple[float, float, float], ...]:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


@dataclass(frozen=True)
class ArmDescriptor:
    arm_id: str
    agent_uid: str
    wrist_camera_uid: str | None
    base_pos_cm: tuple[float, float, float]
    base_quat_wxyz: tuple[float, float, float, float]

    @property
    def rot_world_base(self) -> tuple[tuple[float, float, float], ...]:
        return quat_wxyz_to_matrix(self.base_quat_wxyz)

    @property
    def rot_base_world(self) -> tuple[tuple[float, float, float], ...]:
        return _mat3_transpose(self.rot_world_base)

    def point_base_to_world_cm(self, p_base_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        r = _mat3_vec(self.rot_world_base, p_base_cm)
        return (r[0] + self.base_pos_cm[0], r[1] + self.base_pos_cm[1], r[2] + self.base_pos_cm[2])

    def point_world_to_base_cm(self, p_world_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        shifted = (
            p_world_cm[0] - self.base_pos_cm[0],
            p_world_cm[1] - self.base_pos_cm[1],
            p_world_cm[2] - self.base_pos_cm[2],
        )
        return _mat3_vec(self.rot_base_world, shifted)

    def delta_base_to_world_cm(self, d_base_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        return _mat3_vec(self.rot_world_base, d_base_cm)

    def delta_world_to_base_cm(self, d_world_cm: tuple[float, float, float]) -> tuple[float, float, float]:
        return _mat3_vec(self.rot_base_world, d_world_cm)


@dataclass
class ArmControl:
    """Single-step control proposal for one arm in its own base frame."""

    delta_pos_cm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delta_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gripper: str = "hold"  # "open" | "close" | "hold"


@dataclass
class ArmTelemetry:
    arm_id: str
    agent_uid: str
    tcp_world_cm: tuple[float, float, float]
    tcp_base_cm: tuple[float, float, float]
    tcp_rpy_deg: tuple[float, float, float]
    grip_width_cm: float
    grasped: bool
    contact_force_n: float
    min_joint_margin_deg: float | None = None
    held_object_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "armId": self.arm_id,
            "agentUid": self.agent_uid,
            "tcpWorldCm": [round(v, 3) for v in self.tcp_world_cm],
            "tcpBaseCm": [round(v, 3) for v in self.tcp_base_cm],
            "tcpRpyDeg": [round(v, 2) for v in self.tcp_rpy_deg],
            "gripWidthCm": round(self.grip_width_cm, 3),
            "grasped": self.grasped,
            "contactForceN": round(self.contact_force_n, 3),
            "minJointMarginDeg": None if self.min_joint_margin_deg is None else round(self.min_joint_margin_deg, 2),
            "heldObjectId": self.held_object_id,
        }


@dataclass
class _MockArmState:
    descriptor: ArmDescriptor
    tcp_world_cm: tuple[float, float, float]
    tcp_rpy_deg: tuple[float, float, float]
    grip_width_cm: float = 8.0
    grasped: bool = False
    held_object_id: str | None = None
    contact_force_n: float = 0.0
    min_joint_margin_deg: float = 35.0


class DualArmMockBackend:
    """Deterministic dual-arm tabletop mock mirroring TwoRobotStackCube-v1 geometry.

    left  (panda_wristcam-0): base at (0, -75, 0) cm, yaw +90 deg (+X_base -> +Y_world)
    right (panda_wristcam-1): base at (0, +75, 0) cm, yaw -90 deg (+X_base -> -Y_world)
    """

    backend_name: str = "dual_mock"

    def __init__(self, clock: SimulationClock | None = None, task: str = "TwoRobotStackCube-v1") -> None:
        self.task = task
        self.clock = clock or SimulationClock(mode="paused", max_control_steps=400)
        self.episode_id = ""
        self.env_step_count = 0
        self.arm_descriptors: dict[str, ArmDescriptor] = {
            "left": ArmDescriptor(
                arm_id="left",
                agent_uid="panda_wristcam-0",
                wrist_camera_uid="panda_wristcam-0-hand_camera",
                base_pos_cm=(0.0, -75.0, 0.0),
                base_quat_wxyz=(math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
            ),
            "right": ArmDescriptor(
                arm_id="right",
                agent_uid="panda_wristcam-1",
                wrist_camera_uid="panda_wristcam-1-hand_camera",
                base_pos_cm=(0.0, 75.0, 0.0),
                base_quat_wxyz=(math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5)),
            ),
        }
        self._arms: dict[str, _MockArmState] = {}
        self.objects: dict[str, dict[str, Any]] = {}
        self._injected_contact_n: dict[str, float] = {}
        self.reset("dual-mock-init")

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self.arm_descriptors.keys())

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]:
        del seed
        self.episode_id = str(episode_id)
        self.clock.reset()
        self.env_step_count = 0
        self._injected_contact_n.clear()
        self._arms = {
            "left": _MockArmState(
                descriptor=self.arm_descriptors["left"],
                tcp_world_cm=(-3.8, -12.3, 18.2),
                tcp_rpy_deg=(180.0, 0.0, 90.0),
            ),
            "right": _MockArmState(
                descriptor=self.arm_descriptors["right"],
                tcp_world_cm=(3.8, 12.3, 18.2),
                tcp_rpy_deg=(180.0, 0.0, -90.0),
            ),
        }
        self.objects = {
            "cubeA": {"posWorldCm": [0.0, -12.0, 2.0], "sizeCm": 4.0, "holders": []},
            "cubeB": {"posWorldCm": [0.0, 12.0, 2.0], "sizeCm": 4.0, "holders": []},
        }
        return {
            "episodeId": self.episode_id,
            "task": self.task,
            "arms": {aid: d.agent_uid for aid, d in self.arm_descriptors.items()},
            "clock": self.clock.snapshot(),
        }

    def set_contact_force(self, arm_id: str, force_n: float) -> None:
        self._injected_contact_n[arm_id] = float(force_n)

    def get_arm_telemetry(self, arm_id: str) -> ArmTelemetry:
        st = self._arms[arm_id]
        return ArmTelemetry(
            arm_id=arm_id,
            agent_uid=st.descriptor.agent_uid,
            tcp_world_cm=st.tcp_world_cm,
            tcp_base_cm=st.descriptor.point_world_to_base_cm(st.tcp_world_cm),
            tcp_rpy_deg=st.tcp_rpy_deg,
            grip_width_cm=st.grip_width_cm,
            grasped=st.grasped,
            contact_force_n=st.contact_force_n,
            min_joint_margin_deg=st.min_joint_margin_deg,
            held_object_id=st.held_object_id,
        )

    def step_world(self, controls_by_arm: dict[str, ArmControl]) -> bool:
        """Advance both arms in a SINGLE control step."""
        if self.clock.sealed:
            return False
        if not self.clock.step_control():
            return False
        self.env_step_count += 1

        for arm_id, st in self._arms.items():
            ctrl = controls_by_arm.get(arm_id, ArmControl())
            d_world = st.descriptor.delta_base_to_world_cm(ctrl.delta_pos_cm)
            new_pos = (
                st.tcp_world_cm[0] + d_world[0],
                st.tcp_world_cm[1] + d_world[1],
                max(0.5, st.tcp_world_cm[2] + d_world[2]),
            )
            st.tcp_world_cm = new_pos
            st.tcp_rpy_deg = (
                st.tcp_rpy_deg[0] + ctrl.delta_rpy_deg[0],
                st.tcp_rpy_deg[1] + ctrl.delta_rpy_deg[1],
                st.tcp_rpy_deg[2] + ctrl.delta_rpy_deg[2],
            )
            st.contact_force_n = self._injected_contact_n.get(arm_id, 0.0)

            if ctrl.gripper == "close":
                if not st.grasped:
                    # Check if near any object within 3.5 cm
                    for oid, obj in self.objects.items():
                        op = tuple(float(v) for v in obj["posWorldCm"])
                        if math.dist(st.tcp_world_cm, op) <= 3.5:
                            st.grasped = True
                            st.held_object_id = oid
                            st.grip_width_cm = 4.0
                            if arm_id not in obj["holders"]:
                                obj["holders"].append(arm_id)
                            break
                    if not st.grasped:
                        st.grip_width_cm = 0.0
            elif ctrl.gripper == "open":
                if st.grasped and st.held_object_id is not None:
                    obj = self.objects.get(st.held_object_id)
                    if obj and arm_id in obj["holders"]:
                        obj["holders"].remove(arm_id)
                        # Settle onto table or onto another cube if released above it
                        if not obj["holders"]:
                            ox, oy, oz = obj["posWorldCm"]
                            landing_z = 2.0
                            for other_id, other in self.objects.items():
                                if other_id == st.held_object_id:
                                    continue
                                tx, ty, tz = other["posWorldCm"]
                                if math.hypot(ox - tx, oy - ty) <= 3.0 and oz >= tz + 2.0:
                                    landing_z = tz + 4.0
                            obj["posWorldCm"] = [ox, oy, landing_z]
                st.grasped = False
                st.held_object_id = None
                st.grip_width_cm = 8.0

            # Rigidly carry held object with TCP
            if st.grasped and st.held_object_id is not None:
                obj = self.objects.get(st.held_object_id)
                if obj is not None:
                    obj["posWorldCm"] = [round(v, 3) for v in st.tcp_world_cm]

        return True

    def evaluate(self) -> dict[str, Any]:
        ca = self.objects["cubeA"]["posWorldCm"]
        cb = self.objects["cubeB"]["posWorldCm"]
        cube_b_placed = math.hypot(cb[0], cb[1]) <= 6.0 and abs(cb[2] - 2.0) <= 1.0
        cube_a_on_b = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= 3.0 and abs(ca[2] - (cb[2] + 4.0)) <= 1.5
        neither_grasped = not self._arms["left"].grasped and not self._arms["right"].grasped
        success = bool(cube_b_placed and cube_a_on_b and neither_grasped)
        return {
            "success": success,
            "score": 1 if success else 0,
            "terminated": self.clock.termination_reason == "terminated",
            "truncated": self.clock.termination_reason == "truncated",
            "terminationReason": self.clock.termination_reason,
            "raw": {
                "cubeB_placed": cube_b_placed,
                "is_cubeA_on_cubeB": cube_a_on_b,
                "is_cubeA_grasped": self._arms["left"].grasped,
                "is_cubeB_grasped": self._arms["right"].grasped,
            },
        }


class DualArmManiSkillBackend:
    """ManiSkill3 MultiAgent adapter (TwoRobotStackCube-v1 / TwoRobotPickCube-v1).

    Enumerates agents_dict dynamically at startup, maps base_y < 0 -> 'left' and
    base_y > 0 -> 'right', and submits a single Dict action per control step.
    """

    backend_name: str = "dual_maniskill"

    def __init__(
        self,
        task: str = "TwoRobotStackCube-v1",
        *,
        sim_backend: str = "cpu",
        render_backend: str = "cpu",
        max_episode_steps: int = 400,
        image_size: int = 256,
    ) -> None:
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401
            import numpy as np
        except ImportError as error:
            raise RuntimeError("DualArmManiSkillBackend requires gymnasium, mani_skill, and numpy") from error
        self._gym = gym
        self._np = np
        self.task = task
        self.env = gym.make(
            task,
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pose",
            sim_backend=sim_backend,
            render_backend=render_backend,
            max_episode_steps=int(max_episode_steps),
            sensor_configs={"width": int(image_size), "height": int(image_size)},
        )
        u = self.env.unwrapped
        control_hz = float(getattr(u, "control_freq", 20.0))
        physics_hz = float(getattr(u, "sim_freq", 100.0))
        self.clock = SimulationClock(
            mode="paused",
            control_hz=control_hz,
            physics_hz=physics_hz,
            substeps_per_control=max(1, int(round(physics_hz / control_hz))),
            max_control_steps=int(max_episode_steps),
        )
        self.episode_id = ""
        self.env_step_count = 0
        self._last_obs: Any = None
        self._grip_cmd: dict[str, float] = {}
        self.arm_descriptors: dict[str, ArmDescriptor] = {}
        self._discover_arms()

    def _discover_arms(self) -> None:
        obs, _ = self.env.reset(seed=0)
        self._last_obs = obs
        u = self.env.unwrapped
        agents = getattr(u.agent, "agents_dict", None)
        if not isinstance(agents, dict) or len(agents) < 2:
            raise RuntimeError(f"Task {self.task} does not expose a 2-arm MultiAgent agents_dict")
        sd = obs.get("sensor_data", {}) if isinstance(obs, dict) else {}
        entries: list[tuple[float, str, tuple[float, float, float], tuple[float, float, float, float]]] = []
        for uid, ag in agents.items():
            bp = ag.robot.pose.p.cpu().numpy()[0]
            bq = ag.robot.pose.q.cpu().numpy()[0]
            base_cm = (float(bp[0]) * 100.0, float(bp[1]) * 100.0, float(bp[2]) * 100.0)
            quat = (float(bq[0]), float(bq[1]), float(bq[2]), float(bq[3]))
            entries.append((base_cm[1], str(uid), base_cm, quat))
        entries.sort(key=lambda item: item[0])
        names = ("left", "right")
        self.arm_descriptors = {}
        for arm_id, (_, uid, base_cm, quat) in zip(names, entries):
            cam_uid = f"{uid}-hand_camera"
            self.arm_descriptors[arm_id] = ArmDescriptor(
                arm_id=arm_id,
                agent_uid=uid,
                wrist_camera_uid=cam_uid if cam_uid in sd else None,
                base_pos_cm=base_cm,
                base_quat_wxyz=quat,
            )
            self._grip_cmd[arm_id] = 1.0  # open

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return tuple(self.arm_descriptors.keys())

    def reset(self, episode_id: str, seed: int | None = None) -> dict[str, Any]:
        self.episode_id = str(episode_id)
        self.clock.reset()
        self.env_step_count = 0
        obs, _ = self.env.reset(seed=seed)
        self._last_obs = obs
        for aid in self.arm_descriptors:
            self._grip_cmd[aid] = 1.0
        return {
            "episodeId": self.episode_id,
            "task": self.task,
            "arms": {aid: d.agent_uid for aid, d in self.arm_descriptors.items()},
            "clock": self.clock.snapshot(),
        }

    def get_arm_telemetry(self, arm_id: str) -> ArmTelemetry:
        desc = self.arm_descriptors[arm_id]
        ag = self.env.unwrapped.agent.agents_dict[desc.agent_uid]
        tcp_p = ag.tcp.pose.p.cpu().numpy()[0]
        tcp_world_cm = (float(tcp_p[0]) * 100.0, float(tcp_p[1]) * 100.0, float(tcp_p[2]) * 100.0)
        tcp_base_cm = desc.point_world_to_base_cm(tcp_world_cm)
        qpos = ag.robot.get_qpos().cpu().numpy()[0]
        grip_w_cm = float(qpos[-2] + qpos[-1]) * 100.0 if len(qpos) >= 9 else 8.0
        grasped = grip_w_cm < 6.5 and grip_w_cm > 0.5 and self._grip_cmd.get(arm_id, 1.0) < 0.0
        return ArmTelemetry(
            arm_id=arm_id,
            agent_uid=desc.agent_uid,
            tcp_world_cm=tcp_world_cm,
            tcp_base_cm=tcp_base_cm,
            tcp_rpy_deg=(180.0, 0.0, 90.0 if arm_id == "left" else -90.0),
            grip_width_cm=grip_w_cm,
            grasped=grasped,
            contact_force_n=0.0,
        )

    def step_world(self, controls_by_arm: dict[str, ArmControl]) -> bool:
        if self.clock.sealed:
            return False
        if not self.clock.step_control():
            return False
        action_dict: dict[str, Any] = {}
        for arm_id, desc in self.arm_descriptors.items():
            ctrl = controls_by_arm.get(arm_id, ArmControl())
            if ctrl.gripper == "close":
                self._grip_cmd[arm_id] = -1.0
            elif ctrl.gripper == "open":
                self._grip_cmd[arm_id] = 1.0
            vec = self._np.zeros(self.env.action_space[desc.agent_uid].shape, dtype=self._np.float32)
            # pd_ee_delta_pose: [-1, 1] maps to ~10 cm per unit (0.1 m)
            vec[0] = max(-1.0, min(1.0, float(ctrl.delta_pos_cm[0]) / 10.0))
            vec[1] = max(-1.0, min(1.0, float(ctrl.delta_pos_cm[1]) / 10.0))
            vec[2] = max(-1.0, min(1.0, float(ctrl.delta_pos_cm[2]) / 10.0))
            vec[3] = max(-1.0, min(1.0, math.radians(float(ctrl.delta_rpy_deg[0])) / 0.1))
            vec[4] = max(-1.0, min(1.0, math.radians(float(ctrl.delta_rpy_deg[1])) / 0.1))
            vec[5] = max(-1.0, min(1.0, math.radians(float(ctrl.delta_rpy_deg[2])) / 0.1))
            vec[-1] = self._grip_cmd[arm_id]
            action_dict[desc.agent_uid] = vec

        obs, _reward, terminated, truncated, _info = self.env.step(action_dict)
        self._last_obs = obs
        self.env_step_count += 1
        term = bool(terminated.item()) if hasattr(terminated, "item") else bool(terminated)
        trunc = bool(truncated.item()) if hasattr(truncated, "item") else bool(truncated)
        if term or trunc:
            self.clock.seal(terminated=term, truncated=trunc, reason="terminated" if term else "truncated")
        return True

    def evaluate(self) -> dict[str, Any]:
        raw = self.env.unwrapped.evaluate()
        clean = {k: bool(v.item()) if hasattr(v, "item") else v for k, v in raw.items()} if isinstance(raw, dict) else {}
        success = bool(clean.get("success", False))
        return {
            "success": success,
            "score": 1 if success else 0,
            "terminated": self.clock.termination_reason == "terminated",
            "truncated": self.clock.termination_reason == "truncated",
            "terminationReason": self.clock.termination_reason,
            "raw": clean,
        }

    def close(self) -> None:
        self.env.close()
