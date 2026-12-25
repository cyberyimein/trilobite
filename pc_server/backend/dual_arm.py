"""D0/D1 Dual-arm backend abstraction: coordinate transforms, DualArmMockBackend, and DualArmManiSkillBackend.

Key invariant (RUA_MANISKILL_DUAL_ARM.md §4):
Only the world backend advances the environment clock, submitting ALL arms' controls
in a single env.step(action_dict) call per control step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .calibration import CameraCalibration
from .clock import SimulationClock
from ..body.display import TINY_JPEG_B64, height_colormap_rgb, mosaic_jpeg_b64


def _encode_jpeg_tiles(tiles: list[tuple[str, Any]], tile_size: int = 256) -> str:
    """Encode 1..4 labeled RGB numpy tiles horizontally into a single JPEG base64 string."""
    try:
        import base64
        from io import BytesIO
        import numpy as np
        from PIL import Image, ImageDraw
    except ImportError:
        return TINY_JPEG_B64
    if not tiles:
        return TINY_JPEG_B64
    rendered: list[Any] = []
    for label, arr in tiles:
        if arr is None:
            img = Image.new("RGB", (tile_size, tile_size), (24, 28, 34))
        else:
            np_arr = np.asarray(arr)
            if np_arr.ndim == 4:
                np_arr = np_arr[0]
            if np_arr.dtype != np.uint8:
                np_arr = np.clip(np_arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(np_arr[..., :3], mode="RGB")
            if img.size != (tile_size, tile_size):
                img = img.resize((tile_size, tile_size), Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, tile_size, 18), fill=(16, 20, 26))
        draw.text((6, 3), label, fill=(235, 240, 245))
        rendered.append(img)
    canvas = Image.new("RGB", (tile_size * len(rendered), tile_size))
    for i, img in enumerate(rendered):
        canvas.paste(img, (i * tile_size, 0))
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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

    def measure_pixel_world(self, arm_id: str, camera: str, u: float, v: float) -> dict[str, Any] | None:
        del u, v
        tel = self.get_arm_telemetry(arm_id)
        return {
            "camera": camera,
            "xCm": round(tel.tcp_world_cm[0], 2),
            "yCm": round(tel.tcp_world_cm[1], 2),
            "surfaceZCm": 4.0,
            "tcpZCm": round(tel.tcp_world_cm[2], 2),
            "verticalGapCm": round(tel.tcp_world_cm[2] - 4.0, 2),
            "confidence": "high",
        }

    def render_arm_mosaic_b64(self, arm_id: str, *, include_base_depth: bool = False) -> str:
        del arm_id, include_base_depth
        return TINY_JPEG_B64

    def render_brain_triview_b64(self, *, include_base_depth: bool = False) -> str:
        del include_base_depth
        return TINY_JPEG_B64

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

    def _extract_camera_rgb(self, cam_uid: str | None) -> Any:
        if not cam_uid or not isinstance(self._last_obs, dict):
            return None
        sd = self._last_obs.get("sensor_data", {})
        entry = sd.get(cam_uid)
        if not isinstance(entry, dict) or "rgb" not in entry:
            return None
        rgb = entry["rgb"]
        return rgb.cpu().numpy() if hasattr(rgb, "cpu") else rgb

    def _render_base_depth_rgb(self) -> Any:
        if not isinstance(self._last_obs, dict):
            return None
        sd = self._last_obs.get("sensor_data", {})
        base = sd.get("base_camera")
        if not isinstance(base, dict) or "depth" not in base:
            return None
        depth = base["depth"]
        arr = depth.cpu().numpy() if hasattr(depth, "cpu") else self._np.asarray(depth)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        arr = arr.astype(self._np.float32)
        if float(self._np.nanmax(arr)) > 50.0:
            depth_m = arr / 1000.0
        else:
            depth_m = arr
        valid = self._np.isfinite(depth_m) & (depth_m > 0.02) & (depth_m < 3.0)
        sp = self._last_obs.get("sensor_param", {}).get("base_camera")
        z_cm = None
        if isinstance(sp, dict) and "intrinsic_cv" in sp and "cam2world_gl" in sp:
            try:
                K = sp["intrinsic_cv"]
                c2w = sp["cam2world_gl"]
                K = K.cpu().numpy() if hasattr(K, "cpu") else self._np.asarray(K)
                c2w = c2w.cpu().numpy() if hasattr(c2w, "cpu") else self._np.asarray(c2w)
                if K.ndim == 3:
                    K = K[0]
                if c2w.ndim == 3:
                    c2w = c2w[0]
                h, w = depth_m.shape
                u = self._np.arange(w, dtype=self._np.float32)[None, :]
                v = self._np.arange(h, dtype=self._np.float32)[:, None]
                x_cv = (u - float(K[0, 2])) * depth_m / max(float(K[0, 0]), 1e-6)
                y_cv = (v - float(K[1, 2])) * depth_m / max(float(K[1, 1]), 1e-6)
                z_world_m = (
                    float(c2w[2, 0]) * x_cv
                    + float(c2w[2, 1]) * (-y_cv)
                    + float(c2w[2, 2]) * (-depth_m)
                    + float(c2w[2, 3])
                )
                z_cm = z_world_m * 100.0
            except Exception:
                z_cm = None
        if z_cm is None:
            z_cm = self._np.where(valid, (1.2 - depth_m) * 30.0, 0.0)
        return height_colormap_rgb(z_cm, valid)

    def measure_pixel_world(self, arm_id: str, camera: str, u: float, v: float) -> dict[str, Any] | None:
        """Deproject pixel (u, v) in 256x256 tile coordinates to WORLD 3D coordinates using real RGB-D."""
        if not isinstance(self._last_obs, dict):
            return None
        desc = self.arm_descriptors[arm_id]
        cam_uid = "base_camera" if camera == "base" else desc.wrist_camera_uid
        if not cam_uid:
            return None
        sd = self._last_obs.get("sensor_data", {}).get(cam_uid)
        sp = self._last_obs.get("sensor_param", {}).get(cam_uid)
        if not isinstance(sd, dict) or "depth" not in sd or not isinstance(sp, dict):
            return None
        depth = sd["depth"]
        arr = depth.cpu().numpy() if hasattr(depth, "cpu") else self._np.asarray(depth)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        arr = arr.astype(self._np.float32)
        h, w = arr.shape
        px = max(0, min(w - 1, int(round(float(u) * w / 256.0))))
        py = max(0, min(h - 1, int(round(float(v) * h / 256.0))))
        patch = arr[max(0, py - 2):min(h, py + 3), max(0, px - 2):min(w, px + 3)]
        if float(self._np.nanmax(arr)) > 50.0:
            patch = patch / 1000.0
        valid = patch[self._np.isfinite(patch) & (patch > 0.02) & (patch < 3.0)]
        if valid.size == 0:
            return None
        d_m = float(self._np.median(valid))
        K = sp["intrinsic_cv"]
        c2w = sp["cam2world_gl"]
        K = K.cpu().numpy() if hasattr(K, "cpu") else self._np.asarray(K)
        c2w = c2w.cpu().numpy() if hasattr(c2w, "cpu") else self._np.asarray(c2w)
        if K.ndim == 3:
            K = K[0]
        if c2w.ndim == 3:
            c2w = c2w[0]
        x_cv = (px - float(K[0, 2])) * d_m / max(float(K[0, 0]), 1e-6)
        y_cv = (py - float(K[1, 2])) * d_m / max(float(K[1, 1]), 1e-6)
        p_gl = self._np.array([x_cv, -y_cv, -d_m, 1.0], dtype=self._np.float64)
        p_world_m = c2w @ p_gl
        xw, yw, zw = float(p_world_m[0]) * 100.0, float(p_world_m[1]) * 100.0, float(p_world_m[2]) * 100.0
        tel = self.get_arm_telemetry(arm_id)
        return {
            "camera": camera,
            "u": round(float(u), 1),
            "v": round(float(v), 1),
            "xCm": round(xw, 2),
            "yCm": round(yw, 2),
            "surfaceZCm": round(zw, 2),
            "tcpZCm": round(tel.tcp_world_cm[2], 2),
            "verticalGapCm": round(tel.tcp_world_cm[2] - zw, 2),
            "confidence": "high",
        }

    def _cam_base_extrinsic(self, arm_id: str, cam_uid: str | None) -> tuple[tuple[float, ...], ...] | None:
        """Compute 4x4 T_base_cam (OpenCV camera axes -> arm base frame, translation in cm)."""
        if not cam_uid or not isinstance(self._last_obs, dict):
            return None
        sp = self._last_obs.get("sensor_param", {}).get(cam_uid)
        if not isinstance(sp, dict) or "cam2world_gl" not in sp:
            return None
        try:
            c2w = sp["cam2world_gl"]
            c2w = c2w.cpu().numpy() if hasattr(c2w, "cpu") else self._np.asarray(c2w)
            if c2w.ndim == 3:
                c2w = c2w[0]
            # Convert OpenGL camera (+x right, +y up, -z forward) to OpenCV (+x right, +y down, +z forward)
            cv_to_gl = self._np.diag([1.0, -1.0, -1.0, 1.0])
            c2w_cv = c2w @ cv_to_gl
            desc = self.arm_descriptors[arm_id]
            r_bw = self._np.array(desc.rot_base_world, dtype=self._np.float64)
            t_wb_cm = self._np.array(desc.base_pos_cm, dtype=self._np.float64)
            r_bc = r_bw @ c2w_cv[:3, :3]
            t_wc_cm = c2w_cv[:3, 3] * 100.0
            t_bc_cm = r_bw @ (t_wc_cm - t_wb_cm)
            return (
                (float(r_bc[0, 0]), float(r_bc[0, 1]), float(r_bc[0, 2]), float(t_bc_cm[0])),
                (float(r_bc[1, 0]), float(r_bc[1, 1]), float(r_bc[1, 2]), float(t_bc_cm[1])),
                (float(r_bc[2, 0]), float(r_bc[2, 1]), float(r_bc[2, 2]), float(t_bc_cm[2])),
                (0.0, 0.0, 0.0, 1.0),
            )
        except Exception:
            return None

    def _build_arm_calibration(self, arm_id: str, cam_uid: str | None) -> CameraCalibration | None:
        if not cam_uid or not isinstance(self._last_obs, dict):
            return None
        sp = self._last_obs.get("sensor_param", {}).get(cam_uid)
        sd = self._last_obs.get("sensor_data", {}).get(cam_uid)
        t_bc = self._cam_base_extrinsic(arm_id, cam_uid)
        if not isinstance(sp, dict) or "intrinsic_cv" not in sp or t_bc is None:
            return None
        try:
            K = sp["intrinsic_cv"]
            K = K.cpu().numpy() if hasattr(K, "cpu") else self._np.asarray(K)
            if K.ndim == 3:
                K = K[0]
            rgb = sd.get("rgb") if isinstance(sd, dict) else None
            arr = (rgb.cpu().numpy() if hasattr(rgb, "cpu") else self._np.asarray(rgb)) if rgb is not None else None
            if arr is not None and arr.ndim == 4:
                arr = arr[0]
            h, w = (int(arr.shape[0]), int(arr.shape[1])) if arr is not None else (256, 256)
            return CameraCalibration(
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
                width=w,
                height=h,
                T_base_cam=t_bc,
                calibration_version=f"dual-{arm_id}-{cam_uid}",
            )
        except Exception:
            return None

    def render_arm_mosaic_b64(self, arm_id: str, *, include_base_depth: bool = False) -> str:
        desc = self.arm_descriptors[arm_id]
        base_rgb = self._extract_camera_rgb("base_camera")
        wrist_rgb = self._extract_camera_rgb(desc.wrist_camera_uid)
        tel = self.get_arm_telemetry(arm_id)
        wrist_ext = self._cam_base_extrinsic(arm_id, desc.wrist_camera_uid)
        base_ext = self._cam_base_extrinsic(arm_id, "base_camera")
        wrist_cal = self._build_arm_calibration(arm_id, desc.wrist_camera_uid)

        precomputed_height_tile = None
        if include_base_depth:
            depth_rgb = self._render_base_depth_rgb()
            if depth_rgb is not None:
                try:
                    from PIL import Image

                    precomputed_height_tile = Image.fromarray(depth_rgb, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR)
                except Exception:
                    precomputed_height_tile = None

        obs_stub = {
            "cameraViews": {
                "hand_camera": {"rgb": wrist_rgb},
                "base_camera": {"rgb": base_rgb},
            }
        }
        sensor_stub = {
            "eePosCm": list(tel.tcp_base_cm),
            "holdState": "HOLDING" if tel.grasped else "OPEN",
            "tcpClearanceCm": max(0.0, round(tel.tcp_world_cm[2], 1)),
        }
        raw_stub = {
            "imageSize": 256,
            "calibration": wrist_cal,
            "cameraExtrinsics": {
                "hand_camera": wrist_ext,
                "base_camera": base_ext,
            },
        }
        return mosaic_jpeg_b64(
            obs_stub,
            sensor=sensor_stub,
            raw_observation=raw_stub,
            show_hud=True,
            include_base_depth=include_base_depth,
            precomputed_height_tile=precomputed_height_tile,
        )

    def render_brain_triview_b64(self, *, include_base_depth: bool = False) -> str:
        base_rgb = self._extract_camera_rgb("base_camera")
        left_rgb = self._extract_camera_rgb(self.arm_descriptors["left"].wrist_camera_uid)
        right_rgb = self._extract_camera_rgb(self.arm_descriptors["right"].wrist_camera_uid)
        tiles: list[tuple[str, Any]] = [
            ("BASE", base_rgb),
            ("LEFT WRIST", left_rgb),
            ("RIGHT WRIST", right_rgb),
        ]
        if include_base_depth:
            tiles.append(("BASE DEPTH Z", self._render_base_depth_rgb()))
        return _encode_jpeg_tiles(tiles, tile_size=256)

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
