"""Probe ManiSkill3 dual-arm environments (TwoRobotStackCube-v1, TwoRobotPickCube-v1).

Records agents_dict UIDs, base poses, TCP poses, joint names, cameras, action space,
control/sim frequencies, and verifies single-arm motion isolation (move one arm, other stays still).
"""

from __future__ import annotations

import json
import sys
from typing import Any

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np


def probe_task(task: str, robot_uids: Any = None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "obs_mode": "rgbd",
        "control_mode": "pd_ee_delta_pose",
        "sim_backend": "cpu",
        "render_backend": "cpu",
    }
    if robot_uids is not None:
        kwargs["robot_uids"] = robot_uids
    env = gym.make(task, **kwargs)
    try:
        obs, _ = env.reset(seed=0)
        u = env.unwrapped
        agents = getattr(u.agent, "agents_dict", None)
        agent_info: dict[str, Any] = {}
        if isinstance(agents, dict):
            for uid, ag in agents.items():
                bp = ag.robot.pose.p.cpu().numpy()[0].tolist()
                bq = ag.robot.pose.q.cpu().numpy()[0].tolist()
                tcp_p = ag.tcp.pose.p.cpu().numpy()[0].tolist() if hasattr(ag, "tcp") else None
                tcp_q = ag.tcp.pose.q.cpu().numpy()[0].tolist() if hasattr(ag, "tcp") else None
                qpos = ag.robot.get_qpos().cpu().numpy()[0].tolist()
                jnames = [j.name for j in ag.robot.active_joints]
                agent_info[uid] = {
                    "base_p_m": [round(float(v), 4) for v in bp],
                    "base_q_wxyz": [round(float(v), 4) for v in bq],
                    "tcp_p_m": [round(float(v), 4) for v in tcp_p] if tcp_p else None,
                    "tcp_q_wxyz": [round(float(v), 4) for v in tcp_q] if tcp_q else None,
                    "qpos_len": len(qpos),
                    "joints": jnames,
                    "action_shape": list(env.action_space[uid].shape) if isinstance(env.action_space, gym.spaces.Dict) else list(env.action_space.shape),
                }

        sd = obs.get("sensor_data", {}) if isinstance(obs, dict) else {}
        sp = obs.get("sensor_param", {}) if isinstance(obs, dict) else {}
        cameras = {
            cam: {k: list(v.shape) for k, v in data.items() if hasattr(v, "shape")}
            for cam, data in sd.items()
        }

        motion_check: dict[str, Any] = {}
        if isinstance(agents, dict) and isinstance(env.action_space, gym.spaces.Dict):
            keys = list(agents.keys())
            for active_uid in keys:
                obs_r, _ = env.reset(seed=0)
                p0 = {k: agents[k].tcp.pose.p.cpu().numpy()[0].tolist() for k in keys}
                q0 = {k: agents[k].robot.get_qpos().cpu().numpy()[0].tolist() for k in keys}
                act = {k: np.zeros(env.action_space[k].shape, dtype=np.float32) for k in keys}
                for k in keys:
                    act[k][-1] = 1.0  # hold open gripper
                act[active_uid][0] = 0.5  # +X delta on active arm only
                for _ in range(5):
                    env.step(act)
                p1 = {k: agents[k].tcp.pose.p.cpu().numpy()[0].tolist() for k in keys}
                q1 = {k: agents[k].robot.get_qpos().cpu().numpy()[0].tolist() for k in keys}
                motion_check[f"move_{active_uid}"] = {
                    k: {
                        "tcp_delta_cm": [round((p1[k][i] - p0[k][i]) * 100.0, 3) for i in range(3)],
                        "max_q_delta_rad": round(max(abs(q1[k][i] - q0[k][i]) for i in range(len(q0[k]))), 4),
                    }
                    for k in keys
                }

        eval_out = u.evaluate()
        eval_clean = {
            k: bool(v.item()) if hasattr(v, "item") else v
            for k, v in eval_out.items()
        } if isinstance(eval_out, dict) else str(eval_out)

        return {
            "task": task,
            "robot_uids": str(getattr(u, "robot_uids", None)),
            "agent_type": type(u.agent).__name__,
            "action_space_type": type(env.action_space).__name__,
            "max_episode_steps": getattr(env, "_max_episode_steps", None),
            "sim_freq": getattr(u, "sim_freq", None),
            "control_freq": getattr(u, "control_freq", None),
            "agents": agent_info,
            "cameras": cameras,
            "sensor_param_keys": list(sp.keys()),
            "motion_check": motion_check,
            "evaluate_initial": eval_clean,
        }
    finally:
        env.close()


def main() -> None:
    tasks = sys.argv[1:] or ["TwoRobotStackCube-v1"]
    for task in tasks:
        if ":" in task:
            tname, uids_str = task.split(":", 1)
            uids = tuple(uids_str.split(","))
            res = probe_task(tname, robot_uids=uids)
        else:
            res = probe_task(task)
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
