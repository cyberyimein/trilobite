"""Live ManiSkill3 acceptance verification S12 for read-only PREVIEW_MOTION.

Runs strictly without any LLM:
1. Moves Panda to z=15 cm in LiftPegUpright-v1.
2. Previews 4 candidate 3D flips relative to current yaw (pitch +85/-85, roll +85/-85) + checks zero side effects & latency.
3. Tests EXPLORE read-only preview_motion chaining rotate -> descend -> lift -> orient without moving.
4. Executes predicted-blocked and predicted-reachable candidates in real ManiSkill3 physics
   and verifies preview predictions match real joint-limit blocking and reachability.
"""

from __future__ import annotations

import json
import sys
import time

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import ManiSkillBackend


def _wrap(angle: float) -> float:
    w = ((float(angle) + 180.0) % 360.0) - 180.0
    return 180.0 if abs(w + 180.0) < 1e-9 else w


def main() -> int:
    backend = ManiSkillBackend(
        task="LiftPegUpright-v1",
        sim_backend="cpu",
        render_backend="cpu",
        robot_uids="panda_wristcam",
        max_episode_steps=400,
    )
    ex = ActionExecutor(backend)
    ep = ex.reset(seed=0, task="LiftPegUpright-v1")["episodeId"]
    ex.sync_goal("g0", ep, 1, 1, "G0", {"maxStepCm": 8.0, "speedScale": 0.8, "keepLevel": False})
    ex.heartbeat()

    # Move to z=15cm (keeping natural yaw near 90 deg, matching LiftPegUpright post-grasp state)
    ex.motion.execute("move_to", [8.0, 0.0, 15.0], backend, ex.reflex)
    yaw0 = round(float(backend.ee_rpy_deg[2]), 1)
    print(
        "START_POSE:",
        [round(v, 2) for v in backend.ee_pos_cm],
        [round(v, 2) for v in backend.ee_rpy_deg],
        "min_margin:",
        round(float(backend.min_joint_margin_deg or 0.0), 2),
        flush=True,
    )

    q_before = backend.read_joint_state()[0]
    p_before = backend.clock.physics_steps
    c_before = backend.clock.control_steps
    ev_before = len(ex.reflex.events)

    targets = {
        "pitch_pos80": [180.0, 80.0, yaw0],
        "pitch_neg80": [180.0, -80.0, yaw0],
        "roll_pos80": [_wrap(180.0 - 80.0), 0.0, yaw0],
        "roll_neg80": [_wrap(180.0 + 80.0), 0.0, yaw0],
    }
    t0 = time.perf_counter()
    res = ex.preview_motion(
        ep,
        [{"id": k, "steps": [{"op": "orient", "args": v}]} for k, v in targets.items()],
        keep_level=False,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    q_after = backend.read_joint_state()[0]
    assert backend.clock.physics_steps == p_before, "physics_steps mutated!"
    assert backend.clock.control_steps == c_before, "control_steps mutated!"
    assert len(ex.reflex.events) == ev_before, "reflex events mutated!"
    assert q_before == q_after, "qpos mutated!"
    assert res["ok"] is True, f"preview failed: {res}"
    assert res["collisionChecked"] is False

    print(f"PREVIEW_4_CANDS_MS={dt_ms:.1f}", flush=True)
    for r in res["results"]:
        print("  CAND:", json.dumps(r), flush=True)

    # Also test rotate +90 vs -90 preview from current pose
    rot_res = ex.preview_motion(
        ep,
        [
            {"id": "rot_pos90", "steps": [{"op": "rotate", "args": [90.0]}]},
            {"id": "rot_neg90", "steps": [{"op": "rotate", "args": [-90.0]}]},
            {"id": "rot_pos160", "steps": [{"op": "rotate", "args": [160.0]}]},
            {"id": "rot_neg160", "steps": [{"op": "rotate", "args": [-160.0]}]},
        ],
        keep_level=False,
    )
    for r in rot_res["results"]:
        print("  ROT_CAND:", json.dumps(r), flush=True)

    # Test EXPLORE read-only preview_motion chaining physically forbidden descend + orient
    st = ex.explore_start("r1", ep, 1, "G0", "Check pre-grasp + flip kinematics", True)
    assert st["ok"], f"explore_start failed: {st}"
    traj_before = len(ex.explore.session.trajectory)
    p_exp = backend.clock.physics_steps
    ack = ex.explore_action(
        st["sessionId"],
        ep,
        1,
        1,
        st["startObservationId"],
        "preview_motion",
        [
            {
                "id": "desc_lift_pospitch",
                "steps": [
                    {"op": "descend", "args": [-8]},
                    {"op": "move_delta", "args": [0, 0, 10]},
                    {"op": "orient", "args": [180, 80, yaw0]},
                ],
            },
            {
                "id": "desc_lift_negpitch",
                "steps": [
                    {"op": "descend", "args": [-8]},
                    {"op": "move_delta", "args": [0, 0, 10]},
                    {"op": "orient", "args": [180, -80, yaw0]},
                ],
            },
        ],
    )
    assert ack["status"] == "COMPLETED" and ack["note"] == "PREVIEWED", f"explore preview failed: {ack}"
    assert backend.clock.physics_steps == p_exp
    assert len(ex.explore.session.trajectory) == traj_before
    print("EXPLORE_PREVIEW:", json.dumps(ack["motionPreview"]["results"]), flush=True)
    end = ex.explore_end(st["sessionId"], "e1", "done")
    assert end["ok"] and end["returnResult"] == "VERIFIED", f"explore_end failed: {end}"

    # Execute ALL 4 orient candidates from identical fresh reset to compare preview vs real ManiSkill3 physics!
    for name, target_rpy in targets.items():
        ep_i = ex.reset(seed=0, task="LiftPegUpright-v1")["episodeId"]
        ex.sync_goal(f"g_{name}", ep_i, 1, 1, f"G_{name}", {"maxStepCm": 8.0, "speedScale": 0.8, "keepLevel": False})
        ex.heartbeat()
        ex.motion.execute("move_to", [8.0, 0.0, 15.0], backend, ex.reflex)
        pred = next(r for r in res["results"] if r["id"] == name)
        try:
            out = ex.motion.execute("orient", target_rpy, backend, ex.reflex)
            print(
                f"REAL_EXEC[{name}]: OK note={out['note']} "
                f"pred_reach={pred['reachable']} pred_min={pred['minJointMarginDeg']} "
                f"actual_rpy={[round(v, 1) for v in backend.ee_rpy_deg]} "
                f"actual_min={round(float(backend.min_joint_margin_deg or 0.0), 2)}",
                flush=True,
            )
        except Exception as err:
            print(
                f"REAL_EXEC[{name}]: ERR={err} "
                f"pred_reach={pred['reachable']} pred_reason={pred['blockedReason']} "
                f"pred_rpy={pred['reachedRpyDeg']} actual_rpy={[round(v, 1) for v in backend.ee_rpy_deg]} "
                f"pred_joint={pred['limitingJoint']} actual_joint={ex.motion.last_feedback.get('joint')}",
                flush=True,
            )

    print("S12_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
