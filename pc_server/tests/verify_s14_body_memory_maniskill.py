"""Live ManiSkill3 acceptance verification S14 for Body Memory (Body Schema + Auto RGB-D Held Object).

Runs strictly without any LLM in PegInsertionSide-v1:
1. Moves open gripper over the peg, grasps it with ZERO Brain spatial_memory_patch.
2. Verifies BodyMemory automatically segments the peg from pre-grasp RGB-D (no ground truth read by BodyMemory!)
   and computes elongated longAxisBase + endpointA/B matching the real peg pose.
3. Lifts and rotates wrist +90 deg -> verifies BodyMemory rigidly updates longAxisBase & endpoints to match
   the rotated physical peg without any visual re-measurement.
4. Releases -> verifies heldObject clears cleanly.
"""

from __future__ import annotations

import json
import math
import sys

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import ManiSkillBackend
from pc_server.rotation_utils import rpy_to_matrix


def main() -> int:
    backend = ManiSkillBackend(
        task="PegInsertionSide-v1",
        sim_backend="cpu",
        render_backend="cpu",
        robot_uids="panda_wristcam",
        max_episode_steps=400,
    )
    ex = ActionExecutor(backend)
    ep = ex.reset(seed=0, task="PegInsertionSide-v1")["episodeId"]
    ex.sync_goal("g0", ep, 1, 1, "G0", {"maxStepCm": 8.0, "speedScale": 0.6, "keepLevel": False})
    ex.heartbeat()

    # Only the test harness reads env.peg.pose to command the scripted grasp & score accuracy;
    # BodyMemory itself never touches env.peg and only sees pre-grasp RGB-D + forward kinematics!
    env = backend.env.unwrapped
    peg_p = backend._unbatch(env.peg.pose.p)
    peg_q = backend._unbatch(env.peg.pose.q)
    px, py, pz = float(peg_p[0]) * 100.0, float(peg_p[1]) * 100.0, float(peg_p[2]) * 100.0
    peg_rpy = backend._quaternion_to_rpy(list(peg_q))
    peg_rot0 = rpy_to_matrix(peg_rpy)
    peg_axis0 = (peg_rot0[0][0], peg_rot0[1][0], peg_rot0[2][0])
    peg_yaw = math.degrees(math.atan2(peg_axis0[1], peg_axis0[0]))
    print(f"TEST_GT_PEG: pos=({px:.1f},{py:.1f},{pz:.1f}) yaw={peg_yaw:.1f}deg axis0={[round(v,3) for v in peg_axis0]}", flush=True)

    # Move above peg at z=16 cm so wrist & base RGB-D clearly see the peg, capture observation
    for _ in range(5):
        if math.hypot(backend.ee_pos_cm[0] - px, backend.ee_pos_cm[1] - py) < 0.8 and abs(backend.ee_pos_cm[2] - 16.0) < 0.8:
            break
        ex.motion.execute("move_to", [px, py, 16.0], backend, ex.reflex)
    # Align jaw closing axis perpendicular to peg long axis (col1 = jaw_axis -> align col0 = peg_axis)
    dyaw = ((peg_yaw - backend.ee_rpy_deg[2] + 180.0) % 360.0) - 180.0
    if abs(dyaw) > 90.0:
        dyaw = dyaw - 180.0 if dyaw > 0 else dyaw + 180.0
    if abs(dyaw) > 2.0:
        ex.motion.execute("rotate", [dyaw], backend, ex.reflex)

    # Capture unobstructed pre-grasp observation at z=16 cm (just like real Cerebellum before descending!)
    obs_high = ex.capture_observation()
    print("PRE_GRASP_OBS:", obs_high["observationId"], "pos=", [round(v, 2) for v in backend.ee_pos_cm], flush=True)

    # Descend to peg midpoint (z = 2.6 cm) and grip hold via ActionExecutor (with EMPTY WorldMemory!)
    for _ in range(4):
        if backend.ee_pos_cm[2] <= 3.0:
            break
        ex.motion.execute("move_to", [px, py, 2.6], backend, ex.reflex)
    obs_low = ex.capture_observation()
    grip_cmd = {
        "episodeId": ep,
        "epoch": 1,
        "goalId": "G0",
        "batchId": "b1",
        "id": 1,
        "observationId": obs_low["observationId"],
        "validForMs": 5000,
        "dependsOn": [],
        "requires": {},
        "op": "grip",
        "args": ["hold", "normal"],
    }
    grip_rcpt = ex.submit_opcode(grip_cmd)
    print("GRIP_RECEIPT:", grip_rcpt["status"], grip_rcpt["note"], flush=True)
    assert grip_rcpt["status"] == "COMPLETED" and grip_rcpt["note"] == "HOLDING"

    obs_held = ex.capture_observation()
    bm0 = obs_held["sensor"]["bodyMemory"]
    ho0 = bm0["heldObject"]
    print("BODY_AFTER_GRASP:", json.dumps(bm0), flush=True)
    assert ho0 is not None, "BodyMemory must auto-populate heldObject on grasp!"
    assert ho0["shape"] == "elongated", f"Expected elongated peg, got {ho0}"
    assert ho0["longAxisBase"] is not None

    # Compare auto-estimated axis vs true peg axis (unsigned angle)
    est0 = ho0["longAxisBase"]
    dot0 = abs(sum(est0[i] * peg_axis0[i] for i in range(3)))
    err0_deg = math.degrees(math.acos(min(1.0, dot0)))
    print(f"AXIS_ERR_AT_GRASP: {err0_deg:.2f} deg (len={ho0.get('lengthCm')} cm)", flush=True)
    assert err0_deg < 12.0, f"Auto RGB-D peg axis error too large: {err0_deg:.2f} deg"

    # Lift +10 cm and rotate +90 deg -> check rigid-body tracking against real rotated peg!
    ex.motion.execute("move_delta", [0.0, 0.0, 10.0], backend, ex.reflex)
    ex.motion.execute("rotate", [90.0], backend, ex.reflex)
    obs_rot = ex.capture_observation()
    bm1 = obs_rot["sensor"]["bodyMemory"]
    ho1 = bm1["heldObject"]

    peg_q1 = backend._unbatch(env.peg.pose.q)
    peg_rot1 = rpy_to_matrix(backend._quaternion_to_rpy(list(peg_q1)))
    peg_axis1 = (peg_rot1[0][0], peg_rot1[1][0], peg_rot1[2][0])
    est1 = ho1["longAxisBase"]
    dot1 = abs(sum(est1[i] * peg_axis1[i] for i in range(3)))
    err1_deg = math.degrees(math.acos(min(1.0, dot1)))
    print(
        f"AFTER_LIFT_ROT90: rotSinceGrasp={ho1['rotSinceGraspDeg']}deg "
        f"est_axis={est1} gt_axis={[round(v, 3) for v in peg_axis1]} err={err1_deg:.2f}deg "
        f"endA={ho1.get('endpointACm')} endB={ho1.get('endpointBCm')}",
        flush=True,
    )
    assert err1_deg < 15.0, f"Post-rotation rigid tracking axis error too large: {err1_deg:.2f} deg"

    # Release and verify heldObject clears
    rel_cmd = {
        "episodeId": ep,
        "epoch": 1,
        "goalId": "G0",
        "batchId": "b2",
        "id": 2,
        "observationId": obs_rot["observationId"],
        "validForMs": 5000,
        "dependsOn": [],
        "requires": {},
        "op": "grip",
        "args": ["release"],
    }
    ex.submit_opcode(rel_cmd)
    obs_rel = ex.capture_observation()
    assert obs_rel["sensor"]["bodyMemory"]["heldObject"] is None, "heldObject must clear on release"
    print("S14_PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
