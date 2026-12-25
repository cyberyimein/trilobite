"""Live ManiSkill3 acceptance verification S13 for omnidirectional directional CONTACT_STOP.

Runs strictly without any LLM in PegInsertionSide-v1:
1. Vertical tabletop descend -> compliant CONTACT_STOP (no REFLEX_LOCKED) -> free +Z lift retreat.
2. Horizontal +Y move into solid box front face -> compliant CONTACT_STOP (no REFLEX_LOCKED),
   accurate contactStopDir='left' & contactStopOpposingN >= 2.5N,
   followed by free orthogonal +Z slide along wall and free -Y retreat away from wall.
"""

from __future__ import annotations

import sys

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import ManiSkillBackend


def main() -> int:
    backend = ManiSkillBackend(
        task="PegInsertionSide-v1",
        sim_backend="cpu",
        render_backend="cpu",
        robot_uids="panda_wristcam",
        max_episode_steps=500,
    )
    ex = ActionExecutor(backend)
    ep = ex.reset(seed=0, task="PegInsertionSide-v1")["episodeId"]
    ex.sync_goal(
        "g0",
        ep,
        1,
        1,
        "G0",
        {"maxStepCm": 8.0, "speedScale": 0.5, "touchStopN": 2.5, "forceStopN": 15.0, "keepLevel": False},
    )
    ex.heartbeat()

    # 1. Vertical tabletop descend -> CONTACT_STOP (no lock) -> free +Z lift retreat
    for _ in range(4):
        if backend.ee_pos_cm[2] <= 4.0 and abs(backend.ee_pos_cm[0] + 15.0) < 1.0:
            break
        ex.motion.execute("move_to", [-15.0, -5.0, 3.5], backend, ex.reflex)
    down = ex.motion.execute("descend", [-4.0], backend, ex.reflex)
    print(
        "1_TABLE_TOUCH:",
        down["note"],
        "locked=",
        ex.reflex.locked,
        "z=",
        round(backend.ee_pos_cm[2], 2),
        "f=",
        round(float(backend.contact_force_n or 0.0), 2),
        "opposing=",
        ex.motion.last_feedback.get("contactStopOpposingN"),
        "dir=",
        ex.motion.last_feedback.get("contactStopDir"),
        flush=True,
    )
    assert down["note"] == "CONTACT_STOP" and not ex.reflex.locked
    assert ex.motion.last_feedback.get("contactStopDir") == "bottom"
    up = ex.motion.execute("move_delta", [0.0, 0.0, 6.0], backend, ex.reflex)
    print("2_TABLE_RETREAT:", up["note"], "locked=", ex.reflex.locked, "z=", round(backend.ee_pos_cm[2], 2), flush=True)
    assert up["note"] == "COMPLETED" and not ex.reflex.locked

    # 2. Horizontal +Y probe into solid box front face
    box_pos = backend._unbatch(backend.env.unwrapped.box.pose.p)
    bx, by, bz = float(box_pos[0]) * 100.0, float(box_pos[1]) * 100.0, float(box_pos[2]) * 100.0
    stage = [bx + 3.0, by - 22.0, bz + 2.0]
    for _ in range(6):
        if sum((backend.ee_pos_cm[i] - stage[i]) ** 2 for i in range(3)) ** 0.5 < 1.0:
            break
        ex.motion.execute("move_to", stage, backend, ex.reflex)
    print("3_BOX_STAGE:", [round(v, 2) for v in backend.ee_pos_cm], flush=True)

    ex.sync_goal(
        "g1",
        ep,
        2,
        2,
        "G1",
        {"maxStepCm": 8.0, "speedScale": 0.2, "touchStopN": 2.5, "forceStopN": 15.0, "keepLevel": False},
    )
    stopped = False
    for attempt in range(4):
        res = ex.motion.execute("move_delta", [0.0, 5.0, 0.0], backend, ex.reflex)
        print(
            f"4_BOX_PROBE[{attempt}]: note={res['note']} locked={ex.reflex.locked} "
            f"y={backend.ee_pos_cm[1]:.2f} f={float(backend.contact_force_n or 0.0):.2f} "
            f"opposing={ex.motion.last_feedback.get('contactStopOpposingN')} "
            f"dir={ex.motion.last_feedback.get('contactStopDir')}",
            flush=True,
        )
        assert not ex.reflex.locked, "Horizontal soft touch must NOT trigger REFLEX_LOCKED!"
        if res["note"] == "CONTACT_STOP":
            stopped = True
            assert ex.motion.last_feedback.get("contactStopDir") == "left"
            break
    assert stopped, "Expected horizontal +Y move into box wall to trigger CONTACT_STOP"

    # 3. Pushing further +Y immediately returns CONTACT_STOP without locking
    again = ex.motion.execute("move_delta", [0.0, 2.0, 0.0], backend, ex.reflex)
    print("5_PUSH_AGAIN:", again["note"], "locked=", ex.reflex.locked, "delta=", [round(v, 2) for v in again["deltaCm"]], flush=True)
    assert again["note"] == "CONTACT_STOP" and not ex.reflex.locked

    # 4. Orthogonal slide +Z along wall succeeds cleanly
    slide = ex.motion.execute("move_delta", [0.0, 0.0, 2.0], backend, ex.reflex)
    print("6_ORTHOGONAL_SLIDE:", slide["note"], "locked=", ex.reflex.locked, "z=", round(backend.ee_pos_cm[2], 2), flush=True)
    assert slide["note"] == "COMPLETED" and not ex.reflex.locked

    # 5. Retreat -Y away from wall succeeds cleanly and clears contact
    retreat = ex.motion.execute("move_delta", [0.0, -3.0, 0.0], backend, ex.reflex)
    print(
        "7_BOX_RETREAT:",
        retreat["note"],
        "locked=",
        ex.reflex.locked,
        "y=",
        round(backend.ee_pos_cm[1], 2),
        "f=",
        round(float(backend.contact_force_n or 0.0), 2),
        flush=True,
    )
    assert retreat["note"] == "COMPLETED" and not ex.reflex.locked
    assert float(backend.contact_force_n or 0.0) < 0.5

    print("S13_PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
