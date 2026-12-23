"""Phase 0 calibration checks and a scripted Phase 1 pick trial."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

from .action_executor import ActionExecutor
from .maniskill_env import ManiSkillBackend, MockSimBackend
from .motion_controller import MotionController
from .simulation_clock import SimulationClock


def _clock_calibration() -> list[dict[str, Any]]:
    results = []
    for mode, scale in (("paused", 1.0), ("real_time", 1.0), ("scaled_time", 0.25)):
        clock = SimulationClock(mode=mode, scale=scale, max_control_steps=50)
        clock.advance_wall_time(1000.0)
        results.append({"mode": mode, "scale": clock.scale, "controlStepsAfter1sIdle": clock.control_steps, "physicsSteps": clock.physics_steps, "simulationTimeMs": clock.simulation_time_ms})
    return results


def _projection_calibration() -> list[dict[str, Any]]:
    results = []
    for yaw in (0.0, 90.0):
        for height in (15.0, 25.0):
            backend = MockSimBackend(seed=17)
            backend.reset("calibration")
            backend.set_tcp_pose((1.0, -2.0, height), yaw_deg=yaw)
            target = (3.25, 0.75, 1.5)
            backend.set_cube_pose(target)
            observation = backend.capture_observation()
            calibration = observation["calibration"]
            u, v = calibration.project_base_point(target)
            controller = MotionController(max_step_cm=10.0)
            dx, dy, _ = controller.align_pixel(u, v, observation)
            expected_dx, expected_dy = target[0] - 1.0, target[1] + 2.0
            error_cm = math.hypot(dx - expected_dx, dy - expected_dy)
            results.append({"yawDeg": yaw, "tcpHeightCm": height, "pixel": [u, v], "projectionErrorCm": error_cm, "pass": error_cm < 0.1})
    return results


def _scripted_pick(backend: MockSimBackend | ManiSkillBackend) -> dict[str, Any]:
    executor = ActionExecutor(backend)
    reset = executor.reset("phase1-script", seed=17)
    episode_id = reset["episodeId"]
    executor.sync_goal("phase1-goal", episode_id, 1, 1, "pick-cube", {"maxStepCm": 8.0, "holdProfile": "normal"})
    next_id = 0
    previous_id: int | None = None

    def run(op: str, args: list[Any], requires: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal next_id, previous_id
        next_id += 1
        observation = executor.last_observation
        command = {
            "episodeId": episode_id,
            "epoch": 1,
            "goalId": "pick-cube",
            "batchId": "phase1",
            "id": next_id,
            "observationId": observation["observationId"],
            "validForMs": 2000,
            "dependsOn": [] if previous_id is None else [previous_id],
            "requires": requires or {},
            "op": op,
            "args": args,
        }
        previous_id = next_id
        return executor.submit_opcode(command)

    if isinstance(backend, MockSimBackend):
        observation = reset["observation"]
        align = run("align_pixel", [observation["calibration"].cx, observation["calibration"].cy])
        descend = run("descend", [-8.0])
    else:
        cube = getattr(backend.env, "cube", None)
        pose = getattr(cube, "pose", None)
        position = backend._plain(getattr(pose, "p", None))
        if isinstance(position, list) and position and isinstance(position[0], list):
            position = position[0]
        if not isinstance(position, (list, tuple)) or len(position) < 3:
            raise RuntimeError("The selected ManiSkill task does not expose a cube pose for the scripted pick.")
        above_cube = (float(position[0]) * 100.0, float(position[1]) * 100.0, float(position[2]) * 100.0 + 6.0)
        align = {"status": "COMPLETED", "note": "ORACLE_TARGET_FOR_CALIBRATION"}
        for _ in range(12):
            current = backend.ee_pos_cm
            if math.dist(current, above_cube) <= 0.5:
                break
            align = run("move_to", list(above_cube))
            if align["status"] != "COMPLETED":
                break
        descend = run("descend", [-4.0])
    grasp = run("grip", ["hold", "normal"])
    lift = run("move_delta", [0.0, 0.0, 3.0], {"holdState": "HOLDING"})
    held = executor.reflex.hold_state.value == "HOLDING"
    if isinstance(backend, MockSimBackend):
        cube_pose = list(backend.cube_pose_cm)
        lifted = backend.cube_pose_cm[2] > backend.cube_initial_pose_cm[2]
    else:
        cube = getattr(backend.env, "cube", None)
        cube_position = backend._plain(getattr(getattr(cube, "pose", None), "p", (0.0, 0.0, 0.0)))
        if isinstance(cube_position, list) and cube_position and isinstance(cube_position[0], list):
            cube_position = cube_position[0]
        cube_pose = [float(value) * 100.0 for value in cube_position[:3]]
        lifted = held and lift["status"] == "COMPLETED"
    return {
        "receipts": [align, descend, grasp, lift],
        "holdState": executor.reflex.hold_state.value,
        "cubePoseCm": cube_pose,
        "pass": all(receipt["status"] == "COMPLETED" for receipt in (align, descend, grasp, lift)) and held and lifted,
    }


def _phase4_runner(executor: ActionExecutor, episode_id: str, *, goal_id: str = "phase4-goal"):
    next_id = 0

    def run(op: str, args: list[Any], requires: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal next_id
        next_id += 1
        observation = executor.last_observation
        command = {
            "episodeId": episode_id,
            "epoch": 1,
            "goalId": goal_id,
            "batchId": "phase4-benchmark",
            "id": next_id,
            "observationId": observation["observationId"],
            "validForMs": 2000,
            "dependsOn": [],
            "requires": requires or {},
            "op": op,
            "args": args,
        }
        return executor.submit_opcode(command)

    return run


def _run_phase4_calibration() -> dict[str, Any]:
    eccentric_backend = MockSimBackend(seed=29)
    eccentric_executor = ActionExecutor(eccentric_backend)
    eccentric_episode = eccentric_executor.reset(task="PickCube-v1", seed=29)["episodeId"]
    eccentric_executor.sync_goal("phase4-eccentric", eccentric_episode, 1, 1, "phase4-goal", {"holdProfile": "normal"})
    eccentric_backend.inject_eccentric_alignment(0.6)
    eccentric_run = _phase4_runner(eccentric_executor, eccentric_episode)
    eccentric_run("descend", [-8.0])
    eccentric_hold = eccentric_run("grip", ["hold", "normal"])
    eccentric_pass = bool(
        eccentric_hold["status"] == "COMPLETED"
        and eccentric_executor.reflex.hold_state.value == "HOLDING"
        and eccentric_backend.seating_shift_total_cm <= 1.5
    )

    recover_backend = MockSimBackend(seed=29)
    recover_executor = ActionExecutor(recover_backend)
    recover_episode = recover_executor.reset(task="PickCube-v1", seed=29)["episodeId"]
    recover_executor.sync_goal("phase4-recover", recover_episode, 1, 1, "phase4-goal", {"holdProfile": "fragile"})
    recover_run = _phase4_runner(recover_executor, recover_episode)
    recover_run("descend", [-8.0])
    recover_hold = recover_run("grip", ["hold", "fragile"])
    recover_backend.inject_transient_slip(duration_ms=100.0, force_fraction=0.2)
    recover_move = recover_run("move_delta", [1.0, 0.0, 0.0], {"holdState": "HOLDING"})
    response_latency = recover_executor.reflex.metrics["responseLatencyMs"]
    recover_pass = bool(
        recover_hold.get("note") == "HOLDING"
        and recover_move["status"] == "COMPLETED"
        and recover_executor.reflex.hold_state.value == "HOLDING"
        and recover_executor.reflex.commanded_squeeze_target_n <= 3.0
        and response_latency is not None
        and 0.0 < float(response_latency) <= 150.0
    )

    severe_backend = MockSimBackend(seed=29)
    severe_executor = ActionExecutor(severe_backend)
    severe_episode = severe_executor.reset(task="PickCube-v1", seed=29)["episodeId"]
    severe_executor.sync_goal("phase4-severe", severe_episode, 1, 1, "phase4-goal", {"holdProfile": "normal"})
    severe_run = _phase4_runner(severe_executor, severe_episode)
    severe_run("descend", [-8.0])
    severe_hold = severe_run("grip", ["hold", "normal"])
    severe_backend.inject_severe_slip(force_fraction=0.1)
    severe_move = severe_run("move_delta", [5.0, 0.0, 0.0], {"holdState": "HOLDING"})
    severe_pass = bool(
        severe_hold.get("note") == "HOLDING"
        and severe_move["status"] == "FAILED"
        and severe_executor.reflex.hold_state.value == "LOST"
        and severe_executor.reflex.metrics["dropCount"] == 1
    )

    degraded_backend = MockSimBackend(seed=29)
    degraded_executor = ActionExecutor(degraded_backend)
    degraded_episode = degraded_executor.reset(task="PickCube-v1", seed=29)["episodeId"]
    degraded_executor.sync_goal("phase4-degraded", degraded_episode, 1, 1, "phase4-goal", {"holdProfile": "normal"})
    degraded_executor.inject_perturbation("force_calibration_failure")
    degraded_run = _phase4_runner(degraded_executor, degraded_episode)
    degraded_run("descend", [-8.0])
    degraded_hold = degraded_run("grip", ["hold", "normal"])
    degraded_backend.inject_severe_slip(force_fraction=0.1)
    degraded_move = degraded_run("move_delta", [1.0, 0.0, 0.0], {"holdState": "HOLDING"})
    degraded_pass = bool(
        degraded_hold.get("note") == "HOLDING"
        and degraded_move["status"] == "COMPLETED"
        and degraded_executor.reflex.degraded_mode == "position_hold_baseline"
        and degraded_executor.reflex.metrics["falseCompensationCount"] == 0
    )

    stack_backend = MockSimBackend(seed=31)
    stack_executor = ActionExecutor(stack_backend)
    stack_episode = stack_executor.reset(task="StackCube-v1", seed=31)["episodeId"]
    stack_executor.sync_goal(
        "phase4-stack",
        stack_episode,
        1,
        1,
        "phase4-goal",
        {"holdProfile": "normal", "keepLevel": True},
    )
    stack_run = _phase4_runner(stack_executor, stack_episode)
    stack_receipts = [
        stack_run("align_pixel", [128.0, 128.0]),
        stack_run("descend", [-8.0]),
        stack_run("grip", ["hold", "normal"]),
        stack_run("move_delta", [0.0, 0.0, 3.0], {"holdState": "HOLDING"}),
        stack_run("move_to", [8.0, 0.0, 12.0], {"holdState": "HOLDING"}),
        stack_run("descend", [-1.0], {"holdState": "HOLDING"}),
        stack_run("grip", ["release"]),
    ]
    stack_evaluation = stack_backend.evaluate()
    stack_pass = bool(all(receipt["status"] == "COMPLETED" for receipt in stack_receipts) and stack_evaluation["success"])

    reflexes = [recover_executor.reflex, severe_executor.reflex, degraded_executor.reflex]
    response_latencies = [
        float(reflex.metrics["responseLatencyMs"])
        for reflex in reflexes
        if reflex.metrics["responseLatencyMs"] is not None
    ]
    return {
        "seed": 29,
        "compensationSuccessCount": sum(int(reflex.metrics["compensationSuccessCount"]) for reflex in reflexes),
        "falseCompensationCount": sum(int(reflex.metrics["falseCompensationCount"]) for reflex in reflexes),
        "dropCount": sum(int(reflex.metrics["dropCount"]) for reflex in reflexes),
        "responseLatencyMs": max(response_latencies) if response_latencies else None,
        "degradedFallbackPass": degraded_pass,
        "stackCubePass": stack_pass,
        "eccentricSeatPass": eccentric_pass,
        "recoverableSlipPass": recover_pass,
        "unrecoverableSlipPass": severe_pass,
        "stackCube": {
            "receipts": stack_receipts,
            "evaluation": stack_evaluation,
        },
    }


def run_calibration(
    mock: bool = True,
    task: str = "PickCube-v1",
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    robot_uids: str = "panda_wristcam",
) -> dict[str, Any]:
    backend: MockSimBackend | ManiSkillBackend
    if mock:
        backend = MockSimBackend(seed=17)
    else:
        backend_options = {
            "sim_backend": sim_backend,
            "render_backend": render_backend,
            "robot_uids": robot_uids,
        }
        backend_options = {key: value for key, value in backend_options.items() if value}
        backend = ManiSkillBackend(task=task, **backend_options)
    return {
        "runtime": "mock" if mock else "mani_skill",
        "task": task if not mock else "MockPickCube",
        "seed": 17,
        "phase0": {
            "clockModes": _clock_calibration(),
            "alignPixel": _projection_calibration() if mock else [{"pass": False, "reason": "real camera calibration depends on the installed task wrapper"}],
            "contactForceTrace": backend.calibration_trace() if isinstance(backend, MockSimBackend) else [],
            "contactSamplePeriodMs": 1000.0 / backend.clock.control_hz,
        },
        "phase1": _scripted_pick(backend) if isinstance(backend, MockSimBackend) else {"pass": False, "reason": "scripted task adapter is not available for this ManiSkill task"},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate Rua PC simulation clock, camera, contact, and scripted pick.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic checks using the pure-Python backend.")
    parser.add_argument("--task", default="PickCube-v1", help="ManiSkill task name when --mock is omitted.")
    parser.add_argument("--sim-backend", default="cpu", help="ManiSkill simulation backend.")
    parser.add_argument("--render-backend", default="cpu", help="ManiSkill render backend.")
    parser.add_argument("--robot-uids", default="panda_wristcam", help="ManiSkill robot UID.")
    parser.add_argument("--phase4", action="store_true", help="Run fixed-seed Phase 4 reflex and StackCube benchmarks.")
    arguments = parser.parse_args(argv)
    try:
        report = run_calibration(
            mock=arguments.mock,
            task=arguments.task,
            sim_backend=arguments.sim_backend,
            render_backend=arguments.render_backend,
            robot_uids=arguments.robot_uids,
        )
        if arguments.phase4:
            if not arguments.mock:
                report["phase4"] = {"pass": False, "reason": "phase4_requires_mock"}
            else:
                report["phase4"] = _run_phase4_calibration()
    except Exception as error:
        report = {
            "runtime": "mock" if arguments.mock else "mani_skill",
            "task": arguments.task,
            "phase0": {"pass": False},
            "phase1": {"pass": False, "reason": str(error)},
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    if arguments.phase4:
        phase4 = report.get("phase4", {})
        phase4_pass = all(
            bool(phase4.get(key, False))
            for key in ("degradedFallbackPass", "stackCubePass", "eccentricSeatPass", "recoverableSlipPass", "unrecoverableSlipPass")
        )
        return 0 if report["phase1"].get("pass", False) and phase4_pass else 1
    return 0 if report["phase1"].get("pass", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
