import unittest

from pc_server import (
    contact,
    joint_guard,
    maniskill_env,
    motion_controller,
    motion_preview,
    reflex_engine,
    rotation_utils,
    simulation_clock,
)
from pc_server.action_executor import ActionExecutor
from pc_server.backend import CameraCalibration, ManiSkillBackend, MockSimBackend, SimulationClock
from pc_server.motion import MotionController, MotionError, preview_motion_candidates, rpy_to_matrix
from pc_server.reflex import HoldState, ReflexEngine, check_margins, estimate_contact


class P5ExecutionInvariantsTests(unittest.TestCase):
    def test_compatibility_reexports_match_new_packages(self) -> None:
        self.assertIs(motion_controller.MotionController, MotionController)
        self.assertIs(motion_controller.MotionError, MotionError)
        self.assertIs(motion_preview.preview_motion_candidates, preview_motion_candidates)
        self.assertIs(rotation_utils.rpy_to_matrix, rpy_to_matrix)
        self.assertIs(reflex_engine.ReflexEngine, ReflexEngine)
        self.assertIs(reflex_engine.HoldState, HoldState)
        self.assertIs(contact.estimate_contact, estimate_contact)
        self.assertIs(joint_guard.check_margins, check_margins)
        self.assertIs(maniskill_env.MockSimBackend, MockSimBackend)
        self.assertIs(maniskill_env.ManiSkillBackend, ManiSkillBackend)
        self.assertIs(maniskill_env.CameraCalibration, CameraCalibration)
        self.assertIs(simulation_clock.SimulationClock, SimulationClock)

    def test_duplicate_command_resend_returns_cached_receipt_without_extra_motion(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset(task="PickCube-v1")["episodeId"]
        executor.sync_goal("req-g1", ep, 1, 1, "G1", {"maxStepCm": 8.0})
        obs = executor.capture_observation()
        cmd = {
            "type": "opcode",
            "episodeId": ep,
            "epoch": 1,
            "goalId": "G1",
            "batchId": "b1",
            "id": 10,
            "observationId": obs["observationId"],
            "validForMs": 5000,
            "dependsOn": [],
            "op": "move_delta",
            "args": [2.0, 0.0, 0.0],
        }
        r1 = executor.submit_opcode(cmd)
        self.assertEqual(r1["status"], "COMPLETED")
        pos_after_1 = tuple(backend.ee_pos_cm)
        steps_after_1 = backend.clock.physics_steps

        # Re-sending identical command ID must return cached receipt with 0 extra motion/steps
        r2 = executor.submit_opcode(cmd)
        self.assertEqual(r2["status"], "COMPLETED")
        self.assertEqual(r2["id"], r1["id"])
        self.assertEqual(tuple(backend.ee_pos_cm), pos_after_1)
        self.assertEqual(backend.clock.physics_steps, steps_after_1)

    def test_stale_epoch_after_preempt_is_rejected_without_moving_arm(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset(task="PickCube-v1")["episodeId"]
        executor.sync_goal("req-g1", ep, 1, 1, "G1", {"maxStepCm": 8.0})
        obs = executor.capture_observation()
        executor.preempt(episode_id=ep, epoch=1, goal_id="G1")
        executor.sync_goal("req-g2", ep, 2, 2, "G2", {"maxStepCm": 8.0})

        pos_before = tuple(backend.ee_pos_cm)
        steps_before = backend.clock.physics_steps
        stale_receipt = executor.submit_opcode(
            {
                "type": "opcode",
                "episodeId": ep,
                "epoch": 1,
                "goalId": "G1",
                "batchId": "b1",
                "id": 11,
                "observationId": obs["observationId"],
                "validForMs": 5000,
                "dependsOn": [],
                "op": "move_delta",
                "args": [3.0, 0.0, 0.0],
            }
        )
        self.assertEqual(stale_receipt["status"], "STALE")
        self.assertEqual(tuple(backend.ee_pos_cm), pos_before)
        self.assertEqual(backend.clock.physics_steps, steps_before)

    def test_contact_stop_does_not_lock_while_collision_estop_locks_and_blocks_moves(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset(task="PickCube-v1")["episodeId"]
        executor.sync_goal("req-g1", ep, 1, 1, "G1", {"maxStepCm": 8.0, "touchStopN": 2.5, "forceStopN": 15.0})

        # 1. Gentle opposing contact (3.0 N) -> CONTACT_STOP, no lock
        obs1 = executor.capture_observation()
        backend.contact_force_n = 3.0
        backend.contact_force_vector_n = (-3.0, 0.0, 0.0)
        r_touch = executor.submit_opcode(
            {
                "type": "opcode",
                "episodeId": ep,
                "epoch": 1,
                "goalId": "G1",
                "batchId": "b1",
                "id": 20,
                "observationId": obs1["observationId"],
                "validForMs": 5000,
                "dependsOn": [],
                "op": "move_delta",
                "args": [2.0, 0.0, 0.0],
            }
        )
        self.assertEqual(r_touch["status"], "COMPLETED")
        self.assertEqual(r_touch["note"], "CONTACT_STOP")
        self.assertFalse(executor.reflex.locked)

        # 2. Hard collision (16.0 N) -> COLLISION_ESTOP, locks and blocks subsequent unapproved moves
        obs2 = executor.capture_observation()
        backend.contact_force_n = 16.0
        backend.contact_force_vector_n = (-16.0, 0.0, 0.0)
        r_estop = executor.submit_opcode(
            {
                "type": "opcode",
                "episodeId": ep,
                "epoch": 1,
                "goalId": "G1",
                "batchId": "b1",
                "id": 21,
                "observationId": obs2["observationId"],
                "validForMs": 5000,
                "dependsOn": [],
                "op": "move_delta",
                "args": [2.0, 0.0, 0.0],
            }
        )
        self.assertEqual(r_estop["status"], "FAILED")
        self.assertTrue(executor.reflex.locked)

        obs3 = executor.capture_observation()
        pos_locked = tuple(backend.ee_pos_cm)
        r_blocked = executor.submit_opcode(
            {
                "type": "opcode",
                "episodeId": ep,
                "epoch": 1,
                "goalId": "G1",
                "batchId": "b1",
                "id": 22,
                "observationId": obs3["observationId"],
                "validForMs": 5000,
                "dependsOn": [],
                "op": "move_delta",
                "args": [1.0, 0.0, 0.0],
            }
        )
        self.assertEqual(r_blocked["status"], "FAILED")
        self.assertEqual(tuple(backend.ee_pos_cm), pos_locked)

    def test_preview_motion_does_not_mutate_pose_clock_or_action_queue(self) -> None:
        backend = MockSimBackend()
        executor = ActionExecutor(backend)
        ep = executor.reset(task="PickCube-v1")["episodeId"]
        pos_before = tuple(backend.ee_pos_cm)
        rpy_before = tuple(backend.ee_rpy_deg)
        steps_before = backend.clock.physics_steps
        actions_before = len(executor.actions)

        res = executor.preview_motion(
            episode_id=ep,
            candidates=[
                {
                    "id": "cand_a",
                    "steps": [
                        {"op": "move_delta", "args": [2.0, 0.0, 0.0]},
                        {"op": "rotate", "args": [45.0]},
                    ],
                }
            ],
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["collisionChecked"])
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(tuple(backend.ee_pos_cm), pos_before)
        self.assertEqual(tuple(backend.ee_rpy_deg), rpy_before)
        self.assertEqual(backend.clock.physics_steps, steps_before)
        self.assertEqual(len(executor.actions), actions_before)

    def test_fine_step_touch_guard_is_strictly_opt_in_at_low_speed(self) -> None:
        """Fine 0.3 cm gentleTouch stepping activates only when explicitly opted in (speed <= 0.2)."""
        for speed, expect_fine in ((0.15, True), (0.2, True), (0.35, False), (0.45, False)):
            backend = MockSimBackend()
            controller = MotionController()
            reflex = ReflexEngine()
            reflex.hold_state = HoldState.HOLDING
            backend.grasped = True
            backend.grip_width_cm = 3.0
            recorded_controls: list[dict] = []
            orig_move = backend.move_tcp

            def spy_move(target, control=None):
                recorded_controls.append(dict(control or {}))
                return orig_move(target, control)

            backend.move_tcp = spy_move  # type: ignore[method-assign]
            res = controller.execute("move_delta", [0.0, 2.0, 0.0, speed], backend, reflex)
            self.assertEqual(res["note"], "COMPLETED")
            if expect_fine:
                self.assertGreaterEqual(len(recorded_controls), 7, f"speed={speed} must use <=0.3cm fine steps")
                self.assertTrue(all(c.get("gentleTouch") is True for c in recorded_controls))
            else:
                self.assertLessEqual(len(recorded_controls), 4, f"speed={speed} must stay fast without fine-step blowup")
                self.assertTrue(all(not c.get("gentleTouch") for c in recorded_controls))

    def test_settling_tail_static_gravity_sag_within_reached_tol_never_false_hard_stalls(self) -> None:
        """Bug 2 regression: static 0.20 cm Z sag within reached_tol (0.35 cm) must complete without HARD_STALL."""
        backend = MockSimBackend()
        controller = MotionController()
        reflex = ReflexEngine()
        orig_move = backend.move_tcp

        def saggy_move(target, control=None):
            # Simulate 0.20 cm steady-state gravity sag in Z (> settle_tol 0.15 cm, <= reached_tol 0.35 cm)
            ok = orig_move((target[0], target[1], target[2] - 0.20), control)
            backend.ee_vel_cm_s = (0.0, 0.0, 0.0)
            return ok

        backend.move_tcp = saggy_move  # type: ignore[method-assign]
        res = controller.execute("move_delta", [0.0, -2.0, 0.0, 0.2], backend, reflex)
        self.assertEqual(res["note"], "COMPLETED")
        self.assertFalse(reflex.locked, "Static sag within reached_tol must never trigger HARD_STALL lock")
        self.assertFalse(any(ev.get("code") in {"MOTION_STALL", "HARD_STALL"} for ev in reflex.events))


if __name__ == "__main__":
    unittest.main()
