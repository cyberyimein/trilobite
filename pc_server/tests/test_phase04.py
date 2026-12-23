import math
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.reflex_engine import ReflexEngine
from pc_server.server import build_telemetry_message


class PhaseFourTests(unittest.TestCase):
    def test_hold_profiles_match_local_force_bounds(self):
        expected = {
            "fragile": (0.8, 1.5, 3.0, 1.0),
            "normal": (1.5, 3.5, 8.0, 1.5),
            "firm": (3.0, 6.0, 14.0, 1.5),
        }
        reflex = ReflexEngine()
        self.assertFalse(reflex.force_calibration_verified)
        self.assertTrue(ReflexEngine(force_calibration_verified=True).force_calibration_verified)
        for profile, values in expected.items():
            reflex.activate_hold(profile, 4.0, True)
            bounds = reflex.hold_bounds
            self.assertEqual(
                (bounds["F_min"], bounds["F_target"], bounds["F_max"], bounds["max_seat_shift_cm"]),
                values,
            )
            reflex.release_hold()
        capped = ReflexEngine(force_stop_n=5.0)
        capped.activate_hold("firm", 4.0, True)
        self.assertEqual(capped.hold_bounds["F_max"], 5.0)

    def make_executor(self, task="PickCube-v1", constraints=None):
        backend = MockSimBackend(seed=23)
        executor = ActionExecutor(backend)
        reset = executor.reset(task=task, seed=23)
        if task != "StackCube-v1":
            backend.set_tcp_pose((0.0, 0.0, 7.0))
            executor.last_observation = backend.capture_observation()
        episode_id = reset["episodeId"]
        ack = executor.sync_goal("phase4-goal", episode_id, 1, 1, "phase4", constraints or {})
        self.assertEqual(ack["goalId"], "phase4")
        return backend, executor, episode_id

    def run_opcode(self, executor, episode_id, action_id, operation, arguments, requires=None):
        observation = executor.last_observation
        return executor.submit_opcode({
            "episodeId": episode_id,
            "epoch": 1,
            "goalId": "phase4",
            "batchId": "phase4-batch",
            "id": action_id,
            "observationId": observation["observationId"],
            "validForMs": 2000,
            "dependsOn": [],
            "requires": requires or {},
            "op": operation,
            "args": arguments,
        })

    def test_eccentric_grasp_seats_within_profile_limit_and_excessive_offset_empties(self):
        backend, executor, episode_id = self.make_executor(constraints={"holdProfile": "normal"})
        backend.set_tcp_pose(backend.ee_pos_cm, yaw_deg=90.0)
        executor.last_observation = backend.capture_observation()
        backend.inject_eccentric_alignment(0.6)
        receipt = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "normal"])
        self.assertEqual(receipt["status"], "COMPLETED")
        self.assertEqual(receipt["note"], "HOLDING")
        self.assertGreater(backend.seating_shift_total_cm, 0.0)
        self.assertLessEqual(backend.seating_shift_total_cm, 1.5)
        self.assertAlmostEqual(backend.ee_pos_cm[0], 0.0, delta=1e-6)
        self.assertGreater(backend.ee_pos_cm[1], 0.0)
        seating_controls = [entry for entry in backend.control_history if "jawAxisMicroShiftCm" in entry]
        self.assertTrue(seating_controls)
        self.assertTrue(all(abs(entry["armTargetCm"][0]) < 1e-6 for entry in seating_controls))
        self.assertTrue(any(event["code"] == "COMPLIANT_SEAT" for event in executor.reflex.events))
        self.assertEqual(executor.reflex.hold_state.value, "HOLDING")

        backend2, executor2, episode_id2 = self.make_executor(constraints={"holdProfile": "normal"})
        backend2.inject_eccentric_alignment(2.0)
        empty = self.run_opcode(executor2, episode_id2, 1, "grip", ["hold", "normal"])
        self.assertEqual(empty["status"], "COMPLETED")
        self.assertEqual(empty["note"], "EMPTY")
        self.assertEqual(executor2.reflex.hold_state.value, "EMPTY")
        self.assertLessEqual(backend2.seating_shift_total_cm, 1.5)

    def test_seating_workspace_boundary_rejects_before_micro_step(self):
        backend, executor, episode_id = self.make_executor(constraints={"holdProfile": "normal"})
        backend.set_tcp_pose(backend.ee_pos_cm, yaw_deg=90.0)
        backend.inject_eccentric_alignment(0.6)
        executor.reflex.workspace = ((-50.0, 50.0), (-50.0, 0.1), (0.5, 60.0))
        executor.last_observation = backend.capture_observation()
        before_steps = backend.clock.control_steps

        receipt = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "normal"])

        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["note"], "WORKSPACE_REJECTED")
        self.assertEqual(backend.clock.control_steps, before_steps)
        self.assertEqual(backend.seating_shift_total_cm, 0.0)

    def test_collision_during_seating_micro_step_estops(self):
        class SeatingCollisionBackend(MockSimBackend):
            def move_tcp(self, target_cm, control=None):
                moved = super().move_tcp(target_cm, control)
                if moved and control and "jawAxisMicroShiftCm" in control:
                    self.contact_force_n = 20.0
                return moved

        backend = SeatingCollisionBackend(seed=23)
        executor = ActionExecutor(backend)
        reset = executor.reset(task="PickCube-v1", seed=23)
        backend.set_tcp_pose((0.0, 0.0, 7.0), yaw_deg=90.0)
        backend.inject_eccentric_alignment(0.6)
        executor.last_observation = backend.capture_observation()
        episode_id = reset["episodeId"]
        executor.sync_goal("phase4-goal", episode_id, 1, 1, "phase4", {"holdProfile": "normal"})

        receipt = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "normal"])

        self.assertEqual(receipt["status"], "FAILED")
        self.assertEqual(receipt["note"], "COLLISION_ESTOP")
        self.assertTrue(executor.reflex.locked)
        self.assertEqual(executor.reflex.lock_reason, "COLLISION_ESTOP")

    def test_recoverable_slip_compensates_silently_and_fragile_force_is_capped(self):
        backend, executor, episode_id = self.make_executor(constraints={"holdProfile": "fragile"})
        held = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "fragile"])
        self.assertEqual(held["note"], "HOLDING")
        backend.inject_transient_slip(duration_ms=100, force_fraction=0.2)
        moved = self.run_opcode(executor, episode_id, 2, "move_delta", [1.0, 0.0, 0.0], {"holdState": "HOLDING"})
        self.assertEqual(moved["status"], "COMPLETED")
        self.assertEqual(executor.reflex.hold_state.value, "HOLDING")
        self.assertFalse(executor.reflex.locked)
        self.assertEqual(executor.reflex.metrics["compensationSuccessCount"], 1)
        self.assertEqual(executor.reflex.metrics["dropCount"], 0)
        self.assertIsNone(ReflexEngine().metrics["responseLatencyMs"])
        self.assertGreater(executor.reflex.metrics["responseLatencyMs"], 0.0)
        self.assertLessEqual(executor.reflex.metrics["responseLatencyMs"], 150.0)
        self.assertLessEqual(executor.reflex.commanded_squeeze_target_n, 3.0)
        self.assertFalse(any(event["severity"] == "CRITICAL" for event in executor.reflex.events))
        self.assertFalse(any(event["code"] == "SLIP_COMPENSATING" for event in executor.reflex.events))

    def test_abnormal_width_contraction_triggers_and_counts_false_compensation(self):
        reflex = ReflexEngine(force_calibration_verified=True)
        reflex.activate_hold("normal", 4.0, True, left_force_n=1.75, right_force_n=1.75)
        state = reflex.update_hold_feedback(
            True,
            4.0,
            50.0,
            left_force_n=1.75,
            right_force_n=1.75,
        )
        self.assertEqual(state.value, "HOLDING")
        state = reflex.update_hold_feedback(
            True,
            3.7,
            100.0,
            left_force_n=1.75,
            right_force_n=1.75,
        )
        self.assertEqual(state.value, "SLIP_COMPENSATING")
        state = reflex.update_hold_feedback(
            True,
            3.7,
            150.0,
            left_force_n=1.75,
            right_force_n=1.75,
        )
        self.assertEqual(state.value, "HOLDING")
        self.assertEqual(reflex.metrics["falseCompensationCount"], 1)

    def test_persistent_width_contraction_keeps_original_slip_timer_and_locks(self):
        reflex = ReflexEngine(force_calibration_verified=True)
        reflex.activate_hold("normal", 4.0, True, left_force_n=1.0, right_force_n=1.0)
        for sample_time, width in ((0.0, 4.0), (50.0, 3.8), (100.0, 3.6), (150.0, 3.4), (201.0, 3.196)):
            state = reflex.update_hold_feedback(
                True,
                width,
                sample_time,
                left_force_n=1.0,
                right_force_n=1.0,
                width_contraction_rate_cm_s=4.0 if sample_time > 0 else 0.0,
            )

        self.assertEqual(state.value, "LOST")
        self.assertTrue(reflex.locked)
        self.assertEqual(reflex.metrics["dropCount"], 1)
        self.assertTrue(any(event["code"] == "GRIP_LOST" and event["severity"] == "CRITICAL" for event in reflex.events))
        self.assertTrue(any(event["code"] == "REFLEX_LOCKED" for event in reflex.events))

    def test_unrecoverable_slip_locks_with_fresh_id_and_counts_drop(self):
        backend, executor, episode_id = self.make_executor(constraints={"holdProfile": "normal"})
        held = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "normal"])
        self.assertEqual(held["note"], "HOLDING")
        backend.inject_severe_slip(force_fraction=0.1)
        failed = self.run_opcode(executor, episode_id, 2, "move_delta", [5.0, 0.0, 0.0], {"holdState": "HOLDING"})
        self.assertEqual(failed["status"], "FAILED")
        self.assertEqual(failed["note"], "GRIP_LOST")
        self.assertEqual(executor.reflex.hold_state.value, "LOST")
        self.assertTrue(executor.reflex.locked)
        self.assertTrue(executor.reflex.lock_id)
        critical = [event for event in executor.reflex.events if event["code"] == "GRIP_LOST"]
        self.assertEqual(len(critical), 1)
        self.assertEqual(critical[0]["severity"], "CRITICAL")
        self.assertEqual(critical[0]["lockId"], executor.reflex.lock_id)
        self.assertGreater(critical[0]["slipDurationMs"], 150.0)
        self.assertTrue(any(event["code"] == "REFLEX_LOCKED" and event["lockId"] == executor.reflex.lock_id for event in executor.reflex.events))
        self.assertEqual(executor.reflex.metrics["dropCount"], 1)

    def test_failed_force_calibration_uses_position_hold_without_compensation(self):
        backend, executor, episode_id = self.make_executor(constraints={"holdProfile": "normal"})
        backend.set_force_calibration_verified(False)
        backend.inject_eccentric_alignment(0.8)
        held = self.run_opcode(executor, episode_id, 1, "grip", ["hold", "normal"])
        self.assertEqual(held["note"], "HOLDING")
        self.assertEqual(executor.reflex.degraded_mode, "position_hold_baseline")
        backend.inject_severe_slip(force_fraction=0.1)
        moved = self.run_opcode(executor, episode_id, 2, "move_delta", [1.0, 0.0, 0.0], {"holdState": "HOLDING"})
        self.assertEqual(moved["status"], "COMPLETED")
        self.assertEqual(executor.reflex.hold_state.value, "HOLDING")
        self.assertEqual(executor.reflex.metrics["falseCompensationCount"], 0)
        observation = build_telemetry_message(executor, executor.last_observation)
        self.assertEqual(observation["sensor"]["degradedMode"], "position_hold_baseline")
        self.assertEqual(observation["reflexMetrics"]["falseCompensationCount"], 0)
        self.assertEqual(observation["reflexMetrics"]["degradedMode"], "position_hold_baseline")

    def test_health_reports_uncalibrated_backend_before_reset(self):
        backend = MockSimBackend(seed=23)
        backend.set_force_calibration_verified(False)
        executor = ActionExecutor(backend)

        health = executor.get_health()

        self.assertFalse(health["reflexState"]["forceCalibrationVerified"])
        self.assertEqual(health["degradedMode"], "position_hold_baseline")

    def test_keep_level_corrects_drift_with_ramped_translation(self):
        backend, executor, episode_id = self.make_executor(constraints={"keepLevel": True})
        backend.inject_roll_pitch_drift(roll_deg=9.0, pitch_deg=-6.0)
        moved = self.run_opcode(executor, episode_id, 1, "move_delta", [2.0, 0.0, 0.0])
        self.assertEqual(moved["status"], "COMPLETED")
        self.assertAlmostEqual(backend.ee_rpy_deg[0], 180.0, delta=0.01)
        self.assertAlmostEqual(backend.ee_rpy_deg[1], 0.0, delta=0.01)
        self.assertGreater(backend.level_correction_count, 0)
        speeds = [entry["trajectoryVelocityScale"] for entry in backend.control_history if "trajectoryVelocityScale" in entry]
        self.assertGreaterEqual(len(speeds), 3)
        self.assertLess(speeds[0], max(speeds))
        self.assertLess(speeds[-1], max(speeds))
        level_controls = [entry for entry in backend.control_history if entry.get("keepLevel")]
        self.assertEqual(len(level_controls), 3)
        self.assertTrue(all(entry["rpyDeg"][:2] == (180.0, 0.0) for entry in level_controls))
        telemetry = build_telemetry_message(executor, executor.last_observation)
        self.assertIn("KEEP_LEVEL", telemetry["sensor"]["activeReflexes"])

    def test_stack_cube_script_places_and_releases_cube_a_on_cube_b(self):
        backend, executor, episode_id = self.make_executor("StackCube-v1", {"holdProfile": "normal", "keepLevel": True})
        results = []
        results.append(self.run_opcode(executor, episode_id, 1, "align_pixel", [128.0, 128.0]))
        results.append(self.run_opcode(executor, episode_id, 2, "descend", [-8.0]))
        results.append(self.run_opcode(executor, episode_id, 3, "grip", ["hold", "normal"]))
        results.append(self.run_opcode(executor, episode_id, 4, "move_delta", [0.0, 0.0, 3.0], {"holdState": "HOLDING"}))
        results.append(self.run_opcode(executor, episode_id, 5, "move_to", [8.0, 0.0, 12.0], {"holdState": "HOLDING"}))
        results.append(self.run_opcode(executor, episode_id, 6, "descend", [-1.0], {"holdState": "HOLDING"}))
        results.append(self.run_opcode(executor, episode_id, 7, "grip", ["release"]))
        self.assertTrue(all(result["status"] == "COMPLETED" for result in results), results)
        evaluation = backend.evaluate()
        self.assertTrue(evaluation["success"], evaluation)
        self.assertFalse(backend.grasped)
        self.assertLess(math.hypot(backend.cube_pose_cm[0] - backend.cube_b_pose_cm[0], backend.cube_pose_cm[1] - backend.cube_b_pose_cm[1]), 1.0)


if __name__ == "__main__":
    unittest.main()
