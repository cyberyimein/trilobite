import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pc_server.action_executor import ActionExecutor
from pc_server.body.config import (
    BodyAdvisoryConfig,
    BodyConfig,
    get_body_config,
    load_body_config,
    parse_body_config,
)
import pc_server.motion.controller as motion_ctrl_mod
from pc_server.maniskill_env import MockSimBackend

grasp_depth_mod = importlib.import_module("pc_server.body.grasp_depth")


DISABLED_BODY_CFG = BodyConfig(advisory=BodyAdvisoryConfig(finger_descent_clearance=False))
ENABLED_BODY_CFG = BodyConfig(advisory=BodyAdvisoryConfig(finger_descent_clearance=True))


class P3aBodySwitchTests(unittest.TestCase):
    def test_static_loader_cwd_independent_and_strict_validation(self) -> None:
        prev_cwd = os.getcwd()
        try:
            os.chdir(tempfile.gettempdir())
            cfg = load_body_config()
            self.assertTrue(cfg.advisory.finger_descent_clearance)
            self.assertEqual(get_body_config(), cfg)
        finally:
            os.chdir(prev_cwd)

        # Missing file
        with self.assertRaises(FileNotFoundError):
            load_body_config(Path(tempfile.gettempdir()) / "nonexistent_body_switch.json")

        # Unknown top-level / advisory keys & non-boolean values (including int 1/0)
        for bad in (
            [],
            {"advisory": {"fingerDescentClearance": True}, "extra": 1},
            {"advisory": {"fingerDescentClearance": True, "unknownFlag": False}},
            {"advisory": {}},
            {"advisory": {"fingerDescentClearance": 1}},
            {"advisory": {"fingerDescentClearance": "true"}},
            {"advisory": {"fingerDescentClearance": None}},
        ):
            with self.assertRaises(ValueError):
                parse_body_config(bad)

    def test_disabled_skips_finger_samples_and_path_check_with_zero_calls_and_preserves_control(self) -> None:
        def run_sequence(body_cfg: BodyConfig) -> dict:
            backend = MockSimBackend()
            executor = ActionExecutor(backend, body_config=body_cfg)
            reset = executor.reset(task="PickCube-v1")
            ep = reset["episodeId"]
            goal = {
                "goalId": "G1",
                "epoch": 1,
                "kind": "APPROACH",
                "objective": "Test descent.",
                "visualAnchor": "cube",
                "constraints": {"maxStepCm": 8.0, "speedScale": 0.6, "holdProfile": "off"},
                "successCriteria": "ok",
                "abortConditions": [],
                "timeoutMs": 5000,
            }
            executor.sync_goal(
                request_id="req-g1",
                episode_id=ep,
                epoch=1,
                goal_seq=1,
                goal_id="G1",
                constraints=goal["constraints"],
            )
            obs0 = executor.capture_observation()
            # Fixed action 1: move_delta
            r1 = executor.submit_opcode(
                {
                    "type": "opcode",
                    "episodeId": ep,
                    "epoch": 1,
                    "goalId": "G1",
                    "batchId": "b1",
                    "id": 1,
                    "observationId": obs0["observationId"],
                    "validForMs": 5000,
                    "dependsOn": [],
                    "op": "move_delta",
                    "args": [1.0, 0.0, 0.0],
                }
            )
            obs1 = executor.capture_observation()
            # Fixed action 2: descend (exercises path_check when enabled)
            r2 = executor.submit_opcode(
                {
                    "type": "opcode",
                    "episodeId": ep,
                    "epoch": 1,
                    "goalId": "G1",
                    "batchId": "b1",
                    "id": 2,
                    "observationId": obs1["observationId"],
                    "validForMs": 5000,
                    "dependsOn": [],
                    "op": "descend",
                    "args": [-1.0, 2.5],
                }
            )
            # Fixed action 3: CONTACT_STOP at 3.0N opposing contact
            obs2 = executor.capture_observation()
            backend.contact_force_n = 3.0
            backend.contact_force_vector_n = (-3.0, 0.0, 0.0)
            r3 = executor.submit_opcode(
                {
                    "type": "opcode",
                    "episodeId": ep,
                    "epoch": 1,
                    "goalId": "G1",
                    "batchId": "b1",
                    "id": 3,
                    "observationId": obs2["observationId"],
                    "validForMs": 5000,
                    "dependsOn": [],
                    "op": "move_delta",
                    "args": [2.0, 0.0, 0.0],
                }
            )
            # Fixed action 4: COLLISION_ESTOP at 16.0N
            obs3 = executor.capture_observation()
            backend.contact_force_n = 16.0
            backend.contact_force_vector_n = (-16.0, 0.0, 0.0)
            r4 = executor.submit_opcode(
                {
                    "type": "opcode",
                    "episodeId": ep,
                    "epoch": 1,
                    "goalId": "G1",
                    "batchId": "b1",
                    "id": 4,
                    "observationId": obs3["observationId"],
                    "validForMs": 5000,
                    "dependsOn": [],
                    "op": "move_delta",
                    "args": [2.0, 0.0, 0.0],
                }
            )
            return {
                "reset_grasp_depth": reset["observation"]["sensor"]["graspDepth"],
                "obs0_grasp_depth": obs0["sensor"]["graspDepth"],
                "body_memory": obs0["sensor"].get("bodyMemory"),
                "r1": r1,
                "r2": r2,
                "r3": r3,
                "r4": r4,
                "final_pos": backend.ee_pos_cm,
                "physics_steps": backend.clock.physics_steps,
                "locked": executor.reflex.locked,
            }

        # 1. Disabled run: prove 0 calls to _finger_samples and path_check
        with (
            patch.object(grasp_depth_mod, "_finger_samples", wraps=grasp_depth_mod._finger_samples) as finger_spy,
            patch.object(motion_ctrl_mod, "path_check", wraps=motion_ctrl_mod.path_check) as path_spy,
        ):
            res_off = run_sequence(DISABLED_BODY_CFG)
            self.assertEqual(finger_spy.call_count, 0, "_finger_samples must have 0 calls when disabled")
            self.assertEqual(path_spy.call_count, 0, "path_check must have 0 calls when disabled")

        # Verify disabled protocol shape on both reset first frame and subsequent observation
        for gd in (res_off["reset_grasp_depth"], res_off["obs0_grasp_depth"]):
            self.assertIsNone(gd["leftClearanceCm"])
            self.assertIsNone(gd["rightClearanceCm"])
            self.assertIn("centerSurfaceZCm", gd)
            self.assertNotIn("leftCoverage", gd)
            self.assertNotIn("rightCoverage", gd)
            self.assertNotIn("leftObservedMinCm", gd)
            self.assertNotIn("rightObservedMinCm", gd)
        self.assertIsNotNone(res_off["body_memory"])
        self.assertNotIn("pathCheck", res_off["r2"])
        self.assertNotIn("pathCheck", res_off["r3"])
        self.assertNotIn("pathCheck", res_off["r4"])

        # 2. Enabled run (and restoration in a new episode): _finger_samples & path_check run, control outcomes identical
        with (
            patch.object(grasp_depth_mod, "_finger_samples", wraps=grasp_depth_mod._finger_samples) as finger_spy,
            patch.object(motion_ctrl_mod, "path_check", wraps=motion_ctrl_mod.path_check) as path_spy,
        ):
            res_on = run_sequence(ENABLED_BODY_CFG)
            self.assertGreater(finger_spy.call_count, 0)
            self.assertGreater(path_spy.call_count, 0)

        self.assertIn("pathCheck", res_on["r2"])
        self.assertEqual(res_off["obs0_grasp_depth"]["centerSurfaceZCm"], res_on["obs0_grasp_depth"]["centerSurfaceZCm"])
        self.assertEqual(res_off["final_pos"], res_on["final_pos"])
        self.assertEqual(res_off["physics_steps"], res_on["physics_steps"])
        self.assertEqual(res_off["r3"]["note"], "CONTACT_STOP")
        self.assertEqual(res_on["r3"]["note"], "CONTACT_STOP")
        self.assertEqual(res_off["locked"], True)
        self.assertEqual(res_on["locked"], True)

        # 3. finger_mask remains functional even when fingerDescentClearance is disabled
        backend = MockSimBackend()
        executor = ActionExecutor(backend, body_config=DISABLED_BODY_CFG)
        executor.reset(task="PickCube-v1")
        obs = executor.capture_observation()
        mask = grasp_depth_mod.finger_mask(obs)
        self.assertTrue(mask is None or callable(mask))


if __name__ == "__main__":
    unittest.main()
