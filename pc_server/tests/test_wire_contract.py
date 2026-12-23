import base64
import unittest

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.server import (
    LatestFrameBuffer,
    TelemetryPublisher,
    build_telemetry_message,
    heartbeat_response,
    opcode_ack,
    normalize_evaluate,
    _token_matches,
)


class WireContractTests(unittest.TestCase):
    def setUp(self):
        self.executor = ActionExecutor(MockSimBackend(observation_mode="oracle"))
        reset = self.executor.reset(task="PickCube-v1")
        self.episode_id = reset["episodeId"]
        ack = self.executor.sync_goal("g1", self.episode_id, 1, 1, "goal-1", {})
        self.assertEqual(ack["goalId"], "goal-1")

    def test_telemetry_contains_authoritative_goal_reflex_and_camera_fields(self):
        frame = build_telemetry_message(self.executor, self.executor.last_observation)
        self.assertEqual(frame["type"], "telemetry")
        for key in ("episodeId", "epoch", "goalId", "observationId", "captureMonoMs", "physicsStep", "sensor", "rawSummary", "mosaicJpegB64"):
            self.assertIn(key, frame)
        self.assertEqual(frame["episodeId"], self.episode_id)
        self.assertEqual(frame["epoch"], 1)
        self.assertEqual(frame["goalId"], "goal-1")
        self.assertEqual(frame["sensor"]["holdState"], "OPEN")
        self.assertEqual(frame["sensor"]["holdProfile"], "off")
        self.assertFalse(frame["sensor"]["reflexLocked"])
        self.assertIn("minJointMargin", frame["sensor"])
        self.assertTrue(frame["mosaicJpegB64"])
        image = base64.b64decode(frame["mosaicJpegB64"])
        self.assertTrue(image.startswith(b"\xff\xd8"))
        self.assertTrue(image.endswith(b"\xff\xd9"))
        self.executor.reflex.activate_hold("normal", 2.0, True)
        holding = build_telemetry_message(self.executor, self.executor.last_observation)
        self.assertEqual(holding["sensor"]["holdState"], "HOLDING")
        self.assertIn("GRASP_HOLD:normal", holding["sensor"]["activeReflexes"])

    def test_action_receipt_has_separate_input_and_completion_observations(self):
        frame = build_telemetry_message(self.executor, self.executor.last_observation)
        receipt = self.executor.submit_opcode({
            "type": "opcode", "episodeId": self.episode_id, "epoch": 1, "goalId": "goal-1",
            "batchId": "b1", "id": 1, "observationId": frame["observationId"], "validForMs": 900,
            "dependsOn": [], "op": "home", "args": [],
        })
        self.assertEqual(receipt["type"], "receipt")
        self.assertEqual(receipt["status"], "COMPLETED")
        self.assertEqual(receipt["actionObservationId"], frame["observationId"])
        self.assertGreaterEqual(receipt["completionObservationId"], receipt["actionObservationId"])
        self.assertEqual(receipt["validForMs"], 900)
        self.assertIn("completedMonoMs", receipt)

    def test_highres_snapshot_maps_camera_views_to_typed_fields(self):
        observation = {
            **self.executor.last_observation,
            "cameraViews": {
                "base_camera": {"rgb": [[[1, 2, 3]]]},
                "hand_camera": {"rgb": [[[4, 5, 6]]]},
                "side_camera": {"rgb": [[[7, 8, 9]]]},
            },
        }
        snapshot = build_telemetry_message(self.executor, observation, message_type="snapshot")
        self.assertEqual(snapshot["baseRgb"], [[[1, 2, 3]]])
        self.assertEqual(snapshot["wristRgb"], [[[4, 5, 6]]])
        self.assertEqual(snapshot["sideRgb"], [[[7, 8, 9]]])

    def test_ping_and_heartbeat_share_watchdog_path_and_query_token_auth(self):
        before = self.executor._last_client_heartbeat_ms
        response = heartbeat_response(self.executor, "ping")
        self.assertEqual(response["type"], "pong")
        self.assertGreaterEqual(self.executor._last_client_heartbeat_ms, before or 0)
        self.assertEqual(heartbeat_response(self.executor, "heartbeat")["type"], "heartbeat_ack")
        self.assertTrue(_token_matches("secret", None, None, query_token="secret"))
        self.assertFalse(_token_matches("secret", None, None, query_token="wrong"))

    def test_gateway_uses_opcode_ack_for_nonterminal_queue_state_and_normalizes_evaluate(self):
        ack = opcode_ack({"episodeId": self.episode_id, "epoch": 1, "goalId": "goal-1", "id": 9})
        self.assertEqual(ack, {
            "type": "opcode_ack", "episodeId": self.episode_id, "epoch": 1,
            "goalId": "goal-1", "id": 9, "status": "QUEUED",
        })
        result = normalize_evaluate({"result": {"success": True, "score": 1}, "terminationReason": "terminated"}, {})
        self.assertEqual(result, {
            "success": True, "score": 1, "terminated": True, "truncated": False,
            "terminationReason": "terminated", "raw": {"success": True, "score": 1},
        })


class TelemetryPublisherTests(unittest.IsolatedAsyncioTestCase):
    async def test_idle_ticks_publish_periodic_and_change_driven_fresh_frames(self):
        executor = ActionExecutor(MockSimBackend())
        executor.reset()
        buffer = LatestFrameBuffer()
        publisher = TelemetryPublisher(executor, buffer, fast_fps=3)

        publisher.tick(0)
        await publisher.wait()
        first = buffer.pop()
        self.assertEqual(first["type"], "telemetry")
        self.assertEqual(first["observationId"], 2)

        publisher.tick(100)
        await publisher.wait()
        self.assertIsNone(buffer.pop())

        publisher.tick(334)
        await publisher.wait()
        periodic = buffer.pop()
        self.assertGreater(periodic["observationId"], first["observationId"])

        executor.reflex.activate_hold("normal", 2.0, True)
        publisher.tick(340)
        await publisher.wait()
        changed = buffer.pop()
        self.assertGreater(changed["observationId"], periodic["observationId"])
        self.assertEqual(changed["sensor"]["holdState"], "HOLDING")


if __name__ == "__main__":
    unittest.main()
