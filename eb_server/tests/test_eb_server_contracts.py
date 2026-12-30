"""Comprehensive offline E1 contract tests for eb_server.

Covers:
1. 7-DoF discrete action boundary validation (position, rotation, gripper, strict types).
2. Continuous pose conversion & voxel quantization fidelity with upstream eb_man_utils.py.
3. Strict privacy isolation: mutating hidden simulator fields produces identical public outputs
   and zero forbidden keys ever leak into reset/step responses.
4. Cross-frame object ID drift (ascending Y-axis re-numbering each frame).
5. Planning failure step accounting and post-termination / budget-exhausted refusal.
6. HTTP wire contract & Bearer token authentication over real loopback socket.
"""
from __future__ import annotations

import http.client
import json
import threading
import unittest
from typing import Any, Dict, Tuple

from eb_server.backend import MockEbBackend
from eb_server.privacy import FORBIDDEN_DECISION_KEYS
from eb_server.protocol import (
    DiscreteAction7D,
    EbProtocolError,
    MAX_EPISODE_STEPS,
    validate_discrete_action,
    world_point_to_voxel,
)
from eb_server.server import create_http_server
from eb_server.session import EbSessionManager


def _collect_keys_recursive(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_keys_recursive(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys_recursive(item))
    return keys


def _strip_mono_clock(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = json.loads(json.dumps(payload))
    if "observation" in out and isinstance(out["observation"], dict):
        out["observation"].pop("captureMonoMs", None)
    out.pop("captureMonoMs", None)
    return out


class TestProtocolAndActionValidation(unittest.TestCase):
    def test_valid_boundary_actions(self) -> None:
        lo = validate_discrete_action([0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(lo.as_list(), [0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(lo.gripper_state, "CLOSED")
        self.assertEqual(lo.euler_xyz_deg(), (-180, -180, -180))
        x, y, z = lo.world_position_m()
        self.assertAlmostEqual(x, -0.295, places=6)
        self.assertAlmostEqual(y, -0.495, places=6)
        self.assertAlmostEqual(z, 0.605, places=6)

        hi = validate_discrete_action([99, 99, 99, 120, 120, 120, 1])
        self.assertEqual(hi.as_list(), [99, 99, 99, 120, 120, 120, 1])
        self.assertEqual(hi.gripper_state, "OPEN")
        self.assertEqual(hi.euler_xyz_deg(), (180, 180, 180))
        hx, hy, hz = hi.world_position_m()
        self.assertAlmostEqual(hx, 0.695, places=6)
        self.assertAlmostEqual(hy, 0.495, places=6)
        self.assertAlmostEqual(hz, 1.595, places=6)

        mid = validate_discrete_action([50, 50, 50, 60, 60, 60, 1])
        self.assertEqual(mid.euler_xyz_deg(), (0, 0, 0))

    def test_rejects_out_of_bounds_indices(self) -> None:
        cases = [
            ([-1, 0, 0, 60, 60, 60, 1], "POSITION_INDEX_OUT_OF_RANGE"),
            ([100, 0, 0, 60, 60, 60, 1], "POSITION_INDEX_OUT_OF_RANGE"),
            ([0, 100, 0, 60, 60, 60, 1], "POSITION_INDEX_OUT_OF_RANGE"),
            ([0, 0, -1, 60, 60, 60, 1], "POSITION_INDEX_OUT_OF_RANGE"),
            ([0, 0, 0, -1, 60, 60, 1], "ROTATION_INDEX_OUT_OF_RANGE"),
            ([0, 0, 0, 121, 60, 60, 1], "ROTATION_INDEX_OUT_OF_RANGE"),
            ([0, 0, 0, 60, 121, 60, 1], "ROTATION_INDEX_OUT_OF_RANGE"),
            ([0, 0, 0, 60, 60, -1, 1], "ROTATION_INDEX_OUT_OF_RANGE"),
            ([0, 0, 0, 60, 60, 60, 2], "INVALID_GRIPPER_VALUE"),
            ([0, 0, 0, 60, 60, 60, -1], "INVALID_GRIPPER_VALUE"),
        ]
        for raw, expected_code in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(EbProtocolError) as ctx:
                    validate_discrete_action(raw)
                self.assertEqual(ctx.exception.code, expected_code)

    def test_rejects_non_integer_boolean_and_wrong_length(self) -> None:
        for raw, expected_code in [
            ([1, 2, 3, 4, 5, 6], "INVALID_ACTION_LENGTH"),
            ([1, 2, 3, 4, 5, 6, 1, 0], "INVALID_ACTION_LENGTH"),
            ([1.0, 2, 3, 60, 60, 60, 1], "INVALID_ACTION_TYPE"),
            ([1, 2, 3, 60, 60, 60, True], "INVALID_ACTION_TYPE"),
            ([1, 2, 3, 60, 60, 60, False], "INVALID_ACTION_TYPE"),
            (["1", 2, 3, 60, 60, 60, 1], "INVALID_ACTION_TYPE"),
        ]:
            with self.subTest(raw=raw):
                with self.assertRaises(EbProtocolError) as ctx:
                    validate_discrete_action(raw)
                self.assertEqual(ctx.exception.code, expected_code)

    def test_world_point_to_voxel_round_trip(self) -> None:
        for idx in [(0, 0, 0), (50, 25, 75), (99, 99, 99)]:
            a = DiscreteAction7D(*idx, 60, 60, 60, 1)
            self.assertEqual(world_point_to_voxel(a.world_position_m()), idx)


class TestSessionPrivacyAndLifecycle(unittest.TestCase):
    def test_mutating_hidden_fields_does_not_change_public_output(self) -> None:
        backend_a = MockEbBackend(
            hidden_state_override={
                "front_depth": [[0.1, 0.2]],
                "object_informations": {"secret_id": 111},
                "gripper_pose": [0.1, 0.1, 0.7],
                "task_success": 0.0,
                "secret_oracle_answer": [50, 50, 15, 60, 60, 60, 1],
            }
        )
        backend_b = MockEbBackend(
            hidden_state_override={
                "front_depth": [[9.9, 8.8]],
                "object_informations": {"secret_id": 999, "cheating": True},
                "gripper_pose": [0.9, 0.9, 1.5],
                "task_success": 1.0,
                "secret_oracle_answer": [0, 0, 0, 0, 0, 0, 0],
            }
        )
        sess_a = EbSessionManager(backend_a)
        sess_b = EbSessionManager(backend_b)

        reset_a = sess_a.reset(eval_set="base", episode_index=0)
        reset_b = sess_b.reset(eval_set="base", episode_index=0)
        self.assertEqual(_strip_mono_clock(reset_a), _strip_mono_clock(reset_b))

        step_a = sess_a.step(episode_id=reset_a["episodeId"], action=[40, 75, 12, 60, 60, 60, 0])
        step_b = sess_b.step(episode_id=reset_b["episodeId"], action=[40, 75, 12, 60, 60, 60, 0])
        self.assertEqual(_strip_mono_clock(step_a), _strip_mono_clock(step_b))

        for payload in (reset_a, step_a):
            present_keys = _collect_keys_recursive(payload)
            leaked = present_keys.intersection(FORBIDDEN_DECISION_KEYS)
            self.assertEqual(leaked, set(), f"Forbidden keys leaked into agent payload: {leaked}")

    def test_cross_frame_object_id_drift_by_ascending_y(self) -> None:
        sess = EbSessionManager(MockEbBackend())
        res = sess.reset(eval_set="spatial", episode_index=0)
        coords_0 = res["observation"]["avgObjCoord"]
        # Initially cube_red is at y=30 (object 1) and container_blue is at y=60 (object 2)
        self.assertEqual(coords_0["object 1"], [40, 30, 12])
        self.assertEqual(coords_0["object 2"], [50, 60, 12])
        self.assertEqual(res["observation"]["coordMeta"]["numberingScope"], "single_frame_sorted_by_y")

        # Move cube_red to y=80 -> container_blue (y=60) becomes object 1, cube_red becomes object 2
        step1 = sess.step(episode_id=res["episodeId"], action=[40, 80, 12, 60, 60, 60, 0])
        coords_1 = step1["observation"]["avgObjCoord"]
        self.assertEqual(coords_1["object 1"], [50, 60, 12])
        self.assertEqual(coords_1["object 2"], [40, 80, 12])

    def test_planning_failure_consumes_step_and_post_termination_is_refused(self) -> None:
        sess = EbSessionManager(MockEbBackend(target_voxel=(50, 50, 15)))
        res = sess.reset(eval_set="base", episode_index=0)
        ep_id = res["episodeId"]

        # Step 1: planning failure at (99, 99, 99) -> actionSuccess=False, step still increments!
        s1 = sess.step(episode_id=ep_id, action=[99, 99, 99, 60, 60, 60, 1])
        self.assertFalse(s1["actionSuccess"])
        self.assertEqual(s1["step"], 1)
        self.assertFalse(s1["terminated"])
        self.assertNotIn("taskSuccess", s1)
        self.assertNotIn("reward", s1)
        # P2-1: envFeedback MUST NOT leak reward numbers while keeping planning diagnostic text
        self.assertNotIn("reward", s1["envFeedback"].lower())
        self.assertNotIn("reward", s1["observation"]["envFeedback"].lower())
        self.assertIn("Could not find a path", s1["envFeedback"])

        # Step 2: reach target with gripper open -> terminates with task_success=True
        s2 = sess.step(episode_id=ep_id, action=[50, 50, 15, 60, 60, 60, 1])
        self.assertTrue(s2["actionSuccess"])
        self.assertEqual(s2["step"], 2)
        self.assertTrue(s2["terminated"])
        self.assertFalse(s2["truncated"])
        self.assertNotIn("taskSuccess", s2)

        # Step 3 after termination MUST be refused
        with self.assertRaises(EbProtocolError) as ctx:
            sess.step(episode_id=ep_id, action=[50, 50, 15, 60, 60, 60, 1])
        self.assertEqual(ctx.exception.code, "EPISODE_TERMINATED")

        # Evaluator endpoint reveals task success & counts
        ev = sess.evaluate(episode_id=ep_id)
        self.assertTrue(ev["success"])
        self.assertEqual(ev["score"], 1.0)
        self.assertEqual(ev["steps"], 2)
        self.assertEqual(ev["validActionCount"], 1)
        self.assertEqual(ev["invalidActionCount"], 1)
        self.assertEqual(ev["terminationReason"], "task_success")

    def test_failed_reset_invalidates_prior_episode_and_evaluate_requires_episode_id(self) -> None:
        sess = EbSessionManager(MockEbBackend(target_voxel=(50, 50, 15)))
        r1 = sess.reset(eval_set="base", episode_index=0)
        ep1 = r1["episodeId"]
        s1 = sess.step(episode_id=ep1, action=[50, 50, 15, 60, 60, 60, 1])
        self.assertTrue(s1["terminated"])
        self.assertTrue(sess.evaluate(episode_id=ep1)["success"])

        # Out-of-range reset fails AND clears the prior episode so its score can NEVER be inherited!
        with self.assertRaises(EbProtocolError) as reset_ctx:
            sess.reset(eval_set="base", episode_index=4)
        self.assertEqual(reset_ctx.exception.code, "EPISODE_INDEX_OUT_OF_RANGE")

        with self.assertRaises(EbProtocolError) as missing_ctx:
            sess.evaluate()
        self.assertEqual(missing_ctx.exception.code, "MISSING_EPISODE_ID")

        with self.assertRaises(EbProtocolError) as no_ep_ctx:
            sess.evaluate(episode_id=ep1)
        self.assertEqual(no_ep_ctx.exception.code, "NO_ACTIVE_EPISODE")

    def test_step_budget_truncation_at_max_steps(self) -> None:
        sess = EbSessionManager(MockEbBackend(max_steps=MAX_EPISODE_STEPS))
        res = sess.reset(eval_set="base", episode_index=0)
        ep_id = res["episodeId"]

        last = None
        for i in range(MAX_EPISODE_STEPS):
            last = sess.step(episode_id=ep_id, action=[10, 10, 10, 60, 60, 60, 1])
            self.assertEqual(last["step"], i + 1)
        assert last is not None
        self.assertFalse(last["terminated"])
        self.assertTrue(last["truncated"])

        with self.assertRaises(EbProtocolError) as ctx:
            sess.step(episode_id=ep_id, action=[10, 10, 10, 60, 60, 60, 1])
        self.assertEqual(ctx.exception.code, "EPISODE_TERMINATED")

        ev = sess.evaluate(episode_id=ep_id)
        self.assertFalse(ev["success"])
        self.assertEqual(ev["score"], 0.0)
        self.assertTrue(ev["truncated"])
        self.assertEqual(ev["terminationReason"], "max_steps_reached")

    def test_observed_avg_obj_coord_allows_out_of_workspace_integers(self) -> None:
        from eb_server.privacy import sanitize_avg_obj_coord

        clean = sanitize_avg_obj_coord({"object 1": [-5, 102, 17], "object 2": [50, 50, 15]})
        self.assertEqual(clean, {"object 1": [-5, 102, 17], "object 2": [50, 50, 15]})
        with self.assertRaises(EbProtocolError):
            sanitize_avg_obj_coord({"object 1": [True, 50, 15]})
        with self.assertRaises(EbProtocolError):
            sanitize_avg_obj_coord({"object 1": [12.5, 50, 15]})


class TestHttpServerEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.token = "eb-test-secret"
        self.session = EbSessionManager(MockEbBackend())
        self.httpd = create_http_server(
            self.session,
            host="127.0.0.1",
            port=0,
            token=self.token,
        )
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)

    def _req(
        self,
        method: str,
        path: str,
        body: Dict[str, Any] | None = None,
        *,
        token: str | None = "DEFAULT",
    ) -> Tuple[int, Dict[str, Any]]:
        headers = {"Content-Type": "application/json"}
        effective_token = self.token if token == "DEFAULT" else token
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def test_auth_and_full_episode_lifecycle_over_http(self) -> None:
        status, err = self._req("GET", "/health", token=None)
        self.assertEqual(status, 401)
        self.assertEqual(err["error"]["code"], "UNAUTHORIZED")

        status, health = self._req("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["backend"], "mock")

        status, reset = self._req("POST", "/reset", {"evalSet": "base", "episodeIndex": 0})
        self.assertEqual(status, 200)
        ep_id = reset["episodeId"]
        self.assertEqual(reset["maxSteps"], 15)

        # Invalid action -> HTTP 400
        status, bad = self._req("POST", "/step", {"episodeId": ep_id, "action": [100, 0, 0, 60, 60, 60, 1]})
        self.assertEqual(status, 400)
        self.assertEqual(bad["error"]["code"], "POSITION_INDEX_OUT_OF_RANGE")

        # Winning step -> HTTP 200
        status, step = self._req("POST", "/step", {"episodeId": ep_id, "action": [50, 50, 15, 60, 60, 60, 1]})
        self.assertEqual(status, 200)
        self.assertTrue(step["terminated"])
        self.assertTrue(step["actionSuccess"])

        # Step after termination -> HTTP 409
        status, after = self._req("POST", "/step", {"episodeId": ep_id, "action": [50, 50, 15, 60, 60, 60, 1]})
        self.assertEqual(status, 409)
        self.assertEqual(after["error"]["code"], "EPISODE_TERMINATED")

        # Evaluate without episodeId -> HTTP 400
        status, no_id = self._req("POST", "/evaluate", {})
        self.assertEqual(status, 400)
        self.assertEqual(no_id["error"]["code"], "MISSING_EPISODE_ID")

        # Evaluate -> HTTP 200
        status, ev = self._req("POST", "/evaluate", {"episodeId": ep_id})
        self.assertEqual(status, 200)
        self.assertTrue(ev["success"])
        self.assertEqual(ev["score"], 1.0)

        # Out-of-range reset invalidates server episode so /evaluate cannot return prior score
        status, bad_reset = self._req("POST", "/reset", {"evalSet": "base", "episodeIndex": 4})
        self.assertEqual(status, 400)
        self.assertEqual(bad_reset["error"]["code"], "EPISODE_INDEX_OUT_OF_RANGE")
        status, stale_ev = self._req("POST", "/evaluate", {"episodeId": ep_id})
        self.assertEqual(status, 409)
        self.assertEqual(stale_ev["error"]["code"], "NO_ACTIVE_EPISODE")

        # Close session (keep backend alive by default)
        status, closed = self._req("POST", "/close", {})
        self.assertEqual(status, 200)
        self.assertTrue(closed["ok"])
        self.assertFalse(closed["backendShutdown"])


if __name__ == "__main__":
    unittest.main()
