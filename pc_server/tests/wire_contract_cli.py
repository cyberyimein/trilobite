import json

from pc_server.action_executor import ActionExecutor
from pc_server.maniskill_env import MockSimBackend
from pc_server.server import build_telemetry_message, heartbeat_response, normalize_evaluate, opcode_ack


executor = ActionExecutor(MockSimBackend(observation_mode="oracle"))
reset = executor.reset(task="PickCube-v1")
episode_id = reset["episodeId"]
goal_ack = executor.sync_goal("wire-goal-1", episode_id, 1, 1, "wire-goal", {})
telemetry = build_telemetry_message(executor, executor.last_observation)
opcode_payload = {
    "type": "opcode",
    "episodeId": episode_id,
    "epoch": 1,
    "goalId": "wire-goal",
    "batchId": "wire-batch",
    "id": 7,
    "observationId": telemetry["observationId"],
    "validForMs": 900,
    "dependsOn": [],
    "op": "home",
    "args": [],
}
queued_ack = opcode_ack(opcode_payload)
receipt = executor.submit_opcode(opcode_payload)
completion_telemetry = build_telemetry_message(executor, executor.last_observation)
snapshot_observation = {
    **completion_telemetry,
    "cameraViews": {
        "base_camera": {"rgb": [[[1, 2, 3]]]},
        "wrist_camera": {"rgb": [[[4, 5, 6]]]},
        "side_camera": {"rgb": [[[7, 8, 9]]]},
    },
}
print(json.dumps({
    "reset": {**reset, "observation": telemetry},
    "goalAck": goal_ack,
    "opcodeAck": queued_ack,
    "telemetry": telemetry,
    "receipt": receipt,
    "completionTelemetry": completion_telemetry,
    "snapshot": build_telemetry_message(executor, snapshot_observation, message_type="snapshot"),
    "evaluate": normalize_evaluate({"result": {"success": True, "score": 1.0}, "terminationReason": "terminated"}, {"terminated": True}),
    "pong": heartbeat_response(executor, "ping"),
}, separators=(",", ":")))
