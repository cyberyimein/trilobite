"""Optional FastAPI and WebSocket gateway for a local simulation executor."""

from __future__ import annotations

import asyncio
import argparse
import base64
import hmac
import ipaddress
import math
import os
import threading
import time
import uuid
from collections import deque
from io import BytesIO
from typing import Any

try:
    from fastapi import WebSocket as _FastAPIWebSocket
except ImportError:
    _FastAPIWebSocket = Any  # type: ignore[misc,assignment]

from .action_executor import ActionExecutor, TERMINAL_STATUSES
from .body.display import (
    TINY_JPEG_B64 as _TINY_JPEG_B64,
    draw_base_axes_hud as _draw_base_axes_hud,
    draw_base_height_legend as _draw_base_height_legend,
    encode_snapshot_view as _encode_snapshot_view,
    height_colormap_rgb as _height_colormap_rgb,
    mosaic_jpeg_b64 as _mosaic_jpeg_b64,
    project_tcp_crosshair as _project_tcp_crosshair,
    render_base_height_jpeg_b64,
    render_base_height_tile as _render_base_height_tile,
    snapshot_camera_fields as _snapshot_camera_fields,
)
from .config.explore import EXPLORE_IMAGE_SIZE, NORMAL_IMAGE_SIZE
from .config.perception import (
    BASE_HEIGHT_CONTOUR_STEP_CM,
    BASE_HEIGHT_MAX_CM,
    BASE_HEIGHT_MIN_CM,
    MIN_VALID_DEPTH_CM,
)
from .config.timing import (
    DEFAULT_FAST_FPS,
    DUAL_ARM_DEFAULT_MAX_CONTROL_STEPS,
    DUAL_ARM_MANISKILL_WATCHDOG_TIMEOUT_MS,
    MANISKILL_WATCHDOG_TIMEOUT_MS,
    WS_IDLE_TIMEOUT_S,
)
from .reflex.contact import estimate_contact
from .backend.maniskill import ManiSkillBackend, MockSimBackend
from .backend.clock import SimulationClock


class LatestFrameBuffer:
    """Non-blocking latest telemetry slot with a small priority event queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_generation = 0
        self._delivered_generation = 0
        self._priority: deque[dict[str, Any]] = deque()

    def publish_telemetry(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._latest = dict(frame)
            self._latest_generation += 1

    def publish_priority(self, message: dict[str, Any]) -> None:
        with self._lock:
            self._priority.append(dict(message))

    def pop(self) -> dict[str, Any] | None:
        with self._lock:
            if self._priority:
                return self._priority.popleft()
            if self._latest is not None and self._delivered_generation != self._latest_generation:
                self._delivered_generation = self._latest_generation
                return dict(self._latest)
            return None


class TelemetryPublisher:
    """Schedule coalesced telemetry captures without waiting on the physics loop."""

    def __init__(self, executor: ActionExecutor, buffer: LatestFrameBuffer, fast_fps: float = DEFAULT_FAST_FPS) -> None:
        if not isinstance(fast_fps, (int, float)) or not math.isfinite(float(fast_fps)) or fast_fps <= 0:
            raise ValueError("fast_fps must be a positive finite number")
        self.executor = executor
        self.buffer = buffer
        self.interval_ms = 1000.0 / float(fast_fps)
        self._last_publish_ms: float | None = None
        self._last_signature: tuple[Any, ...] | None = None
        self._capture_task: asyncio.Task[Any] | None = None

    def _state_signature(self) -> tuple[Any, ...]:
        service = self.executor
        if service.reflex.locked:
            contact_state = "COLLISION"
        else:
            contact_info = estimate_contact(
                getattr(service.backend, "contact_force_n", None),
                getattr(service.backend, "contact_force_vector_n", None),
                touch_stop_n=service.effective_touch_stop_n(),
                force_stop_n=service.reflex.force_stop_n,
            )
            contact_state = contact_info["contactState"]
        return (
            service.episode_id,
            service.active_epoch,
            service.active_goal_id,
            service.reflex.hold_state.value,
            service.reflex.hold_profile,
            contact_state,
            service.reflex.locked,
            service.reflex.lock_id,
        )

    def tick(self, now_mono_ms: float) -> None:
        if self.executor.episode_id is None:
            return
        signature = self._state_signature()
        changed = signature != self._last_signature
        periodic = self._last_publish_ms is None or now_mono_ms - self._last_publish_ms >= self.interval_ms
        if not changed and not periodic:
            return
        if self._capture_task is not None and not self._capture_task.done():
            return
        self._last_signature = signature
        self._last_publish_ms = now_mono_ms
        self._capture_task = asyncio.create_task(self._capture_and_publish())

    async def _capture_and_publish(self) -> None:
        observation = await asyncio.to_thread(self.executor.capture_observation)
        self.buffer.publish_telemetry(build_telemetry_message(self.executor, observation))

    async def wait(self) -> None:
        if self._capture_task is not None:
            await self._capture_task


async def submit_opcode_nonblocking(executor: ActionExecutor, payload: dict[str, Any]) -> dict[str, Any]:
    """Run synchronous control work off the FastAPI event loop."""
    return await asyncio.to_thread(executor.submit_opcode, payload)


def _wire_observation(observation: dict[str, Any] | None, *, include_raw_cameras: bool = False) -> dict[str, Any] | None:
    if observation is None:
        return None
    excluded = {"calibration", "calibrations"} if include_raw_cameras else {"calibration", "calibrations", "cameraData", "cameraViews"}
    result = {key: value for key, value in observation.items() if key not in excluded}
    def wire_value(value: Any) -> Any:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, dict):
            return {key: wire_value(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [wire_value(item) for item in value]
        if isinstance(value, list):
            return [wire_value(item) for item in value]
        return value

    if include_raw_cameras:
        if "cameraData" in result:
            result["cameraData"] = wire_value(result["cameraData"])
        if "cameraViews" in result:
            result["cameraViews"] = wire_value(result["cameraViews"])
    calibration = observation.get("calibration")
    if isinstance(calibration, dict):
        result["calibration"] = wire_value(calibration)
    elif calibration is not None:
        result["calibration"] = {
            "fx": calibration.fx,
            "fy": calibration.fy,
            "cx": calibration.cx,
            "cy": calibration.cy,
            "width": calibration.width,
            "height": calibration.height,
            "cropX": calibration.crop_x,
            "cropY": calibration.crop_y,
            "scaleX": calibration.scale_x,
            "scaleY": calibration.scale_y,
            "TBaseCam": calibration.T_base_cam,
            "calibrationVersion": calibration.calibration_version,
        }
    return result


def build_telemetry_message(
    executor: ActionExecutor,
    observation: dict[str, Any] | None,
    *,
    message_type: str = "telemetry",
    precomputed_base_height_tile: Any | None = None,
) -> dict[str, Any]:
    wire = _wire_observation(observation, include_raw_cameras=False) or {}
    mode = getattr(executor.backend, "observation_mode", "sensors")
    sensor = dict(wire.get("sensor") or {})
    sensor_defaults = {
        "eePosCm": "unknown",
        "eeRpyDeg": "unknown",
        "eeVelCmS": "unknown",
        "depthGridCm": "unknown",
        "centerDepthCm": "unknown",
        "gripWidthCm": "unknown",
        "contactState": "unknown",
        "contactDir": "unknown",
        "contactSurface": "unknown",
    }
    for key, default in sensor_defaults.items():
        sensor.setdefault(key, default)
    raw_dict = observation if isinstance(observation, dict) else {}
    hold_state = str(raw_dict.get("_snapshotHoldState", executor.reflex.hold_state.value))
    hold_profile = str(raw_dict.get("_snapshotHoldProfile", executor.reflex.hold_profile))
    locked = bool(raw_dict.get("_snapshotLocked", executor._is_world_locked()))
    lock_id = raw_dict.get("_snapshotLockId", executor._world_lock_id())
    snap_epoch = raw_dict.get("_snapshotEpoch", executor.active_epoch)
    snap_goal_id = raw_dict.get("_snapshotGoalId", executor.active_goal_id or "")
    active_reflexes = sensor.get("activeReflexes")
    active_reflexes = list(active_reflexes) if isinstance(active_reflexes, list) else []
    if hold_state in {"HOLDING", "SLIP_COMPENSATING"}:
        hold_reflex = f"GRASP_HOLD:{hold_profile}"
        if hold_reflex not in active_reflexes:
            active_reflexes.append(hold_reflex)
    if hold_state == "COMPLIANT_SEAT" and "COMPLIANT_SEAT" not in active_reflexes:
        active_reflexes.append("COMPLIANT_SEAT")
    if hold_state == "SLIP_COMPENSATING" and "SLIP_COMPENSATING" not in active_reflexes:
        active_reflexes.append("SLIP_COMPENSATING")
    if executor.reflex.degraded_mode and "POSITION_HOLD_BASELINE" not in active_reflexes:
        active_reflexes.append("POSITION_HOLD_BASELINE")
    if locked and "REFLEX_LOCK" not in active_reflexes:
        active_reflexes.append("REFLEX_LOCK")
    signals = sensor.get("signals")
    signals = list(signals) if isinstance(signals, list) else []
    derived_signal = {
        "HOLDING": "holding_stable",
        "SLIP_COMPENSATING": "slip_compensating",
        "EMPTY": "grip_empty",
        "LOST": "grip_lost",
        "CLOSING": "grip_closing",
        "OPEN": "grip_open",
    }.get(hold_state)
    if derived_signal and derived_signal not in signals:
        signals.append(derived_signal)
    if locked and "reflex_locked" not in signals:
        signals.append("reflex_locked")
    min_joint_margin = sensor.get("minJointMarginDeg", sensor.get("minJointMargin", "unknown"))
    if min_joint_margin is None:
        min_joint_margin = "unknown"
    obj_relief = sensor.get("objReliefCm", "unknown")
    if obj_relief is None:
        obj_relief = "unknown"
    if executor.active_constraints.get("keepLevel") and "KEEP_LEVEL" not in active_reflexes:
        active_reflexes.append("KEEP_LEVEL")
    # Read immutable contact state frozen onto the observation snapshot. Never fall back to live
    # backend force or mutable executor thresholds when formatting a historical observation.
    obs_dict = observation if isinstance(observation, dict) else {}
    if mode == "vision":
        sensor.pop("graspDepth", None)
        sensor.pop("arms", None)
        sensor.pop("activeArmId", None)
        snap_contact_state = "unknown"
        snap_contact_force: Any = "unknown"
        snap_contact_dir = "unknown"
        snap_contact_surface = "unknown"
        snap_contact_stop = False
    elif "_snapshotContactState" in obs_dict:
        snap_contact_state = str(obs_dict["_snapshotContactState"])
        raw_snap_force = obs_dict.get("_snapshotContactForceN")
        snap_contact_force = "unknown" if raw_snap_force is None else raw_snap_force
        snap_contact_dir = str(obs_dict.get("_snapshotContactDir", "unknown"))
        snap_contact_surface = str(obs_dict.get("_snapshotContactSurface", sensor.get("contactSurface", "unknown")))
        snap_contact_stop = bool(obs_dict.get("_snapshotContactStopActive", False))
    else:
        # Unfrozen observation (e.g., direct unit-test dict): compute strictly from this observation's
        # own rawSummary using reflex defaults; missing force strictly yields unknown.
        raw_summary = wire.get("rawSummary") if isinstance(wire.get("rawSummary"), dict) else {}
        contact_info = estimate_contact(
            raw_summary.get("contactForceN"),
            raw_summary.get("contactForceVectorN"),
            touch_stop_n=executor.reflex.touch_stop_n,
            force_stop_n=executor.reflex.force_stop_n,
        )
        snap_contact_state = contact_info["contactState"]
        snap_contact_force = "unknown" if contact_info["contactForceN"] is None else contact_info["contactForceN"]
        snap_contact_dir = contact_info["contactDir"]
        snap_contact_surface = contact_info["contactSurface"]
        snap_contact_stop = False
    if mode != "vision" and snap_contact_stop and "contact_stop" not in signals:
        signals.append("contact_stop")
    snap_spatial_memory: Any = "unknown" if mode == "vision" else obs_dict.get("_snapshotSpatialMemory", sensor.get("spatialMemory", []))
    snap_body_memory: Any = "unknown" if mode == "vision" else obs_dict.get("_snapshotBodyMemory", sensor.get("bodyMemory", "unknown"))
    sensor.update({
        "holdState": "unknown" if mode == "vision" else hold_state,
        "holdProfile": "unknown" if mode == "vision" else hold_profile,
        "contactState": snap_contact_state,
        "contactForceN": snap_contact_force,
        "contactDir": snap_contact_dir,
        "contactSurface": snap_contact_surface,
        "bodyMemory": snap_body_memory,
        "spatialMemory": snap_spatial_memory,
        "reflexLocked": locked,
        "lockId": lock_id,
        "forceCalibrationVerified": executor.reflex.force_calibration_verified,
        "degradedMode": executor.reflex.degraded_mode,
        "reflexState": executor.reflex.get_state(),
        "reflexMetrics": executor.reflex.get_metrics(),
        "activeReflexes": [] if mode == "vision" else active_reflexes,
        "motionState": "RUNNING" if executor._active_action_context is not None else "IDLE",
        **({"eeVelCmS": [0.0, 0.0, 0.0]} if executor._active_action_context is None and mode != "vision" else {}),
        "wsWarn": "REFLEX_LOCKED" if locked else sensor.get("wsWarn", "none"),
        "minJointMargin": "unknown" if mode == "vision" else min_joint_margin,
        "objReliefCm": "unknown" if mode == "vision" else obj_relief,
        "signals": [] if mode == "vision" else signals,
    })
    dual_arm_frame_fields: dict[str, Any] = {}
    if getattr(executor.backend, "is_dual_arm", False):
        snap_arm_id = raw_dict["_snapshotArmId"] if "_snapshotArmId" in raw_dict else executor.active_arm_id
        snap_world_rev = raw_dict["_snapshotWorldRevision"] if "_snapshotWorldRevision" in raw_dict else executor.world_revision
        dual_arm_frame_fields["armId"] = snap_arm_id
        dual_arm_frame_fields["worldRevision"] = snap_world_rev
        if mode != "vision":
            snap_arms = raw_dict["_snapshotArms"] if "_snapshotArms" in raw_dict else executor.get_arms_snapshot()
            sensor["activeArmId"] = snap_arm_id
            sensor["arms"] = snap_arms
            dual_arm_frame_fields["arms"] = snap_arms
    frame: dict[str, Any] = {
        "type": message_type,
        "episodeId": wire.get("episodeId", executor.episode_id),
        "epoch": snap_epoch,
        "goalId": snap_goal_id,
        "observationId": wire.get("observationId", 0),
        "captureMonoMs": wire.get("captureMonoMs", executor.backend.clock.capture_mono_ms()),
        "physicsStep": wire.get("physicsStep", executor.backend.clock.physics_steps),
        "sensor": sensor,
        "reflexMetrics": executor.reflex.get_metrics(),
        **dual_arm_frame_fields,
        "mosaicJpegB64": _mosaic_jpeg_b64(
            observation or wire,
            sensor=sensor,
            raw_observation=observation,
            show_hud=(mode != "vision"),
            include_base_depth=(
                mode != "vision"
                and bool(executor.active_constraints.get("includeBaseDepth", False))
                and not executor.explore.active
            ),
            precomputed_height_tile=precomputed_base_height_tile,
        ),
    }
    if mode == "oracle" and "rawSummary" in wire:
        frame["rawSummary"] = wire["rawSummary"]
        if "oracle" in wire:
            frame["oracle"] = wire["oracle"]
    elif mode == "sensors" and isinstance(wire.get("rawSummary"), dict):
        allowed_raw_keys = (
            "source",
            "contactForceN",
            "contactForceVectorN",
            "contactForceAvailable",
            "gripForceN",
            "gripWidthCm",
        )
        sanitized = {key: wire["rawSummary"][key] for key in allowed_raw_keys if key in wire["rawSummary"]}
        if sanitized:
            frame["rawSummary"] = sanitized
    for key in ("calibration", "cameraName"):
        if key in wire:
            frame[key] = wire[key]
    if message_type == "snapshot":
        raw_views = observation.get("cameraViews") if isinstance(observation, dict) else None
        frame.update(_snapshot_camera_fields(raw_views))
    return frame


def heartbeat_response(executor: ActionExecutor, message_type: str) -> dict[str, Any]:
    acknowledgement = executor.heartbeat()
    if message_type == "ping":
        return {"type": "pong", "ts": acknowledgement["captureMonoMs"]}
    return acknowledgement


def opcode_ack(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "opcode_ack",
        "episodeId": payload.get("episodeId"),
        "epoch": payload.get("epoch"),
        "goalId": payload.get("goalId"),
        "id": payload.get("id"),
        "status": "QUEUED",
    }


def normalize_evaluate(result: dict[str, Any], clock: dict[str, Any]) -> dict[str, Any]:
    raw = result.get("result", result)
    raw = raw if isinstance(raw, dict) else {"value": raw}
    success = raw.get("success")
    score = raw.get("score")
    if success is None and isinstance(score, (int, float)):
        success = bool(score >= 1.0)
    if score is None and isinstance(success, bool):
        score = 1.0 if success else 0.0
    reason = result.get("terminationReason", clock.get("terminationReason"))
    return {
        "success": success,
        "score": score,
        "terminated": bool(result.get("terminated", clock.get("terminated", reason == "terminated"))),
        "truncated": bool(result.get("truncated", clock.get("truncated", reason not in {None, "terminated"}))),
        "terminationReason": reason,
        "raw": raw,
    }


def _create_service(
    mock: bool = False,
    task: str = "PickCube-v1",
    observation_mode: str = "sensors",
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    robot_uids: str = "panda_wristcam",
    max_control_steps: int | None = None,
) -> ActionExecutor:
    if mock:
        mock_kwargs: dict[str, Any] = {"observation_mode": observation_mode}
        if max_control_steps is not None:
            mock_kwargs["clock"] = SimulationClock(max_control_steps=max_control_steps)
        return ActionExecutor(MockSimBackend(**mock_kwargs))
    resolved_robot_uids = None if (task.startswith("TwoRobot") and robot_uids == "panda_wristcam") else robot_uids
    backend_options: dict[str, Any] = {
        "sim_backend": sim_backend,
        "render_backend": render_backend,
        "robot_uids": resolved_robot_uids,
    }
    backend_options = {key: value for key, value in backend_options.items() if value}
    is_dual_task = task.startswith("TwoRobot")
    if max_control_steps is not None:
        backend_options["max_episode_steps"] = int(max_control_steps)
    elif is_dual_task:
        backend_options["max_episode_steps"] = DUAL_ARM_DEFAULT_MAX_CONTROL_STEPS
    executor = ActionExecutor(ManiSkillBackend(task=task, observation_mode=observation_mode, **backend_options))
    watchdog_ms = (
        DUAL_ARM_MANISKILL_WATCHDOG_TIMEOUT_MS
        if (is_dual_task or getattr(executor.backend, "is_dual_arm", False) is True)
        else MANISKILL_WATCHDOG_TIMEOUT_MS
    )
    executor.set_watchdog_timeout_ms(watchdog_ms)
    return executor


def _requires_auth(host: str) -> bool:
    normalized = host.strip().strip("[]").lower()
    if normalized == "localhost":
        return False
    try:
        return not ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return True


def _validate_server_auth(host: str, token: str | None) -> bool:
    required = _requires_auth(host)
    if required and not token:
        raise RuntimeError("RUA_SERVER_TOKEN must be configured when binding to a non-loopback host")
    return required or bool(token)


def _token_matches(
    expected: str | None,
    authorization: str | None,
    header_token: str | None,
    query_token: str | None = None,
) -> bool:
    if not expected:
        return False
    if header_token and hmac.compare_digest(header_token, expected):
        return True
    if query_token and hmac.compare_digest(query_token, expected):
        return True
    if authorization:
        scheme, separator, supplied = authorization.partition(" ")
        if separator and scheme.lower() == "bearer" and hmac.compare_digest(supplied.strip(), expected):
            return True
    return False


def create_app(
    executor: ActionExecutor | None = None,
    *,
    mock: bool = False,
    task: str | None = None,
    observation_mode: str | None = None,
    sim_backend: str = "cpu",
    render_backend: str = "cpu",
    robot_uids: str = "panda_wristcam",
    max_control_steps: int | None = None,
    fast_fps: float | None = None,
    host: str = "127.0.0.1",
    token: str | None = None,
) -> Any:
    """Build the FastAPI app, importing web dependencies only when requested."""
    server_token = os.environ.get("RUA_SERVER_TOKEN") if token is None else token
    auth_required = _validate_server_auth(host, server_token)
    service = executor or _create_service(
        mock=mock,
        task=task or os.environ.get("MANISKILL_TASK", "PickCube-v1"),
        observation_mode=observation_mode or os.environ.get("OBSERVATION_MODE", "sensors"),
        sim_backend=sim_backend,
        render_backend=render_backend,
        robot_uids=robot_uids,
        max_control_steps=max_control_steps,
    )
    if executor is not None and observation_mode is not None and hasattr(service.backend, "set_observation_mode"):
        service.backend.set_observation_mode(observation_mode)  # type: ignore[attr-defined]
    try:
        from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
    except ImportError as error:
        raise RuntimeError("FastAPI is required to create the PC server app") from error

    buffer = LatestFrameBuffer()
    app = FastAPI(
        title="Rua PC Simulation Server",
        docs_url=None if auth_required else "/docs",
        redoc_url=None if auth_required else "/redoc",
        openapi_url=None if auth_required else "/openapi.json",
    )
    app.state.executor = service
    app.state.telemetry_buffer = buffer
    telemetry_publisher = TelemetryPublisher(
        service,
        buffer,
        fast_fps=float(fast_fps if fast_fps is not None else os.environ.get("FAST_FPS", "3")),
    )
    app.state.telemetry_publisher = telemetry_publisher
    app.state.backend = service.backend_mode
    app.state.reflex_mode = "control_step_baseline"

    async def verify_http_auth(
        authorization: str | None = Header(default=None),
        x_rua_server_token: str | None = Header(default=None),
    ) -> None:
        if auth_required and not _token_matches(server_token, authorization, x_rua_server_token):
            raise HTTPException(status_code=401, detail="unauthorized")

    auth_dependencies = [Depends(verify_http_auth)] if auth_required else []

    @app.on_event("startup")
    async def start_simulation_loop() -> None:
        async def run_loop() -> None:
            last_mono_ms = time.monotonic() * 1000.0
            last_watchdog_ms = last_mono_ms
            while True:
                await asyncio.sleep(0.01)
                now_mono_ms = time.monotonic() * 1000.0
                await asyncio.to_thread(service.advance_idle_wall_time, now_mono_ms - last_mono_ms, False)
                last_mono_ms = now_mono_ms
                telemetry_publisher.tick(now_mono_ms)
                for event in service.drain_reflex_events():
                    buffer.publish_priority(event)
                if now_mono_ms - last_watchdog_ms >= 500.0:
                    await asyncio.to_thread(service.check_watchdog, service.session_active)
                    for event in service.drain_reflex_events():
                        buffer.publish_priority(event)
                    last_watchdog_ms = now_mono_ms

        app.state.simulation_loop = asyncio.create_task(run_loop())

    @app.on_event("shutdown")
    async def stop_simulation_loop() -> None:
        task = getattr(app.state, "simulation_loop", None)
        if task is not None:
            task.cancel()

    @app.post("/reset", dependencies=auth_dependencies)
    async def reset_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        result = await asyncio.to_thread(
            service.reset,
            seed=payload.get("seed"),
            mode=payload.get("clockMode"),
            scale=payload.get("scale"),
            task=payload.get("task"),
            observationMode=payload.get("observationMode"),
        )
        frame = build_telemetry_message(service, result.get("observation"))
        result["observation"] = frame
        if payload.get("task"):
            result["task"] = payload["task"]
        buffer.publish_telemetry(frame)
        return result

    @app.get("/snapshot/highres", dependencies=auth_dependencies)
    async def highres_snapshot(include_base_depth: bool = False) -> dict[str, Any]:
        observation = await asyncio.to_thread(service.capture_observation)
        need_base_depth = include_base_depth and getattr(service.backend, "observation_mode", "sensors") != "vision"
        height_tile = await asyncio.to_thread(_render_base_height_tile, observation) if need_base_depth else None
        payload = build_telemetry_message(
            service,
            observation,
            message_type="snapshot",
            precomputed_base_height_tile=height_tile,
        )
        if need_base_depth:
            height_b64 = await asyncio.to_thread(render_base_height_jpeg_b64, observation, precomputed_tile=height_tile)
            if height_b64:
                payload["baseHeightRgb"] = height_b64
        return payload

    def _format_explore_response(res: dict[str, Any]) -> dict[str, Any]:
        out = dict(res)
        obs = out.get("observation")
        if isinstance(obs, dict):
            out["observation"] = build_telemetry_message(service, obs, message_type="snapshot")
        return out

    @app.post("/explore/start", dependencies=auth_dependencies)
    async def explore_start_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_start,
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("episodeId", service.episode_id or "")),
            int(payload.get("epoch", service.active_epoch)),
            str(payload.get("goalId", service.active_goal_id or "")),
            str(payload.get("objective", "")),
            bool(payload.get("allowMotion", True)),
        )
        return _format_explore_response(res)

    @app.post("/explore/action", dependencies=auth_dependencies)
    async def explore_action_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_action,
            str(payload.get("sessionId", "")),
            str(payload.get("episodeId", service.episode_id or "")),
            int(payload.get("epoch", service.active_epoch)),
            int(payload.get("actionId", 0)),
            int(payload.get("observationId", 0)),
            str(payload.get("op", "")),
            list(payload.get("args") or []),
        )
        return _format_explore_response(res)

    @app.post("/explore/end", dependencies=auth_dependencies)
    async def explore_end_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        res = await asyncio.to_thread(
            service.explore_end,
            str(payload.get("sessionId", "")),
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("reason", "evidence_collected")),
        )
        return _format_explore_response(res)

    @app.post("/explore/summary", dependencies=auth_dependencies)
    async def explore_summary_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(service.explore_summary, payload)

    @app.post("/preview/motion", dependencies=auth_dependencies)
    async def preview_motion_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.preview_motion,
            str(payload.get("episodeId", service.episode_id or "")),
            payload.get("candidates"),
            payload.get("keepLevel"),
        )

    @app.post("/spatial_memory", dependencies=auth_dependencies)
    async def spatial_memory_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(
            service.sync_spatial_memory,
            str(payload.get("requestId", uuid.uuid4().hex)),
            str(payload.get("episodeId", service.episode_id or "")),
            payload.get("patch") if isinstance(payload.get("patch"), dict) else {},
        )

    @app.post("/evaluate", dependencies=auth_dependencies)
    async def evaluate_endpoint() -> dict[str, Any]:
        result = await asyncio.to_thread(service.evaluate)
        return normalize_evaluate(result, service.backend.clock.snapshot())

    @app.get("/health", dependencies=auth_dependencies)
    async def health_endpoint() -> dict[str, Any]:
        return service.get_health()

    @app.websocket("/ws/control")
    async def control_socket(socket: _FastAPIWebSocket) -> None:
        if auth_required and not _token_matches(
            server_token,
            socket.headers.get("authorization"),
            socket.headers.get("x-rua-server-token"),
            socket.query_params.get("token"),
        ):
            await socket.close(code=4401)
            return
        await socket.accept()
        connection_id = uuid.uuid4().hex
        conn_buffer = LatestFrameBuffer()
        service.register_session(connection_id)
        opcode_tail: asyncio.Task[Any] | None = None
        background_tasks: set[asyncio.Task[Any]] = set()
        pending_opcodes: list[tuple[dict[str, Any], threading.Event]] = []

        def track(task: asyncio.Task[Any]) -> None:
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        async def execute_opcode(
            payload: dict[str, Any],
            previous: asyncio.Task[Any] | None,
            cancel_event: threading.Event,
        ) -> None:
            try:
                if previous is not None:
                    try:
                        await previous
                    except asyncio.CancelledError:
                        return
                    except Exception:
                        pass
                if cancel_event.is_set():
                    receipt = await asyncio.to_thread(service.cancel_unstarted_opcode, payload, "preempted")
                else:
                    receipt = await submit_opcode_nonblocking(service, payload)
                if receipt.get("type") == "receipt" and receipt.get("status") not in TERMINAL_STATUSES:
                    conn_buffer.publish_priority(opcode_ack(payload))
                else:
                    conn_buffer.publish_priority(receipt)
                observation = await asyncio.to_thread(service.capture_observation)
                conn_buffer.publish_telemetry(build_telemetry_message(service, observation))
            finally:
                pending_opcodes[:] = [item for item in pending_opcodes if item[1] is not cancel_event]

        async def publish_executor_call(
            message_type: str,
            callable_value: Any,
            arguments: tuple[Any, ...],
            previous: asyncio.Task[Any] | None = None,
            response_fields: dict[str, Any] | None = None,
        ) -> None:
            if previous is not None:
                try:
                    await previous
                except asyncio.CancelledError:
                    return
                except Exception:
                    pass
            result = await asyncio.to_thread(callable_value, *arguments)
            if message_type == "preempt_ack":
                result = {"type": "preempt_ack", "cancelled": bool(result), **(response_fields or {})}
            conn_buffer.publish_priority(result)
            if message_type == "goal_ack" and result.get("episodeId") == service.episode_id and result.get("goalId") == service.active_goal_id:
                observation = await asyncio.to_thread(service.capture_observation)
                conn_buffer.publish_telemetry(build_telemetry_message(service, observation))

        try:
            while True:
                try:
                    payload = await asyncio.wait_for(socket.receive_json(), timeout=WS_IDLE_TIMEOUT_S)
                except asyncio.TimeoutError:
                    while True:
                        queued = conn_buffer.pop() or buffer.pop()
                        if queued is None:
                            break
                        await socket.send_json(queued)
                    continue
                message_type = payload.get("type")
                event_count = len(service.reflex.events)
                if message_type == "sync_goal":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "goal_ack",
                        service.sync_goal,
                        (
                            payload.get("requestId", ""), payload.get("episodeId", ""), payload.get("epoch", -1),
                            payload.get("goalSeq", -1), payload.get("goalId", ""), payload.get("constraints", {}),
                            payload.get("armId"),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "sync_goal", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_start":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_start_ack",
                        lambda *a: _format_explore_response(service.explore_start(*a)),
                        (
                            payload.get("requestId", ""),
                            payload.get("episodeId", ""),
                            payload.get("epoch", -1),
                            payload.get("goalId", ""),
                            payload.get("objective", ""),
                            bool(payload.get("allowMotion", True)),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_start", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_action":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_action_ack",
                        lambda *a: _format_explore_response(service.explore_action(*a)),
                        (
                            payload.get("sessionId", ""),
                            payload.get("episodeId", ""),
                            payload.get("epoch", -1),
                            payload.get("actionId", 0),
                            payload.get("observationId", 0),
                            payload.get("op", ""),
                            list(payload.get("args") or []),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_action", "status": "QUEUED"}
                elif message_type == "explore_end":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_result",
                        lambda *a: _format_explore_response(service.explore_end(*a)),
                        (
                            payload.get("sessionId", ""),
                            payload.get("requestId", ""),
                            payload.get("reason", "evidence_collected"),
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_end", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "explore_summary":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "explore_summary_ack",
                        service.explore_summary,
                        (payload,),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "explore_summary", "status": "QUEUED"}
                elif message_type == "sync_spatial_memory":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "spatial_memory_ack",
                        service.sync_spatial_memory,
                        (
                            payload.get("requestId", ""),
                            payload.get("episodeId", ""),
                            payload.get("patch") if isinstance(payload.get("patch"), dict) else {},
                        ),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "sync_spatial_memory", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                elif message_type == "opcode":
                    previous = opcode_tail
                    cancel_event = threading.Event()
                    pending_opcodes.append((payload, cancel_event))
                    task = asyncio.create_task(execute_opcode(payload, previous, cancel_event))
                    opcode_tail = task
                    track(task)
                    response = opcode_ack(payload)
                elif message_type in {"ping", "heartbeat"}:
                    response = heartbeat_response(service, message_type)
                elif message_type == "preempt":
                    requested_epoch = payload.get("epoch", -1)
                    if isinstance(requested_epoch, int) and not isinstance(requested_epoch, bool):
                        for pending_payload, cancel_event in tuple(pending_opcodes):
                            if (
                                str(pending_payload.get("episodeId")) == str(payload.get("episodeId", ""))
                                and pending_payload.get("epoch") == requested_epoch
                                and str(pending_payload.get("goalId")) == str(payload.get("goalId", ""))
                                and (payload.get("batchId") is None or str(pending_payload.get("batchId")) == str(payload.get("batchId")))
                                and pending_payload.get("interruptible", True)
                            ):
                                cancel_event.set()
                    task = asyncio.create_task(publish_executor_call(
                        "preempt_ack",
                        service.preempt,
                        (
                            payload.get("episodeId", ""), payload.get("epoch", -1),
                            payload.get("goalId", ""), payload.get("batchId"),
                        ),
                        None,
                        {
                            "requestId": payload.get("requestId"),
                            "episodeId": payload.get("episodeId", ""),
                            "epoch": payload.get("epoch", -1),
                            "goalId": payload.get("goalId", ""),
                            **({"batchId": payload["batchId"]} if payload.get("batchId") is not None else {}),
                            "reason": payload.get("reason"),
                        },
                    ))
                    track(task)
                    response = {"type": "request_ack", "requestType": "preempt", "status": "QUEUED"}
                elif message_type == "request_recovery":
                    previous = opcode_tail
                    task = asyncio.create_task(publish_executor_call(
                        "recovery_ack",
                        service.request_recovery,
                        (payload.get("episodeId", ""), payload.get("requestId", ""), payload.get("lockId", "")),
                        previous,
                    ))
                    opcode_tail = task
                    track(task)
                    response = {"type": "request_ack", "requestType": "request_recovery", "requestId": payload.get("requestId", ""), "status": "QUEUED"}
                else:
                    response = {"type": "error", "reason": "unknown_message_type"}
                for event in service.drain_reflex_events():
                    buffer.publish_priority(event)
                await socket.send_json(response)
                while True:
                    queued = conn_buffer.pop() or buffer.pop()
                    if queued is None:
                        break
                    if queued != response:
                        await socket.send_json(queued)
        except WebSocketDisconnect:
            pass
        finally:
            service.unregister_session(connection_id)
            pending = tuple(pending_opcodes)
            for pending_payload, cancel_event in pending:
                cancel_event.set()
                pending_epoch = pending_payload.get("epoch", -1)
                if isinstance(pending_epoch, int) and not isinstance(pending_epoch, bool):
                    await asyncio.to_thread(
                        service.preempt,
                        pending_payload.get("episodeId", ""),
                        pending_epoch,
                        pending_payload.get("goalId", ""),
                        pending_payload.get("batchId"),
                    )
            for task in background_tasks:
                task.cancel()

    return app


def main() -> None:
    try:
        import uvicorn
    except ImportError as error:
        raise SystemExit("Install pc_server/requirements.txt to run the FastAPI server") from error
    parser = argparse.ArgumentParser(description="Run the Rua PC simulation server")
    parser.add_argument("--mock", action="store_true", help="Use the deterministic Python mock backend")
    parser.add_argument("--task", default=os.environ.get("MANISKILL_TASK", "PickCube-v1"))
    parser.add_argument("--sim-backend", default="cpu")
    parser.add_argument("--render-backend", default="cpu")
    parser.add_argument("--robot-uids", default="panda_wristcam")
    parser.add_argument("--max-control-steps", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args()
    app_kwargs: dict[str, Any] = {
        "mock": arguments.mock,
        "task": arguments.task,
        "host": arguments.host,
        "sim_backend": arguments.sim_backend,
        "render_backend": arguments.render_backend,
        "robot_uids": arguments.robot_uids,
    }
    if arguments.max_control_steps is not None:
        app_kwargs["max_control_steps"] = arguments.max_control_steps
    uvicorn.run(
        create_app(**app_kwargs),
        host=arguments.host,
        port=arguments.port,
    )


if __name__ == "__main__":
    main()
