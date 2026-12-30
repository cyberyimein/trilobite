"""Episode session manager enforcing turn-based stepping and evaluator isolation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .backend import BackendStepOutput, EbBackend
from .privacy import (
    RawPublicObservationInput,
    build_evaluator_result,
    build_public_observation,
)
from .protocol import (
    DEFAULT_RESOLUTION,
    EB_PROTOCOL_VERSION,
    EB_UPSTREAM_COMMIT,
    EbProtocolError,
    SUPPORTED_RESOLUTIONS,
    validate_discrete_action,
    validate_episode_index,
    validate_eval_set,
)


@dataclass
class _EpisodeState:
    episode_id: str
    eval_set: str
    episode_index: int
    task_variation: str
    instruction: str
    max_steps: int
    step: int = 0
    observation_id: int = 0
    terminated: bool = False
    truncated: bool = False
    termination_reason: Optional[str] = None
    # Evaluator-only fields — NEVER serialized into reset/step responses
    task_success: bool = False
    action_successes: List[bool] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    last_public_obs: Optional[Dict[str, Any]] = None


class EbSessionManager:
    """Stateful turn-based session manager wrapping an EbBackend."""

    def __init__(self, backend: EbBackend) -> None:
        self._backend = backend
        self._episode_seq = 0
        self._episode: Optional[_EpisodeState] = None
        self._closed = False

    @property
    def active_episode_id(self) -> Optional[str]:
        return self._episode.episode_id if self._episode else None

    def _now_mono_ms(self) -> float:
        return round(time.monotonic() * 1000.0, 3)

    def _to_public_obs(
        self,
        ep: _EpisodeState,
        out: BackendStepOutput,
        *,
        capture_mono_ms: float,
    ) -> Dict[str, Any]:
        return build_public_observation(
            RawPublicObservationInput(
                episode_id=ep.episode_id,
                observation_id=ep.observation_id,
                step=out.step,
                max_steps=out.max_steps,
                eval_set=out.eval_set,
                episode_index=out.episode_index,
                task_variation=out.task_variation,
                instruction=out.instruction,
                resolution=out.resolution,
                front_rgb_b64=out.front_rgb_b64,
                image_format=out.image_format,
                xyz_axes_drawn=out.xyz_axes_drawn,
                detection_boxes_drawn=out.detection_boxes_drawn,
                avg_obj_coord=out.avg_obj_coord,
                capture_mono_ms=capture_mono_ms,
                terminated=out.terminated,
                truncated=out.truncated,
                action_success=out.action_success,
                env_feedback=out.env_feedback,
                multiview=out.multiview,
            )
        )

    def reset(
        self,
        *,
        eval_set: str = "base",
        episode_index: int = 0,
        resolution: int = DEFAULT_RESOLUTION,
        detection_box: bool = True,
        multiview: bool = False,
    ) -> Dict[str, Any]:
        if self._closed:
            raise EbProtocolError("SERVER_CLOSED", "EB session manager is closed.", status_code=409)
        # Invalidate any prior episode BEFORE validation or backend reset so a failed reset
        # can NEVER leak or evaluate the previous episode's score.
        self._episode = None
        clean_set = validate_eval_set(eval_set)
        clean_idx = validate_episode_index(episode_index)
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution not in SUPPORTED_RESOLUTIONS:
            raise EbProtocolError(
                "INVALID_RESOLUTION",
                f"resolution must be one of {list(SUPPORTED_RESOLUTIONS)}, got {resolution!r}.",
            )
        if not isinstance(detection_box, bool):
            raise EbProtocolError("INVALID_DETECTION_BOX", "detectionBox must be a boolean.")
        if not isinstance(multiview, bool):
            raise EbProtocolError("INVALID_MULTIVIEW", "multiview must be a boolean.")

        out = self._backend.reset(
            clean_set,
            clean_idx,
            resolution=resolution,
            detection_box=detection_box,
            multiview=multiview,
        )
        self._episode_seq += 1
        episode_id = f"eb-{clean_set}-{clean_idx}-{self._episode_seq}"
        ep = _EpisodeState(
            episode_id=episode_id,
            eval_set=out.eval_set,
            episode_index=out.episode_index,
            task_variation=out.task_variation,
            instruction=out.instruction,
            max_steps=out.max_steps,
            step=out.step,
            observation_id=0,
            terminated=out.terminated,
            truncated=out.truncated,
            task_success=out.task_success,
        )
        public_obs = self._to_public_obs(ep, out, capture_mono_ms=self._now_mono_ms())
        ep.last_public_obs = public_obs
        self._episode = ep
        return {
            "protocolVersion": EB_PROTOCOL_VERSION,
            "upstreamCommit": EB_UPSTREAM_COMMIT,
            "episodeId": ep.episode_id,
            "evalSet": ep.eval_set,
            "episodeIndex": ep.episode_index,
            "taskVariation": ep.task_variation,
            "instruction": ep.instruction,
            "maxSteps": ep.max_steps,
            "observation": public_obs,
        }

    def step(self, *, episode_id: str, action: Any) -> Dict[str, Any]:
        if self._closed:
            raise EbProtocolError("SERVER_CLOSED", "EB session manager is closed.", status_code=409)
        ep = self._episode
        if ep is None:
            raise EbProtocolError(
                "NO_ACTIVE_EPISODE",
                "Cannot step before calling /reset.",
                status_code=409,
            )
        if not isinstance(episode_id, str) or episode_id != ep.episode_id:
            raise EbProtocolError(
                "EPISODE_MISMATCH",
                f"Episode mismatch: expected '{ep.episode_id}', got {episode_id!r}.",
                status_code=409,
            )
        if ep.terminated or ep.truncated or ep.step >= ep.max_steps:
            raise EbProtocolError(
                "EPISODE_TERMINATED",
                f"Episode '{ep.episode_id}' already ended (terminated={ep.terminated}, truncated={ep.truncated}, step={ep.step}/{ep.max_steps}).",
                status_code=409,
            )

        validated = validate_discrete_action(action)
        out = self._backend.step(validated)
        ep.step = out.step
        ep.observation_id += 1
        ep.terminated = out.terminated
        ep.truncated = out.truncated
        ep.task_success = out.task_success
        ep.action_successes.append(bool(out.action_success))
        ep.rewards.append(float(out.reward))
        if ep.terminated:
            ep.termination_reason = "task_success"
        elif ep.truncated:
            ep.termination_reason = "max_steps_reached"

        public_obs = self._to_public_obs(ep, out, capture_mono_ms=self._now_mono_ms())
        ep.last_public_obs = public_obs
        return {
            "protocolVersion": EB_PROTOCOL_VERSION,
            "episodeId": ep.episode_id,
            "observationId": ep.observation_id,
            "step": ep.step,
            "maxSteps": ep.max_steps,
            "action": validated.as_list(),
            "actionSuccess": bool(out.action_success),
            "envFeedback": str(public_obs.get("envFeedback", "")),
            "terminated": ep.terminated,
            "truncated": ep.truncated,
            "observation": public_obs,
        }

    def evaluate(self, *, episode_id: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise EbProtocolError(
                "MISSING_EPISODE_ID",
                "evaluate() requires an explicit non-empty 'episodeId'.",
                status_code=400,
            )
        ep = self._episode
        if ep is None:
            raise EbProtocolError(
                "NO_ACTIVE_EPISODE",
                "No episode to evaluate. Call /reset first.",
                status_code=409,
            )
        if episode_id != ep.episode_id:
            raise EbProtocolError(
                "EPISODE_MISMATCH",
                f"Episode mismatch: expected '{ep.episode_id}', got {episode_id!r}.",
                status_code=409,
            )
        return build_evaluator_result(
            episode_id=ep.episode_id,
            eval_set=ep.eval_set,
            episode_index=ep.episode_index,
            task_variation=ep.task_variation,
            instruction=ep.instruction,
            steps=ep.step,
            max_steps=ep.max_steps,
            task_success=ep.task_success,
            terminated=ep.terminated,
            truncated=ep.truncated,
            termination_reason=ep.termination_reason,
            action_successes=ep.action_successes,
        )

    def health(self) -> Dict[str, Any]:
        ep = self._episode
        return {
            "ok": not self._closed,
            "protocolVersion": EB_PROTOCOL_VERSION,
            "upstreamCommit": EB_UPSTREAM_COMMIT,
            "backend": self._backend.backend_kind,
            "activeEpisodeId": ep.episode_id if ep else None,
            "evalSet": ep.eval_set if ep else None,
            "episodeIndex": ep.episode_index if ep else None,
            "step": ep.step if ep else 0,
            "maxSteps": ep.max_steps if ep else None,
            "terminated": ep.terminated if ep else False,
            "truncated": ep.truncated if ep else False,
            "dataset": self._backend.dataset_info(),
        }

    def close(self, *, shutdown_backend: bool = False) -> Dict[str, Any]:
        prev_episode = self._episode.episode_id if self._episode else None
        self._episode = None
        if shutdown_backend and not self._closed:
            self._closed = True
            self._backend.close()
        return {
            "ok": True,
            "closedEpisodeId": prev_episode,
            "backendShutdown": bool(shutdown_backend),
        }
