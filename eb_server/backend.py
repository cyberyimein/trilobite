"""Backend abstractions for EB-Manipulation: MockEbBackend (offline) and RealEbManBackend (WSL2)."""
from __future__ import annotations

import base64
import copy
import io
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from .protocol import (
    DEFAULT_RESOLUTION,
    DiscreteAction7D,
    EbProtocolError,
    MAX_EPISODE_STEPS,
    VALID_EVAL_SETS,
)

# Valid 1x1 PNG (transparent pixel) used by offline MockEbBackend so image decoders succeed.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@dataclass
class BackendStepOutput:
    """Internal backend output separating public observation inputs from evaluator-only fields."""

    eval_set: str
    episode_index: int
    task_variation: str
    instruction: str
    resolution: int
    front_rgb_b64: str
    image_format: str
    xyz_axes_drawn: bool
    detection_boxes_drawn: bool
    avg_obj_coord: Dict[str, List[int]]
    step: int
    max_steps: int
    action_success: Optional[bool]
    env_feedback: Optional[str]
    terminated: bool
    truncated: bool
    # Evaluator-only fields (MUST NEVER cross into agent-facing observation)
    task_success: bool
    reward: float
    multiview: bool = False
    # Raw simulator dict kept solely to prove privacy isolation in tests; never forwarded
    raw_hidden_debug: Dict[str, Any] = field(default_factory=dict)


class EbBackend(Protocol):
    """Interface implemented by both RealEbManBackend and MockEbBackend."""

    @property
    def backend_kind(self) -> str: ...

    def dataset_info(self) -> Dict[str, Any]: ...

    def reset(
        self,
        eval_set: str,
        episode_index: int,
        *,
        resolution: int = DEFAULT_RESOLUTION,
        detection_box: bool = True,
        multiview: bool = False,
    ) -> BackendStepOutput: ...

    def step(self, action: DiscreteAction7D) -> BackendStepOutput: ...

    def close(self) -> None: ...


class MockEbBackend:
    """Deterministic offline backend mimicking EBManEnv semantics and edge cases.

    Supports:
    - Target voxel + gripper success condition
    - Planning failure simulation when x == 99 and y == 99 and z == 99 (action_success=False, still costs 1 step)
    - Cross-frame object re-numbering sorted by ascending Y coordinate
    - Arbitrary hidden-state injection (depths, masks, misc, object_informations, task_success)
      to test strict privacy isolation.
    """

    def __init__(
        self,
        *,
        max_steps: int = MAX_EPISODE_STEPS,
        hidden_state_override: Optional[Dict[str, Any]] = None,
        target_voxel: Tuple[int, int, int] = (50, 50, 15),
    ) -> None:
        self._max_steps = max_steps
        self._hidden_override: Dict[str, Any] = copy.deepcopy(hidden_state_override or {})
        self._target_voxel = target_voxel
        self._eval_set = "base"
        self._episode_index = 0
        self._task_variation = "pick_cube_shape"
        self._instruction = "pick up the red cube and place it into the container"
        self._resolution = DEFAULT_RESOLUTION
        self._detection_box = True
        self._multiview = False
        self._step = 0
        self._objects: List[Dict[str, Any]] = []
        self._terminated = False
        self._truncated = False
        self._task_success = False

    @property
    def backend_kind(self) -> str:
        return "mock"

    def set_hidden_state(self, hidden: Dict[str, Any]) -> None:
        self._hidden_override = copy.deepcopy(hidden)

    def dataset_info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_kind,
            "evalSets": list(VALID_EVAL_SETS),
            "mockEpisodesPerSet": 4,
            "maxSteps": self._max_steps,
        }

    def _sorted_avg_obj_coord(self) -> Dict[str, List[int]]:
        # Matches upstream form_obs_for_input: re-assigns "object 1..N" by ascending Y each frame!
        ordered = sorted(self._objects, key=lambda item: item["coord"][1])
        return {f"object {i + 1}": list(item["coord"]) for i, item in enumerate(ordered)}

    def _build_hidden_debug(self) -> Dict[str, Any]:
        base_hidden: Dict[str, Any] = {
            "front_depth": [[0.42, 0.43]],
            "wrist_depth": [[0.11, 0.12]],
            "front_mask": [[1, 2]],
            "misc": {"front_camera_near": 0.01, "front_camera_far": 5.0},
            "object_informations": {"cube_basic0": {"id": 1, "secret_pose": [0.2, 0.0, 0.75]}},
            "gripper_pose": [0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 1.0],
            "joint_positions": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7],
            "task_success": 1.0 if self._task_success else 0.0,
        }
        base_hidden.update(self._hidden_override)
        return base_hidden

    def reset(
        self,
        eval_set: str,
        episode_index: int,
        *,
        resolution: int = DEFAULT_RESOLUTION,
        detection_box: bool = True,
        multiview: bool = False,
    ) -> BackendStepOutput:
        if eval_set not in VALID_EVAL_SETS:
            raise EbProtocolError("INVALID_EVAL_SET", f"Unknown evalSet: {eval_set}")
        if episode_index >= 4:
            raise EbProtocolError(
                "EPISODE_INDEX_OUT_OF_RANGE",
                f"Mock backend has 4 episodes per set (0..3), got {episode_index}.",
            )
        self._eval_set = eval_set
        self._episode_index = episode_index
        self._task_variation = (
            "stack_cubes_color" if episode_index % 2 == 1 else "pick_cube_shape"
        )
        self._instruction = (
            f"[{eval_set}#{episode_index}] pick up the target cube and place it on the goal"
        )
        self._resolution = resolution
        self._detection_box = detection_box
        self._multiview = bool(multiview)
        self._step = 0
        self._terminated = False
        self._truncated = False
        self._task_success = False
        # Two objects whose Y-order can swap across steps to exercise ID drift!
        self._objects = [
            {"internal": "cube_red", "coord": [40, 30, 12]},
            {"internal": "container_blue", "coord": [50, 60, 12]},
        ]
        return BackendStepOutput(
            eval_set=self._eval_set,
            episode_index=self._episode_index,
            task_variation=self._task_variation,
            instruction=self._instruction,
            resolution=self._resolution,
            front_rgb_b64=_TINY_PNG_B64,
            image_format="png",
            xyz_axes_drawn=True,
            detection_boxes_drawn=self._detection_box,
            avg_obj_coord=self._sorted_avg_obj_coord(),
            step=0,
            max_steps=self._max_steps,
            action_success=None,
            env_feedback=None,
            terminated=False,
            truncated=False,
            task_success=False,
            reward=0.0,
            raw_hidden_debug=self._build_hidden_debug(),
        )

    def step(self, action: DiscreteAction7D) -> BackendStepOutput:
        self._step += 1
        # Simulate planning failure at extreme corner (99, 99, 99) — still consumes 1 step!
        if (action.x, action.y, action.z) == (99, 99, 99):
            action_success = False
            reward = -1.0
            task_success = False
            env_feedback = (
                f"You are currently performing the task intended to {self._instruction.lower()} "
                f"At this moment, you have completed executing {self._step} steps. "
                f"Last action is invalid. Could not find a path.The current reward obtained is -1."
            )
        else:
            action_success = True
            # Move first object when gripper closes near it or directly move it to exercise Y-order swap
            if action.gripper == 0:
                self._objects[0]["coord"] = [action.x, action.y, action.z]
            task_success = (
                (action.x, action.y, action.z) == self._target_voxel
                and action.gripper == 1
            )
            reward = 1.0 if task_success else 0.0
            env_feedback = (
                f"You are currently performing the task intended to {self._instruction.lower()} "
                f"At this moment, you have completed executing {self._step} steps. "
                f"Last action is valid. The current reward obtained is {reward}."
            )

        self._task_success = task_success
        self._terminated = task_success
        self._truncated = (not task_success) and (self._step >= self._max_steps)

        return BackendStepOutput(
            eval_set=self._eval_set,
            episode_index=self._episode_index,
            task_variation=self._task_variation,
            instruction=self._instruction,
            resolution=self._resolution,
            front_rgb_b64=_TINY_PNG_B64,
            image_format="png",
            xyz_axes_drawn=True,
            detection_boxes_drawn=self._detection_box,
            avg_obj_coord=self._sorted_avg_obj_coord(),
            step=self._step,
            max_steps=self._max_steps,
            action_success=action_success,
            env_feedback=env_feedback,
            terminated=self._terminated,
            truncated=self._truncated,
            task_success=task_success,
            reward=reward,
            multiview=self._multiview,
            raw_hidden_debug=self._build_hidden_debug(),
        )

    def close(self) -> None:
        return None


class RealEbManBackend:
    """Adapter wrapping upstream EmbodiedBench EBManEnv@9be4e980.

    Reuses a single CoppeliaSim/PyRep instance across episodes and eval sets
    to avoid CoppeliaSim 4.1.0 + PyRep QApplication shutdown segfaults.
    Must be created and called exclusively from one dedicated thread (main thread).
    """

    def __init__(
        self,
        *,
        initial_eval_set: str = "base",
        resolution: int = DEFAULT_RESOLUTION,
        detection_box: bool = True,
        eb_root: Optional[str] = None,
    ) -> None:
        self._resolution = resolution
        self._detection_box = detection_box
        self._multiview = False
        self._eb_root = eb_root or os.environ.get(
            "EMBODIEDBENCH_ROOT", os.path.expanduser("~/EmbodiedBench")
        )
        self._current_eval_set = initial_eval_set
        self._current_episode_index = 0
        self._env: Any = None
        self._datasets_by_set: Dict[str, Any] = {}
        self._tmp_dir = tempfile.mkdtemp(prefix="rua_eb_server_")
        self._init_upstream(initial_eval_set, resolution)

    @property
    def backend_kind(self) -> str:
        return "eb_manipulation"

    def _init_upstream(self, eval_set: str, resolution: int) -> None:
        import sys

        if self._eb_root and self._eb_root not in sys.path:
            sys.path.insert(0, self._eb_root)
        # YOLO("yolo11n.pt") in eb_man_utils resolves relative to CWD
        if self._eb_root and os.path.isdir(self._eb_root):
            os.chdir(self._eb_root)

        from embodiedbench.envs.eb_manipulation.EBManEnv import EBManEnv

        self._env = EBManEnv(
            eval_set=eval_set,
            render_mode=None,
            img_size=(resolution, resolution),
            down_sample_ratio=1.0,
            log_path=self._tmp_dir,
        )
        self._datasets_by_set[eval_set] = list(self._env.dataset)

    def _ensure_eval_set_loaded(self, eval_set: str) -> List[Any]:
        if eval_set in self._datasets_by_set:
            return self._datasets_by_set[eval_set]
        from pathlib import Path
        from amsolver.backend.utils import task_file_to_task_class
        from amsolver.task_environment import TTMS_FOLDER
        from embodiedbench.envs.eb_manipulation.EBManEnv import EVAL_SETS

        task_files = EVAL_SETS[eval_set]
        eval_tasks = [task_file_to_task_class(t, parent_folder="vlm") for t in task_files]
        data_folder = Path(os.path.join(TTMS_FOLDER, f"data/{eval_set}/eval"))
        dataset = self._env._load_dataset(eval_tasks, data_folder, task_files)
        self._datasets_by_set[eval_set] = list(dataset)
        return self._datasets_by_set[eval_set]

    def dataset_info(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_kind,
            "currentEvalSet": self._current_eval_set,
            "loadedEvalSets": {k: len(v) for k, v in self._datasets_by_set.items()},
            "resolution": self._resolution,
            "detectionBox": self._detection_box,
            "maxSteps": int(self._env._max_episode_steps),
        }

    def _render_official_front_rgb_and_coords(
        self,
        obs_dict: Dict[str, Any],
        *,
        detection_box: bool,
        multiview: bool = False,
    ) -> Tuple[str, Dict[str, List[int]]]:
        from PIL import Image
        from embodiedbench.envs.eb_manipulation.eb_man_utils import (
            draw_bounding_boxes,
            draw_xyz_coordinate,
            form_object_coord_for_input,
        )

        camera_views = ["front_rgb"]
        avg_obj_coord, all_avg_point_list, cam_ext, cam_int = form_object_coord_for_input(
            obs_dict,
            self._env.task_class,
            camera_views,
        )
        img_path = os.path.join(
            self._tmp_dir,
            f"ep{self._current_episode_index}_step{self._env._current_step}_front_rgb.png",
        )
        annotated_path = img_path
        try:
            Image.fromarray(obs_dict["front_rgb"]).save(img_path)
            annotated_path = draw_xyz_coordinate(img_path, self._resolution)
            if detection_box:
                out_paths = draw_bounding_boxes(
                    [annotated_path], all_avg_point_list, cam_ext, cam_int
                )
                annotated_path = out_paths[0]

            with Image.open(annotated_path) as im:
                front_im = im.convert("RGB")
                if multiview and "wrist_rgb" in obs_dict and obs_dict["wrist_rgb"] is not None:
                    wrist_im = Image.fromarray(obs_dict["wrist_rgb"]).convert("RGB")
                    if wrist_im.size != front_im.size:
                        wrist_im = wrist_im.resize(front_im.size)
                    w, h = front_im.size
                    combined = Image.new("RGB", (w * 2, h))
                    combined.paste(front_im, (0, 0))
                    combined.paste(wrist_im, (w, 0))
                    out_im = combined
                else:
                    out_im = front_im
                buf = io.BytesIO()
                out_im.save(buf, format="JPEG", quality=90)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            for p in {img_path, annotated_path}:
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass

        clean_coords = {str(k): [int(v[0]), int(v[1]), int(v[2])] for k, v in avg_obj_coord.items()}
        return b64, clean_coords

    def reset(
        self,
        eval_set: str,
        episode_index: int,
        *,
        resolution: int = DEFAULT_RESOLUTION,
        detection_box: bool = True,
        multiview: bool = False,
    ) -> BackendStepOutput:
        if resolution != self._resolution:
            raise EbProtocolError(
                "RESOLUTION_MISMATCH",
                f"Live EBManEnv was launched with resolution={self._resolution}; cannot switch to {resolution} without restart.",
            )
        dataset = self._ensure_eval_set_loaded(eval_set)
        if episode_index < 0 or episode_index >= len(dataset):
            raise EbProtocolError(
                "EPISODE_INDEX_OUT_OF_RANGE",
                f"episodeIndex {episode_index} out of range for evalSet='{eval_set}' (size={len(dataset)}).",
            )
        self._current_eval_set = eval_set
        self._current_episode_index = episode_index
        self._detection_box = detection_box
        self._multiview = bool(multiview)

        # Reuse the live CoppeliaSim env by pointing dataset and episode cursor directly
        self._env.dataset = dataset
        self._env.number_of_episodes = len(dataset)
        self._env._current_episode_num = episode_index
        instruction, obs = self._env.reset()
        obs_dict = vars(obs)
        front_b64, avg_obj_coord = self._render_official_front_rgb_and_coords(
            obs_dict, detection_box=detection_box, multiview=self._multiview
        )
        return BackendStepOutput(
            eval_set=eval_set,
            episode_index=episode_index,
            task_variation=str(self._env.current_task_variation),
            instruction=str(instruction),
            resolution=self._resolution,
            front_rgb_b64=front_b64,
            image_format="jpeg",
            xyz_axes_drawn=True,
            detection_boxes_drawn=detection_box,
            avg_obj_coord=avg_obj_coord,
            step=int(self._env._current_step),
            max_steps=int(self._env._max_episode_steps),
            action_success=None,
            env_feedback=None,
            terminated=False,
            truncated=False,
            task_success=False,
            reward=0.0,
            multiview=self._multiview,
        )

    def step(self, action: DiscreteAction7D) -> BackendStepOutput:
        obs_dict, reward, done, info = self._env.step(action.as_list())
        action_success = float(info.get("action_success", 0.0)) == 1.0
        task_success = float(info.get("task_success", 0.0)) == 1.0
        step_num = int(info.get("env_step", self._env._current_step))
        max_steps = int(self._env._max_episode_steps)
        terminated = bool(done and task_success)
        truncated = bool(done and not task_success)

        front_b64, avg_obj_coord = self._render_official_front_rgb_and_coords(
            obs_dict, detection_box=self._detection_box, multiview=self._multiview
        )
        return BackendStepOutput(
            eval_set=self._current_eval_set,
            episode_index=self._current_episode_index,
            task_variation=str(self._env.current_task_variation),
            instruction=str(info.get("instruction", self._env.episode_language_instruction)),
            resolution=self._resolution,
            front_rgb_b64=front_b64,
            image_format="jpeg",
            xyz_axes_drawn=True,
            detection_boxes_drawn=self._detection_box,
            avg_obj_coord=avg_obj_coord,
            step=step_num,
            max_steps=max_steps,
            action_success=action_success,
            env_feedback=str(info.get("env_feedback", "")),
            terminated=terminated,
            truncated=truncated,
            task_success=task_success,
            reward=float(reward),
            multiview=self._multiview,
        )

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None
