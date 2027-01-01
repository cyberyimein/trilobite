#!/usr/bin/env python3
"""Official EmbodiedBench (EB-Manipulation) ManipPlanner Baseline Worker.

Runs inside WinPC WSL2 with `source ~/EmbodiedBench/activate_eb_man.sh` under `xvfb-run -a`.
Imports upstream `EBManEnv` and `ManipPlanner` verbatim without modifying `~/EmbodiedBench`,
replicates `EB_ManipulationEvaluator.evaluate()` for requested episode indices,
and emits one JSON line per episode with `RESULT_JSON:` prefix.

Supports two input modes on stdin:
1. Batch mode (default): stdin is a single JSON object containing `indices: [...]`.
2. Stream mode (`stream_mode: true`): first line of stdin is JSON config, worker prints
   `READY` once CoppeliaSim + ManipPlanner are initialized, then reads `NEXT_EP:<idx>`
   lines one-by-one (exiting on `QUIT` or EOF) for dual-worker dynamic work stealing.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

import numpy as np

from embodiedbench.envs.eb_manipulation.EBManEnv import EBManEnv, EVAL_SETS
from embodiedbench.envs.eb_manipulation.eb_man_utils import (
    draw_bounding_boxes,
    draw_xyz_coordinate,
    form_object_coord_for_input,
)
from embodiedbench.evaluator.config.eb_manipulation_example import (
    llm_examples,
    vlm_examples_ablation,
    vlm_examples_baseline,
)
from embodiedbench.evaluator.config.system_prompts import eb_manipulation_system_prompt
from embodiedbench.planner.manip_planner import ManipPlanner


def load_demonstration(eval_set: str, config: Dict[str, Any]) -> Dict[str, Any]:
    all_examples: Dict[str, Any] = {}
    if config["language_only"] == 1:
        if config["visual_icl"] == 1:
            for variation in EVAL_SETS[eval_set]:
                all_examples[variation] = vlm_examples_ablation[variation.split("_")[0]]
        else:
            for variation in EVAL_SETS[eval_set]:
                all_examples[variation] = llm_examples[variation.split("_")[0]]
    else:
        if (
            config["detection_box"] == 1
            and config["multiview"] == 0
            and config["visual_icl"] == 0
            and config["multistep"] == 0
        ):
            for variation in EVAL_SETS[eval_set]:
                all_examples[variation] = vlm_examples_baseline[variation.split("_")[0]]
        else:
            for variation in EVAL_SETS[eval_set]:
                all_examples[variation] = vlm_examples_ablation[variation.split("_")[0]]
    return all_examples


class UsageTracker:
    """Non-invasive observer on OpenAI chat.completions.create to record calls/tokens/cost."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.usd = 0.0

    def install(
        self,
        planner: ManipPlanner,
        *,
        reasoning_effort: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        client = getattr(getattr(planner, "model", None), "model", None)
        completions = getattr(getattr(client, "chat", None), "completions", None)
        if completions is None or not hasattr(completions, "create"):
            return
        orig_create = completions.create

        def wrapped_create(*args: Any, **kwargs: Any) -> Any:
            if reasoning_effort:
                extra_body = dict(kwargs.get("extra_body") or {})
                extra_body.setdefault("reasoning", {"effort": reasoning_effort})
                kwargs["extra_body"] = extra_body
            if seed is not None:
                kwargs.setdefault("seed", int(seed))
            resp = orig_create(*args, **kwargs)
            self.calls += 1
            usage = getattr(resp, "usage", None)
            if usage is not None:
                self.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                self.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                self.total_tokens += int(getattr(usage, "total_tokens", 0) or 0)
                cost = getattr(usage, "cost", None)
                if cost is None and hasattr(usage, "model_extra") and isinstance(usage.model_extra, dict):
                    cost = usage.model_extra.get("cost")
                if isinstance(cost, (int, float)):
                    self.usd += float(cost)
            return resp

        completions.create = wrapped_create


def _ensure_openai_compatible_respond(planner: ManipPlanner, model_name: str) -> None:
    """Route OpenAI-compatible remote models (e.g. deepseek/* on OpenRouter) via RemoteModel._call_gpt."""
    known_substrings = (
        "claude",
        "gemini",
        "gpt",
        "qwen",
        "Qwen",
        "Llama",
        "InternVL",
        "90b-vision",
    )
    if not any(sub in model_name for sub in known_substrings):
        planner.model.respond = planner.model._call_gpt


def run_single_episode(
    env: EBManEnv,
    planner: ManipPlanner,
    tracker: UsageTracker,
    *,
    eval_set: str,
    idx: int,
    camera_views: List[str],
    resolution: int,
    detection_box: int,
    language_only: int,
    seed: Optional[int],
) -> Dict[str, Any]:
    task_spec = f"{eval_set}:{idx}"
    tracker.reset()
    t0 = time.monotonic()
    try:
        env._current_episode_num = idx
        _, obs = env.reset()
        task_variation = str(getattr(env, "current_task_variation", ""))
        user_instruction = str(env.episode_language_instruction)
        img_path_list = env.save_image(camera_views)
        avg_obj_coord, all_avg_point_list, camera_extrinsics_list, camera_intrinsics_list = (
            form_object_coord_for_input(vars(copy.deepcopy(obs)), env.task_class, camera_views)
        )
        if not language_only:
            for i, img_path in enumerate(img_path_list):
                if "front_rgb" in img_path:
                    img_path_list[i] = draw_xyz_coordinate(img_path, resolution)
        if detection_box and not language_only:
            img_path_list = draw_bounding_boxes(
                img_path_list, all_avg_point_list, camera_extrinsics_list, camera_intrinsics_list
            )

        planner.reset()
        done = False
        rewards: List[float] = []
        action_successes: List[int] = []
        reasoning_list: List[str] = []
        info: Dict[str, Any] = {"task_success": 0, "episode_elapsed_seconds": 0}
        empty_plan_quit = False

        while not done:
            action, reasoning = planner.act(
                img_path_list, user_instruction, str(avg_obj_coord), task_variation
            )
            reasoning_list.append(str(reasoning))
            if len(action) == 0:
                rewards.append(0.0)
                action_successes.append(0)
                info = {"task_success": 0, "episode_elapsed_seconds": 0}
                empty_plan_quit = True
                break

            remaining = min(env._max_episode_steps - env._current_step, len(action))
            for action_single in action[:remaining]:
                obs, reward, done, info = env.step(action_single)
                planner.update_info(info)
                img_path_list = env.save_image(camera_views)
                rewards.append(float(reward))
                action_successes.append(int(bool(info.get("action_success", 0))))
                if done:
                    break

            avg_obj_coord, all_avg_point_list, camera_extrinsics_list, camera_intrinsics_list = (
                form_object_coord_for_input(copy.deepcopy(obs), env.task_class, camera_views)
            )
            if not done:
                if not language_only:
                    for i, img_path in enumerate(img_path_list):
                        if "front_rgb" in img_path:
                            img_path_list[i] = draw_xyz_coordinate(img_path, resolution)
                if detection_box and not language_only:
                    img_path_list = draw_bounding_boxes(
                        img_path_list,
                        all_avg_point_list,
                        camera_extrinsics_list,
                        camera_intrinsics_list,
                    )

        wall_sec = time.monotonic() - t0
        task_success = int(info.get("task_success", 0))
        valid_actions = sum(1 for x in action_successes if x)
        invalid_actions = sum(1 for x in action_successes if not x)
        reason = (
            "success"
            if task_success == 1
            else (
                "empty_plan"
                if empty_plan_quit
                else ("budget_exhausted" if env._current_step >= env._max_episode_steps else "task_fail")
            )
        )
        return {
            "task": task_spec,
            "episodeIndex": idx,
            "taskVariation": task_variation,
            "instruction": user_instruction,
            "status": "passed" if task_success == 1 else "failed",
            "score": task_success,
            "steps": int(env._current_step),
            "maxSteps": int(env._max_episode_steps),
            "plannerSteps": int(planner.planner_steps),
            "plannerOutputError": int(planner.output_json_error),
            "validActions": valid_actions,
            "invalidActions": invalid_actions,
            "avgReward": float(np.mean(rewards)) if rewards else 0.0,
            "wallSec": round(wall_sec, 2),
            "llmCalls": tracker.calls,
            "promptTokens": tracker.prompt_tokens,
            "completionTokens": tracker.completion_tokens,
            "usd": round(tracker.usd, 6),
            "seed": seed,
            "reason": reason,
        }
    except Exception as exc:
        wall_sec = time.monotonic() - t0
        return {
            "task": task_spec,
            "episodeIndex": idx,
            "status": "error",
            "score": 0,
            "wallSec": round(wall_sec, 2),
            "llmCalls": tracker.calls,
            "usd": round(tracker.usd, 6),
            "seed": seed,
            "reason": f"exception: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-1000:],
        }


def run_worker(cfg: Dict[str, Any]) -> None:
    if cfg.get("api_key"):
        os.environ["OPENAI_API_KEY"] = cfg["api_key"]
    if cfg.get("base_url"):
        os.environ["OPENAI_BASE_URL"] = cfg["base_url"]

    eval_set: str = cfg.get("eval_set", "base")
    model_name: str = cfg["model_name"]
    resolution: int = int(cfg.get("resolution", 500))
    detection_box: int = int(cfg.get("detection_box", 1))
    multiview: int = int(cfg.get("multiview", 0))
    n_shots: int = int(cfg.get("n_shots", 10))
    chat_history: int = int(cfg.get("chat_history", 0))
    language_only: int = int(cfg.get("language_only", 0))
    multistep: int = int(cfg.get("multistep", 0))
    visual_icl: int = int(cfg.get("visual_icl", 0))
    reasoning_effort: Optional[str] = cfg.get("reasoning_effort") or None
    seed: Optional[int] = int(cfg["seed"]) if cfg.get("seed") is not None else None
    log_path: str = cfg.get("log_path", "/tmp/eb_official_baseline")
    stream_mode: bool = bool(cfg.get("stream_mode", False))

    config = {
        "model_name": model_name,
        "model_type": "remote",
        "n_shots": n_shots,
        "resolution": resolution,
        "language_only": language_only,
        "chat_history": chat_history,
        "detection_box": detection_box,
        "multiview": multiview,
        "multistep": multistep,
        "visual_icl": visual_icl,
        "tp": 1,
    }

    os.makedirs(log_path, exist_ok=True)
    env = EBManEnv(
        eval_set=eval_set,
        img_size=(resolution, resolution),
        down_sample_ratio=1.0,
        log_path=log_path,
    )
    ic_examples = load_demonstration(eval_set, config)
    planner = ManipPlanner(
        model_name=model_name,
        model_type="remote",
        system_prompt=eb_manipulation_system_prompt,
        examples=ic_examples,
        n_shot=n_shots,
        chat_history=chat_history,
        language_only=language_only,
        multiview=multiview,
        multistep=multistep,
        visual_icl=visual_icl,
        tp=1,
    )
    _ensure_openai_compatible_respond(planner, model_name)
    tracker = UsageTracker()
    tracker.install(planner, reasoning_effort=reasoning_effort, seed=seed)

    camera_views = ["front_rgb", "wrist_rgb"] if multiview else ["front_rgb"]

    try:
        if stream_mode:
            print("READY", flush=True)
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                if line == "QUIT":
                    break
                if line.startswith("NEXT_EP:"):
                    idx = int(line.split(":", 1)[1].strip())
                    result = run_single_episode(
                        env,
                        planner,
                        tracker,
                        eval_set=eval_set,
                        idx=idx,
                        camera_views=camera_views,
                        resolution=resolution,
                        detection_box=detection_box,
                        language_only=language_only,
                        seed=seed,
                    )
                    print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False), flush=True)
        else:
            indices: List[int] = [int(i) for i in cfg["indices"]]
            for idx in indices:
                result = run_single_episode(
                    env,
                    planner,
                    tracker,
                    eval_set=eval_set,
                    idx=idx,
                    camera_views=camera_views,
                    resolution=resolution,
                    detection_box=detection_box,
                    language_only=language_only,
                    seed=seed,
                )
                print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Official EB ManipPlanner worker")
    parser.add_argument("--worker-tag", type=str, default="default", help="Unique worker tag for isolated process cleanup")
    parser.add_argument("--stream", action="store_true", help="Read single-line JSON config then NEXT_EP:<idx> commands")
    cli_args = parser.parse_args()

    if cli_args.stream:
        first_line = sys.stdin.readline()
        if not first_line:
            sys.exit(0)
        cfg = json.loads(first_line)
        cfg["stream_mode"] = True
    else:
        raw_cfg = sys.stdin.read()
        cfg = json.loads(raw_cfg)
    run_worker(cfg)
