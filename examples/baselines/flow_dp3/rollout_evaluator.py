"""Shared EMA rollouts and step-based training evaluation; simulator truth stays out of policy inputs."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import torch

from experiment_logging import preserve_rng
from obs_adapter import (config_from_contract, adapt_observation, make_env,
                         validate_env, action_bounds, clip_action)
from task_metrics import task_metrics
from task_registry import get_task


@torch.no_grad()
def rollout_policy(policy, contract, *, device, episodes=20, start_seed=1000, policy_seed=42,
                   max_steps=None, reset_policy_seed_per_episode=True, video_dir=None,
                   video_episodes=0, video_fps=None, save_trace=False, on_episode=None):
    """Evaluate an existing policy without changing its tensors, modes or the caller's RNG."""
    if episodes < 1 or start_seed < 0 or policy_seed < 0:
        raise ValueError("episodes 必须为正数，场景和策略种子不能为负")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps 必须为正数")
    if not 0 <= video_episodes <= episodes or (video_episodes and video_dir is None):
        raise ValueError("视频数量必须在 0..episodes 内，录像需指定目录")
    if video_fps is not None and video_fps < 1:
        raise ValueError("video_fps 必须为正数")
    device = torch.device(device)
    config = config_from_contract(contract)
    if policy.config.length_scale != config.length_scale:
        raise ValueError("数据与策略长度尺度不一致")
    max_steps = max_steps or get_task(contract["env_id"]).max_steps
    video_dir = Path(video_dir).resolve() if video_dir is not None else None
    if video_episodes:
        for seed in range(start_seed, start_seed + video_episodes):
            if (video_dir / f"seed_{seed}.mp4").exists():
                raise FileExistsError(video_dir / f"seed_{seed}.mp4")
    results, traces = [], []
    env = None
    started = time.monotonic()
    modes = {module: module.training for module in policy.modules()}
    with preserve_rng():
        try:
            policy.eval()
            torch.manual_seed(policy_seed)
            env = make_env(max_episode_steps=max_steps,
                           render_mode="rgb_array" if video_episodes else None, contract=contract)
            validate_env(env, contract)
            video_fps = video_fps or env.unwrapped.control_freq
            if video_episodes:
                from mani_skill.utils.wrappers.record import RecordEpisode
                env = RecordEpisode(env, output_dir=str(video_dir), save_trajectory=False, save_video=True,
                                    save_on_reset=False, info_on_video=False, video_fps=video_fps,
                                    save_video_trigger=lambda _: len(results) < video_episodes)
            for seed in range(start_seed, start_seed + episodes):
                if reset_policy_seed_per_episode:
                    torch.manual_seed(policy_seed)
                reset_start = time.monotonic()
                obs, _ = env.reset(seed=seed)
                validate_env(env, contract)
                reset_seconds = time.monotonic() - reset_start
                preprocess_start = time.monotonic()
                adapted, _ = adapt_observation(obs, env.unwrapped.agent, config, contract=contract)
                preprocess_seconds = time.monotonic() - preprocess_start
                history = deque([adapted] * policy.config.n_obs_steps, maxlen=policy.config.n_obs_steps)
                pending = deque()
                success_once, success_end, clipped, action_values, inferences = False, False, 0, 0, 0
                inference_seconds = 0.0
                simulation_seconds = 0.0
                executed_clipped, executed_values = 0, 0
                low, high = (torch.tensor(x) for x in action_bounds(contract))
                episode_trace = []
                for step in range(max_steps):
                    if not pending:
                        policy_obs = {key: torch.stack([frame[key] for frame in history], dim=1).to(device)
                                      for key in adapted}
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        inference_start = time.monotonic()
                        prediction = policy.predict_action(policy_obs)["action"][0].cpu()
                        inference_seconds += time.monotonic() - inference_start
                        inferences += 1
                        clipped += int(((prediction < low) | (prediction > high)).sum())
                        action_values += prediction.numel()
                        pending.extend(prediction)
                    action = pending.popleft()
                    executed_clipped += int(((action < low) | (action > high)).sum())
                    executed_values += action.numel()
                    step_start = time.monotonic()
                    executed = clip_action(action, contract)
                    obs, _, _, truncated, info = env.step(executed.numpy())
                    simulation_seconds += time.monotonic() - step_start
                    success_end = bool(torch.as_tensor(info["success"]).item())
                    success_once |= success_end
                    episode_trace.append({"step": step + 1, **task_metrics(env, info),
                                          "action": executed.tolist()})
                    # 不因瞬时 success/terminated 提前结束；统一执行到任务评估上限。
                    if bool(torch.as_tensor(truncated).item()):
                        break
                    preprocess_start = time.monotonic()
                    adapted, _ = adapt_observation(obs, env.unwrapped.agent, config, contract=contract)
                    preprocess_seconds += time.monotonic() - preprocess_start
                    history.append(adapted)
                result = {"seed": seed, "steps": step + 1, "success_once": success_once,
                          "success_end": success_end, "inferences": inferences,
                          "mean_inference_seconds": inference_seconds / max(1, inferences),
                          "reset_seconds": reset_seconds, "preprocess_seconds": preprocess_seconds,
                          "simulation_and_render_seconds": simulation_seconds,
                          "predicted_action_clip_fraction": clipped / max(1, action_values),
                          "executed_action_clip_fraction": executed_clipped / max(1, executed_values)}
                if episode_trace:
                    result.update({"final_task_metrics": {k: v for k, v in episode_trace[-1].items()
                                                           if k not in ("step", "action")},
                                   "final_arm_qvel_maxabs": episode_trace[-1]["arm_qvel_maxabs"],
                                   "success_steps": sum(x["success"] for x in episode_trace),
                                   "last40_success_fraction": sum(x["success"] for x in episode_trace[-40:]) / min(40, len(episode_trace))})
                    if "goal_error_m" in episode_trace[-1]:
                        result.update(final_goal_error_m=episode_trace[-1]["goal_error_m"],
                                      min_goal_error_m=min(x["goal_error_m"] for x in episode_trace))
                    if "is_grasped" in episode_trace[-1]:
                        result.update(grasped_once=any(x["is_grasped"] for x in episode_trace),
                                      grasped_end=episode_trace[-1]["is_grasped"])
                    if "is_tool_grasped" in episode_trace[-1]:
                        result.update(tool_grasped_once=any(x["is_tool_grasped"] for x in episode_trace),
                                      tool_cube_contact_once=any(x["tool_cube_contact"] for x in episode_trace),
                                      grasped_tool_contact_once=any(x["is_tool_grasped"] and x["tool_cube_contact"]
                                                                   for x in episode_trace))
                    if save_trace:
                        traces.append({"seed": seed, "steps": episode_trace})
                if len(results) < video_episodes:
                    encode_start = time.monotonic()
                    env.flush_video(name=f"seed_{seed}", verbose=True)
                    video_path = video_dir / f"seed_{seed}.mp4"
                    if not video_path.is_file() or not video_path.stat().st_size:
                        raise RuntimeError(f"视频录制未生成有效文件：{video_path}")
                    result["video_path"] = str(video_path)
                    result["video_encoding_seconds"] = time.monotonic() - encode_start
                results.append(result)
                print(json.dumps(result), flush=True)
                if on_episode is not None:
                    on_episode(result, len(results), video_fps)
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                # Restore even mixed per-module train/eval modes without changing parameters.
                for module, mode in modes.items():
                    module.training = mode
    summary = {"success_once_rate": sum(r["success_once"] for r in results) / episodes,
               "success_end_rate": sum(r["success_end"] for r in results) / episodes,
               "episodes": episodes, "elapsed_seconds": time.monotonic() - started,
               "mean_executed_action_clip_fraction": sum(r["executed_action_clip_fraction"] for r in results) / episodes}
    if all("final_goal_error_m" in r for r in results):
        summary["mean_final_goal_error_m"] = sum(r["final_goal_error_m"] for r in results) / episodes
    return {"episodes": results, "traces": traces, "summary": summary,
            "max_steps": max_steps, "video_fps": video_fps}


@dataclass(frozen=True)
class RolloutSettings:
    every: int = 10000
    episodes: int = 20
    start_seed: int = 1000
    policy_seed: int = 42
    video_episodes: int = 1

    def __post_init__(self):
        if any(type(value) is not int for value in asdict(self).values()):
            raise ValueError("评测频率、数量及种子必须为整数")
        if self.every < 0 or self.episodes < 1 or self.start_seed < 0 or self.policy_seed < 0:
            raise ValueError("评测频率/种子非负，episode 数必须为正数")
        if not 0 <= self.video_episodes <= self.episodes:
            raise ValueError("评测录像数量不能超过 episode 数量")


def add_rollout_args(parser):
    # None means inherit a resumed protocol, or use the documented fresh-run defaults.
    parser.add_argument("--rollout-every", type=int, help="默认10000次更新评测一次；0显式关闭")
    parser.add_argument("--rollout-episodes", type=int, help="默认每次评测20条完整轨迹")
    parser.add_argument("--rollout-start-seed", type=int, help="默认1000；固定验证场景起始seed")
    parser.add_argument("--rollout-policy-seed", type=int, help="默认42；每条轨迹重置策略随机流")
    parser.add_argument("--rollout-video-episodes", type=int, help="默认仅保存每次评测的首条视频；0关闭录像")


class TrainingRollout:
    """Keep the evaluation protocol and completed/best steps in resumable checkpoints."""
    def __init__(self, args, saved=None):
        previous = saved["settings"] if saved is not None else asdict(RolloutSettings())
        settings = {key: (getattr(args, "rollout_" + key, None)
                          if getattr(args, "rollout_" + key, None) is not None else value)
                    for key, value in previous.items()}
        self.settings = RolloutSettings(**settings)
        if saved is not None and asdict(self.settings) != previous:
            raise ValueError("恢复训练必须使用相同评测协议；省略参数会沿用checkpoint设置")
        self.last_eval_step = saved["last_eval_step"] if saved is not None else 0
        self.best_success_rate = saved["best_success_rate"] if saved is not None else None
        self.best_step = saved["best_step"] if saved is not None else None
        if type(self.last_eval_step) is not int or self.last_eval_step < 0:
            raise ValueError("checkpoint 评测步数无效")
        if self.best_success_rate is None:
            if self.best_step is not None or self.last_eval_step != 0:
                raise ValueError("checkpoint 缺少已完成评测的最佳分数")
        elif (not math.isfinite(self.best_success_rate) or not 0 <= self.best_success_rate <= 1 or
              type(self.best_step) is not int or not 0 < self.best_step <= self.last_eval_step):
            raise ValueError("checkpoint 最佳评测状态无效")

    def state_dict(self):
        return {"settings": asdict(self.settings), "last_eval_step": self.last_eval_step,
                "best_success_rate": self.best_success_rate, "best_step": self.best_step}

    def due(self, step):
        return self.settings.every > 0 and step > self.last_eval_step and step % self.settings.every == 0

    def evaluate(self, policy, contract, device, step, output):
        if not self.due(step):
            raise ValueError("当前步数不需要评测")
        directory = Path(output) / "rollouts" / f"step_{step:08d}"
        # Retrying a failed/crashed evaluation never overwrites earlier reports or videos.
        attempt = 1
        while (directory / f"attempt_{attempt:04d}").exists():
            attempt += 1
        directory = directory / f"attempt_{attempt:04d}"
        directory.mkdir(parents=True)
        report_path = directory / "report.json"
        print(f"[Rollout] step={step}, episodes={self.settings.episodes}, report={report_path}", flush=True)
        try:
            result = rollout_policy(policy, contract, device=device, episodes=self.settings.episodes,
                                    start_seed=self.settings.start_seed, policy_seed=self.settings.policy_seed,
                                    reset_policy_seed_per_episode=True, video_dir=directory / "videos",
                                    video_episodes=self.settings.video_episodes)
            summary = result["summary"]
            score = summary["success_end_rate"]
            if (len(result["episodes"]) != self.settings.episodes or
                    any(not math.isfinite(value) for value in summary.values()) or not 0 <= score <= 1):
                raise ValueError("评测结果不完整或非有限")
            improved = self.best_success_rate is None or score > self.best_success_rate
            report = {"status": "completed", "training_step": step, "weights": "ema",
                      "settings": asdict(self.settings), "contract": contract,
                      "summary": summary, "episodes": result["episodes"], "is_best_success": improved}
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        except Exception as error:
            report_path.write_text(json.dumps({"status": "failed", "training_step": step,
                                               "error": f"{type(error).__name__}: {error}"},
                                              ensure_ascii=False, indent=2) + "\n")
            raise
        self.last_eval_step = step
        if improved:
            self.best_success_rate, self.best_step = score, step
        print(f"[Rollout] step={step}, end={score:.3f}, once={summary['success_once_rate']:.3f}", flush=True)
        return summary, improved, str(report_path)
