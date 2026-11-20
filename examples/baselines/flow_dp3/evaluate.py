"""加载独立 checkpoint，以观测历史和动作块在 CPU 仿真中闭环评估。"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from experiment_logging import ExperimentLogger, add_wandb_args, require_wandb, preserve_rng
from obs_adapter import config_from_contract
from rollout_evaluator import rollout_policy
from task_registry import TASKS, get_task
from control_modes import CONTROL_CHOICES, check_control_mode
from runtime_utils import load_policy, select_device, sha256
from pointcloud_inputs import ABLATIONS


def evaluate(args):
    if args.episodes < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("episodes 与 max_steps 必须为正数")
    if args.output.exists():
        raise FileExistsError(f"报告已存在：{args.output}；请选择新路径")
    trace_path = args.output.with_name(args.output.stem + "-trace.json")
    if getattr(args, "save_trace", False) and trace_path.exists():
        raise FileExistsError(trace_path)
    if args.video_dir and not args.save_video:
        raise ValueError("--video-dir 需要同时指定 --save-video")
    if args.video_fps is not None and args.video_fps < 1:
        raise ValueError("video-fps 必须为正整数")
    if args.wandb_upload_videos and (not args.save_video or args.wandb_mode == "disabled"):
        raise ValueError("上传 W&B 视频需要 --save-video 和 online/offline 的 --wandb-mode")
    video_dir = (args.video_dir or args.output.parent / (args.output.stem + "-videos")).resolve()
    if args.save_video:
        for seed in range(args.start_seed, args.start_seed + args.episodes):
            if (video_dir / f"seed_{seed}.mp4").exists():
                raise FileExistsError(f"视频已存在：{video_dir / f'seed_{seed}.mp4'}；请选择新目录")
    with preserve_rng():
        require_wandb(args)
    device = select_device(args.device)
    torch.manual_seed(args.policy_seed)
    policy, checkpoint = load_policy(args.checkpoint, device, use_ema=not args.raw_weights)
    if getattr(args, "ablation", None) is not None and args.ablation != checkpoint["ablation"]:
        raise ValueError("指定消融组别与 checkpoint 不匹配")
    if getattr(args, "n_action_steps", None) is not None:
        policy.config = replace(policy.config, n_action_steps=args.n_action_steps)
    contract = checkpoint["contract"]
    check_control_mode(getattr(args, "control_mode", None), contract)
    config = config_from_contract(contract)
    if args.env_id is not None and args.env_id != contract["env_id"]:
        raise ValueError("指定任务与 checkpoint 不匹配")
    args.max_steps = args.max_steps or get_task(contract["env_id"]).max_steps
    print(f'实际任务={contract["env_id"]} | robot={contract["robot_uids"]} | '
          f'control_mode={contract["control_mode"]} | action_dim={contract["action_dim"]}', flush=True)
    if contract.get("env_kwargs", {}).get("model_ids"):
        print(f'固定操作物体={contract["env_kwargs"]["model_ids"]}', flush=True)
    if policy.config.length_scale != config.length_scale:
        raise ValueError("checkpoint 中数据与策略长度尺度不一致")
    results = []
    started = time.monotonic()
    logger = None
    completed = False
    try:
        logger = ExperimentLogger(args, args.output.parent / (args.output.stem + "-logging"),
                                  {"policy": checkpoint["config"]["policy"], "contract": contract,
                                   "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": checkpoint["step"],
                                   "source_training_run": checkpoint.get("wandb"), "device": str(device),
                                   "max_steps": args.max_steps, "start_seed": args.start_seed,
                                   "policy_seed": args.policy_seed, "save_video": args.save_video},
                                  "eval", group=(checkpoint.get("wandb") or {}).get("id"))
        rollout = rollout_policy(
            policy, contract, device=device, episodes=args.episodes, start_seed=args.start_seed,
            policy_seed=args.policy_seed, max_steps=args.max_steps,
            reset_policy_seed_per_episode=getattr(args, "reset_policy_seed_per_episode", False),
            video_dir=video_dir, video_episodes=args.episodes if args.save_video else 0,
            video_fps=args.video_fps, save_trace=getattr(args, "save_trace", False),
            on_episode=lambda result, index, fps: (
                results.append(result),
                logger.log_episode(result, index, upload_video=args.wandb_upload_videos, fps=fps)))
        video_fps = rollout["video_fps"]
        completed = True
    finally:
        if logger is not None:
            logger.finish({"eval/success_once_rate": sum(r["success_once"] for r in results) / max(1, len(results)),
                           "eval/success_end_rate": sum(r["success_end"] for r in results) / max(1, len(results)),
                           "eval/episodes": len(results)}, exit_code=0 if completed else 1)
    report = {"algorithm": "flow_dp3", "encoder": policy.config.pointcloud_encoder_type,
              "representation": policy.config.pointcloud_representation, "ablation": checkpoint["ablation"],
              "pointcloud_input": checkpoint["pointcloud_input"],
              "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
              "checkpoint_step": checkpoint["step"], "weights": "raw" if args.raw_weights else "ema",
              "device": str(device), "contract": contract, "policy_seed": args.policy_seed,
              "max_steps": args.max_steps, "episodes": results,
              "n_action_steps": policy.config.n_action_steps,
              "reset_policy_seed_per_episode": getattr(args, "reset_policy_seed_per_episode", False),
              "success_once_rate": sum(r["success_once"] for r in results) / len(results),
              "success_end_rate": sum(r["success_end"] for r in results) / len(results),
              "elapsed_seconds": time.monotonic() - started,
              "save_video": args.save_video, "video_fps": video_fps if args.save_video else None,
              "wandb": logger.metadata if logger is not None else None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if getattr(args, "save_trace", False):
        trace_path.write_text(json.dumps({"checkpoint_sha256": report["checkpoint_sha256"],
                                         "n_action_steps": policy.config.n_action_steps,
                                         "episodes": rollout["traces"]}, ensure_ascii=False, indent=2) + "\n")
    print(f"成功率 once={report['success_once_rate']:.3f}, end={report['success_end_rate']:.3f}；报告={args.output}")

    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ablation", choices=list(ABLATIONS), help="仅校验checkpoint组别，不能覆盖模型输入")
    parser.add_argument("--control-mode", choices=CONTROL_CHOICES,
                        help="默认跟随checkpoint；只允许EE控制器校验")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=1000, help="与训练示范 seed 分离")
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--n-action-steps", type=int, help="只调整推理动作块长度，不改变模型权重；例如2与8对照")
    parser.add_argument("--reset-policy-seed-per-episode", action="store_true", help="每局从同一个随机流开始，便于配对比较")
    parser.add_argument("--save-trace", action="store_true", help="保存逐步任务诊断与实际动作；不输入模型")
    parser.add_argument("--env-id", choices=list(TASKS), help="可选任务校验；实际环境从 checkpoint 读取，不允许跨任务强制覆盖")
    parser.add_argument("--max-steps", type=int, help="默认按任务注册表；Draw不得超过300")
    parser.add_argument("--raw-weights", action="store_true", help="默认使用 EMA")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-video", action="store_true", help="保存每局 MP4，默认不录制")
    parser.add_argument("--video-dir", type=Path, help="默认 <报告文件名>-videos 目录")
    parser.add_argument("--video-fps", type=int, help="默认使用任务控制频率")
    add_wandb_args(parser)
    parser.add_argument("--wandb-upload-videos", action="store_true", help="将已录制的视频同时记录到 W&B")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
