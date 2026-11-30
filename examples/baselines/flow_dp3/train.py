"""离线 FlowDP3 训练：按 episode 留出验证、训练集统计、EMA 和可恢复 checkpoint。"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import default_collate

from dataset import DemoDataset
from experiment_logging import ExperimentLogger, add_wandb_args, require_wandb, preserve_rng
from policy import FlowDP3, PolicyConfig, update_ema
from obs_adapter import config_from_contract
from task_registry import TASKS
from control_modes import CONTROL_CHOICES
from pointcloud_inputs import ABLATIONS, ablation_group
from rollout_evaluator import TrainingRollout, add_rollout_args

from runtime_utils import (DEFAULT_CONFIG, canonical, load_config, save_checkpoint,
                           select_device, sha256, to_device, CHECKPOINT_VERSION,
                           pointcloud_contract, validate_checkpoint)


def sample_batch(dataset, size, generator):
    indices = torch.randint(len(dataset), (size,), generator=generator).tolist()
    return default_collate([dataset[index] for index in indices])


def train(args):
    config = load_config(args.config, getattr(args, "ablation", None))
    settings = config["training"]
    steps = args.steps if args.steps is not None else settings["steps"]
    batch_size = args.batch_size if args.batch_size is not None else settings["batch_size"]
    if steps < 1 or batch_size < 1 or args.wandb_log_every < 1 or settings["lr"] <= 0 or settings["grad_clip"] <= 0 or any(
        settings[key] < 1 for key in ("val_every", "val_batches", "checkpoint_every")
    ):
        raise ValueError("步数、批大小、学习率、裁剪阈值及检查频率必须为正数")
    with preserve_rng():
        require_wandb(args)
    device = select_device(args.device)
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    policy_config = PolicyConfig(**config["policy"])
    common = dict(horizon=policy_config.horizon, n_obs_steps=policy_config.n_obs_steps,
                  n_action_steps=policy_config.n_action_steps, val_ratio=settings["val_ratio"], seed=settings["seed"],
                  control_mode=getattr(args, "control_mode", None))
    training = DemoDataset(args.data, split="train", **common)
    validation = DemoDataset(args.data, split="val", **common)
    config_from_contract(training.contract)
    if args.env_id is not None and args.env_id != training.contract["env_id"]:
        raise ValueError("指定训练任务与 HDF5 不匹配")
    for field in ("state_dim", "action_dim"):
        recorded = training.contract[field]
        if field in config["policy"] and config["policy"][field] != recorded:
            raise ValueError(f"配置 {field} 与数据契约不匹配")
        config["policy"][field] = recorded
    required_version = settings.get("required_contract_version")
    if required_version is not None and training.contract["version"] != required_version:
        raise ValueError(f"配置要求数据契约 v{required_version}，实际为 v{training.contract['version']}；"
                         "请使用保持示范的新数据，旧实验恢复需沿用原保存配置")
    policy_config = PolicyConfig(**config["policy"])
    if training.contract["pointcloud"]["length_scale"] != policy_config.length_scale:
        raise ValueError("数据与策略 length_scale 不一致，拒绝重复或错误缩放")
    group = ablation_group(policy_config)
    input_contract = pointcloud_contract(policy_config, training.contract)
    fingerprint = sha256(args.data)
    model = FlowDP3(policy_config).to(device)
    states, actions = training.normalizer_data()
    model.state_normalizer.fit(states)
    model.action_normalizer.fit(actions)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]),
                                 weight_decay=settings["weight_decay"], eps=1e-8)
    sampler = torch.Generator().manual_seed(settings["seed"] + 10)
    step, best_validation = 0, math.inf
    # 学习率以配置的总 steps 为基准；--steps 可用于提前停下，不改变预定调度。
    def lr_multiplier(index):
        warmup = settings["warmup_steps"]
        if index < warmup:
            return index / max(1, warmup)
        progress = min(1, (index - warmup) / max(1, settings["steps"] - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    output_root = args.output.resolve()
    output = output_root / group / f"seed_{settings['seed']}"
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        validate_checkpoint(checkpoint)
        if checkpoint["data_sha256"] != fingerprint or canonical(
            checkpoint["config"]
        ) != canonical(config) or canonical(checkpoint["contract"]) != canonical(training.contract):
            raise ValueError("resume 的格式、配置、数据指纹或输入契约不匹配")
        if checkpoint["batch_size"] != batch_size:
            raise ValueError("恢复训练需要相同 batch_size")
        model.load_state_dict(checkpoint["model"], strict=True)
        ema.load_state_dict(checkpoint["ema"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        sampler.set_state(checkpoint["sampler_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            if checkpoint["cuda_rng"] is None:
                raise ValueError("不能精确地将 CPU 训练恢复到显卡；请使用同一计算设备")
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        elif checkpoint["cuda_rng"] is not None:
            raise ValueError("不能精确地将显卡训练恢复到 CPU")
        step = checkpoint["step"]
        best_validation = checkpoint["best_validation"]
        resume_dir = Path(args.resume).resolve().parent
        if output_root not in (resume_dir, resume_dir.parent.parent):
            raise ValueError("resume 必须写回原训练输出目录，防止混淆运行记录")
        output = resume_dir
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出目录非空：{output}；请选择新目录或显式 --resume")
    rollout = TrainingRollout(args, (checkpoint or {}).get("rollout"))
    if rollout.last_eval_step > step:
        raise ValueError("checkpoint 的评测进度超过训练步数")
    if step > steps or (step == steps and not rollout.due(step)):
        raise ValueError(f"目标 steps={steps} 必须大于已训练 step={step}")
    output.mkdir(parents=True, exist_ok=True)
    import yaml
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    run = {"algorithm": "flow_dp3", "encoder": policy_config.pointcloud_encoder_type,
           "representation": policy_config.pointcloud_representation, "ablation": group,
           "seed": settings["seed"], "pointcloud_input": input_contract, "device": str(device),
           "torch": str(torch.__version__), "data": str(args.data.resolve()), "data_sha256": fingerprint,
           "contract": training.contract, "data_group": training.group_name,
           "train_episodes": training.episodes, "val_episodes": validation.episodes,
           "train_windows": len(training), "val_windows": len(validation),
           "parameter_count": sum(p.numel() for p in model.parameters()), "batch_size": batch_size}
    run["rollout"] = rollout.state_dict()
    run["encoder_parameter_count"] = sum(p.numel() for p in model.distance_encoder.parameters())
    (output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(run, ensure_ascii=False), flush=True)
    started = time.monotonic()
    logger = None
    completed = False
    try:
        name_prefix = getattr(args, "wandb_name", None) or training.contract["env_id"].lower()
        args.wandb_name = f"{name_prefix}-{group}-seed{settings['seed']}"
        logger = ExperimentLogger(args, output, {**config, "runtime": run, "target_steps": steps},
                                  "train", resume=bool(args.resume), previous=(checkpoint or {}).get("wandb"))
        run["wandb"] = logger.metadata
        (output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
        def checkpoint_payload():
            return {"format_version": CHECKPOINT_VERSION, "config": config, "contract": training.contract,
                    "pointcloud_input": input_contract, "ablation": group, "data_group": training.group_name,
                    "data_sha256": fingerprint, "model": model.state_dict(), "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "batch_size": batch_size, "best_validation": best_validation,
                    "rollout": rollout.state_dict(), "wandb": logger.metadata,
                    "sampler_rng": sampler.get_state(), "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}

        # The loaded CPU payload can be large; the live model/optimizer now own the state.
        checkpoint = None
        with (output / "metrics.jsonl").open("a") as metrics:
            def finish_step(record):
                is_best_success = False
                if rollout.due(step):
                    optimizer.zero_grad(set_to_none=True)
                    # A failed/interrupted evaluation can resume this exact update.
                    save_checkpoint(output / "last.pt", checkpoint_payload())
                    summary, is_best_success, report_path = rollout.evaluate(
                        ema, training.contract, device, step, output)
                    record["rollout"] = summary
                    record["rollout_report"] = report_path
                metrics.write(json.dumps(record, allow_nan=False) + "\n")
                metrics.flush()
                if (step == 1 or step % args.wandb_log_every == 0 or step == steps or
                        "val_loss" in record or "rollout" in record):
                    # Same W&B run and global_step for loss and closed-loop success.
                    logger.log_training(record)
                if step == 1 or step % 10 == 0 or step == steps or "rollout" in record:
                    print(json.dumps(record), flush=True)
                if step % settings["checkpoint_every"] == 0 or step == steps or "rollout" in record:
                    payload = checkpoint_payload()
                    if is_best_success:
                        save_checkpoint(output / "best_success.pt", payload)
                    save_checkpoint(output / "last.pt", payload)

            # A pre-evaluation last.pt has an update but no completed evaluation yet.
            if rollout.due(step):
                finish_step({"step": step})
            while step < steps:
                model.train()
                batch = to_device(sample_batch(training, batch_size, sampler), device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练损失非有限")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                decay = update_ema(ema, model, step)
                step += 1
                record = {"step": step, "train_loss": float(loss.detach().cpu()),
                          "grad_norm": float(grad_norm.cpu()), "lr": scheduler.get_last_lr()[0], "ema_decay": decay}
                del batch, loss, grad_norm
                if step % settings["val_every"] == 0 or step == steps:
                    # Fixed independent validation RNG; no effect on training sampling.
                    with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []), torch.no_grad():
                        torch.manual_seed(settings["seed"] + 100)
                        generator = torch.Generator().manual_seed(settings["seed"] + 101)
                        losses = [ema.compute_loss(to_device(sample_batch(validation, batch_size, generator), device))
                                  for _ in range(settings["val_batches"])]
                        record["val_loss"] = float(torch.stack(losses).mean().cpu())
                        del losses
                    if not math.isfinite(record["val_loss"]):
                        raise FloatingPointError("验证损失非有限")
                    # Loss remains diagnostic; it never selects or triggers a checkpoint.
                    best_validation = min(best_validation, record["val_loss"])
                finish_step(record)
        completed = True
    finally:
        training.close()
        validation.close()
        if logger is not None:
            summary = {"train/final_step": step}
            if math.isfinite(best_validation):
                summary["val/best_loss"] = best_validation
            if rollout.best_success_rate is not None:
                summary["rollout/best_success_end_rate"] = rollout.best_success_rate
                summary["rollout/best_step"] = rollout.best_step
            logger.finish(summary, exit_code=0 if completed else 1)
    print(f"完成 {step} updates；{time.monotonic() - started:.1f}s；checkpoint={output / 'last.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ablation", choices=list(ABLATIONS), help="选择四组固定点云配置；与显式配置冲突时报错")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--control-mode", choices=CONTROL_CHOICES,
                        help="仅校验EE控制器，默认跟随任务数据")
    parser.add_argument("--env-id", choices=list(TASKS), help="可选任务校验，实际维度和任务从数据契约读取")
    parser.add_argument("--output", type=Path, required=True, help="输出根目录；新训练写入 <根目录>/<组别>/seed_<seed>")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--steps", type=int, help="目标总更新次数，包含已恢复步数")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--resume", type=Path)
    add_wandb_args(parser)
    add_rollout_args(parser)
    parser.add_argument("--wandb-log-every", type=int, default=10, help="每多少次更新记录 W&B；首步、验证和末步始终记录")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
