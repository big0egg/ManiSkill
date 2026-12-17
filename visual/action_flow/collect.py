"""Collect one real closed-loop decision and its original flow sampling trace."""

import argparse
import hashlib
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.common import OUTPUT, ROOT, fresh_directory, write_json

# isort: split
import numpy as np
import torch
from action_flow.trace import project_translation, record_prediction
from experiment_logging import preserve_rng
from obs_adapter import (
    action_bounds,
    adapt_observation,
    clip_action,
    config_from_contract,
    make_env,
    validate_env,
)
from runtime_utils import load_policy, select_device, sha256
from task_metrics import task_metrics
from task_registry import get_task


def state_arrays(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for key, part in sorted(value.items()):
            result.update(state_arrays(part, prefix + key + "/"))
        return result
    return {prefix.rstrip("/"): torch.as_tensor(value).detach().cpu().numpy().copy()}


def fingerprint(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        digest.update(name.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def tcp_at_base(base):
    return (base.agent.robot.pose.inv() * base.agent.tcp_pose).p[0].cpu().numpy().copy()


def scene_points(obs, base, contract):
    xyzw = obs["pointcloud"]["xyzw"][0].cpu().numpy()
    valid = (xyzw[:, 3] > 0.5) & np.isfinite(xyzw).all(axis=1)
    transform = base.agent.robot.pose.inv().to_transformation_matrix()[0].cpu().numpy()
    xyz = xyzw[valid, :3] @ transform[:3, :3].T + transform[:3, 3]
    cfg = contract["pointcloud"]
    keep = ((xyz >= cfg["crop_min"]) & (xyz <= cfg["crop_max"])).all(axis=1)
    xyz = xyz[keep]
    if len(xyz) > 6000:
        xyz = xyz[np.random.default_rng(0).choice(len(xyz), 6000, replace=False)]
    return xyz


@torch.no_grad()
def collect(args):
    started = time.monotonic()
    device = select_device(args.device)
    policy, checkpoint = load_policy(
        args.checkpoint, device, use_ema=not args.raw_weights
    )
    config = policy.config
    if args.decision_step < 0 or args.decision_step % config.n_action_steps:
        raise ValueError("decision-step must be a nonnegative action-chunk boundary")
    contract = checkpoint["contract"]
    max_steps = get_task(contract["env_id"]).max_steps
    if args.decision_step + config.n_action_steps > max_steps:
        raise ValueError("The final full action chunk exceeds the episode limit")
    metadata = {
        "task": contract["env_id"],
        "group": checkpoint["ablation"],
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": checkpoint["step"],
        "checkpoint_sha256": sha256(args.checkpoint),
        "data_sha256": checkpoint["data_sha256"],
        "weights": "raw" if args.raw_weights else "ema",
        "policy": asdict(config),
        "contract": contract,
        "scene_seed": args.scene_seed,
        "policy_seed": args.policy_seed,
        "decision_step": args.decision_step,
        "device": str(device),
        "torch": str(torch.__version__),
        "selection_note": args.selection_note,
        "semantics": "ideal cumulative translation targets, plus real final-chunk TCP",
    }
    del checkpoint
    out = fresh_directory(args.output_dir)
    write_json(out / "manifest.json", {**metadata, "complete": False})
    env = None
    with preserve_rng():
        try:
            torch.manual_seed(args.policy_seed)
            env = make_env(contract=contract, max_episode_steps=max_steps)
            base = env.unwrapped
            torch.manual_seed(args.policy_seed)
            obs, _ = env.reset(seed=args.scene_seed)
            validate_env(env, contract)
            cfg = config_from_contract(contract)
            adapted, _ = adapt_observation(obs, base.agent, cfg, contract=contract)
            history = deque([adapted] * config.n_obs_steps, maxlen=config.n_obs_steps)
            pending = deque()
            prefix_actions, prefix_tcp, prefix_metrics = [], [tcp_at_base(base)], []

            def policy_obs():
                return {
                    k: torch.stack([f[k] for f in history], dim=1).to(device)
                    for k in adapted
                }

            for step in range(args.decision_step):
                if not pending:
                    pending.extend(
                        policy.predict_action(policy_obs())["action"][0].cpu()
                    )
                action = clip_action(pending.popleft(), contract)
                obs, _, _, truncated, info = env.step(action.numpy())
                if bool(torch.as_tensor(truncated).item()):
                    raise RuntimeError("Episode ended before selected decision")
                prefix_actions.append(action.numpy().copy())
                prefix_tcp.append(tcp_at_base(base))
                prefix_metrics.append(task_metrics(env, info))
                adapted, _ = adapt_observation(obs, base.agent, cfg, contract=contract)
                history.append(adapted)
            if pending:
                raise AssertionError("Selected time is not an actual policy decision")
            print(
                f"Selected {contract['env_id']} seed={args.scene_seed}, step={args.decision_step}",
                flush=True,
            )
            before = state_arrays(base.get_state_dict())
            decision_metrics = task_metrics(base)
            current = tcp_at_base(base)
            inputs = policy_obs()
            result, trace, checks = record_prediction(policy, inputs)
            after = state_arrays(base.get_state_dict())
            if fingerprint(before) != fingerprint(after):
                raise AssertionError("Simulation advanced during flow sampling")
            scene = scene_points(obs, base, contract)
            arm = base.agent.controller.controllers["arm"]
            control = {
                key: getattr(arm.config, key)
                for key in ("frame", "use_delta", "use_target", "normalize_action")
            }
            control.update(
                {
                    key: np.broadcast_to(getattr(arm.config, key), 3).tolist()
                    for key in ("pos_lower", "pos_upper")
                }
            )
            start = config.n_obs_steps - 1
            trace.update(
                project_translation(
                    trace["actions_unclipped"],
                    current,
                    control,
                    action_bounds(contract),
                    start,
                    config.n_action_steps,
                )
            )
            trace.update({"scene_xyz": scene, "tcp_start_m": current})
            trace.update({"obs_" + k: v.cpu().numpy() for k, v in inputs.items()})
            if "goal_base_pos" in contract["state_fields"]:
                a, b = contract["state_fields"]["goal_base_pos"]
                trace["goal_m"] = adapted["state"][0, a:b].numpy().copy()
            real_tcp, targets, executed, diagnostics = [current], [current], [], []
            for action in result["action"][0].cpu():
                clipped = clip_action(action, contract)
                _, _, _, _, info = env.step(clipped.numpy())
                executed.append(clipped.numpy().copy())
                real_tcp.append(tcp_at_base(base))
                targets.append(arm._target_pose.p[0].cpu().numpy().copy())
                diagnostics.append(task_metrics(env, info))
            trace.update(
                {
                    "actual_tcp_m": np.stack(real_tcp),
                    "actual_controller_targets_m": np.stack(targets),
                    "actual_executed_actions": np.stack(executed),
                    "prefix_actions": np.asarray(
                        prefix_actions, dtype=np.float32
                    ).reshape(-1, config.action_dim),
                    "prefix_tcp_m": np.stack(prefix_tcp),
                }
            )
            np.testing.assert_array_equal(
                trace["execution_clipped"][-1], trace["actual_executed_actions"]
            )
            # Independent check against the controller's actual translation scaling.
            processed = torch.cat(
                [
                    arm._preprocess_action(torch.from_numpy(action[None, :-1]))
                    for action in trace["execution_clipped"][-1]
                ]
            )
            np.testing.assert_allclose(
                processed[:, :3].cpu().numpy(),
                trace["position_delta_m"][-1],
                atol=1e-7,
                rtol=0,
            )
            snapshots = [0, config.num_inference_steps // 2, config.num_inference_steps]
            checks.update(
                {
                    "simulator_frozen_during_sampling": True,
                    "initial_state_sha256": fingerprint(before),
                    "actual_executed_chunk_matches": True,
                    "controller_translation_scaling_matches": True,
                    "hook_cleanup": not policy.model._forward_hooks
                    and not policy.model._forward_pre_hooks,
                }
            )
            np.savez_compressed(out / "trace.npz", **trace)
            np.savez_compressed(out / "decision_state.npz", **before)
            metadata.update(
                {
                    "complete": True,
                    "snapshot_steps": snapshots,
                    "snapshot_flow_times": [
                        float(trace["flow_times"][k]) for k in snapshots
                    ],
                    "controller": control,
                    "checks": checks,
                    "decision_metrics": decision_metrics,
                    "prefix_metrics": prefix_metrics,
                    "executed_metrics": diagnostics,
                    "clipped_fraction": trace["clipped_fraction"].tolist(),
                    "actual_tcp_endpoint_m": real_tcp[-1].tolist(),
                    "ideal_tcp_endpoint_m": trace["ideal_targets_m"][-1, -1].tolist(),
                    "source_sha256": {
                        str(p.relative_to(ROOT)): sha256(p)
                        for p in [
                            ROOT / "examples/baselines/flow_dp3/policy.py",
                            Path(__file__),
                            Path(__file__).with_name("trace.py"),
                        ]
                    },
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            write_json(out / "manifest.json", metadata)
            print(
                f"Saved {len(trace['flow_times'])} sampling states; parity={checks['parity_max_abs']}",
                flush=True,
            )
            print(out, flush=True)
        finally:
            if env is not None:
                env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--scene-seed", type=int, default=2003)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--decision-step", type=int, default=24)
    parser.add_argument("--raw-weights", action="store_true")
    parser.add_argument(
        "--selection-note",
        default="Fixed scene and decision step, selected before visualization",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT / "pickcube-action-flow-20261213"
    )
    args = parser.parse_args()
    if args.scene_seed < 0 or args.policy_seed < 0:
        parser.error("Seeds must be nonnegative")
    collect(args)


if __name__ == "__main__":
    main()
