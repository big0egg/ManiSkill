"""Collect 64-D point-encoder features from training experts and real policy rollouts."""

import argparse
import hashlib
import json
import sys
from contextlib import AbstractContextManager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.common import OUTPUT, ROOT, fresh_directory, write_csv, write_json

# isort: split
import h5py
import numpy as np
import rollout_evaluator as rollout
import torch
from dataset import DemoDataset
from pointcloud_inputs import ABLATIONS
from runtime_utils import canonical, load_policy, select_device, sha256, to_device
from torch.utils.data import default_collate

FEATURE_DIM = 64


class FeatureTap(AbstractContextManager):
    def __init__(self, policy):
        self.policy = policy
        self.value = None
        self.handle = None

    def __enter__(self):
        self.handle = (
            self.policy.distance_encoder.output_projection.register_forward_hook(
                self.capture
            )
        )
        return self

    def capture(self, module, inputs, value):
        self.value = value.detach().cpu().numpy().copy()

    def take(self):
        if self.value is None:
            raise RuntimeError("Point encoder was not called")
        values = self.value.reshape(-1, self.policy.config.n_obs_steps, FEATURE_DIM)[
            :, -1
        ].copy()
        self.value = None
        return values

    def __exit__(self, *args):
        self.handle.remove()


def expert_features(policy, tap, dataset, args, device):
    chosen_episodes = dataset.episodes
    if args.expert_episodes:
        if args.expert_episodes > len(chosen_episodes):
            raise ValueError(
                f"Requested {args.expert_episodes} expert episodes, train split has {len(chosen_episodes)}"
            )
        rng = np.random.default_rng(args.random_seed)
        chosen_episodes = sorted(
            rng.choice(chosen_episodes, args.expert_episodes, replace=False).tolist()
        )
    allowed = set(chosen_episodes)
    selected = [
        (i, name, start + policy.config.n_obs_steps - 1)
        for i, (name, start, length) in enumerate(dataset.index)
        if name in allowed
        and 0 <= start + policy.config.n_obs_steps - 1 < length
        and (start + policy.config.n_obs_steps - 1) % policy.config.n_action_steps == 0
    ]
    features, rows = [], []
    parity = None
    for pos in range(0, len(selected), args.batch_size):
        chunk = selected[pos : pos + args.batch_size]
        obs = to_device(
            default_collate([dataset[i]["obs"] for i, _, _ in chunk]), device
        )
        policy.condition(obs)
        vector = tap.take()
        if parity is None:
            single = {k: v[:1] for k, v in obs.items()}
            policy.condition(single)
            offline = tap.take()
            with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
                policy.predict_action(single)
            online = tap.take()
            np.testing.assert_allclose(offline, online, atol=1e-6, rtol=1e-5)
            parity = float(np.max(np.abs(offline - online)))
        features.append(vector)
        rows.extend(
            dict(
                source="expert",
                episode=int(name.removeprefix("episode_")),
                env_step=int(step),
                hdf5_episode=name,
                hdf5_frame=int(step),
                episode_seed="",
                success="",
                success_once="",
            )
            for _, name, step in chunk
        )
    if not features:
        raise ValueError("No expert observations selected")
    return np.concatenate(features), rows, parity, chosen_episodes


def initial_state(base):
    state = base.get_state_dict()
    digest = hashlib.sha256()
    parts = {}
    for category in ("actors", "articulations"):
        for key, value in sorted(state[category].items()):
            array = value.detach().cpu().numpy()
            parts[f"{category}/{key}"] = array.tolist()
            digest.update(category.encode() + key.encode() + array.tobytes())
    return digest.hexdigest(), parts


def rollout_features(policy, tap, contract, device, args, output):
    vectors, rows, pending_vectors, pending_actions, episodes, states = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    original_make = rollout.make_env
    original_predict = policy.predict_action
    interval = policy.config.n_action_steps
    initial_obs = []

    def make_recording_env(*a, **kw):
        env = original_make(*a, **kw)
        reset = env.reset

        def record_reset(*reset_args, **reset_kw):
            result = reset(*reset_args, **reset_kw)
            fingerprint, snapshot = initial_state(env.unwrapped)
            states.append(
                dict(seed=reset_kw.get("seed"), sha256=fingerprint, state=snapshot)
            )
            return result

        env.reset = record_reset
        return env

    def predict(obs):
        result = original_predict(obs)
        (value,) = tap.take()
        pending_vectors.append(value)
        pending_actions.append(result["action"][0].detach().cpu().numpy())
        if not initial_obs:
            initial_obs.append(
                {k: v.detach().cpu().numpy().copy() for k, v in obs.items()}
            )
        return result

    with h5py.File(output / "predicted_actions.h5", "w") as actions:

        def finish_episode(result, number, fps):
            if result["inferences"] != len(pending_vectors):
                raise ValueError("Feature count does not match actual policy decisions")
            ep = actions.create_group(f"episode_{number-1:05d}")
            ep.create_dataset("action_chunks", data=np.stack(pending_actions))
            ep.create_dataset(
                "decision_steps", data=np.arange(len(pending_vectors)) * interval
            )
            for i, vector in enumerate(pending_vectors):
                vectors.append(vector)
                rows.append(
                    dict(
                        source="rollout",
                        episode=number - 1,
                        env_step=i * interval,
                        hdf5_episode="",
                        hdf5_frame="",
                        episode_seed=result["seed"],
                        success=int(result["success_end"]),
                        success_once=int(result["success_once"]),
                    )
                )
            episodes.append(result)
            pending_vectors.clear()
            pending_actions.clear()

        with patch.object(
            rollout, "make_env", side_effect=make_recording_env
        ), patch.object(policy, "predict_action", side_effect=predict):
            result = rollout.rollout_policy(
                policy,
                contract,
                device=device,
                episodes=args.episodes,
                start_seed=args.eval_seed,
                policy_seed=args.policy_seed,
                reset_policy_seed_per_episode=True,
                save_trace=True,
                on_episode=finish_episode,
            )
        for i, item in enumerate(result["traces"]):
            actions[f"episode_{i:05d}"].create_dataset(
                "executed_actions",
                data=np.asarray(
                    [row["action"] for row in item["steps"]], dtype=np.float32
                ),
            )
        first = actions.create_group("first_policy_observation")
        for key, value in initial_obs[0].items():
            first.create_dataset(key, data=value)
    return np.stack(vectors), rows, episodes, states, result["summary"]


def collect_group(args, group, path, output, expected):
    device = select_device(args.device)
    policy, checkpoint = load_policy(path, device, use_ema=not args.raw_weights)
    if (
        checkpoint["ablation"] != group
        or checkpoint["config"]["training"]["seed"] != args.train_seed
    ):
        raise ValueError("Checkpoint group or training seed differs from request")
    task = checkpoint["contract"]["env_id"]
    if args.task and task != args.task:
        raise ValueError(f"Checkpoint task {task} differs from --task")
    if args.data_path:
        data = args.data_path
    else:
        run_path = path.parent / "run.json"
        if not run_path.is_file():
            raise FileNotFoundError(
                "Provide --data-path when the checkpoint has no neighboring run.json"
            )
        data = Path(json.loads(run_path.read_text())["data"])
    fingerprint = sha256(data)
    if fingerprint != checkpoint["data_sha256"]:
        raise ValueError(
            "Expert HDF5 fingerprint differs from checkpoint training data"
        )
    cfg, settings, contract = (
        policy.config,
        checkpoint["config"]["training"],
        checkpoint["contract"],
    )
    metadata = dict(
        task=task,
        group=group,
        checkpoint=str(path.resolve()),
        checkpoint_sha256=sha256(path),
        checkpoint_step=checkpoint["step"],
        weights="model" if args.raw_weights else "ema",
        feature_layer="distance_encoder.output_projection",
        feature_dim=FEATURE_DIM,
        train_seed=settings["seed"],
        device=str(device),
        data=str(data.resolve()),
        data_sha256=fingerprint,
        decision_interval=cfg.n_action_steps,
        n_obs_steps=cfg.n_obs_steps,
        expert_episode_limit=args.expert_episodes,
        policy_seed=args.policy_seed,
        eval_seed=args.eval_seed,
    )
    del checkpoint
    dataset = DemoDataset(
        data,
        horizon=cfg.horizon,
        n_obs_steps=cfg.n_obs_steps,
        n_action_steps=cfg.n_action_steps,
        split="train",
        val_ratio=settings["val_ratio"],
        seed=settings["seed"],
    )
    if canonical(dataset.contract) != canonical(contract):
        raise ValueError("Dataset and checkpoint observation contracts differ")
    destination = output / group
    destination.mkdir()
    try:
        with torch.no_grad(), FeatureTap(policy) as tap:
            expert, expert_rows, parity, selection = expert_features(
                policy, tap, dataset, args, device
            )
            print(
                f"{group} expert observations={len(expert)} parity={parity:.3g}",
                flush=True,
            )
            online, online_rows, episodes, states, summary = rollout_features(
                policy, tap, contract, device, args, destination
            )
        rows = [
            dict(feature_index=i, **row)
            for i, row in enumerate(expert_rows + online_rows)
        ]
        features = np.concatenate((expert, online)).astype(np.float32)
        if (
            features.shape != (len(rows), FEATURE_DIM)
            or not np.isfinite(features).all()
        ):
            raise ValueError("Feature data are incomplete or non-finite")
        signature = dict(
            task=task,
            data_sha256=fingerprint,
            expert_frames=[(r["hdf5_episode"], r["hdf5_frame"]) for r in expert_rows],
            initial_states=[r["sha256"] for r in states],
        )
        if args.checkpoint == "last":
            signature["checkpoint_step"] = metadata["checkpoint_step"]
        if expected is not None and signature != expected:
            raise ValueError(
                "Groups differ in expert observations, evaluation initial states, task or last step"
            )
        np.savez_compressed(destination / "features.npz", features=features)
        write_csv(destination / "samples.csv", rows)
        write_json(destination / "initial_states.json", states)
        write_json(
            destination / "run.json",
            dict(
                **metadata,
                parity_max_abs_error=parity,
                expert_samples=len(expert),
                rollout_samples=len(online),
                expert_episodes=selection,
                episodes=episodes,
                summary=summary,
                episode_step_limit=result_step_limit(contract),
            ),
        )
        print(f"{group} saved {features.shape} to {destination}", flush=True)
        return signature
    finally:
        dataset.close()
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()


def result_step_limit(contract):
    from task_registry import get_task

    return get_task(contract["env_id"]).max_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-root",
        type=Path,
        default=ROOT / ".runtime/flow_dp3/pickcube-ablation-001/runs",
    )
    parser.add_argument("--task", help="Optional task ID consistency check")
    parser.add_argument("--groups", nargs="+", choices=ABLATIONS, default=["D"])
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint", choices=("last", "best_success"), default="last"
    )
    parser.add_argument(
        "--checkpoint-file", type=Path, help="Explicit checkpoint for a single group"
    )
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--expert-episodes",
        type=int,
        default=0,
        help="0 selects the entire training split",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16, help="Expert encoder batch size"
    )
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--raw-weights", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "tsne")
    args = parser.parse_args()
    if (
        min(args.episodes, args.batch_size) < 1
        or min(
            args.expert_episodes,
            args.eval_seed,
            args.train_seed,
            args.random_seed,
            args.policy_seed,
        )
        < 0
    ):
        parser.error("Invalid count or negative seed")
    if (
        len(set(args.groups)) != len(args.groups)
        or args.checkpoint_file
        and len(args.groups) != 1
    ):
        parser.error("Use distinct groups and one group with --checkpoint-file")
    paths = [
        args.checkpoint_file
        or args.training_root / g / f"seed_{args.train_seed}" / f"{args.checkpoint}.pt"
        for g in args.groups
    ]
    if not all(p.is_file() for p in paths):
        parser.error(f"Missing checkpoints: {paths}")
    out = fresh_directory(args.output_dir)
    signature = None
    for group, path in zip(args.groups, paths):
        signature = collect_group(args, group, path, out, signature)
    write_json(
        out / "manifest.json",
        dict(
            groups=args.groups,
            training_root=str(args.training_root.resolve()),
            episodes=args.episodes,
            expert_episode_limit=args.expert_episodes,
            complete=True,
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
