"""Predeclared interaction-based keyframes for expert and policy figures."""

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from obs_adapter import make_env
from task_metrics import task_metrics
from mani_skill.trajectory.utils import index_dict


def object_position(base):
    for name in ("cube", "obj", "peg"):
        if hasattr(base, name):
            return getattr(base, name).pose.p[0].cpu().numpy().copy()
    raise ValueError("Define an object-position adapter for this task")


def find_interaction(env, actions):
    base = env.unwrapped
    initial = object_position(base)
    previous = base._obs_mode
    base._obs_mode = "none"
    distances = [
        float(np.linalg.norm(base.agent.tcp_pose.p[0].cpu().numpy() - initial))
    ]
    event = None
    try:
        for k, action in enumerate(actions, 1):
            _, _, _, _, info = env.step(action)
            metrics = task_metrics(base, info)
            obj = object_position(base)
            distances.append(
                float(np.linalg.norm(base.agent.tcp_pose.p[0].cpu().numpy() - obj))
            )
            if base.spec.id == "PullCube-v1":
                reached = np.linalg.norm(obj[:2] - initial[:2]) >= 0.01
                rule = "first_object_xy_displacement_at_least_0.01m"
            else:
                reached = metrics.get("is_grasped", False)
                rule = "first_environment_grasp_flag"
            if reached:
                event = k
                break
    finally:
        base._obs_mode = previous
    if event is None:
        return {
            "event_frame": None,
            "frame": int(np.argmin(distances)),
            "rule": "closest_observed_tcp_to_object_fallback",
        }
    return {
        "event_frame": event,
        "frame": max(0, event - 1),
        "rule": rule + "_previous_observation",
    }


def expert_keyframe(dataset_path, episode=0):
    with h5py.File(dataset_path, "r") as f:
        contract = json.loads(f.attrs["contract"])
        manifest = json.loads(f.attrs["manifest"])
        data = f[f"episode_{episode:05d}"]
        metadata = json.loads(data.attrs["metadata"])
        actions = data["action"][:]
    env = make_env(contract=contract)
    try:
        env.reset(seed=metadata["seed"])
        with h5py.File(manifest["source"], "r") as f:
            env.unwrapped.set_state_dict(
                index_dict(f[f"traj_{metadata['source_episode']}/env_states"], 0)
            )
        return {
            **find_interaction(env, actions),
            "episode": episode,
            "scene_seed": metadata["seed"],
            "source": "fixed expert episode 0, interaction rule selected before plotting",
        }
    finally:
        env.close()


def policy_keyframe(tsne_group):
    tsne_group = Path(tsne_group)
    run = json.loads((tsne_group / "run.json").read_text())
    with h5py.File(run["data"], "r") as f:
        contract = json.loads(f.attrs["contract"])
    with h5py.File(tsne_group / "predicted_actions.h5", "r") as f:
        actions = f["episode_00000/executed_actions"][:]
    env = make_env(contract=contract)
    try:
        torch.manual_seed(run["policy_seed"])
        env.reset(seed=run["eval_seed"])
        selection = find_interaction(env, actions)
        interval = run["decision_interval"]
        selected = min(
            selection["frame"] // interval * interval, len(actions) - interval
        )
        return {
            **selection,
            "decision_step": max(0, selected),
            "scene_seed": run["eval_seed"],
            "policy_seed": run["policy_seed"],
            "source": "first fixed evaluation episode; same interaction rule as expert figures",
        }
    finally:
        env.close()
