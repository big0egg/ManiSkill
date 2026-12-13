"""Read-only instrumentation of the original FlowDP3 sampling loop."""

import random
from unittest.mock import patch

import numpy as np
import torch


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_initialized()
            else []
        ),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def same_rng(a, b):
    return (
        a["python"] == b["python"]
        and a["numpy"][0] == b["numpy"][0]
        and np.array_equal(a["numpy"][1], b["numpy"][1])
        and a["numpy"][2:] == b["numpy"][2:]
        and torch.equal(a["torch"], b["torch"])
        and len(a["cuda"]) == len(b["cuda"])
        and all(torch.equal(x, y) for x, y in zip(a["cuda"], b["cuda"]))
    )


@torch.no_grad()
def record_prediction(policy, obs):
    """Capture N model inputs/velocities and the exact final normalized sample.

    A second uninstrumented call verifies both outputs and RNG advancement.
    The caller is left at the RNG state of ONE original prediction.
    """
    if any(module.training for module in policy.modules()):
        raise ValueError("Load an eval-mode policy before tracing")
    config = policy.config
    states, velocities, times, terminal = [], [], [], []
    observed = {k: v.clone() for k, v in obs.items()}
    before = rng_state()
    unnormalize = policy.action_normalizer.unnormalize

    def capture_input(module, inputs):
        states.append(inputs[0].detach().cpu().clone())
        times.append(inputs[1].detach().cpu().clone())

    def capture_velocity(module, inputs, output):
        velocities.append(output.detach().cpu().clone())

    def capture_terminal(value):
        terminal.append(value.detach().cpu().clone())
        return unnormalize(value)

    handles = [
        policy.model.register_forward_pre_hook(capture_input),
        policy.model.register_forward_hook(capture_velocity),
    ]
    try:
        with patch.object(policy.action_normalizer, "unnormalize", capture_terminal):
            result = policy.predict_action(obs)
    finally:
        for handle in handles:
            handle.remove()
    after = rng_state()
    try:
        restore_rng(before)
        reference = policy.predict_action(obs)
        errors = {}
        for key in ("action", "action_pred"):
            torch.testing.assert_close(result[key], reference[key], atol=1e-6, rtol=0)
            errors[key] = float((result[key] - reference[key]).abs().max())
        if not same_rng(after, rng_state()):
            raise AssertionError("Tracing changed the original sampler RNG advancement")
        if not all(torch.equal(v, observed[k]) for k, v in obs.items()):
            raise AssertionError("Tracing changed the policy observation")
    finally:
        restore_rng(after)
    n = config.num_inference_steps
    if len(states) != n or len(velocities) != n or len(terminal) != 1:
        raise AssertionError("Expected N original velocity calls and one final sample")
    normalized = torch.stack([*states, terminal[0]])
    if normalized.shape != (n + 1, 1, config.horizon, config.action_dim):
        raise ValueError(
            "This visualization expects one observation with the saved horizon"
        )
    device = policy.action_normalizer.scale.device
    actions = unnormalize(normalized.to(device)).cpu()[:, 0]
    torch.testing.assert_close(
        actions[-1], result["action_pred"][0].cpu(), atol=0, rtol=0
    )
    network_times = torch.stack(times)[:, 0].numpy() / config.fm_time_scale
    flow_times = config.fm_eps + np.arange(n + 1) * (1 - config.fm_eps) / n
    np.testing.assert_allclose(network_times, flow_times[:-1], atol=1e-6, rtol=0)
    start = config.n_obs_steps - 1
    stop = start + config.n_action_steps
    torch.testing.assert_close(
        actions[-1, start:stop], result["action"][0].cpu(), atol=0, rtol=0
    )
    arrays = {
        "normalized_states": normalized[:, 0].numpy(),
        "velocity": torch.stack(velocities)[:, 0].numpy(),
        "flow_times": flow_times,
        "network_times": network_times,
        "actions_unclipped": actions.numpy(),
        "final_action_chunk": result["action"][0].detach().cpu().numpy(),
        "initial_cpu_rng": before["torch"].numpy(),
        "final_cpu_rng": after["torch"].numpy(),
    }
    for i, value in enumerate(before["cuda"]):
        arrays[f"initial_cuda_rng_{i}"] = value.numpy()
        arrays[f"final_cuda_rng_{i}"] = after["cuda"][i].numpy()
    if not all(
        np.isfinite(arrays[k]).all()
        for k in ("normalized_states", "velocity", "actions_unclipped")
    ):
        raise FloatingPointError("Non-finite action flow")
    checks = {
        "velocity_calls": n,
        "sampling_states": n + 1,
        "parity_max_abs": errors,
        "rng_advancement_identical": True,
        "observation_unchanged": True,
        "action_slice": [start, stop],
        "full_horizon": config.horizon,
        "comparison_extra_predictions": 1,
    }
    if config.sigma_var == 0:
        residual = np.diff(arrays["normalized_states"], axis=0) - (
            (1 - config.fm_eps) / n * arrays["velocity"]
        )
        checks["zero_sigma_update_residual_max"] = float(np.abs(residual).max())
        np.testing.assert_allclose(residual, 0, atol=1e-6, rtol=0)
    return result, arrays, checks


def project_translation(actions, tcp, controller, bounds, start, count):
    """Ideal base-frame targets assuming each previous target is reached.

    Actual current-pose feedback, IK, contacts and rotations are deliberately
    left to the separately recorded simulator execution.
    """
    if not controller["use_delta"] or "root_translation" not in controller["frame"]:
        raise ValueError("Only base-frame delta-position controllers are supported")
    if start < 0 or count < 1 or start + count > actions.shape[1]:
        raise ValueError("Invalid execution slice")
    selected = actions[:, start : start + count]
    low, high = (np.asarray(v, dtype=actions.dtype) for v in bounds)
    clipped = np.clip(selected, low, high)
    position = clipped[..., :3].copy()
    if controller["normalize_action"]:
        pos_low = np.asarray(controller["pos_lower"], dtype=actions.dtype)
        pos_high = np.asarray(controller["pos_upper"], dtype=actions.dtype)
        position = (position + 1) / 2 * (pos_high - pos_low) + pos_low
    origin = np.broadcast_to(tcp, (len(actions), 1, 3))
    targets = np.concatenate((origin, tcp + np.cumsum(position, axis=1)), axis=1)
    return {
        "execution_unclipped": selected,
        "execution_clipped": clipped,
        "position_delta_m": position,
        "ideal_targets_m": targets,
        "clipped_fraction": np.mean(selected != clipped, axis=(1, 2)),
    }
