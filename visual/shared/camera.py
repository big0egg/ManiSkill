"""Restore the recorded decision and capture a calibrated RGB display frame."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shared.common import write_json
from action_flow.collect import fingerprint, state_arrays
from obs_adapter import make_env, adapt_observation, config_from_contract


def project_points(points, calibration):
    shape = points.shape
    points = points.reshape(-1, 3)
    transform = calibration["base_to_world"]
    extrinsic = calibration["extrinsic_cv"]
    world = points @ transform[:3, :3].T + transform[:3, 3]
    cv = world @ extrinsic[:, :3].T + extrinsic[:, 3]
    valid = cv[:, 2] > 0.01
    image = cv @ calibration["intrinsic_cv"].T
    uv = np.divide(
        image[:, :2],
        image[:, 2:3],
        out=np.full_like(image[:, :2], np.nan),
        where=valid[:, None],
    )
    return uv.reshape(*shape[:-1], 2)


def capture_decision_rgb(source, destination, resolution=1024):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "rgb_camera.npz").exists():
        with np.load(destination / "rgb_camera.npz", allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    metadata = json.loads((source / "manifest.json").read_text())
    with np.load(source / "trace.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    from mani_skill.sensors.camera import Camera, CameraConfig

    env = make_env(contract=metadata["contract"])
    try:
        base = env.unwrapped
        torch.manual_seed(metadata["policy_seed"])
        obs, _ = env.reset(seed=metadata["scene_seed"])
        for action in data["prefix_actions"]:
            obs, *_ = env.step(action)
        actual = fingerprint(state_arrays(base.get_state_dict()))
        if actual != metadata["checks"]["initial_state_sha256"]:
            raise AssertionError("RGB replay state differs from the sampled decision")
        adapted, _ = adapt_observation(
            obs,
            base.agent,
            config_from_contract(metadata["contract"]),
            contract=metadata["contract"],
        )
        errors = {
            k: float(np.abs(v.numpy() - data["obs_" + k][:, -1]).max())
            for k, v in adapted.items()
        }
        if max(errors.values()) > 1e-5:
            raise AssertionError(f"RGB replay observation differs: {errors}")
        config = metadata["contract"]["sensor_configs"]["base_camera"]
        w, h = config["width"], config["height"]
        original = obs["pointcloud"]["rgb"][0].cpu().numpy().reshape(h, w, 3)
        Image.fromarray(original).save(destination / "rgb_observation.png")
        original_params = obs["sensor_param"]["base_camera"]
        e0 = original_params["extrinsic_cv"][0].cpu().numpy()
        k0 = original_params["intrinsic_cv"][0].cpu().numpy()
        xyzw = obs["pointcloud"]["xyzw"][0].cpu().numpy()
        pixels = np.flatnonzero((xyzw[:, 3] > 0.5) & np.isfinite(xyzw).all(1))
        cv = xyzw[pixels, :3] @ e0[:, :3].T + e0[:, 3]
        valid = cv[:, 2] > config["near"]
        projected = cv[valid] @ k0.T
        projected = projected[:, :2] / projected[:, 2:3]
        expected = np.column_stack((pixels[valid] % w, pixels[valid] // w)) + 0.5
        error = float(np.abs(projected - expected).max())
        if error > 1:
            raise AssertionError(f"Camera reprojection error exceeds 1 px: {error}")
        display = Camera(
            CameraConfig(
                "flow_display",
                pose=config["pose"],
                width=resolution,
                height=resolution,
                fov=config["fov"],
                near=config["near"],
                far=config["far"],
                shader_pack="default",
            ),
            base.scene,
        )
        base.scene.update_render()
        display.capture()
        rgb = (
            display.get_obs(rgb=True, depth=False, position=False, segmentation=False)[
                "rgb"
            ][0]
            .cpu()
            .numpy()
        )
        params = display.get_params()
        calibration = {
            "rgb": rgb,
            "intrinsic_cv": params["intrinsic_cv"][0].cpu().numpy(),
            "extrinsic_cv": params["extrinsic_cv"][0].cpu().numpy(),
            "base_to_world": base.agent.robot.pose.to_transformation_matrix()[0]
            .cpu()
            .numpy(),
        }
        np.testing.assert_allclose(calibration["extrinsic_cv"], e0, atol=1e-6, rtol=0)
        expected_k = k0.copy()
        expected_k[0] *= resolution / w
        expected_k[1] *= resolution / h
        np.testing.assert_allclose(
            calibration["intrinsic_cv"], expected_k, atol=1e-4, rtol=0
        )
        if fingerprint(state_arrays(base.get_state_dict())) != actual:
            raise AssertionError("RGB capture advanced the physical simulation")
        np.savez_compressed(destination / "rgb_camera.npz", **calibration)
        Image.fromarray(rgb).save(destination / "rgb_display.png")
        write_json(
            destination / "rgb_replay_checks.json",
            {
                "source": str(source.resolve()),
                "state_exact_match": True,
                "policy_input_max_abs": errors,
                "projection_max_error_px": error,
                "policy_resolution": [w, h],
                "display_resolution": [resolution, resolution],
                "same_pose_fov": True,
                "intrinsics_scaled_correctly": True,
                "physical_state_unchanged": True,
            },
        )
        return calibration
    finally:
        env.close()
