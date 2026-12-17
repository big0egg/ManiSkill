"""Capture seven real cameras at one frozen expert state and export paired views."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from shared.common import (
    ROOT,
    COVERAGE,
    CloudFrame,
    display_camera,
    fresh_directory,
    sample_raw,
    write_json,
)

# isort: split
import h5py
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sapien
import torch
from action_flow.collect import fingerprint, state_arrays
from mani_skill.trajectory.utils import index_dict
from obs_adapter import adapt_observation, config_from_contract, make_env
from projection.plot import render_views
from shared.style import (
    DPI,
    STYLE,
    WIDTH_MM,
    DISPLAY_AZIM,
    white_axes3d,
    axis_labels3d,
    panel_caption,
    save_figure,
)

VIEWS = ("C0", "C1", "C2", "C3", "C4", "C5", "Corner")


def read_json(path):
    return json.loads(Path(path).read_text())


def array(value):
    return (
        value.detach().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value)
    )


def capture_views(reference, cache, plan_path=COVERAGE / "sampling_plan.json"):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "manifest.json").exists():
        record = read_json(cache / "manifest.json")
        if record.get("complete"):
            assert record["episode"] == reference.metadata["episode"]
            assert record["frame"] == reference.metadata["frame"]
            assert (
                record["camera_plan_sha256"]
                == hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
            )
            return {
                view: CloudFrame.load(cache / view / "frame.npz") for view in VIEWS
            }, record
    contract = reference.contract
    task = contract["env_id"]
    plan = read_json(plan_path)[task]
    if plan["contract"] != contract:
        raise ValueError("Camera plan and current dataset contracts differ")
    poses = plan["cameras"]
    if set(poses) != set(VIEWS):
        raise ValueError("Expected C0-C5 and Corner in the reference camera plan")
    episode, frame_id = reference.metadata["episode"], reference.metadata["frame"]
    dataset = Path(reference.metadata["dataset"])
    with h5py.File(dataset, "r") as stream:
        data = stream[f"episode_{episode:05d}"]
        metadata = json.loads(data.attrs["metadata"])
        actions = data["action"][:frame_id]
    env = make_env(contract=contract)
    try:
        base = env.unwrapped
        env.reset(seed=metadata["seed"])
        with h5py.File(reference.metadata["raw_source"], "r") as raw:
            base.set_state_dict(
                index_dict(raw[f"traj_{metadata['source_episode']}/env_states"], 0)
            )
        mode = base._obs_mode
        base._obs_mode = "none"
        try:
            for action in actions:
                env.step(action)
        finally:
            base._obs_mode = mode
        initial = state_arrays(base.get_state_dict())
        state_sha = fingerprint(initial)
        np.savez_compressed(cache / "physical_state.npz", **initial)
        actor = next(
            getattr(base, name)
            for name in ("cube", "obj", "peg")
            if hasattr(base, name)
        )
        object_ids = array(actor.per_scene_id).reshape(-1)
        camera = base._sensors["base_camera"].camera
        frames, records = {}, {}
        try:
            for view in VIEWS:
                pose = poses[view]
                camera.set_local_pose(sapien.Pose(pose[:3], pose[3:]))
                obs = base.get_obs()
                assert (
                    fingerprint(state_arrays(base.get_state_dict())) == state_sha
                ), "Camera capture advanced physics"
                adapted, _ = adapt_observation(
                    obs, base.agent, config_from_contract(contract), contract=contract
                )
                xyzw = obs["pointcloud"]["xyzw"][0].cpu()
                valid = (xyzw[:, 3] > 0.5) & torch.isfinite(xyzw).all(-1)
                pixels = torch.nonzero(valid).flatten().numpy()
                transform = (
                    base.agent.robot.pose.inv().to_transformation_matrix().cpu()[0]
                )
                xyz = (xyzw[valid, :3] @ transform[:3, :3].T + transform[:3, 3]).numpy()
                chosen = sample_raw(xyz, contract)
                sampled = adapted["pointcloud_xyz"][0].numpy()
                np.testing.assert_allclose(xyz[chosen], sampled, rtol=0, atol=1e-5)
                start = contract["state_fields"]["tcp_base_pose_wxyz"][0]
                tcp = adapted["state"][0, start : start + 3].numpy()
                np.testing.assert_allclose(tcp, reference.tcp, rtol=0, atol=1e-5)
                rgb = obs["pointcloud"]["rgb"][0].cpu().numpy()[pixels]
                segmentation = (
                    obs["pointcloud"]["segmentation"][0, :, 0].cpu().numpy()[pixels]
                )
                labels = np.isin(segmentation, object_ids).astype(np.uint8)
                params = obs["sensor_param"]["base_camera"]
                extrinsic = params["extrinsic_cv"][0].cpu().numpy()
                eye = -extrinsic[:, :3].T @ extrinsic[:, 3]
                eye_error = float(np.abs(eye - np.asarray(pose[:3])).max())
                if eye_error > 1e-5:
                    raise AssertionError(f"{view} camera position differs from plan")
                actual_contract = deepcopy(contract)
                actual_contract["sensor_configs"]["base_camera"]["pose"] = pose
                cloud = CloudFrame(
                    xyz,
                    sampled,
                    tcp,
                    adapted["pointcloud_distance"][0].numpy(),
                    rgb,
                    labels,
                    labels[chosen],
                    pixels,
                    pixels[chosen],
                    base.agent.robot.pose.to_transformation_matrix()[0].cpu().numpy(),
                    extrinsic,
                    params["intrinsic_cv"][0].cpu().numpy(),
                    actual_contract,
                    {
                        **reference.metadata,
                        "camera": view,
                        "pose_world_wxyz": pose,
                        "physical_state_sha256": state_sha,
                        "state_exact_match": True,
                        "camera_eye_max_error_m": eye_error,
                    },
                )
                cloud.validate()
                parity = {}
                if view == "C0":
                    for name in (
                        "raw",
                        "xyz",
                        "distance",
                        "tcp",
                        "raw_pixel",
                        "pixel",
                        "raw_rgb",
                        "extrinsic",
                        "intrinsic",
                    ):
                        actual, expected = getattr(cloud, name), getattr(
                            reference, name
                        )
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
                        parity[name] = float(
                            np.abs(actual.astype(float) - expected.astype(float)).max()
                        )
                directory = cache / view
                directory.mkdir(exist_ok=True)
                cloud.save(directory / "frame.npz")
                frames[view] = cloud
                records[view] = {
                    "raw_points": len(xyz),
                    "fps_points": len(sampled),
                    "physical_state_sha256": state_sha,
                    "state_exact_match": True,
                    "camera_eye_max_error_m": eye_error,
                    "c0_parity_max_abs": parity,
                    "object_raw_points": int(labels.sum()),
                    "object_fps_points": int(labels[chosen].sum()),
                }
                print(
                    f"{task} {view}: raw={len(xyz)}, FPS={len(sampled)}, frozen-state=exact",
                    flush=True,
                )
        finally:
            pose = poses["C0"]
            camera.set_local_pose(sapien.Pose(pose[:3], pose[3:]))
        assert fingerprint(state_arrays(base.get_state_dict())) == state_sha
        record = {
            "complete": True,
            "task": task,
            "episode": episode,
            "frame": frame_id,
            "dataset": str(dataset),
            "views": list(VIEWS),
            "cameras": records,
            "camera_plan": str(Path(plan_path).resolve()),
            "camera_plan_sha256": hashlib.sha256(
                Path(plan_path).read_bytes()
            ).hexdigest(),
            "poses_world_wxyz": poses,
            "physical_state_sha256": state_sha,
            "state_exact_match": True,
            "c0_matches_v1": True,
        }
        write_json(cache / "manifest.json", record)
        return frames, record
    finally:
        env.close()


def render_camera_layout(frames, out, dpi=DPI):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 122 / 25.4), layout="constrained")
    grid = fig.add_gridspec(3, 1, height_ratios=(1, 0.1, 0.1))
    ax = fig.add_subplot(grid[0], projection="3d")
    white_axes3d(ax)
    source = frames["C0"]
    points = source.raw[source.raw_labels == 1]
    world = points @ source.base_to_world[:3, :3].T + source.base_to_world[:3, 3]
    ax.scatter(*world.T, c="#d83d42", s=3, depthshade=False)
    info = {}
    for name, frame in frames.items():
        extrinsic = frame.extrinsic
        eye = -extrinsic[:, :3].T @ extrinsic[:, 3]
        direction = extrinsic[2, :3]
        ax.scatter(*eye, marker="^", s=25, c="#4874a1", depthshade=False)
        ax.text(*(eye + np.array([0, 0, 0.012])), name)
        ax.quiver(*eye, *direction, length=0.10, color="#4874a1", linewidth=0.8)
        info[name] = {
            "eye_world": eye.tolist(),
            "optical_axis_world": direction.tolist(),
            "intrinsic_cv": frame.intrinsic.tolist(),
            "extrinsic_cv": extrinsic.tolist(),
        }
    ax.view_init(elev=25, azim=DISPLAY_AZIM)
    ax.set_box_aspect((1, 1, 0.75), zoom=0.76)
    axis_labels3d(ax)
    caption = fig.add_subplot(grid[1])
    caption.set_axis_off()
    panel_caption(caption, "七机位位置与观察方向")
    legend = fig.add_subplot(grid[2])
    legend.set_axis_off()
    legend.legend(
        handles=[
            Line2D(
                [], [], marker="o", color="#d83d42", linestyle="none", label="操作物体"
            ),
            Line2D(
                [], [], marker="^", color="#4874a1", linestyle="none", label="相机位置"
            ),
            Line2D([], [], color="#4874a1", label="光轴方向"),
        ],
        loc="center",
        ncols=3,
        frameon=False,
    )
    for ext in ("png", "pdf"):
        save_figure(fig, Path(out) / f"camera_positions.{ext}", dpi)
    plt.close(fig)
    return info


def render_multiview(
    reference, out, cache, plan_path=COVERAGE / "sampling_plan.json", count=32, dpi=DPI
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames, capture = capture_views(reference, cache, plan_path)
    camera = display_camera(reference)
    scale = [
        0.0,
        max(
            float(f.distance[:, 3].max() * f.contract["pointcloud"]["length_scale"])
            for f in frames.values()
        ),
    ]
    records, exports = {}, []
    for name in VIEWS:
        records[name] = render_views(
            frames[name], out / name, camera, count, scale, dpi
        )
        for export in records[name]["exports"]:
            exports.append(
                {
                    **export,
                    "file": f"{name}/{export['file']}",
                    "camera": name,
                    "role": "composite" if export["panels"] == 4 else "panel",
                }
            )
    positions = render_camera_layout(frames, out, dpi)
    exports.append(
        {"file": "camera_positions", "panels": 1, "camera": "all", "role": "layout"}
    )
    result = {
        "complete": True,
        "views": list(VIEWS),
        "same_frame": True,
        "same_physical_state": capture["state_exact_match"],
        "c0_matches_v1": capture["c0_matches_v1"],
        "projection_max_error_px": max(
            r["projection_max_error_px"] for r in records.values()
        ),
        "distance_limits": scale,
        "display_camera": camera,
        "camera_calibration": positions,
        "cameras": records,
        "capture": capture,
        "plot_style": STYLE,
        "exports": exports,
    }
    write_json(out / "manifest.json", result)
    lines = [
        "# 七机位视角对照",
        "",
        "同一专家状态，逐机位独立成像与采样；所有机位共用三维展示范围和距离色标。",
        "",
        "| 机位 | 四联图 | 投影误差/px |",
        "| --- | --- | --- |",
    ]
    for name in VIEWS:
        lines.append(
            f"| {name} | [PNG]({name}/comparison.png) / [PDF]({name}/comparison.pdf) | {records[name]['projection_max_error_px']:.6f} |"
        )
    lines += ["", "[机位布置 PNG](camera_positions.png) / [PDF](camera_positions.pdf)"]
    (out / "index.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--camera-plan", type=Path, default=COVERAGE / "sampling_plan.json"
    )
    args = parser.parse_args()
    render_multiview(
        CloudFrame.load(args.frame_data),
        fresh_directory(args.output_dir),
        args.cache_dir,
        args.camera_plan,
    )


if __name__ == "__main__":
    main()
