"""Export one expert HDF5 frame as point clouds and TCP vectors."""

import argparse
import json
from pathlib import Path

from shared.common import (
    OUTPUT,
    CloudFrame,
    display_camera,
    fresh_directory,
    render_four,
    sample_raw,
)

# isort: split
import h5py
import numpy as np
import torch
from obs_adapter import adapt_observation, config_from_contract, make_env
from pointcloud_inputs import STORAGE_CONTRACT
from shared.style import DPI

from mani_skill.trajectory.utils import index_dict


def load_expert_frame(path, episode, frame, raw_source=None):
    with h5py.File(path, "r") as source:
        if (
            json.loads(source.attrs.get("pointcloud_storage", "null"))
            != STORAGE_CONTRACT
        ):
            raise ValueError("Dataset must store independent robot-base XYZ")
        contract = json.loads(source.attrs["contract"])
        manifest = json.loads(source.attrs["manifest"])
        data = source[f"episode_{episode:05d}"]
        if not 0 <= frame < len(data["state"]):
            raise ValueError(f"Frame must be in [0, {len(data['state'])-1}]")
        metadata = json.loads(data.attrs["metadata"])
        expected = {
            k: data[k][frame]
            for k in ("pointcloud_xyz", "pointcloud_distance", "state")
        }
        actions = data["action"][:frame]
    raw_path = Path(raw_source or manifest["source"])
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Provide --raw-source pointing to the original raw HDF5: {raw_path}"
        )
    env = make_env(contract=contract)
    try:
        base = env.unwrapped
        env.reset(seed=metadata["seed"])
        with h5py.File(raw_path, "r") as raw:
            base.set_state_dict(
                index_dict(raw[f"traj_{metadata['source_episode']}/env_states"], 0)
            )
        previous = base._obs_mode
        base._obs_mode = "none"
        try:
            for action in actions:
                env.step(action)
        finally:
            base._obs_mode = previous
        obs = base.get_obs()
        cfg = config_from_contract(contract)
        sampled, _ = adapt_observation(obs, base.agent, cfg, contract=contract)
        errors = {
            k: float(np.max(np.abs(sampled[k][0].numpy() - expected[k])))
            for k in expected
        }
        if any(value > 1e-5 for value in errors.values()):
            raise ValueError(f"Live replay differs from stored frame: {errors}")
        xyzw = obs["pointcloud"]["xyzw"][0].cpu()
        valid = (xyzw[:, 3] > 0.5) & torch.isfinite(xyzw).all(-1)
        pixel = torch.nonzero(valid).flatten().numpy()
        tf = base.agent.robot.pose.inv().to_transformation_matrix().cpu()[0]
        points = xyzw[valid, :3] @ tf[:3, :3].T + tf[:3, 3]
        chosen = sample_raw(points.numpy(), contract)
        np.testing.assert_allclose(
            points.numpy()[chosen], expected["pointcloud_xyz"], atol=1e-5, rtol=0
        )
        raw_rgb = obs["pointcloud"]["rgb"][0].cpu().numpy()[pixel]
        start = contract["state_fields"]["tcp_base_pose_wxyz"][0]
        params = obs["sensor_param"]["base_camera"]
        result = CloudFrame(
            points.numpy(),
            expected["pointcloud_xyz"],
            expected["state"][start : start + 3],
            expected["pointcloud_distance"],
            raw_rgb,
            np.zeros(len(points), np.uint8),
            np.zeros(len(chosen), np.uint8),
            pixel,
            pixel[chosen],
            base.agent.robot.pose.to_transformation_matrix().cpu().numpy()[0],
            params["extrinsic_cv"].cpu().numpy()[0],
            params["intrinsic_cv"].cpu().numpy()[0],
            contract,
            dict(
                dataset=str(path.resolve()),
                raw_source=str(raw_path.resolve()),
                episode=episode,
                frame=frame,
                seed=metadata["seed"],
                parity_max_abs=errors,
            ),
        )
        result.validate()
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--frame-data", type=Path, help="Previously exported frame.npz")
    parser.add_argument("--raw-source", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--vectors", type=int, default=32)
    parser.add_argument("--display-camera", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "pointcloud")
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--no-html", action="store_true")
    parser.add_argument("--export-ply", action="store_true")
    args = parser.parse_args()
    if args.episode < 0 or args.frame < 0 or args.dpi < 50:
        parser.error("Episode/frame must be nonnegative and dpi at least 50")
    frame = (
        CloudFrame.load(args.frame_data)
        if args.frame_data
        else load_expert_frame(args.dataset, args.episode, args.frame, args.raw_source)
    )
    camera = display_camera(frame, args.display_camera)
    out = fresh_directory(args.output_dir)
    manifest = render_four(
        frame, out, camera, args.vectors, dpi=args.dpi, html=not args.no_html
    )
    if args.export_ply:
        for name, xyz in (("raw", frame.raw), ("fps", frame.xyz)):
            with (out / f"{name}.ply").open("w") as f:
                f.write(
                    f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
                )
                np.savetxt(f, xyz, fmt="%.8f")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
