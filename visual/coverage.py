"""Redraw paired multi-camera coverage records and trace the two SA layers."""

import argparse
import csv
import json
from pathlib import Path

from common import (
    COVERAGE,
    OUTPUT,
    CloudFrame,
    axes3d,
    display_camera,
    draw3d,
    fresh_directory,
    pose_matrix,
    project,
    render_four,
    vector_indices,
    write_json,
)

# isort: split
import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from ee_relation_encoder import (
    ball_query_indices,
    farthest_point_indices,
    gather_points,
)
from matplotlib.collections import LineCollection
from style import (
    DISPLAY_AZIM,
    DPI,
    STYLE,
    distance_colorbar,
    panel_caption,
    panel_figure,
    save_figure,
    white_axes3d,
)


def load_record(experiment, task, episode, frame, camera):
    with h5py.File(experiment / "formal" / f"{task}.h5", "r") as source:
        contract = json.loads(source.attrs["contract"])
        ep = source[f"ep_{episode:05d}"]
        record = ep[f"f_{frame:04d}"]
        data = record[camera]
        articulation = record["snapshot/articulations"]
        if len(articulation) != 1:
            raise ValueError("Expected one robot articulation")
        base_pose = next(iter(articulation.values()))[:].reshape(-1)[:7]
        raw = data["xyz"][:]
        pixels = data["pixel"][:]
        rgb = data["rgb"][:][pixels]
        result = dict(
            raw=raw,
            raw_rgb=rgb,
            raw_labels=data["labels"][:],
            raw_pixel=pixels,
            base_to_world=pose_matrix(base_pose),
            extrinsic=data["extrinsic_cv"][:],
            intrinsic=data["intrinsic_cv"][:],
            tcp=data["tcp"][:],
            contract=contract,
        )
    path = experiment / "measure" / f"formal-{task}-fps.h5"
    with h5py.File(path, "r") as source:
        data = source[f"ep_{episode:05d}/f_{frame:04d}/{camera}"]
        result.update(
            xyz=data["pointcloud_xyz"][:],
            distance=data["pointcloud_distance"][:],
            labels=data["labels"][:],
            pixel=data["pixel"][:],
        )
    result["metadata"] = dict(
        experiment=str(experiment.resolve()),
        episode=episode,
        frame=frame,
        camera=camera,
        input_source=str(path.resolve()),
    )
    result = CloudFrame(**result)
    result.validate()
    location = {int(pixel): i for i, pixel in enumerate(result.raw_pixel)}
    raw_ids = np.array([location[int(p)] for p in result.pixel])
    np.testing.assert_allclose(result.raw[raw_ids], result.xyz, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(result.raw_labels[raw_ids], result.labels)
    return result


def metrics_rows(experiment, task, episode, frame):
    with (experiment / "frame_metrics.csv").open() as source:
        return {
            row["name"]: row
            for row in csv.DictReader(source)
            if row["cohort"] == "formal"
            and row["task"] == task
            and int(row["episode"]) == episode
            and int(row["frame"]) == frame
            and row["family"] == "camera"
        }


def trace_sa(frame, settings):
    geometry = torch.from_numpy(frame.distance[None, :, :3])
    i1 = farthest_point_indices(geometry, int(settings["c1"]))
    first = gather_points(geometry, i1)
    j1, m1 = ball_query_indices(
        geometry, first, float(settings["r1"]), int(settings["k1"])
    )
    i2 = farthest_point_indices(first, int(settings["c2"]))
    j2, m2 = ball_query_indices(
        first, gather_points(first, i2), float(settings["r2"]), int(settings["k2"])
    )
    i1, i2, j1, m1, j2, m2 = [v[0].numpy() for v in (i1, i2, j1, m1, j2, m2)]
    routes1 = np.zeros((len(i1), len(frame.xyz)), dtype=bool)
    routes1[np.arange(len(i1)), i1] = True
    a, b = np.nonzero(m1)
    routes1[a, j1[a, b]] = True
    routes2 = np.stack([routes1[row[valid]].any(0) for row, valid in zip(j2, m2)])
    routes2[np.arange(len(i2)), i1[i2]] = True
    key = frame.labels & 2 != 0
    counts = dict(
        key_fps=int(key.sum()),
        key_sa1_center=int(key[i1].sum()),
        key_sa2_center=int(key[i1[i2]].sum()),
        key_sa1=int((routes1.any(0) & key).sum()),
        key_sa2=int((routes2.any(0) & key).sum()),
        key_sa2_groups=int((routes2 & key).any(1).sum()),
    )
    for name, count in counts.items():
        if count != int(settings[name]):
            raise ValueError(
                f"SA trace differs from coverage CSV for {name}: {count} vs {settings[name]}"
            )
    return (
        dict(
            i1=i1,
            i2=i1[i2],
            j1=j1,
            mask1=m1,
            j2=j2,
            mask2=m2,
            reach1=routes1.any(0),
            reach2=routes2.any(0),
        ),
        counts,
    )


def sa_figure(frame, trace, counts, camera, out, dpi):
    fig, axes, captions, _ = panel_figure(1, 3, 83)
    key = frame.labels & 2 != 0
    for i, title in enumerate(("FPS输入", "SA1覆盖", "SA2覆盖")):
        ax = axes[i]
        axes3d(ax, camera)
        ax.computed_zorder = False
        ax.scatter(
            *frame.xyz.T, color="#c4c7cb", s=2, alpha=0.4, depthshade=False, zorder=1
        )
        active = np.ones(len(key), dtype=bool) if i == 0 else trace[f"reach{i}"]
        if i:
            centers = frame.xyz[trace[f"i{i}"]]
            ax.scatter(
                *centers.T,
                facecolors="none",
                edgecolors="#2e6db5",
                s=10 if i == 1 else 18,
                linewidths=0.8,
                depthshade=False,
                zorder=2,
            )
        ax.scatter(
            *frame.xyz[key & active].T,
            color="#d83d42",
            s=18,
            depthshade=False,
            zorder=3,
        )
        count = counts["key_fps"] if i == 0 else counts[f"key_sa{i}"]
        panel_caption(captions[i], f"({chr(97 + i)}) {title}")
        ax.text2D(0, 1.02, f"关键点{count}个", transform=ax.transAxes)
    for ext in ("png", "pdf"):
        save_figure(fig, out / f"sa_coverage_C0.{ext}", dpi)
    plt.close(fig)
    np.savez_compressed(out / "sa_indices_C0.npz", **trace)


def paired_views(frame, camera, out, count, scale, dpi):
    fig, axes, captions, bar = panel_figure(2, 2, 166, projection=None, colorbar=True)
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(*scale)
    width = frame.contract["sensor_configs"]["base_camera"]["width"]
    height = frame.contract["sensor_configs"]["base_camera"]["height"]
    for row, mode in enumerate(("raw", "overlay")):
        ax = axes[row * 2]
        ax.set(
            xlim=(-0.5, width - 0.5),
            ylim=(height - 0.5, -0.5),
            aspect="equal",
            xlabel="u/px",
            ylabel="v/px",
        )
        if mode == "raw":
            uv = (
                np.column_stack((frame.raw_pixel % width, frame.raw_pixel // width))
                + 0.5
            )
            ax.scatter(
                *uv.T, c=frame.raw_rgb / 255, s=0.6, linewidths=0, rasterized=True
            )
        else:
            dist = frame.distance[:, 3] * frame.contract["pointcloud"]["length_scale"]
            uv = project(frame, frame.xyz)
            tcp = project(frame, frame.tcp[None])[0]
            chosen = vector_indices(dist, count)
            segments = np.stack((np.broadcast_to(tcp, (count, 2)), uv[chosen]), axis=1)
            ax.add_collection(
                LineCollection(
                    segments, colors=cmap(norm(dist[chosen])), linewidths=0.65
                )
            )
            ax.scatter(*uv.T, c=cmap(norm(dist)), s=5, linewidths=0)
            ax.scatter(*tcp, s=35, color="#e74840", marker="*")
            ax.annotate(
                "末端",
                tcp,
                xytext=(6, 7),
                textcoords="offset points",
                color="#a1322d",
            )
        name = "原始点云" if mode == "raw" else "点云与矢量"
        panel_caption(captions[row * 2], f"({chr(97 + row * 2)}) 采集视角{name}")
        old = axes[row * 2 + 1]
        position = old.get_subplotspec()
        old.remove()
        ax = fig.add_subplot(position, projection="3d")
        axes[row * 2 + 1] = ax
        mapper = draw3d(ax, frame, mode, camera, count, scale)
        panel_caption(captions[row * 2 + 1], f"({chr(98 + row * 2)}) 统一视角{name}")
    distance_colorbar(fig, mapper, bar)
    for ext in ("png", "pdf"):
        save_figure(fig, out / f"paired_views.{ext}", dpi)
    plt.close(fig)
    uv = project(frame, frame.raw)
    expected = (
        np.column_stack((frame.raw_pixel % width, frame.raw_pixel // width)) + 0.5
    )
    visible = np.isfinite(uv).all(1)
    if not visible.any():
        raise ValueError("No raw points have positive camera depth")
    error = float(np.max(np.abs(uv[visible] - expected[visible])))
    # Stored SAPIEN position textures have millimetre quantization.
    if error > 1.0:
        raise ValueError(f"Projection differs from original pixels by {error:.4g} px")
    return error


def camera_layout(frames, out, dpi):
    fig = plt.figure(figsize=(154 / 25.4, 116 / 25.4), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    white_axes3d(ax)
    source = frames["C0"]
    object_points = source.raw[(source.raw_labels & 1) != 0]
    world = object_points @ source.base_to_world[:3, :3].T + source.base_to_world[:3, 3]
    ax.scatter(*world.T, c="#d83d42", s=2, label="操作物体")
    camera_info = {}
    for name, frame in frames.items():
        ext = frame.extrinsic
        eye = -ext[:, :3].T @ ext[:, 3]
        direction = ext[2, :3]
        ax.scatter(*eye, marker="^", s=35)
        ax.text(*eye, "角落" if name == "Corner" else name)
        ax.quiver(*eye, *direction, length=0.13, color="#4874a1")
        camera_info[name] = dict(
            eye_world=eye.tolist(),
            extrinsic_cv=ext.tolist(),
            intrinsic_cv=frame.intrinsic.tolist(),
        )
    ax.set(
        xlabel="X/m",
        ylabel="Y/m",
        zlabel="Z/m",
    )
    ax.view_init(elev=24, azim=DISPLAY_AZIM)
    ax.set_box_aspect((1, 1, 0.75), zoom=0.83)
    ax.legend(frameon=False, loc="upper left")
    for ext in ("png", "pdf"):
        save_figure(fig, out / f"camera_positions.{ext}", dpi)
    plt.close(fig)
    return camera_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=COVERAGE)
    parser.add_argument("--task", default="PickCube-v1")
    parser.add_argument(
        "--episode", type=int, help="Prepared episode ID stored in ep_XXXXX"
    )
    parser.add_argument(
        "--frame", type=int, help="Physical frame in the coverage record"
    )
    parser.add_argument("--cameras", nargs="+")
    parser.add_argument("--vectors", type=int, default=32)
    parser.add_argument("--display-camera", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "coverage")
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument("--html", action="store_true")
    args = parser.parse_args()
    with h5py.File(args.experiment / "formal" / f"{args.task}.h5", "r") as source:
        episode = args.episode
        if episode is None:
            episode = int(next(iter(source)).removeprefix("ep_"))
        ep = source[f"ep_{episode:05d}"]
        frame = (
            args.frame
            if args.frame is not None
            else json.loads(ep.attrs["metadata"])["event"]
        )
        available = json.loads(source.attrs["views"])
    views = list(dict.fromkeys(["C0", *(args.cameras or available)]))
    frames = {
        v: load_record(args.experiment, args.task, episode, frame, v) for v in views
    }
    camera = display_camera(frames["C0"], args.display_camera)
    scale = (
        0.0,
        max(
            float(f.distance[:, 3].max() * f.contract["pointcloud"]["length_scale"])
            for f in frames.values()
        ),
    )
    expected = metrics_rows(args.experiment, args.task, episode, frame)
    out = fresh_directory(args.output_dir)
    manifests = {}
    for view, cloud in frames.items():
        settings = expected[view]
        if int(settings["key_fps"]) != int((cloud.labels & 2 != 0).sum()):
            raise ValueError("Sampled key labels differ from coverage CSV")
        folder = out / view
        folder.mkdir()
        manifests[view] = render_four(
            cloud, folder, camera, args.vectors, scale, args.dpi, args.html
        )
        manifests[view]["projection_max_error_px"] = paired_views(
            cloud, camera, folder, args.vectors, scale, args.dpi
        )
        manifests[view]["unprojectable_raw_points"] = int(
            (~np.isfinite(project(cloud, cloud.raw)).all(1)).sum()
        )
        write_json(folder / "manifest.json", manifests[view])
        print(f"{view} raw={len(cloud.raw)} fps={len(cloud.xyz)}", flush=True)
    trace, counts = trace_sa(frames["C0"], expected["C0"])
    sa_figure(frames["C0"], trace, counts, camera, out, args.dpi)
    layout = camera_layout(frames, out, args.dpi)
    write_json(
        out / "manifest.json",
        dict(
            task=args.task,
            episode=episode,
            frame=frame,
            cameras=manifests,
            camera_calibration=layout,
            sa_counts=counts,
            sa_settings={
                k: expected["C0"][k] for k in ("r1", "r2", "c1", "c2", "k1", "k2")
            },
            distance_limits=scale,
            display_camera=camera,
            plot_style={**STYLE, "dpi": args.dpi},
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
