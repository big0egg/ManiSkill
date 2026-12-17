"""Four same-frame views: camera/3D point clouds and camera/3D vectors."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from shared.common import (
    CloudFrame,
    display_camera,
    draw3d,
    fresh_directory,
    project,
    vector_indices,
    write_json,
)
from shared.style import (
    DPI,
    STYLE,
    panel_figure,
    panel_caption,
    distance_colorbar,
    save_figure,
)

TITLES = ("采集视角点云", "统一三维点云", "采集视角矢量", "统一三维矢量")
STEMS = ("01_camera_points", "02_scene_points", "03_camera_vectors", "04_scene_vectors")


def draw_panel(ax, index, frame, camera, count, scale):
    if index % 2:
        return draw3d(
            ax, frame, "raw" if index == 1 else "overlay", camera, count, scale
        )
    sensor = frame.contract["sensor_configs"]["base_camera"]
    w, h = sensor["width"], sensor["height"]
    ax.set(xlim=(0, w), ylim=(h, 0), aspect="equal", xlabel="u/px", ylabel="v/px")
    if index == 0:
        uv = np.column_stack((frame.raw_pixel % w, frame.raw_pixel // w)) + 0.5
        ax.scatter(*uv.T, c=frame.raw_rgb / 255, s=0.6, linewidths=0, rasterized=True)
        return None
    distance = frame.distance[:, 3] * frame.contract["pointcloud"]["length_scale"]
    norm = plt.Normalize(*scale)
    uv, tcp = project(frame, frame.xyz), project(frame, frame.tcp[None])[0]
    chosen = vector_indices(distance, count)
    lines = np.stack((np.broadcast_to(tcp, (count, 2)), uv[chosen]), axis=1)
    ax.add_collection(
        LineCollection(
            lines,
            colors=plt.get_cmap("viridis")(norm(distance[chosen])),
            linewidths=0.65,
        )
    )
    ax.scatter(*uv.T, c=distance, cmap="viridis", norm=norm, s=5, linewidths=0)
    ax.scatter(*tcp, s=35, marker="*", color="#e74840")
    return plt.cm.ScalarMappable(norm=norm, cmap="viridis")


def render_views(frame, out, camera, count=32, scale=None, dpi=DPI):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scale = list(
        scale
        or (
            0,
            max(
                0.01,
                float(
                    frame.distance[:, 3].max()
                    * frame.contract["pointcloud"]["length_scale"]
                ),
            ),
        )
    )
    records = []
    selections = [(STEMS[i], [i], 1, 1) for i in range(4)] + [
        ("comparison", list(range(4)), 2, 2)
    ]
    for stem, indices, rows, cols in selections:
        fig, old_axes, captions, bar = panel_figure(
            rows,
            cols,
            166 if rows == 2 else 112,
            projection=None,
            colorbar=len(indices) > 1 or indices[0] >= 2,
        )
        mapper = None
        for old, caption, index in zip(old_axes, captions, indices):
            ax = old
            if index % 2:
                spec = old.get_subplotspec()
                old.remove()
                ax = fig.add_subplot(spec, projection="3d")
            value = draw_panel(ax, index, frame, camera, count, scale)
            if value is not None:
                mapper = value
            panel_caption(caption, f"({chr(97+index)}) {TITLES[index]}")
        if mapper is not None:
            distance_colorbar(fig, mapper, bar)
        for ext in ("png", "pdf"):
            save_figure(fig, out / f"{stem}.{ext}", dpi)
        plt.close(fig)
        records.append({"file": stem, "panels": len(indices)})
    projected = project(frame, frame.raw)
    w = frame.contract["sensor_configs"]["base_camera"]["width"]
    expected = np.column_stack((frame.raw_pixel % w, frame.raw_pixel // w)) + 0.5
    good = np.isfinite(projected).all(1)
    error = float(np.abs(projected[good] - expected[good]).max())
    if error > 1:
        raise AssertionError(f"Projection error exceeds 1 pixel: {error}")
    result = {
        "complete": True,
        "same_frame": True,
        "projection_max_error_px": error,
        "vector_count": count,
        "distance_limits": scale,
        "display_camera": camera,
        "plot_style": STYLE,
        "exports": records,
    }
    write_json(out / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-data", type=Path, required=True)
    parser.add_argument("--display-camera", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = CloudFrame.load(args.frame_data)
    render_views(
        frame,
        fresh_directory(args.output_dir),
        display_camera(frame, args.display_camera),
    )


if __name__ == "__main__":
    main()
