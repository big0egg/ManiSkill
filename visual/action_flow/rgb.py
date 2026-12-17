"""RGB paper view: target points only, normalized inference progress 0/.5/1."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.lines import Line2D

from shared.common import fresh_directory, write_json
from shared.camera import capture_decision_rgb, project_points
from shared.style import WIDTH_MM, STYLE, DPI, panel_caption, save_figure
from runtime_utils import sha256

NAMES = ("噪声初始化", "生成中间态", "最终动作")
STEMS = ("01_noise", "02_midpoint", "03_final")


def layout(columns, count):
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, (78 if columns == 3 else 122) / 25.4),
        layout="constrained",
    )
    fig.get_layout_engine().set(rect=(0.04, 0, 0.80, 1))
    grid = fig.add_gridspec(3, columns, height_ratios=(1, 0.23, 0.22))
    axes = [fig.add_subplot(grid[0, i]) for i in range(columns)]
    captions = [fig.add_subplot(grid[1, i]) for i in range(columns)]
    for ax in captions:
        ax.set_axis_off()
    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.set_axis_off()
    legend = legend_ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color="#287c8e",
                marker="o",
                linestyle="none",
                markersize=4,
                label="目标轨迹",
            ),
            Line2D(
                [],
                [],
                color="#d74343",
                marker="*",
                linestyle="none",
                markersize=7,
                label="当前末端",
            ),
        ],
        loc="center",
        ncols=2,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=1.5,
    )
    cmap = colors.ListedColormap(
        plt.get_cmap("viridis")(np.linspace(0.05, 0.95, count))
    )
    norm = colors.BoundaryNorm(np.arange(0.5, count + 1.5), count)
    bar_ax = fig.add_axes((0.90, 0.32, 0.017, 0.43))
    bar_ax.set_in_layout(False)
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=bar_ax,
        ticks=[1, max(1, count // 2), count],
    )
    bar_ax.set_title("动作步", pad=7)
    return fig, axes, captions, legend, cmap, norm


def render_rgb(source, destination, resolution=1024, dpi=DPI):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source / "manifest.json").read_text())
    with np.load(source / "trace.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    before = sha256(source / "trace.npz")
    camera = capture_decision_rgb(source, destination, resolution)
    uv = project_points(data["ideal_targets_m"], camera)
    h, w = camera["rgb"].shape[:2]
    inside = (
        np.isfinite(uv).all(-1)
        & (uv[..., 0] >= 0)
        & (uv[..., 0] < w)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] < h)
    )
    visible = uv[inside]
    if len(visible) < 1:
        raise ValueError("No trajectory points project into the RGB image")
    low, high = visible.min(0), visible.max(0)
    center = (low + high) / 2
    side = min(max(float((high - low).max()) * 2.3, w * 0.49), w, h)
    left = np.clip(center[0] - side / 2, 0, w - side)
    top = np.clip(center[1] - side / 2, 0, h - side)
    roi = [float(left), float(left + side), float(top), float(top + side)]
    steps = metadata["snapshot_steps"]
    count = metadata["policy"]["n_action_steps"]
    n = metadata["policy"]["num_inference_steps"]
    records = []
    for stem, stages, indices in [
        (STEMS[i], [step], [i]) for i, step in enumerate(steps)
    ] + [("comparison", steps, [0, 1, 2])]:
        fig, axes, captions, legend, cmap, norm = layout(len(stages), count)
        for ax, caption, stage, index in zip(axes, captions, stages, indices):
            ax.imshow(camera["rgb"], extent=(0, w, h, 0), interpolation="lanczos")
            ax.set(xlim=roi[:2], ylim=(roi[3], roi[2]))
            ax.set_axis_off()
            points = uv[stage]
            good = inside[stage, 1:]
            ax.scatter(
                *points[1:][good].T,
                c=np.arange(1, count + 1)[good],
                cmap=cmap,
                norm=norm,
                s=18 if len(stages) == 3 else 30,
                edgecolors="white",
                linewidths=0.6,
                zorder=6,
            )
            if inside[stage, 0]:
                ax.scatter(
                    *points[0],
                    marker="*",
                    s=65,
                    color="#e43e41",
                    edgecolors="white",
                    linewidths=0.5,
                    zorder=9,
                )
            if len(ax.lines) or len(ax.patches) or len(ax.texts):
                raise AssertionError("RGB paper view must contain markers only")
            panel_caption(caption, f"({chr(97+index)}) {NAMES[index]}\nt={stage/n:g}")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box = legend.get_window_extent(renderer)
        if any(box.overlaps(ax.bbox) for ax in axes + captions):
            raise ValueError("RGB legend overlaps data or captions")
        for ext in ("png", "pdf"):
            save_figure(fig, destination / f"{stem}.{ext}", dpi)
        plt.close(fig)
        records.append(
            {
                "file": stem,
                "sampling_steps": stages,
                "panels": len(stages),
                "visible_target_points": [int(inside[k, 1:].sum()) for k in stages],
            }
        )
    np.savez_compressed(
        destination / "projected_trajectories.npz",
        ideal_uv=uv,
        flow_times=data["flow_times"],
        crop_uv=roi,
    )
    if sha256(source / "trace.npz") != before:
        raise AssertionError("RGB export changed the action trace")
    result = {
        "complete": True,
        "source": str(source.resolve()),
        "source_trace_sha256": before,
        "snapshot_steps": steps,
        "display_progress": [k / n for k in steps],
        "solver_times": metadata["snapshot_flow_times"],
        "display_progress_definition": "(solver_time-fm_eps)/(1-fm_eps)",
        "legend_labels": ["目标轨迹", "当前末端"],
        "point_connections": False,
        "inference_updates_visible": False,
        "actual_trajectory_visible": False,
        "shared_crop_uv": roi,
        "out_of_frame_target_points": [int((~inside[k, 1:]).sum()) for k in steps],
        "plot_style": STYLE,
        "exports": records,
    }
    write_json(destination / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()
    out = fresh_directory(args.output_dir)
    render_rgb(args.input_dir, out, args.resolution)
    print(out)


if __name__ == "__main__":
    main()
