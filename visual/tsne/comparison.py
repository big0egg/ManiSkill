"""Two encoders by three feature views, with independently fitted embeddings."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from shared.common import fresh_directory, write_csv, write_json
from shared.style import WIDTH_MM, STYLE, panel_caption, save_figure
from tsne.plot import COLORS, STAGES, plot_group

TITLES = ("观测来源", "环境步时段", "闭环结果")


def draw_view(ax, rows, column):
    coords = np.array([[float(r["tsne_x"]), float(r["tsne_y"])] for r in rows])
    source = np.array([r["source"] for r in rows])
    phase = np.array([r["stage"] for r in rows])
    success = np.array([r["success"] for r in rows])
    if column == 0:
        classes = [
            (source == "expert", "专家", COLORS["expert"], "o"),
            (source == "rollout", "推理", COLORS["rollout"], "^"),
        ]
    elif column == 1:
        classes = [
            (phase == name, label, color, "o")
            for name, label, color in zip(
                STAGES, ("早段", "中段", "晚段"), ("#54a789", "#5594be", "#9e70ab")
            )
        ]
    else:
        classes = [
            (source == "expert", "专家", COLORS["reference"], "o"),
            ((source == "rollout") & (success == "1"), "成功", COLORS["success"], "^"),
            ((source == "rollout") & (success == "0"), "失败", COLORS["failure"], "s"),
        ]
    handles = []
    for mask, label, color, marker in classes:
        if mask.any():
            ax.scatter(
                *coords[mask].T,
                c=color,
                s=12,
                marker=marker,
                alpha=0.8,
                linewidths=0.3,
                edgecolors="white",
            )
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                linestyle="none",
                markersize=4,
                label=label if mask.any() else label + "(0)",
            )
        )
    low, high = coords.min(0), coords.max(0)
    center = (low + high) / 2
    radius = max(float((high - low).max()) * 0.58, 1e-3)
    ax.set(
        xlim=(center[0] - radius, center[0] + radius),
        ylim=(center[1] - radius, center[1] + radius),
        xlabel="t-SNE 1",
        ylabel="t-SNE 2" if column == 0 else "",
    )
    ax.grid(color="#d8d8d8", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="box")
    ax.locator_params(axis="both", nbins=3)
    return handles, {label: int(mask.sum()) for mask, label, _, _ in classes}


def render_rows(out, stem, groups, runs, embedded, columns):
    rows = len(groups)
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, (172 if rows == 2 else 87) / 25.4),
        layout="constrained",
    )
    grid = fig.add_gridspec(
        rows * 3, len(columns), height_ratios=[1, 0.13, 0.24] * rows
    )
    layouts = []
    for row, group in enumerate(groups):
        data = [r for r in embedded if r["group"] == group]
        for j, column in enumerate(columns):
            ax = fig.add_subplot(grid[row * 3, j])
            legend_ax = fig.add_subplot(grid[row * 3 + 1, j])
            caption = fig.add_subplot(grid[row * 3 + 2, j])
            legend_ax.set_axis_off()
            caption.set_axis_off()
            handles, counts = draw_view(ax, data, column)
            legend = legend_ax.legend(
                handles=handles,
                loc="center",
                frameon=False,
                ncols=len(handles),
                handlelength=0.7,
                handletextpad=0.2,
                columnspacing=0.5,
                borderaxespad=0,
                borderpad=0,
            )
            index = "BD".index(group) * 3 + column
            step = f"{runs[group]['checkpoint_step']:,}".replace(",", " ")
            panel_caption(
                caption, f"({chr(97+index)}) {group}组 {TITLES[column]}\n第{step}步"
            )
            layouts.append((ax, legend, caption, counts))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax, legend, caption, counts in layouts:
        box = legend.get_window_extent(renderer)
        boxes.append(box)
        if (
            box.y1 >= ax.get_tightbbox(renderer).y0
            or box.y0 <= caption.texts[0].get_window_extent(renderer).y1
        ):
            raise ValueError("t-SNE legend overlaps panel labels or caption")
    if any(
        a.overlaps(b)
        for i, a in enumerate(boxes)
        for j, b in enumerate(boxes)
        if i != j
    ):
        raise ValueError("t-SNE legends overlap")
    geometry = [
        {
            "legend_bbox": legend.get_window_extent(renderer)
            .transformed(fig.transFigure.inverted())
            .extents.tolist(),
            "labels": [label.get_text() for label in legend.get_texts()],
            "xlim": list(ax.get_xlim()),
            "ylim": list(ax.get_ylim()),
            "legend_below_plot": True,
            "legend_above_caption": True,
        }
        for ax, legend, caption, counts in layouts
    ]
    for ext in ("png", "pdf"):
        save_figure(fig, out / f"{stem}.{ext}")
    plt.close(fig)
    return {
        "file": stem,
        "panels": len(layouts),
        "counts": [x[3] for x in layouts],
        "layout": geometry,
    }


def render_comparison(source, out, perplexity=30, random_seed=0, neighbors=5):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = source / f"embedding_p{perplexity:g}"
    if (cache / "manifest.json").exists():
        settings = json.loads((cache / "manifest.json").read_text())
        if any(
            settings[k] != v
            for k, v in {
                "perplexity": perplexity,
                "random_seed": random_seed,
                "neighbors": neighbors,
            }.items()
        ):
            raise ValueError(
                "Embedding cache parameters changed; choose a new cache directory"
            )
    if not (cache / "embedding.csv").exists():
        cache.mkdir(exist_ok=True)
        arguments = SimpleNamespace(
            perplexity=[perplexity], random_seed=random_seed, neighbors=neighbors
        )
        embedded, summary, records = [], [], []
        for group in "BD":
            a, b, c = plot_group(source / group, cache, arguments)
            embedded.extend(a)
            summary.extend(b)
            records.append(c)
        write_csv(cache / "embedding.csv", embedded)
        write_csv(cache / "distance_summary.csv", summary)
        write_json(
            cache / "manifest.json",
            {
                "groups": records,
                "perplexity": perplexity,
                "random_seed": random_seed,
                "neighbors": neighbors,
            },
        )
    with (cache / "embedding.csv").open() as f:
        embedded = list(csv.DictReader(f))
    runs = {g: json.loads((source / g / "run.json").read_text()) for g in "BD"}
    with (source / "B/samples.csv").open() as f:
        b = [
            (r["hdf5_episode"], r["hdf5_frame"])
            for r in csv.DictReader(f)
            if r["source"] == "expert"
        ]
    with (source / "D/samples.csv").open() as f:
        d = [
            (r["hdf5_episode"], r["hdf5_frame"])
            for r in csv.DictReader(f)
            if r["source"] == "expert"
        ]
    if b != d:
        raise AssertionError("B/D expert observations differ")
    states = {
        g: json.loads((source / g / "initial_states.json").read_text()) for g in "BD"
    }
    if [r["sha256"] for r in states["B"]] != [r["sha256"] for r in states["D"]]:
        raise AssertionError("B/D evaluation scenes differ")
    exports = []
    for g in "BD":
        for column in range(3):
            stem = f"{'BD'.index(g)*3+column+1:02d}_{g}_{('source','stage','outcome')[column]}"
            exports.append(render_rows(out, stem, [g], runs, embedded, [column]))
    exports.append(
        render_rows(out, "comparison", list("BD"), runs, embedded, [0, 1, 2])
    )
    result = {
        "complete": True,
        "groups": list("BD"),
        "checkpoint_steps": {g: runs[g]["checkpoint_step"] for g in "BD"},
        "same_expert_frames": True,
        "paired_initial_states": True,
        "embedding": "separate B/D fits; 2D distances are not comparable between encoders",
        "perplexity": perplexity,
        "random_seed": random_seed,
        "plot_style": STYLE,
        "exports": exports,
        "qualitative_rollouts": {
            g: {
                "episodes": len(runs[g]["episodes"]),
                "end_successes": sum(e["success_end"] for e in runs[g]["episodes"]),
            }
            for g in "BD"
        },
    }
    write_json(out / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    render_comparison(args.input_dir, fresh_directory(args.output_dir))


if __name__ == "__main__":
    main()
