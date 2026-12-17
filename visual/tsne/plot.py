"""Fit joint expert/rollout t-SNE and measure distances in the original 64-D space."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.common import fresh_directory, write_csv, write_json

# isort: split
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from shared.style import STYLE, WIDTH_MM, panel_caption
from shared.style import save_figure as save_figure_artifact
from threadpoolctl import threadpool_limits

STAGES = ("Early", "Middle", "Late")
COLORS = dict(
    expert="#2274a5",
    rollout="#d07599",
    success="#33977c",
    failure="#8258a0",
    reference="#c2c9d0",
)
TSNE_STYLE = {
    **STYLE,
    "legend_position": "below_plot",
    "legend_alignment": "horizontal_center",
}


def read_group(path):
    run = json.loads((path / "run.json").read_text())
    with np.load(path / "features.npz", allow_pickle=False) as data:
        features = data["features"]
    with (path / "samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if features.shape != (len(rows), 64) or not np.isfinite(features).all():
        raise ValueError("Expected N x 64 finite encoder features matching samples.csv")
    if [int(r["feature_index"]) for r in rows] != list(range(len(rows))):
        raise ValueError("Feature row numbers differ from metadata")
    source = np.array([r["source"] for r in rows])
    if set(source) != {"expert", "rollout"}:
        raise ValueError("Both expert and rollout observations are required")
    for key in ("expert", "rollout"):
        if sum(source == key) != run[f"{key}_samples"]:
            raise ValueError("Feature source count differs from run metadata")
    step = np.array([int(r["env_step"]) for r in rows])
    if (step < 0).any() or (step >= run["episode_step_limit"]).any():
        raise ValueError("Sample steps lie outside the evaluation horizon")
    stage = step * 3 // run["episode_step_limit"]
    episode = np.array([int(r["episode"]) for r in rows])
    success = np.array([r["success"] for r in rows])
    if set(success[source == "rollout"]) - {"0", "1"}:
        raise ValueError("Rollout outcomes must be 0 or 1")
    return run, features, rows, source, step, stage, episode, success


def balanced_sample(source, step, rng):
    chosen = []
    for current in np.unique(step):
        expert = np.flatnonzero((source == "expert") & (step == current))
        online = np.flatnonzero((source == "rollout") & (step == current))
        count = min(len(expert), len(online))
        chosen.extend(rng.choice(expert, count, replace=False))
        chosen.extend(rng.choice(online, count, replace=False))
    if not chosen:
        raise ValueError("No matched expert and rollout decision steps")
    return np.sort(chosen)


def neighbor_distances(features, source, stage, episode, k):
    values = np.full(len(features), np.nan)
    for phase in range(3):
        expert = np.flatnonzero((stage == phase) & (source == "expert"))
        targets = np.flatnonzero(stage == phase)
        if len(expert) < k:
            continue
        # Bound temporary memory when the entire training split is selected.
        for start in range(0, len(targets), 1024):
            chosen = targets[start : start + 1024]
            distance = cdist(features[chosen], features[expert])
            exclude = (source[chosen, None] == "expert") & (
                episode[chosen, None] == episode[expert]
            )
            distance[exclude] = np.inf
            neighbors = np.partition(distance, k - 1, axis=1)[:, :k]
            valid = np.isfinite(neighbors).all(1)
            values[chosen[valid]] = neighbors[valid].mean(1)
    return values


def save_figure(path, coords, run, source, stage, success, perplexity):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, 80 / 25.4), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 0.12, 0.13))
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    legend_axes = [fig.add_subplot(grid[1, index]) for index in range(3)]
    captions = [fig.add_subplot(grid[2, index]) for index in range(3)]
    for ax in (*legend_axes, *captions):
        ax.set_axis_off()
    legends = []

    def scatter(ax, mask, label, color, marker="o"):
        if mask.any():
            ax.scatter(
                *coords[mask].T,
                c=color,
                s=12,
                marker=marker,
                alpha=0.8,
                linewidths=0.3,
                edgecolors="white",
                label=label,
            )

    for src in ("expert", "rollout"):
        scatter(
            axes[0],
            source == src,
            "专家" if src == "expert" else "推理",
            COLORS[src],
            "o" if src == "expert" else "^",
        )
    for phase, color in enumerate(("#54a789", "#5594be", "#9e70ab")):
        scatter(axes[1], stage == phase, ("早段", "中段", "晚段")[phase], color)
    scatter(axes[2], source == "expert", "专家", COLORS["reference"])
    scatter(axes[2], success == "1", "成功", COLORS["success"], "^")
    scatter(axes[2], success == "0", "失败", COLORS["failure"], "s")
    for index, (ax, title) in enumerate(
        zip(axes, ("观测来源", "环境步时段", "闭环结果"))
    ):
        ax.set(xlabel="t-SNE 1", facecolor="white")
        ax.grid(color="#d8d8d8", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.set_box_aspect(1)
        ax.set_aspect("equal", adjustable="datalim")
        handles, labels = ax.get_legend_handles_labels()
        legends.append(
            legend_axes[index].legend(
                handles,
                labels,
                loc="center",
                frameon=False,
                ncol=len(labels),
                handlelength=0.7,
                handletextpad=0.2,
                columnspacing=0.5,
                borderaxespad=0,
                borderpad=0,
            )
        )
        ax.locator_params(axis="both", nbins=3)
        panel_caption(captions[index], f"({chr(97 + index)}) {title}")
    axes[0].set_ylabel("t-SNE 2")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [legend.get_window_extent(renderer) for legend in legends]
    layout = []
    for index, (legend, box) in enumerate(zip(legends, boxes)):
        plot_box = axes[index].get_tightbbox(renderer)
        caption_box = captions[index].texts[0].get_window_extent(renderer)
        if box.y1 >= plot_box.y0 or box.y0 <= caption_box.y1:
            raise ValueError(
                "t-SNE legends must sit below the plot labels and above the panel caption"
            )
        if any(box.overlaps(other) for j, other in enumerate(boxes) if j != index):
            raise ValueError("Adjacent t-SNE legends overlap")
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(
            box.x1, box.y1
        ):
            raise ValueError("t-SNE legend extends outside the figure")
        layout.append(
            dict(
                labels=[text.get_text() for text in legend.get_texts()],
                legend_bbox=box.transformed(
                    fig.transFigure.inverted()
                ).extents.tolist(),
                below_plot=True,
                above_caption=True,
            )
        )
    stem = f"{run['group']}_p{perplexity:g}"
    for ext in ("png", "pdf", "svg"):
        save_figure_artifact(fig, path / f"{stem}.{ext}")
    plt.close(fig)
    return dict(group=run["group"], perplexity=perplexity, legends=layout)


def plot_group(path, out, args):
    run, features, rows, source, step, stage, episode, success = read_group(path)
    distance = neighbor_distances(features, source, stage, episode, args.neighbors)
    chosen = balanced_sample(source, step, np.random.default_rng(args.random_seed))
    if len(chosen) <= max(args.perplexity):
        raise ValueError(f"{len(chosen)} balanced points, perplexity must be smaller")
    embedded, figure_layouts = [], []
    for perplexity in args.perplexity:
        with threadpool_limits(limits=1):
            coords = TSNE(
                n_components=2,
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=args.random_seed,
            ).fit_transform(features[chosen])
        figure_layouts.append(
            save_figure(
                out,
                coords,
                run,
                source[chosen],
                stage[chosen],
                success[chosen],
                perplexity,
            )
        )
        for i, (x, y) in zip(chosen, coords):
            embedded.append(
                dict(
                    task=run["task"],
                    group=run["group"],
                    checkpoint_step=run["checkpoint_step"],
                    perplexity=perplexity,
                    random_seed=args.random_seed,
                    **rows[i],
                    stage=STAGES[stage[i]],
                    tsne_x=float(x),
                    tsne_y=float(y),
                    expert_neighbor_distance=(
                        float(distance[i]) if np.isfinite(distance[i]) else ""
                    ),
                )
            )
    summary = []
    populations = dict(
        expert_loo=source == "expert",
        rollout=source == "rollout",
        rollout_success=(source == "rollout") & (success == "1"),
        rollout_failure=(source == "rollout") & (success == "0"),
    )
    for name, mask in populations.items():
        for phase in (-1, 0, 1, 2):
            selected = mask if phase == -1 else mask & (stage == phase)
            values = distance[selected & np.isfinite(distance)]
            quantiles = (
                np.quantile(values, [0.25, 0.5, 0.75]) if len(values) else ("", "", "")
            )
            summary.append(
                dict(
                    task=run["task"],
                    group=run["group"],
                    checkpoint_step=run["checkpoint_step"],
                    population=name,
                    stage="All" if phase == -1 else STAGES[phase],
                    k=args.neighbors,
                    episodes=len(np.unique(episode[selected])),
                    samples=int(selected.sum()),
                    valid_samples=len(values),
                    p25=quantiles[0],
                    median=quantiles[1],
                    p75=quantiles[2],
                )
            )
    print(
        f"{run['group']} collected={len(features)} balanced={len(chosen)}", flush=True
    )
    return (
        embedded,
        summary,
        dict(
            group=run["group"],
            raw_samples=len(features),
            balanced_samples=len(chosen),
            sources={
                s: int(np.sum(source[chosen] == s)) for s in ("expert", "rollout")
            },
            figure_layouts=figure_layouts,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--groups", nargs="+", choices=tuple("ABCD"))
    parser.add_argument("--perplexity", type=float, nargs="+", default=[30, 15, 50])
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    if (
        args.neighbors < 1
        or args.random_seed < 0
        or any(not np.isfinite(p) or p <= 0 for p in args.perplexity)
    ):
        parser.error("Neighbors and perplexities must be positive, seed nonnegative")
    groups = args.groups or [
        g for g in "ABCD" if (args.input_dir / g / "run.json").exists()
    ]
    if (
        not groups
        or len(groups) != len(set(groups))
        or len(args.perplexity) != len(set(args.perplexity))
    ):
        parser.error(
            "Specify distinct groups and perplexities with completed collections"
        )
    out = fresh_directory(args.output_dir or args.input_dir / "figures")
    coordinates, summary, records = [], [], []
    for group in groups:
        a, b, c = plot_group(args.input_dir / group, out, args)
        coordinates.extend(a)
        summary.extend(b)
        records.append(c)
    write_csv(out / "embedding.csv", coordinates)
    write_csv(out / "distance_summary.csv", summary)
    write_json(
        out / "manifest.json",
        dict(
            groups=records,
            perplexity=args.perplexity,
            neighbors=args.neighbors,
            random_seed=args.random_seed,
            balancing="equal count per source at each environment step",
            plot_style=TSNE_STYLE,
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
