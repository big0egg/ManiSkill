"""Render initial, middle and final action samples from one cached prediction."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.common import axes3d, fresh_directory, write_json

# isort: split
import matplotlib.pyplot as plt
import numpy as np
from action_flow.trace import project_translation
from matplotlib import colors
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
from runtime_utils import sha256
from shared.style import DPI, STYLE, WIDTH_MM, panel_caption, save_figure


NAMES = ("噪声初始化", "生成中间态", "最终动作")
FILES = ("01_noise", "02_midpoint", "03_final")


def load_trace(folder):
    metadata = json.loads((folder / "manifest.json").read_text())
    if not metadata["complete"]:
        raise ValueError("Collection is incomplete")
    with np.load(folder / "trace.npz", allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    config = metadata["policy"]
    n, horizon, dim = (
        config[k] for k in ("num_inference_steps", "horizon", "action_dim")
    )
    if data["normalized_states"].shape != (n + 1, horizon, dim):
        raise ValueError("Trace shape differs from saved policy")
    if data["velocity"].shape != (n, horizon, dim):
        raise ValueError("Velocity trace is incomplete")
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Trace contains non-finite values")
    bounds = metadata["contract"].get(
        "action_space", {"low": [-1] * dim, "high": [1] * dim}
    )
    rebuilt = project_translation(
        data["actions_unclipped"],
        data["tcp_start_m"],
        metadata["controller"],
        (bounds["low"], bounds["high"]),
        config["n_obs_steps"] - 1,
        config["n_action_steps"],
    )
    for key, value in rebuilt.items():
        np.testing.assert_allclose(value, data[key], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(
        data["actual_executed_actions"], data["execution_clipped"][-1]
    )
    return metadata, data


def figure_layout(columns, count):
    fig = plt.figure(
        figsize=(WIDTH_MM / 25.4, (78 if columns == 3 else 122) / 25.4),
        layout="constrained",
    )
    fig.get_layout_engine().set(rect=(0.04, 0, 0.80, 1))
    grid = fig.add_gridspec(3, columns, height_ratios=(1, 0.23, 0.22))
    axes = [fig.add_subplot(grid[0, i], projection="3d") for i in range(columns)]
    captions = [fig.add_subplot(grid[1, i]) for i in range(columns)]
    for ax in captions:
        ax.set_axis_off()
    legend_ax = fig.add_subplot(grid[2, :])
    legend_ax.set_axis_off()
    handles = [
        Line2D([], [], color="#287c8e", marker="o", markersize=3, label="目标轨迹"),
        Line2D(
            [],
            [],
            color="#d74343",
            marker="*",
            linestyle="none",
            markersize=7,
            label="当前末端",
        ),
        Line2D(
            [],
            [],
            color="#6b6485",
            marker=">",
            markersize=3,
            linewidth=0.6,
            label="推理更新",
        ),
        Line2D(
            [],
            [],
            color="#d05a78",
            linestyle="--",
            marker="D",
            markerfacecolor="none",
            markersize=4,
            label="实际轨迹",
        ),
    ]
    legend = legend_ax.legend(
        handles=handles,
        loc="center",
        ncols=4,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.3,
        columnspacing=0.7,
    )
    bar_ax = fig.add_axes((0.90, 0.32, 0.017, 0.43))
    bar_ax.set_in_layout(False)
    cmap = colors.ListedColormap(
        plt.get_cmap("viridis")(np.linspace(0.05, 0.95, count))
    )
    norm = colors.BoundaryNorm(np.arange(0.5, count + 1.5), count)
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=bar_ax,
        ticks=[1, count // 2, count],
    )
    bar.ax.set_title("动作步", pad=7)
    return fig, axes, captions, legend, cmap, norm


def draw_snapshot(ax, data, stage, camera, cmap, norm, final):
    axes3d(ax, camera)
    ax.computed_zorder = False
    bounds = np.asarray(camera["limits"])
    scene = data["scene_xyz"]
    scene = scene[((scene >= bounds[:, 0]) & (scene <= bounds[:, 1])).all(axis=1)]
    ax.scatter(
        *scene.T,
        color="#a7abb0",
        alpha=0.22,
        s=0.65,
        depthshade=False,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    path = data["ideal_targets_m"][stage]
    count = len(path) - 1
    segments = np.stack((path[:-1], path[1:]), axis=1)
    ax.add_collection3d(
        Line3DCollection(
            segments,
            colors=cmap(norm(np.arange(1, count + 1))),
            linewidths=1.4,
            zorder=3,
        )
    )
    ax.scatter(
        *path[1:].T,
        c=np.arange(1, count + 1),
        cmap=cmap,
        norm=norm,
        s=16 if ax.get_subplotspec().get_gridspec().ncols == 3 else 24,
        edgecolors="white",
        linewidths=0.35,
        depthshade=False,
        zorder=4,
    )
    ax.scatter(*path[0], marker="*", s=55, color="#d74343", depthshade=False, zorder=9)
    previous, following = (stage - 1, stage) if final else (stage, stage + 1)
    a = data["ideal_targets_m"][previous, 1:]
    delta = data["ideal_targets_m"][following, 1:] - a
    moving = np.linalg.norm(delta, axis=1) > 1e-8
    ax.quiver(
        *a[moving].T,
        *delta[moving].T,
        color="#6b6485",
        alpha=0.65,
        linewidth=0.65,
        arrow_length_ratio=0.15,
        normalize=False,
        zorder=2,
    )
    if final:
        ax.plot(
            *data["actual_tcp_m"].T,
            color="#d05a78",
            linewidth=1.3,
            linestyle="--",
            marker=".",
            markersize=3,
            zorder=8,
        )
        ax.scatter(
            *data["actual_tcp_m"][-1],
            marker="D",
            s=40,
            facecolors="none",
            edgecolors="#d05a78",
            linewidths=1.1,
            depthshade=False,
            zorder=10,
        )


def export_figure(out, stem, stages, indices, metadata, data, camera, dpi):
    count = metadata["policy"]["n_action_steps"]
    fig, axes, captions, legend, cmap, norm = figure_layout(len(stages), count)
    for ax, caption, stage, index in zip(axes, captions, stages, indices):
        draw_snapshot(
            ax, data, stage, camera, cmap, norm, stage == len(data["flow_times"]) - 1
        )
        panel_caption(
            caption,
            f"({chr(97+index)}) {NAMES[index]}\nk={stage}, t={data['flow_times'][stage]:.3f}",
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = legend.get_window_extent(renderer)
    if any(box.overlaps(ax.bbox) for ax in axes + captions):
        raise ValueError("Legend overlaps a data panel or caption")
    if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
        raise ValueError("Legend is outside the exported figure")
    for extension in ("png", "pdf"):
        save_figure(fig, out / f"{stem}.{extension}", dpi)
    record = {
        "file": stem,
        "sampling_steps": stages,
        "legend_below_panels": True,
        "shared_limits": camera["limits"],
        "axis_labels_checked": True,
    }
    plt.close(fig)
    with Image.open(out / f"{stem}.png") as image:
        record.update({"pixels": list(image.size), "dpi": list(image.info["dpi"])})
        if abs(image.width / image.info["dpi"][0] * 25.4 - WIDTH_MM) > 0.2:
            raise ValueError("Exported physical width differs from 154 mm")
    return record


def write_report(out, folder, metadata, data, camera, records):
    steps = metadata["snapshot_steps"]
    rows = []
    for name, k in zip(NAMES, steps):
        path = data["ideal_targets_m"][k]
        rows.append(
            f"| {name} | {k} | {data['flow_times'][k]:.3f} | {100*data['clipped_fraction'][k]:.2f}% | {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.4f} |"
        )
    error = np.linalg.norm(data["actual_tcp_m"][-1] - data["ideal_targets_m"][-1, -1])
    content = f"""# Flow Matching 动作轨迹生成可视化：第一版

![三阶段动作轨迹](comparison.png)

本例使用 **{metadata['task']} / {metadata['group']}组 / 第{metadata['checkpoint_step']:,}步 / {metadata['weights'].upper()}权重**。
场景种子为{metadata['scene_seed']}，策略种子为{metadata['policy_seed']}，取闭环运行第{metadata['decision_step']}步、执行下一动作块之前的决策。
选择依据：{metadata['selection_note']}。本次实际计算设备为`{metadata['device']}`，PyTorch为`{metadata['torch']}`；图示是一次决策的定性案例。

三张图来自同一份两帧观测及一次真实预测中的初始噪声、中间状态和最终状态。推理期间仿真保持不动。
完整记录包含{len(data['flow_times'])}个采样状态、{len(data['velocity'])}次速度预测、每个状态的{metadata['policy']['horizon']}步完整动作。
主图采用原策略的执行切片`[{metadata['checks']['action_slice'][0]}:{metadata['checks']['action_slice'][1]}]`，突出实际执行的8步。

| 阶段 | 已完成更新数 | 推理时间t | 动作分量裁剪比例 | 理想轨迹长度/m |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

彩线和圆点是**理想平移目标轨迹**：先逆动作归一化，再按照环境动作范围裁剪、按控制器真实尺度转换为基座系平移增量，最后从当前TCP累积。
这相当于假设每一步都达到上一目标。机器人真实控制器以当前实际位姿为反馈，IK、动力学、接触与姿态会使真实TCP路径不同。
最终图的粉色虚线记录原动作块实际执行8步后的TCP路径，空心菱形标记实际终点，其与理想累计终点相差 **{error:.4f} m**；这不是策略目标误差。
姿态和夹爪维度保存在完整缓存中，主图显示平移部分。

细箭头表示**相邻推理状态在上述轨迹投影中的变化**，不是机械臂沿轨迹的执行方向，也不是整个三维工作空间的速度场。
初始图箭头为0→1，中间图为{steps[1]}→{steps[1]+1}，最终图为{steps[-1]-1}→{steps[-1]}；没有额外计算t=1的速度场。
模型实际的动作序列空间速度保存在`trace.npz/velocity`，图中t表示推理时间，色条表示未来控制步序号。
三图共用场景、视角、颜色范围及坐标范围，节点直接来自保存的采样结果。
默认显示统一的局部视野，范围由全部11个阶段的理想目标与实际TCP路径的并集确定，并留出背景边距；完整场景点仍保存在缓存中。可用`--full-scene`绘制完整背景。

已核对：启用采集与原始预测的完整动作、8步动作块最大绝对差分别为
**{metadata['checks']['parity_max_abs']['action_pred']:.3g} / {metadata['checks']['parity_max_abs']['action']:.3g}**，随机状态推进一致，观测与仿真状态保持一致，最终实际执行动作与缓存逐项相等。
校验另运行了一次原始预测，该调用只用于一致性检查；一次真实采样本身仍为{metadata['checks']['velocity_calls']}次网络推理。
导出检查覆盖白底、五号10.5 pt、154 mm宽、图例下置、色条右置、Z轴左置，以及轴名与刻度无重叠和无裁切。
当前字体为{STYLE['chinese_font']}及{STYLE['latin_font']}；{'使用学院指定字体。' if STYLE['exact_required_fonts'] else '沿用项目既有替代字体，指定字体名称要求仍待补齐。'}

- [初始噪声图](01_noise.png) · [PDF](01_noise.pdf)
- [中间态图](02_midpoint.png) · [PDF](02_midpoint.pdf)
- [最终动作图](03_final.png) · [PDF](03_final.pdf)
- [三联图PDF](comparison.pdf)

原始数据目录：`{folder.resolve()}`。其中`trace.npz`保存全部采样状态、速度、原始/裁剪动作、实际TCP轨迹和原始策略输入；`decision_state.npz`保存决策时仿真状态；`manifest.json`保存checkpoint指纹、控制器参数、种子和数值核验。
本图展示单次动作生成，不作为多场景成功率、跨任务泛化或轨迹平滑性的统计证据。
"""
    (out / "report.md").write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dpi", type=int, default=DPI)
    parser.add_argument(
        "--full-scene",
        action="store_true",
        help="Include the full cached scene in the shared display limits",
    )
    args = parser.parse_args()
    metadata, data = load_trace(args.input_dir)
    out = (
        fresh_directory(args.output_dir)
        if args.output_dir
        else args.input_dir.resolve()
    )
    if (out / "comparison.png").exists():
        raise FileExistsError("Use a new output-dir to preserve an existing export")
    before = sha256(args.input_dir / "trace.npz")
    parts = [data["ideal_targets_m"].reshape(-1, 3), data["actual_tcp_m"]]
    if args.full_scene:
        parts.append(data["scene_xyz"])
    points = np.concatenate(parts, axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum((high - low) * 0.12, 0.03)
    padding[2] = max(padding[2], 0.04)
    camera = {
        "limits": np.stack((low - padding, high + padding), axis=1).tolist(),
        "elev": 25,
        "azim": -135,
        "scope": "full_scene" if args.full_scene else "all_sampling_trajectories_union",
    }
    steps = metadata["snapshot_steps"]
    records = [
        export_figure(out, stem, [stage], [i], metadata, data, camera, args.dpi)
        for i, (stem, stage) in enumerate(zip(FILES, steps))
    ]
    records.append(
        export_figure(
            out, "comparison", steps, [0, 1, 2], metadata, data, camera, args.dpi
        )
    )
    if sha256(args.input_dir / "trace.npz") != before:
        raise AssertionError("Plotting changed numerical data")
    write_json(
        out / "plot_checks.json",
        {
            "complete": True,
            "plot_style": STYLE,
            "trace_sha256": before,
            "plot_source_sha256": sha256(Path(__file__)),
            "numerical_data_unchanged": True,
            "display_camera": camera,
            "figures": records,
        },
    )
    write_report(out, args.input_dir, metadata, data, camera, records)
    print(f"Saved three stages and comparison to {out}")


if __name__ == "__main__":
    main()
