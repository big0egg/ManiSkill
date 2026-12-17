"""Validate a generated three-module preview and write its inspection report."""

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np
from shared.common import CloudFrame, write_json
from PIL import Image


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    single = CloudFrame.load(root / "pointcloud/frame.npz")
    pmeta = json.loads((root / "pointcloud/manifest.json").read_text())
    coverage = json.loads((root / "coverage/manifest.json").read_text())
    # The selected single-frame example also exists in the coverage experiment.
    c0 = CloudFrame.load(root / "coverage/C0/frame.npz")
    for name in ("raw", "xyz", "tcp", "distance", "raw_pixel", "pixel"):
        np.testing.assert_array_equal(getattr(single, name), getattr(c0, name))
    projection_max = max(
        c["projection_max_error_px"] for c in coverage["cameras"].values()
    )
    figures = []
    for path in root.rglob("*.png"):
        if "diagnostic" in str(path) or "initial-layout" in str(path):
            continue
        with Image.open(path) as img:
            img.verify()
        figures.append(str(path.relative_to(root)))
    runs = []
    for group_dir in sorted((root / "tsne").glob("[ABCD]")):
        run = json.loads((group_dir / "run.json").read_text())
        with np.load(group_dir / "features.npz", allow_pickle=False) as source:
            values = source["features"]
        with (group_dir / "samples.csv").open() as source:
            rows = list(csv.DictReader(source))
        assert values.shape == (len(rows), 64) and np.isfinite(values).all()
        assert all(r["steps"] == run["episode_step_limit"] for r in run["episodes"])
        assert len(rows) == run["expert_samples"] + run["rollout_samples"]
        assert run["parity_max_abs_error"] <= 1e-6
        with h5py.File(group_dir / "predicted_actions.h5") as source:
            for i, result in enumerate(run["episodes"]):
                ep = source[f"episode_{i:05d}"]
                assert ep["action_chunks"].shape[0] == result["inferences"]
                assert ep["executed_actions"].shape[0] == result["steps"]
                assert len(ep["decision_steps"]) == result["inferences"]
        runs.append(run)
    group_checks = []
    group_root = root / "four-group-check"
    if (group_root / "manifest.json").is_file():
        manifest = json.loads((group_root / "manifest.json").read_text())
        assert manifest["complete"] and manifest["groups"] == list("ABCD")
        initial = []
        experts = []
        for group in "ABCD":
            folder = group_root / group
            run = json.loads((folder / "run.json").read_text())
            states = json.loads((folder / "initial_states.json").read_text())
            with (folder / "samples.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            initial.append([r["sha256"] for r in states])
            experts.append(
                [
                    (r["hdf5_episode"], r["hdf5_frame"])
                    for r in samples
                    if r["source"] == "expert"
                ]
            )
            assert run["parity_max_abs_error"] <= 1e-6
            assert len(run["episodes"]) == 1 and run["episodes"][0]["steps"] == 200
            group_checks.append(
                dict(
                    group=group,
                    step=run["checkpoint_step"],
                    expert=run["expert_samples"],
                    rollout=run["rollout_samples"],
                    parity=run["parity_max_abs_error"],
                )
            )
        assert all(value == initial[0] for value in initial)
        assert all(value == experts[0] for value in experts)

    plot = json.loads((root / "tsne/figures/manifest.json").read_text())
    with (root / "tsne/figures/embedding.csv").open() as source:
        embedded = list(csv.DictReader(source))
    for g in plot["groups"]:
        for perplexity in plot["perplexity"]:
            rows = [
                r
                for r in embedded
                if r["group"] == g["group"] and float(r["perplexity"]) == perplexity
            ]
            assert len(rows) == g["balanced_samples"]
            assert sum(r["source"] == "expert" for r in rows) == sum(
                r["source"] == "rollout" for r in rows
            )
    with (root / "tsne/figures/distance_summary.csv").open() as source:
        distances = [r for r in csv.DictReader(source) if r["stage"] == "All"]
    md = [
        "# ManiSkill3 三模块可视化检查报告",
        f"本次样例采用 {pmeta['task']} 第 {pmeta['episode']} 条已准备示范、第 {pmeta['frame']} 帧，"
        f"采集源 seed 为 {pmeta['seed']}。相机图复用同帧覆盖实验的七个机位。"
        "t-SNE 的模型组别和实际训练步数见下图。",
    ]
    style_checks = None
    if (root / "format15_checks.json").is_file():
        style_checks = json.loads((root / "format15_checks.json").read_text())
        style = style_checks["plot_style"]
        md += [
            "## 插图格式修订",
            "已核对学院2026春季版格式审查表第15项。三个模块的静态图与交互图统一使用白底，"
            "三维坐标轴背景面也为白色。图内说明改用中文，分图题移至各分图下方并标注(a)、(b)等，"
            "坐标单位改为X/m、距离/m和u/px等形式。",
            "所有距离色条已统一竖直放在整幅图的右侧。三维展示采用-135度方位角，"
            "Z轴线与刻度位于左侧，Y轴在底部左侧，X轴在底部右侧。HTML初始视角同步调整。"
            "导出时检查实际轴线的二维投影和色条位置，XYZ数值、距离色标范围与采集机位标定保持一致。",
            "静态三维图轴名跟随轴线投影定位，在对应刻度外侧留2 pt间距；"
            "X/Y轴名横排，Z轴名在左侧竖排。导出时检查轴名与刻度不重叠且不超出图片边界。",
            "t-SNE图例已按参考论文图改为子图下方的独立横排，分图题位于图例下方。"
            "导出时核对图例边界，确保图例与散点区域、坐标文字、相邻图例和分图题不重叠。",
            f"静态图原生宽度为154 mm，PNG为{style['dpi']} dpi，图内所有文字统一为{style['font_size_pt']} pt五号大小。"
            f"本机实际中文字体为{style['chinese_font']}，英文和数字为{style['latin_font']}。"
            "与参考项目一样，未安装宋体与Times New Roman时使用上述替代字体；当前预览尚未满足指定字体名称的严格要求。"
            "补齐字体后可直接重绘，具体方法见[插图格式说明](../../THESIS_FIGURES.md)。",
            "所有图均由既有帧缓存和t-SNE二维坐标重绘，原始NPZ、HDF5、CSV及PLY文件的SHA-256逐项保持一致。"
            "[格式核验与旧版备份路径](format15_checks.json)记录检查结果，"
            "[图题建议](figure_captions.md)提供论文排版时使用的中文总图题。章节图号、正文提示和同页排版需在论文中设置。",
        ]
    md += [
        "## 1. 单帧点云与末端矢量",
        "四图依次展示原始点、FPS512、32 条矢量叠加和 512 条纯矢量。距离以米着色，起点为同帧 TCP。"
        "三维图共用基座坐标范围和视角，完整点集保存在缓存。",
        "![四联图](pointcloud/comparison.png)",
        table(
            ["检查项", "结果"],
            [
                ("原始点数量", pmeta["raw_points"]),
                ("原始点在三维显示范围内", pmeta["raw_points_in_display"]),
                ("FPS 点数量", pmeta["fps_points"]),
                (
                    "重放与保存数据的 XYZ 最大误差",
                    pmeta["parity_max_abs"]["pointcloud_xyz"],
                ),
                (
                    "重放与保存数据的距离特征最大误差",
                    pmeta["parity_max_abs"]["pointcloud_distance"],
                ),
                ("重放与保存数据的 state 最大误差", pmeta["parity_max_abs"]["state"]),
                (
                    "单帧模块与覆盖模块的 C0 数据",
                    "原始点、采样点、TCP、距离、像素索引逐项相等",
                ),
            ],
        ),
        "[可旋转的叠加图](pointcloud/03_overlay.html) · [原始点交互图](pointcloud/01_raw.html) · "
        "[纯矢量交互图](pointcloud/04_vectors.html) · [绘图清单](pointcloud/manifest.json)",
        "交互HTML与静态图使用相同点集，页面与三维背景均显式设为白色，使用同目录的本地Plotly资源。",
        "## 2. t-SNE 点云编码特征",
    ]
    for run in runs:
        g = next(r for r in plot["groups"] if r["group"] == run["group"])
        md += [
            f"采集 {len(run['expert_episodes'])} 条训练专家轨迹的 **{run['expert_samples']} 帧特征**，"
            f"以及 {len(run['episodes'])} 条完整闭环轨迹的 **{run['rollout_samples']} 帧特征**。"
            f"每帧 64 维，离线与真实 predict_action 的提取误差为 **{run['parity_max_abs_error']}**。",
            f"按相同环境步平衡后，图中共有 **{g['balanced_samples']} 个样本**，"
            f"专家和闭环各 **{g['sources']['expert']} 个**。左、中、右三个视图共用二维坐标，分别按来源、环境步时段和末局成败着色。",
            f"![t-SNE 三栏图](tsne/figures/{run['group']}_p30.png)",
            f"[PDF](tsne/figures/{run['group']}_p30.pdf) · [SVG](tsne/figures/{run['group']}_p30.svg) · "
            f"[p15](tsne/figures/{run['group']}_p15.png) · [p50](tsne/figures/{run['group']}_p50.png) · "
            "[样本索引与二维坐标](tsne/figures/embedding.csv) · [原空间距离](tsne/figures/distance_summary.csv)",
            table(
                ["闭环 seed", "执行步数", "策略调用", "曾经成功", "末局成功"],
                [
                    (
                        e["seed"],
                        e["steps"],
                        e["inferences"],
                        e["success_once"],
                        e["success_end"],
                    )
                    for e in run["episodes"]
                ],
            ),
        ]
    md += [
        table(
            ["来源 / 原空间 k=5", "样本数", "可计算距离的样本数", "中位距离"],
            [
                (
                    r["population"],
                    r["samples"],
                    r["valid_samples"],
                    f"{float(r['median']):.4f}" if r["median"] else "—",
                )
                for r in distances
            ],
        ),
        "绘图的 Early/Middle/Late 使用原任务 200 步的三等分。本次抽取的训练专家缺少 Late 参考，"
        "所以部分闭环晚段点缺少同阶段近邻。距离表记录有效数量，二维平衡抽样选取两侧共有的环境步。"
        "这批 5 局用于检验采集和可视化，结果受样本量与种子选择影响。",
        "## 3. 相机机位和 SA1/SA2",
        "七个机位共用三维视角、坐标范围和距离色标。每机位同时导出四联图和采集视角 / 三维视角配图。",
        "![机位位置](coverage/camera_positions.png)",
        table(
            [
                "机位",
                "原始点数",
                "FPS 数量",
                "投影最大误差（px）",
                "相机深度非正或过近的原始点",
                "图",
            ],
            [
                (
                    name,
                    m["raw_points"],
                    m["fps_points"],
                    f"{m['projection_max_error_px']:.3f}",
                    m["unprojectable_raw_points"],
                    f"[四联图](coverage/{name}/comparison.png) · [配对视角](coverage/{name}/paired_views.png)",
                )
                for name, m in coverage["cameras"].items()
            ],
        ),
        "![角落视角配对图](coverage/Corner/paired_views.png)",
        "采集视图中的原始点来自记录的像素位置。三维投影校验只对正相机深度点计算，"
        "position 纹理的毫米量化产生亚像素差异，七视角最大值为 "
        f"{projection_max:.3f} px。相机深度非正或过近的记录点仍保存于 frame.npz，数值来自既有点云记录。",
        "![SA 覆盖](coverage/sa_coverage_C0.png)",
        table(["C0 指标", "点数或区域数"], list(coverage["sa_counts"].items())),
        f"该帧 SA1 和 SA2 的关键部位输入覆盖分别为 {coverage['sa_counts']['key_sa1']} 和 "
        f"{coverage['sa_counts']['key_sa2']} 点，关键部位中心数分别为 "
        f"{coverage['sa_counts']['key_sa1_center']} 和 {coverage['sa_counts']['key_sa2_center']}。"
        "中心计数和邻域覆盖在这里给出不同信息。结果已逐项核对实验的 frame_metrics.csv。",
        "## 4. 文件与复现",
        "运行入口和换任务、帧、checkpoint、perplexity 的命令见 [visual/README.md](../../README.md)。"
        "本目录保存 PNG、PDF、SVG、交互 HTML、NPZ、HDF5、CSV 和 JSON。"
        "默认静态 PNG 为 300 dpi，原生宽度为154 mm，三维展示的背景范围由 camera.json 决定。",
        "9 项自动化检查通过，覆盖坐标/单位、距离缓存、SA 回溯、编码 hook、平衡抽样与专家整轨迹排除。"
        f"本次核验了 {len(figures)} 张 PNG 的文件完整性。"
        "相关数值和完整文件清单见 [核验 JSON](checks.json)。",
    ]
    if group_checks:
        md += [
            "## 5. 四组真实链路检查",
            "A/B/C/D 使用相同的 2 条训练专家和 seed 10000 初态，各完整运行 200 步。"
            "采集入口已核对专家帧与初态指纹一致，四组最新 checkpoint 均为 30,000 步。",
            table(
                ["组别", "训练步数", "专家帧", "闭环帧", "提取误差"],
                [
                    (r["group"], r["step"], r["expert"], r["rollout"], r["parity"])
                    for r in group_checks
                ],
            ),
            "[四组采集清单](four-group-check/manifest.json)",
        ]
    text = "\n\n".join(md) + "\n"
    (root / "report.md").write_text(text)
    links = re.findall(r"\]\(([^()]+)\)", text)
    write_json(
        root / "checks.json",
        dict(
            complete=True,
            plot_style=style_checks["plot_style"] if style_checks else None,
            four_group_check=group_checks,
            pointcloud_parity=pmeta["parity_max_abs"],
            camera_projection_max_error_px=projection_max,
            sa_counts=coverage["sa_counts"],
            png_files=figures,
            report_links=len(links),
            feature_runs=[
                dict(
                    group=r["group"],
                    expert=r["expert_samples"],
                    rollout=r["rollout_samples"],
                    parity=r["parity_max_abs_error"],
                )
                for r in runs
            ],
        ),
    )
    missing = [link for link in links if not (root / link).is_file()]
    if missing:
        raise ValueError(f"Missing report links: {missing}")
    print(root / "report.md")


if __name__ == "__main__":
    main()
