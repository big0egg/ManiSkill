"""Build a resumable four-module paper package from real data and policies."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from shared.common import (
    ROOT,
    CloudFrame,
    display_camera,
    render_four,
    write_csv,
    write_json,
)

MODULES = {
    "01_observation": ("观测构建", ["01_raw", "02_fps", "03_overlay", "04_vectors"]),
    "02_projection": (
        "视角对照",
        [
            "01_camera_points",
            "02_scene_points",
            "03_camera_vectors",
            "04_scene_vectors",
        ],
    ),
    "03_tsne": (
        "B/D特征分布",
        [
            "01_B_source",
            "02_B_stage",
            "03_B_outcome",
            "04_D_source",
            "05_D_stage",
            "06_D_outcome",
        ],
    ),
    "04_action_flow": ("RGB动作生成", ["01_noise", "02_midpoint", "03_final"]),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def completed(path):
    return (path / "manifest.json").exists() and read_json(path / "manifest.json").get(
        "complete", False
    )


def reuse_numeric_cache(source, out, config):
    source = Path(source).resolve()
    previous = read_json(source / "config.json")
    for key in ("tasks", "expert_episode", "checkpoint", "train_seed", "tsne"):
        if previous[key] != config[key]:
            raise ValueError(f"Cannot reuse cache with changed {key}")
    records = []
    for family in ("observations", "tsne", "action_flow"):
        for task in config["tasks"]:
            relative = Path("cache") / family / task["slug"]
            original, destination = source / relative, out / relative
            if not destination.exists():
                shutil.copytree(original, destination)
            for file in original.rglob("*"):
                if file.suffix not in (".npz", ".h5", ".csv"):
                    continue
                name = file.relative_to(source)
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
                    raise AssertionError(f"Reused numerical cache differs: {name}")
                records.append({"file": str(name), "sha256": digest})
    write_json(
        out / "cache_reuse.json",
        {"source": str(source), "identical": True, "files": records},
    )


def build_task(task, config, out, device):
    from observation.pointcloud import load_expert_frame
    from projection.plot import render_views
    from shared.selection import expert_keyframe, policy_keyframe
    from tsne.comparison import render_comparison
    from action_flow.collect import collect
    from action_flow.rgb import render_rgb
    import h5py
    import numpy as np

    slug = task["slug"]
    base = ROOT / ".runtime/flow_dp3" / f"{slug}-ablation-001"
    dataset = ROOT / task.get("data", str(base / "demos.h5"))
    training = ROOT / task.get("training_root", str(base / "runs"))
    task_out = out / "tasks" / slug
    obs_cache = out / "cache/observations" / slug
    tsne_cache = out / "cache/tsne" / slug
    flow_cache = out / "cache/action_flow" / slug
    obs_cache.mkdir(parents=True, exist_ok=True)
    task_out.mkdir(parents=True, exist_ok=True)
    print(f"[{slug}] observation replay and projection", flush=True)
    if not (obs_cache / "frame.npz").exists():
        selection = expert_keyframe(dataset, config["expert_episode"])
        frame = load_expert_frame(dataset, selection["episode"], selection["frame"])
        frame.save(obs_cache / "frame.npz")
        write_json(obs_cache / "selection.json", selection)
    frame = CloudFrame.load(obs_cache / "frame.npz")
    if frame.contract["env_id"] != task["env_id"]:
        raise ValueError("Observation task differs from configuration")
    camera = display_camera(frame)
    projection = task_out / "02_projection"
    if not completed(projection):
        if config.get("projection", {}).get("mode") == "multiview":
            from projection.multiview import render_multiview

            render_multiview(
                frame,
                projection,
                out / "cache/projection" / slug,
                ROOT / config["projection"]["camera_plan"],
                config["vectors"],
            )
        else:
            render_views(frame, projection, camera, config["vectors"])
    projection_record = read_json(projection / "manifest.json")
    observation = task_out / "01_observation"
    if not completed(observation):
        observation.mkdir(parents=True, exist_ok=True)
        record = render_four(
            frame,
            observation,
            camera,
            config["vectors"],
            scale=projection_record["distance_limits"],
            html=False,
        )
        write_json(observation / "manifest.json", {**record, "complete": True})

    print(f"[{slug}] paired B/D feature views", flush=True)
    if not completed(tsne_cache):
        if tsne_cache.exists() and any(tsne_cache.iterdir()):
            raise RuntimeError(
                f"Incomplete feature cache; inspect its log before restarting: {tsne_cache}"
            )
        options = config["tsne"]
        command = [
            "bash",
            str(ROOT / "visual/run.sh"),
            "tsne-collect",
            "--training-root",
            str(training),
            "--task",
            task["env_id"],
            "--groups",
            *options["groups"],
            "--checkpoint",
            config["checkpoint"],
            "--train-seed",
            str(config["train_seed"]),
            "--expert-episodes",
            str(options["expert_episodes"]),
            "--episodes",
            str(options["episodes"]),
            "--eval-seed",
            str(options["eval_seed"]),
            "--policy-seed",
            str(options["policy_seed"]),
            "--random-seed",
            str(options["random_seed"]),
            "--batch-size",
            str(options["batch_size"]),
            "--device",
            device,
            "--output-dir",
            str(tsne_cache),
        ]
        with (out / "logs" / f"{slug}-tsne.log").open("w") as log:
            subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True
            )
    tsne_out = task_out / "03_tsne"
    if not completed(tsne_out):
        options = config["tsne"]
        render_comparison(
            tsne_cache,
            tsne_out,
            options["perplexity"],
            options["random_seed"],
            options["neighbors"],
        )

    print(f"[{slug}] real sampling trace and calibrated RGB", flush=True)
    if not completed(flow_cache):
        selection = policy_keyframe(tsne_cache / "D")
        collect(
            SimpleNamespace(
                checkpoint=training
                / "D"
                / f"seed_{config['train_seed']}"
                / f"{config['checkpoint']}.pt",
                device=device,
                raw_weights=False,
                scene_seed=selection["scene_seed"],
                policy_seed=selection["policy_seed"],
                decision_step=selection["decision_step"],
                selection_note=json.dumps(selection, ensure_ascii=False),
                output_dir=flow_cache,
            )
        )
        write_json(flow_cache / "selection.json", selection)
    with np.load(flow_cache / "trace.npz", allow_pickle=False) as trace:
        prefix = trace["prefix_actions"]
    with h5py.File(tsne_cache / "D/predicted_actions.h5", "r") as actions:
        expected = actions["episode_00000/executed_actions"][: len(prefix)]
    np.testing.assert_allclose(prefix, expected, rtol=0, atol=1e-6)
    flow_out = task_out / "04_action_flow"
    if not completed(flow_out):
        render_rgb(flow_cache, flow_out, config["rgb_resolution"])
    write_json(
        task_out / "manifest.json",
        {
            "complete": True,
            "task": task["env_id"],
            "slug": slug,
            "expert_selection": read_json(obs_cache / "selection.json"),
            "policy_selection": read_json(flow_cache / "selection.json"),
            "policy_prefix_matches_tsne_rollout": True,
            "modules": {
                key: read_json(task_out / key / "manifest.json") for key in MODULES
            },
        },
    )


def index_package(config, out):
    from shared.style import STYLE

    index, task_records = [], []
    main_set = {tuple(pair) for pair in config["main_figures"]}
    for task in config["tasks"]:
        slug = task["slug"]
        path = out / "tasks" / slug
        if not completed(path):
            continue
        task_records.append(read_json(path / "manifest.json"))
        for module, (label, stems) in MODULES.items():
            relative = Path("tasks") / slug / module
            metadata = read_json(path / module / "manifest.json")
            exports = (
                metadata["exports"]
                if module == "02_projection" and "views" in metadata
                else [
                    {
                        "file": stem,
                        "role": "composite" if stem == "comparison" else "panel",
                        "panels": len(stems) if stem == "comparison" else 1,
                        "camera": "",
                    }
                    for stem in stems + ["comparison"]
                ]
            )
            for export in exports:
                stem = export["file"]
                view = export.get("camera", "")
                placement = (
                    "paper_main"
                    if (slug, module) in main_set and view in ("", "C0")
                    else "appendix"
                )
                copy_stem = f"{slug}-{module}" + (f"-{view}" if view else "")
                if export["role"] == "layout":
                    copy_stem = f"{slug}-{module}-camera_positions"
                index.append(
                    {
                        "task": task["env_id"],
                        "slug": slug,
                        "module": module,
                        "label": label,
                        "role": export["role"],
                        "panels": export["panels"],
                        "camera": view,
                        "png": str(relative / f"{stem}.png"),
                        "pdf": str(relative / f"{stem}.pdf"),
                        "placement": placement,
                        "copy_stem": copy_stem,
                    }
                )
                if export["role"] in ("composite", "layout"):
                    (out / placement).mkdir(exist_ok=True)
                    for ext in ("png", "pdf"):
                        shutil.copy2(
                            out / relative / f"{stem}.{ext}",
                            out / placement / f"{copy_stem}.{ext}",
                        )
    write_csv(out / "figure_index.csv", index)
    manifest = {
        "schema_version": config["schema_version"],
        "complete": len(task_records) == len(config["tasks"]),
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "tasks": task_records,
        "figure_groups": sum(r["role"] == "composite" for r in index),
        "independent_panels": sum(r["role"] == "panel" for r in index),
        "camera_layout_figures": sum(r["role"] == "layout" for r in index),
        "formats": ["png", "pdf"],
        "plot_style": STYLE,
        "config": config,
        "selection_rule": "fixed expert episode 0 and fixed policy evaluation seed 10000; interaction-based keyframes",
    }
    write_json(out / "manifest.json", manifest)
    write_report(out, manifest, index)
    captions = [
        "# 论文总图题建议",
        "",
        "图号按论文章节另行填写，图题放在整幅组合图下方；不要缩放图片来调整字号。",
        "",
        "| 任务 | 模块 | 中文图题建议 |",
        "| --- | --- | --- |",
    ]
    subjects = {
        "01_observation": "点云观测构建与末端距离矢量表示",
        "02_projection": "采集视角与统一三维视角的点云及矢量对照",
        "03_tsne": "B组与D组编码器的专家及闭环观测特征分布",
        "04_action_flow": "Flow Matching动作生成在RGB观测中的三个推理阶段",
    }
    for task in manifest["tasks"]:
        for module, subject in subjects.items():
            captions.append(
                f"| {task['task']} | {MODULES[module][0]} | {task['task']}任务的{subject} |"
            )
    (out / "figure_captions.md").write_text("\n".join(captions) + "\n")
    return manifest


def write_report(out, manifest, index):
    style = manifest["plot_style"]
    config = manifest["config"]
    multi = config.get("projection", {}).get("mode") == "multiview"
    main_count = sum(
        row["role"] == "composite" and row["placement"] == "paper_main" for row in index
    )
    appendix_count = sum(
        row["role"] == "composite" and row["placement"] == "appendix" for row in index
    )
    lines = [
        "# ManiSkill3 论文插图 " + config.get("figure_version", "v1"),
        "",
        f"生成日期：{datetime.now():%Y-%m-%d}。四任务每个任务4类图，共{manifest['figure_groups']}组组合图、{manifest['independent_panels']}幅独立子图，另有{manifest.get('camera_layout_figures',0)}张机位布置图，均提供PNG和PDF。",
        "",
        "[完整清单](figure_index.csv) · [配置](config.json) · [来源与核验](manifest.json) · [检查结果](checks.json) · [图题建议](figure_captions.md)",
        "",
        "## 图片入口",
        "",
        (
            "| 任务 | 观测构建：4幅 | 视角对照：C0示例 | B/D t-SNE：6幅 | RGB动作生成：3幅 |"
            if multi
            else "| 任务 | 观测构建：4幅 | 视角对照：4幅 | B/D t-SNE：6幅 | RGB动作生成：3幅 |"
        ),
        "| --- | --- | --- | --- | --- |",
    ]
    for record in manifest["tasks"]:
        slug = record["slug"]
        links = [
            f"[PNG](tasks/{slug}/{key}/{'C0/' if multi and key=='02_projection' else ''}comparison.png) / [PDF](tasks/{slug}/{key}/{'C0/' if multi and key=='02_projection' else ''}comparison.pdf)"
            for key in MODULES
        ]
        lines.append("| " + " | ".join([record["task"], *links]) + " |")
    if multi:
        lines += [
            "",
            "## 七机位完整入口",
            "",
            "上表视角对照入口为C0。以下列出全部七机位；每个机位各有四幅独立图及一套四联图。",
            "",
            "| 任务 | C0 | C1 | C2 | C3 | C4 | C5 | Corner | 布置图 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for record in manifest["tasks"]:
            slug = record["slug"]
            links = [
                f"[PNG](tasks/{slug}/02_projection/{view}/comparison.png)/[PDF](tasks/{slug}/02_projection/{view}/comparison.pdf)"
                for view in config["projection"]["views"]
            ]
            links.append(
                f"[PNG](tasks/{slug}/02_projection/camera_positions.png)/[PDF](tasks/{slug}/02_projection/camera_positions.pdf)"
            )
            lines.append("| " + " | ".join([record["task"], *links]) + " |")
        lines += [
            "",
            "七机位沿用原覆盖实验的位姿：C1/C2为世界Z−/+0.10 m，C3/C4为世界X−/+0.10 m，C5为世界Y+0.10 m，五个平移机位保持C0朝向，Corner沿用各任务角落位姿及朝向。相机分辨率、FOV、crop、FPS512和距离定义保持生产配置。每个机位重新渲染并独立采样；统一三维视角只用于展示。",
            "",
            "同一专家帧通过原始初态与动作重放到达，之后冻结物理状态拍摄七次。每机位检查状态指纹、TCP和相机实际位置；C0与v1的XYZ、距离、RGB、像素索引和标定逐项核对。七机位及观测构建共用距离色标和三维展示范围。完整状态与标定在cache/projection中保留。",
            "",
            "v1的专家帧、t-SNE特征及二维坐标、动作采样轨迹复用后核对SHA-256；本版所有论文图片使用宋体与Times New Roman重新导出。",
        ]
    lines += [
        "",
        f"正文候选{main_count}组在 [paper_main](paper_main/)，其余{appendix_count}组组合图及{manifest.get('camera_layout_figures',0)}张机位布置图在 [appendix](appendix/)。这些文件是原图的直接副本，未缩放。每个任务目录另有全部独立子图。",
        "",
        "## 数据、模型与选帧",
        "",
        (
            "观测构建和C0视角对照使用正式专家数据中的同一帧、相同512点和32条稀疏矢量；其他机位在同一物理状态下独立成像和采样，展示范围与色标统一。专家固定选episode 0；抓取任务取首次抓住前一帧，PullCube取物体首次平移至少1 cm前一帧。没有触发时取整条轨迹中TCP距物体最近的观测并在元数据注明。"
            if multi
            else "观测构建和视角对照使用正式专家数据中的同一帧、相同512点、相同32条矢量和色标；选帧规则记录于各任务manifest。"
        ),
        "",
        "动作生成使用D组、EMA、best_success检查点。固定取t-SNE评测的第一局seed=10000，以同一规则定位交互，再向前对齐8步动作块边界。整段前缀动作核对该局原始策略输出，三图来自同一次10步推理。所有帧号和环境步从0开始。",
        "",
        "| 任务 | 专家帧 / 事件帧 | D策略决策步 | B/D检查点步数 | B/D专家与闭环特征数 | B/D绘图点数 | B/D末局成功局数 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in manifest["tasks"]:
        slug = record["slug"]
        runs = {g: read_json(out / "cache/tsne" / slug / g / "run.json") for g in "BD"}
        sample_text = " / ".join(
            f"{runs[g]['expert_samples']}+{runs[g]['rollout_samples']}" for g in "BD"
        )
        successes = " / ".join(
            f"{sum(e['success_end'] for e in runs[g]['episodes'])}/{len(runs[g]['episodes'])}"
            for g in "BD"
        )
        selection = record["expert_selection"]
        counts = record["modules"]["03_tsne"]["exports"][-1]["counts"]
        plotted = f"{sum(counts[0].values())} / {sum(counts[3].values())}"
        lines.append(
            f"| {record['task']} | {selection['frame']} / {selection['event_frame']} | {record['policy_selection']['decision_step']} | {runs['B']['checkpoint_step']} / {runs['D']['checkpoint_step']} | {sample_text} | {plotted} | {successes} |"
        )
    lines += [
        "",
        "相同的是best_success选择规则，各任务各组的实际检查点步数见上表。模型与数据SHA-256、固定YCB物体、采集合同及原始闭环结果在cache下的run.json/manifest.json中保留。",
        "",
        "## 四类图的含义",
        "",
        "1. 观测构建：原始点云、FPS512、512点叠加32条矢量、完整512条矢量，四图共用基座坐标系和三维展示范围。",
        "2. 视角对照：每机位均有采集视角点云、统一三维点云、采集视角矢量、统一三维矢量。采集视角使用该相机真实标定投影；三维展示方位角仅影响展示。",
        "3. t-SNE：B/D为两行，来源、环境步早中晚、末局成败为三列。同组的三个视图共用坐标。两组使用相同10条训练专家轨迹、3个评测初态（10000–10002），随机种子0、perplexity=30、k=5。按相同环境步对专家与闭环样本等量抽样，再分别拟合各编码器。样本数0的类别在图例保留(0)。完整64维特征保存在cache/tsne/<任务>/B或D/features.npz，二维坐标与同阶段专家近邻统计在同任务的embedding_p30目录。B/D独立嵌入，不能跨图比较二维距离；不同模型原始特征尺度也可能不同，近邻距离用于各模型内部诊断。三局用于本版可视化，不代替正式成功率评测。",
        "4. 动作生成：同一RGB背景，目标点按动作步着色、当前末端用星形表示。没有点间连线、推理更新箭头或实际轨迹。目标点是动作反归一化、按原策略裁剪及控制器尺度累计后的理想平移目标；不等同于实际TCP轨迹，也不是完整高维速度场。",
        "",
        "RGB三图显示归一化推理进度t=0、0.5、1，对应第0/5/10次采样状态；当前模型真实求解时间约0.010/0.505/1.000，定义t=(求解时间−fm_eps)/(1−fm_eps)。实际数组、16步完整动作、执行切片和速度都保存在trace.npz，未改变采样器。RGB辅助渲染使用原相机的位姿/FOV与1024分辨率，物理状态保持一致；原始256观测及逐项标定核验随图保存。落在相机外的目标点不伪造位置，数量写入模块manifest。",
        "",
        "## 排版与重绘",
        "",
        f"图幅按最终组合图宽{style['max_width_mm']:g} mm导出，图内字为{style['font_size_pt']:g} pt，PNG 300 dpi，PDF保留矢量文字与标记。白底，距离色条在右侧，三维Z轴在左侧，图例在图下方，分图题下置，单位按‘名称/单位’。不要在论文中任意缩小已导出的整图，否则字体物理尺寸会随之改变；应先确定最终宽度，再用统一入口的--width-mm重新排版导出。独立子图若自行拼版也应按最终宽度重绘。",
        "",
        f"当前实际中文字体：{style['chinese_font']}；英文数字：{style['latin_font']}。"
        + (
            "已启用两种指定字体；本地文件、下载来源与SHA-256见[字体记录](../../fonts/manifest.json)。核验PDF实际嵌入字体。"
            if style["exact_required_fonts"]
            else "本版为替代字体预览，严格字体要求需补齐指定字体后重绘。"
        ),
        "",
        "```bash",
        f"bash visual/run.sh paper --config visual/configs/paper_{config.get('figure_version','v1')}.json \\",
        f"  --output-dir {out.relative_to(ROOT)} --device cpu --resume",
        "bash visual/run.sh check --input-dir " + str(out.relative_to(ROOT)),
        "```",
        "",
        "数值缓存可复用。更改排版时应输出到新版本目录，或显式重新渲染相应模块；--resume保留已经完成的图片，不会主动替换它们。跨仿真复现要求见 [paint.md](../../paint.md)。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "visual/configs/paper_v2.json"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks", nargs="+")
    args = parser.parse_args()
    config = read_json(args.config)
    os.environ.setdefault("VISUAL_WIDTH_MM", str(config["width_mm"]))
    os.environ.setdefault("VISUAL_FONT_SIZE_PT", str(config["font_size_pt"]))
    from shared.style import WIDTH_MM, FONT_SIZE, STYLE

    config["width_mm"] = WIDTH_MM
    config["font_size_pt"] = FONT_SIZE
    if config.get("require_exact_fonts") and not STYLE["exact_required_fonts"]:
        raise RuntimeError(
            "This package requires SimSun and Times New Roman in visual/fonts"
        )
    if args.tasks and set(args.tasks) - {t["slug"] for t in config["tasks"]}:
        parser.error("Unknown task slug")
    out = (
        args.output_dir
        or ROOT
        / "visual/outputs"
        / f"{datetime.now():%Y-%m-%d}{config.get('figure_version','v1')}"
    ).resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        parser.error("Output exists: use a new version directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    if (out / "config.json").exists() and read_json(out / "config.json") != config:
        raise ValueError("Cannot resume with a different experiment configuration")
    write_json(out / "config.json", config)
    if config.get("reuse_from"):
        reuse_numeric_cache(ROOT / config["reuse_from"], out, config)
    for task in config["tasks"]:
        if args.tasks and task["slug"] not in args.tasks:
            continue
        build_task(task, config, out, args.device)
        index_package(config, out)
    manifest = index_package(config, out)
    if manifest["complete"]:
        from paper.check import check_package

        check_package(out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
