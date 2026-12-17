"""Re-export an existing preview using cached frames and t-SNE coordinates."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from shared.common import CloudFrame, left_z_camera, render_four, write_json
from projection.coverage import (
    camera_layout,
    metrics_rows,
    paired_views,
    sa_figure,
    trace_sa,
)

# isort: split
import numpy as np
from PIL import Image
from shared.style import DPI, STYLE, WIDTH_MM
from tsne.plot import STAGES, TSNE_STYLE, save_figure


def data_hashes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file() and path.suffix in (".npz", ".h5", ".csv", ".ply")
    }


def restyle_cloud(folder, stage, camera, scale, dpi):
    stage.mkdir(parents=True)
    old = json.loads((folder / "manifest.json").read_text())
    frame = CloudFrame.load(folder / "frame.npz")
    result = render_four(
        frame,
        stage,
        camera,
        len(old["vector_indices"]),
        scale,
        dpi,
        any(folder.glob("*.html")),
    )
    write_json(stage / "manifest.json", {**old, **result})
    return frame


def restyle_tsne(folder, stage):
    if not folder.is_dir():
        return
    stage.mkdir(parents=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    with (folder / "embedding.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for record in manifest["groups"]:
        group = record["group"]
        run = json.loads((folder.parent / group / "run.json").read_text())
        figure_layouts = []
        for perplexity in manifest["perplexity"]:
            subset = [
                row
                for row in rows
                if row["group"] == group and float(row["perplexity"]) == perplexity
            ]
            if len(subset) != record["balanced_samples"]:
                raise ValueError("Cached t-SNE sample count differs from manifest")
            coords = np.array(
                [[float(r["tsne_x"]), float(r["tsne_y"])] for r in subset]
            )
            figure_layouts.append(
                save_figure(
                    stage,
                    coords,
                    run,
                    np.array([r["source"] for r in subset]),
                    np.array([STAGES.index(r["stage"]) for r in subset]),
                    np.array([r["success"] for r in subset]),
                    perplexity,
                )
            )
        records.append({**record, "figure_layouts": figure_layouts})
    write_json(
        stage / "manifest.json",
        {**manifest, "groups": records, "plot_style": {**TSNE_STYLE, "dpi": DPI}},
    )


def check_images(stage, dpi):
    checked = []
    for path in sorted(stage.rglob("*.png")):
        with Image.open(path) as source:
            actual_dpi = source.info["dpi"]
            if any(abs(d - dpi) > 0.05 for d in actual_dpi):
                raise ValueError(f"Incorrect DPI: {path}")
            width_mm = source.width / actual_dpi[0] * 25.4
            if abs(width_mm - WIDTH_MM) > 0.2:
                raise ValueError(f"Incorrect print width: {path}")
            rgb = source.convert("RGB")
            if any(
                rgb.getpixel(p) != (255, 255, 255)
                for p in (
                    (0, 0),
                    (rgb.width - 1, 0),
                    (0, rgb.height - 1),
                    (rgb.width - 1, rgb.height - 1),
                )
            ):
                raise ValueError(f"Non-white image border: {path}")
            checked.append(
                dict(
                    file=str(path.relative_to(stage)),
                    width_mm=width_mm,
                    dpi=actual_dpi[0],
                )
            )
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    before = data_hashes(root)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = root.parent / ".backups" / f"{root.name}-before-format15-{stamp}"
    with tempfile.TemporaryDirectory(prefix="maniskill-format15-") as folder:
        stage = Path(folder)
        single = json.loads((root / "pointcloud/manifest.json").read_text())
        restyle_cloud(
            root / "pointcloud",
            stage / "pointcloud",
            left_z_camera(single["display_camera"]),
            single["distance_limits"],
            DPI,
        )
        print("pointcloud rendered from cache", flush=True)
        coverage = json.loads((root / "coverage/manifest.json").read_text())
        camera, scale = (
            left_z_camera(coverage["display_camera"]),
            coverage["distance_limits"],
        )
        frames, manifests = {}, {}
        for name in coverage["cameras"]:
            destination = stage / "coverage" / name
            cloud = restyle_cloud(
                root / "coverage" / name, destination, camera, scale, DPI
            )
            error = paired_views(cloud, camera, destination, 32, scale, DPI)
            old = coverage["cameras"][name]
            if abs(error - old["projection_max_error_px"]) > 1e-9:
                raise ValueError("Projection changed during style export")
            frames[name] = cloud
            manifests[name] = json.loads((destination / "manifest.json").read_text())
            print(f"coverage {name} rendered from cache", flush=True)
        source = frames["C0"].metadata
        settings = metrics_rows(
            Path(source["experiment"]),
            coverage["task"],
            coverage["episode"],
            coverage["frame"],
        )["C0"]
        trace, counts = trace_sa(frames["C0"], settings)
        if counts != coverage["sa_counts"]:
            raise ValueError("SA counts changed during style export")
        with np.load(root / "coverage/sa_indices_C0.npz") as original:
            for name, value in trace.items():
                np.testing.assert_array_equal(value, original[name])
        sa_figure(frames["C0"], trace, counts, camera, stage / "coverage", DPI)
        camera_layout(frames, stage / "coverage", DPI)
        write_json(
            stage / "coverage/manifest.json",
            {
                **coverage,
                "display_camera": camera,
                "cameras": manifests,
                "plot_style": {**STYLE, "dpi": DPI},
            },
        )
        for name in ("tsne", "four-group-check"):
            restyle_tsne(root / name / "figures", stage / name / "figures")
        print("t-SNE rendered from saved embedding.csv without refitting", flush=True)
        images = check_images(stage, DPI)
        backup.parent.mkdir(exist_ok=True)
        shutil.copytree(root, backup)
        for path in stage.rglob("*"):
            if path.is_file() and path.suffix in (
                ".png",
                ".pdf",
                ".svg",
                ".html",
                ".js",
                ".json",
            ):
                destination = root / path.relative_to(stage)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    after = data_hashes(root)
    if after != before:
        raise ValueError(
            "Cached numerical data changed; restore from the recorded backup"
        )
    write_json(
        root / "format15_checks.json",
        dict(
            plot_style={**STYLE, "dpi": DPI},
            backup=str(backup),
            numerical_data_unchanged=True,
            protected_data_files=before,
            png_files=images,
        ),
    )
    (root / "figure_captions.md").write_text(
        "# 论文图题建议\n\n"
        "图编号由论文实际章节和插图顺序确定, 下列章号和序号是待替换字段。总图题在论文中居中置于图下, 不烧录到图片。\n\n"
        "| 文件 | 中文图题建议 |\n| --- | --- |\n"
        "| pointcloud/comparison.png | 图 章号-序号  拾取方块任务的点云与末端距离矢量 |\n"
        "| tsne/figures/D_p30.png | 图 章号-序号  专家示范与闭环推理的点云编码特征分布 |\n"
        "| coverage/camera_positions.png | 图 章号-序号  同状态点云覆盖实验的相机布置 |\n"
        "| coverage/相机名/comparison.png | 图 章号-序号  指定相机下的点云与末端距离矢量 |\n"
        "| coverage/相机名/paired_views.png | 图 章号-序号  采集视角与统一三维视角的点云对照 |\n"
        "| coverage/sa_coverage_C0.png | 图 章号-序号  两级集合抽象对关键部位点的覆盖 |\n\n"
        "中文图题使用宋体五号, 英文与数字使用 Times New Roman 五号, 图编号后空两个半角空格, 最小行距18磅。"
        "硕士论文只写中文总图题, 博士论文另加英文总图题并置于中文下方。图注放在总图题之上。"
        "正文先引用插图, 图片与图题设置为同页, 按第15项设置段前段后间距。\n"
    )
    print(f"Updated {len(images)} PNG files in {root}", flush=True)
    print(f"Backup: {backup}", flush=True)


if __name__ == "__main__":
    main()
