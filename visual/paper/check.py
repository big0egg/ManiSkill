"""Validate the complete paper package and its numerical provenance."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from shared.common import CloudFrame, write_json


def read_json(path):
    return json.loads(Path(path).read_text())


def check_package(out):
    out = Path(out).resolve()
    manifest = read_json(out / "manifest.json")
    config = manifest["config"]
    multi = config.get("projection", {}).get("mode") == "multiview"
    tasks_count = len(config["tasks"])
    view_count = len(config["projection"]["views"]) if multi else 1
    groups_count = tasks_count * (3 + view_count)
    panels_count = tasks_count * (13 + 4 * view_count)
    layouts_count = tasks_count if multi else 0
    assert manifest["complete"], "Package is incomplete"
    assert len(manifest["tasks"]) == tasks_count
    assert (
        manifest["figure_groups"] == groups_count
        and manifest["independent_panels"] == panels_count
    )
    assert manifest.get("camera_layout_figures", 0) == layouts_count
    with (out / "figure_index.csv").open() as stream:
        index = list(csv.DictReader(stream))
    assert len(index) == groups_count + panels_count + layouts_count
    if config.get("require_exact_fonts"):
        assert manifest["plot_style"]["exact_required_fonts"]
    records = []
    width = manifest["plot_style"]["max_width_mm"]
    for row in index:
        for ext in ("png", "pdf"):
            path = out / row[ext]
            assert path.is_file() and path.stat().st_size > 1000, path
        with Image.open(out / row["png"]) as image:
            dpi = image.info["dpi"]
            assert abs(dpi[0] - 300) < 0.1 and abs(dpi[1] - 300) < 0.1
            assert abs(image.width / dpi[0] * 25.4 - width) < 0.2
            assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
        pdf = subprocess.run(
            ["pdfinfo", str(out / row["pdf"])],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert re.search(r"Pages:\s+1\b", pdf)
        pdf_width = float(re.search(r"Page size:\s+([\d.]+)", pdf).group(1)) / 72 * 25.4
        assert abs(pdf_width - width) < 0.02
        font_names = []
        if config.get("require_exact_fonts"):
            fonts = subprocess.run(
                ["pdffonts", str(out / row["pdf"])],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            font_names = [
                line.split()[0].split("+")[-1]
                for line in fonts.splitlines()[2:]
                if line.strip()
            ]
            assert "SimSun" in font_names and "TimesNewRomanPSMT" in font_names, (
                row["pdf"],
                font_names,
            )
            assert set(font_names) == {"SimSun", "TimesNewRomanPSMT"}
            assert all(line.split()[-5] == "yes" for line in fonts.splitlines()[2:] if line.strip())
        records.append(
            {
                "file": row["pdf"],
                "physical_width_mm": pdf_width,
                "embedded_fonts": font_names,
            }
        )
    tasks = []
    for task in manifest["tasks"]:
        slug = task["slug"]
        frame = CloudFrame.load(out / "cache/observations" / slug / "frame.npz")
        frame.validate()
        assert len(frame.xyz) == 512
        assert max(frame.metadata["parity_max_abs"].values()) <= 1e-5
        obs = task["modules"]["01_observation"]
        views = task["modules"]["02_projection"]
        assert obs["distance_limits"] == views["distance_limits"]
        assert obs["display_camera"] == views["display_camera"]
        assert views["projection_max_error_px"] <= 1
        if multi:
            from action_flow.collect import fingerprint

            assert views["views"] == config["projection"]["views"]
            capture = read_json(out / "cache/projection" / slug / "manifest.json")
            with np.load(
                out / "cache/projection" / slug / "physical_state.npz",
                allow_pickle=False,
            ) as state:
                assert (
                    fingerprint({key: state[key] for key in state.files})
                    == capture["physical_state_sha256"]
                )
            for view in config["projection"]["views"]:
                cloud = CloudFrame.load(
                    out / "cache/projection" / slug / view / "frame.npz"
                )
                cloud.validate()
                assert len(cloud.xyz) == 512
                assert (
                    cloud.metadata["physical_state_sha256"]
                    == capture["physical_state_sha256"]
                )
                assert capture["cameras"][view]["state_exact_match"]
                assert (
                    views["cameras"][view]["distance_limits"]
                    == views["distance_limits"]
                )
                assert (
                    views["cameras"][view]["display_camera"] == views["display_camera"]
                )
                assert views["cameras"][view]["projection_max_error_px"] <= 1
                np.testing.assert_allclose(cloud.tcp, frame.tcp, atol=1e-5, rtol=0)
                if view == "C0":
                    for name in (
                        "xyz",
                        "raw",
                        "distance",
                        "raw_rgb",
                        "pixel",
                        "raw_pixel",
                    ):
                        np.testing.assert_array_equal(
                            getattr(cloud, name), getattr(frame, name)
                        )
        tsne = task["modules"]["03_tsne"]
        assert tsne["same_expert_frames"] and tsne["paired_initial_states"]
        for export in tsne["exports"]:
            for panel in export["layout"]:
                assert panel["legend_below_plot"] and panel["legend_above_caption"]
                np.testing.assert_allclose(np.ptp(panel["xlim"]), np.ptp(panel["ylim"]))
        flow = task["modules"]["04_action_flow"]
        assert flow["snapshot_steps"] == [0, 5, 10]
        np.testing.assert_allclose(flow["display_progress"], [0, 0.5, 1])
        assert flow["legend_labels"] == ["目标轨迹", "当前末端"]
        assert not any(
            flow[k]
            for k in (
                "point_connections",
                "inference_updates_visible",
                "actual_trajectory_visible",
            )
        )
        rgb = read_json(out / "tasks" / slug / "04_action_flow/rgb_replay_checks.json")
        assert rgb["projection_max_error_px"] <= 1
        trace = read_json(out / "cache/action_flow" / slug / "manifest.json")
        assert trace["checks"]["simulator_frozen_during_sampling"]
        assert trace["checks"]["actual_executed_chunk_matches"]
        assert task["policy_prefix_matches_tsne_rollout"]
        tasks.append(
            {
                "task": task["task"],
                "observation_max_error": max(frame.metadata["parity_max_abs"].values()),
                "projection_max_error_px": views["projection_max_error_px"],
                "rgb_checks": rgb,
                "snapshot_steps": flow["snapshot_steps"],
                "solver_times": flow["solver_times"],
            }
        )
    counts = {}
    for placement in ("paper_main", "appendix"):
        counts[placement] = sum(
            row["role"] in ("composite", "layout") and row["placement"] == placement
            for row in index
        )
        assert len(list((out / placement).glob("*.pdf"))) == counts[placement]
    for row in index:
        if row["role"] in ("composite", "layout"):
            for ext in ("png", "pdf"):
                original = out / row[ext]
                copy = (
                    out
                    / row["placement"]
                    / f"{row.get('copy_stem', row['slug']+'-'+row['module'])}.{ext}"
                )
                assert (
                    hashlib.sha256(original.read_bytes()).digest()
                    == hashlib.sha256(copy.read_bytes()).digest()
                )
    for link in re.findall(r"\]\(([^)]+)\)", (out / "report.md").read_text()):
        if "://" not in link and link != "checks.json":
            assert (out / link.split("#")[0]).exists(), link
    if multi:
        reused = read_json(out / "cache_reuse.json")
        for record in reused["files"]:
            assert (
                hashlib.sha256((out / record["file"]).read_bytes()).hexdigest()
                == record["sha256"]
            )
    result = {
        "passed": True,
        "tasks": tasks,
        "figure_groups": groups_count,
        "independent_panels": panels_count,
        "camera_layout_figures": layouts_count,
        "validated_exports": len(index) * 2,
        "main_groups": counts["paper_main"],
        "appendix_groups": counts["appendix"],
        "plot_style": manifest["plot_style"],
        "pdf_page_widths": records,
    }
    write_json(out / "checks.json", result)
    print(
        f"Checked: {tasks_count} tasks, {groups_count} composites, {panels_count} panels, {layouts_count} camera layouts, {len(index)*2} PNG/PDF exports",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    check_package(args.input_dir)


if __name__ == "__main__":
    main()
