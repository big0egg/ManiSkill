"""Unified entry point for paper figures, with legacy scripts preserved."""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

COMMANDS = {
    "paper": "paper.build",
    "pointcloud": "observation.pointcloud",
    "views": "projection.plot",
    "multiview": "projection.multiview",
    "coverage": "projection.coverage",
    "tsne-collect": "tsne.collect",
    "tsne-plot": "tsne.plot",
    "tsne-compare": "tsne.comparison",
    "flow-collect": "action_flow.collect",
    "flow-plot": "action_flow.plot",
    "flow-rgb": "action_flow.rgb",
    "restyle": "tools.restyle",
    "review": "tools.review",
    "check": "paper.check",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--width-mm", type=float)
    parser.add_argument("--font-size", type=float, choices=(9, 10.5))
    sizes, remaining = parser.parse_known_args()
    if sizes.width_mm is not None:
        os.environ["VISUAL_WIDTH_MM"] = str(sizes.width_mm)
    if sizes.font_size is not None:
        os.environ["VISUAL_FONT_SIZE_PT"] = str(sizes.font_size)
    if not remaining or remaining[0] not in COMMANDS:
        print(
            "Usage: bash visual/run.sh <command> [--width-mm 154] [--font-size 10.5] ..."
        )
        print("Commands: " + ", ".join(COMMANDS))
        if remaining and remaining[0] not in ("-h", "--help"):
            raise SystemExit(2)
        return
    command, *arguments = remaining
    if command == "paper":
        config_parser = argparse.ArgumentParser(add_help=False)
        config_parser.add_argument(
            "--config",
            type=Path,
            default=Path(__file__).resolve().parent / "configs/paper_v2.json",
        )
        selected, _ = config_parser.parse_known_args(arguments)
        config = json.loads(selected.config.read_text())
        os.environ.setdefault("VISUAL_WIDTH_MM", str(config["width_mm"]))
        os.environ.setdefault("VISUAL_FONT_SIZE_PT", str(config["font_size_pt"]))
    sys.argv = [command, *arguments]
    importlib.import_module(COMMANDS[command]).main()


if __name__ == "__main__":
    main()
