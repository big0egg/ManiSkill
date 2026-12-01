"""Read ManiSkill point clouds and draw metric views in robot-base axes."""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "examples/baselines/flow_dp3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BASELINE))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime/matplotlib"))
os.environ.setdefault("MS_ASSET_DIR", str(ROOT / ".runtime/maniskill"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime/cache"))
os.environ.setdefault(
    "VK_ICD_FILENAMES",
    str(ROOT / ".runtime/mesa-env/share/vulkan/icd.d/lvp_icd.x86_64.json"),
)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ee_relation_encoder import farthest_point_indices
from matplotlib import colors
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from obs_adapter import config_from_contract
from scipy.spatial.transform import Rotation
from style import (
    DISPLAY_AZIM,
    DPI,
    STYLE,
    distance_colorbar,
    panel_caption,
    panel_figure,
    save_figure,
    white_axes3d,
)

COVERAGE = ROOT / ".runtime/flow_dp3/maniskill-pointcloud-coverage-20261123"
OUTPUT = ROOT / "visual/outputs"
MODES = ("raw", "fps", "overlay", "vectors")


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to save")
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fresh_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory contains files: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def pose_matrix(pose):
    pose = np.asarray(pose).reshape(-1)
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


@dataclass
class CloudFrame:
    raw: np.ndarray
    xyz: np.ndarray
    tcp: np.ndarray
    distance: np.ndarray
    raw_rgb: np.ndarray
    raw_labels: np.ndarray
    labels: np.ndarray
    raw_pixel: np.ndarray
    pixel: np.ndarray
    base_to_world: np.ndarray
    extrinsic: np.ndarray
    intrinsic: np.ndarray
    contract: dict
    metadata: dict = field(default_factory=dict)

    def validate(self):
        n = len(self.xyz)
        if self.raw.ndim != 2 or self.raw.shape[1] != 3 or self.xyz.shape != (n, 3):
            raise ValueError("Expected raw and sampled N x 3 point clouds")
        if self.tcp.shape != (3,) or self.distance.shape != (n, 4):
            raise ValueError("TCP or distance feature shape mismatch")
        if any(
            not np.isfinite(a).all()
            for a in (self.raw, self.xyz, self.tcp, self.distance)
        ):
            raise ValueError("Non-finite point coordinates or distances")
        scale = self.contract["pointcloud"]["length_scale"]
        delta = self.xyz - self.tcp
        np.testing.assert_allclose(
            self.distance[:, :3] * scale, delta, atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(
            self.distance[:, 3] * scale,
            np.linalg.norm(delta, axis=1),
            atol=1e-5,
            rtol=0,
        )
        if self.raw_rgb.shape != (len(self.raw), 3) or self.raw_labels.shape != (
            len(self.raw),
        ):
            raise ValueError("Raw point colors or labels do not align")
        if self.labels.shape != (n,) or self.pixel.shape != (n,):
            raise ValueError("Sampled labels or pixels do not align")
        if len(np.unique(self.pixel)) != n:
            raise ValueError("Repeated sampled pixel indices")

    def save(self, path):
        self.validate()
        values = {
            name: value
            for name, value in vars(self).items()
            if isinstance(value, np.ndarray)
        }
        np.savez_compressed(
            path,
            **values,
            contract=json.dumps(self.contract),
            metadata=json.dumps(self.metadata),
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as source:
            values = {k: source[k] for k in source if k not in ("contract", "metadata")}
            result = cls(
                **values,
                contract=json.loads(str(source["contract"])),
                metadata=json.loads(str(source["metadata"])),
            )
        result.validate()
        return result


def sample_raw(xyz, contract):
    cfg = config_from_contract(contract)
    keep = np.flatnonzero(((xyz >= cfg.crop_min) & (xyz <= cfg.crop_max)).all(1))
    if len(keep) < cfg.num_points:
        raise ValueError(f"Crop has {len(keep)} real points, needs {cfg.num_points}")
    if len(keep) > cfg.pre_sample_points:
        rng = torch.Generator().manual_seed(cfg.sampling_seed)
        keep = keep[
            torch.randperm(len(keep), generator=rng)[: cfg.pre_sample_points].numpy()
        ]
    chosen = farthest_point_indices(torch.from_numpy(xyz[keep][None]), cfg.num_points)[
        0
    ].numpy()
    return keep[chosen]


def rgb_for_points(xyz):
    spread = np.ptp(xyz, axis=0)
    return np.divide(xyz - xyz.min(0), spread, out=np.zeros_like(xyz), where=spread > 0)


def vector_indices(distances, count):
    if count < 1 or count > len(distances):
        raise ValueError(f"Vector count must be between 1 and {len(distances)}")
    order = np.argsort(distances, kind="stable")
    return order[np.linspace(0, len(order) - 1, count, dtype=int)]


def display_camera(frame, path=None):
    if path:
        result = json.loads(Path(path).read_text())
    else:
        cfg = frame.contract["pointcloud"]
        low = np.asarray(cfg["crop_min"]) - 0.04
        high = np.asarray(cfg["crop_max"]) + 0.04
        result = dict(
            elev=27,
            azim=DISPLAY_AZIM,
            limits=np.stack((low, high), axis=1).tolist(),
            plotly_eye=dict(x=-1.5, y=-1.5, z=1.05),
            z_axis_side="left",
        )
    if np.asarray(result["limits"]).shape != (3, 2) or np.any(
        np.diff(result["limits"], axis=1) <= 0
    ):
        raise ValueError("Display limits must be three increasing [min, max] pairs")
    return result


def left_z_camera(camera):
    """Update presentation angles while preserving physical coordinate ranges."""
    eye = camera["plotly_eye"]
    return {
        **camera,
        "azim": DISPLAY_AZIM,
        "plotly_eye": {**eye, "x": -abs(eye["x"]), "y": -abs(eye["y"])},
        "z_axis_side": "left",
    }


def in_view(points, camera):
    bounds = np.asarray(camera["limits"])
    return ((points >= bounds[:, 0]) & (points <= bounds[:, 1])).all(1)


def axes3d(ax, camera):
    bounds = np.asarray(camera["limits"])
    ax.set(
        xlim=bounds[0],
        ylim=bounds[1],
        zlim=bounds[2],
        xlabel="",
        ylabel="",
        zlabel="",
    )
    ax.view_init(elev=camera["elev"], azim=camera["azim"])
    columns = ax.get_subplotspec().get_gridspec().ncols
    ax.set_box_aspect(np.ptp(bounds, axis=1), zoom=0.69 if columns == 3 else 0.80)
    white_axes3d(ax)
    if columns == 3:
        # Omit the Y label at the front axis junction, where it touches the
        # nearest X tick at the native 154 mm width. Its grid line is retained.
        ticks = ax.get_yticks()
        visible = ticks[(ticks >= bounds[1, 0]) & (ticks <= bounds[1, 1])]
        if len(visible) > 1:
            front = visible[0]
            ax.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda value, _: "" if np.isclose(value, front) else f"{value:g}"
                )
            )
    # Place labels in the paper plane, as in the reference figure renderer.
    # mplot3d's automatic Z label can overlap its ticks in narrow multi-panels.
    for text, x, y in (
        ("Y/m", 0.20, -0.055),
        ("X/m", 0.85, -0.055),
        ("Z/m", 0.06, 0.91),
    ):
        ax.text2D(x, y, text, transform=ax.transAxes, ha="center", va="center")


def draw3d(ax, frame, mode, camera, count=32, scale=None):
    axes3d(ax, camera)
    dist = frame.distance[:, 3] * frame.contract["pointcloud"]["length_scale"]
    norm = colors.Normalize(*(scale or (0, max(0.01, float(dist.max())))))
    cmap = plt.get_cmap("viridis")
    if mode == "raw":
        show = in_view(frame.raw, camera)
        ax.scatter(
            *frame.raw[show].T,
            c=frame.raw_rgb[show] / 255,
            s=0.65,
            linewidths=0,
            rasterized=True,
            depthshade=False,
        )
    elif mode != "vectors":
        show = in_view(frame.xyz, camera)
        ax.scatter(
            *frame.xyz[show].T,
            c=(
                cmap(norm(dist[show]))
                if mode == "overlay"
                else rgb_for_points(frame.xyz)[show]
            ),
            s=4,
            linewidths=0,
            rasterized=True,
            depthshade=False,
        )
    if mode in ("overlay", "vectors"):
        indices = vector_indices(dist, count if mode == "overlay" else len(dist))
        tips = frame.xyz[indices]
        origin = np.broadcast_to(frame.tcp, tips.shape)
        segments = np.stack((origin, tips), axis=1)
        ax.add_collection3d(
            Line3DCollection(
                segments,
                colors=cmap(norm(dist[indices])),
                linewidths=0.45 if mode == "overlay" else 0.25,
                alpha=0.8,
            )
        )
        ax.scatter(*frame.tcp, color="#e74840", s=32, marker="*", depthshade=False)
        ax.text(*frame.tcp, " 末端", color="#a1322d")
        return plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    return None


def project(frame, points):
    world = points @ frame.base_to_world[:3, :3].T + frame.base_to_world[:3, 3]
    cv = world @ frame.extrinsic[:, :3].T + frame.extrinsic[:, 3]
    uv = cv @ frame.intrinsic.T
    valid = cv[:, 2] > frame.contract["sensor_configs"]["base_camera"]["near"]
    return np.divide(
        uv[:, :2],
        cv[:, 2:3],
        out=np.full((len(points), 2), np.nan),
        where=valid[:, None],
    )


def render_html(frame, mode, path, camera, count, scale):
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise RuntimeError(
            "Install visual/requirements.txt with visual/setup_env.sh, or use --no-html"
        ) from error
    xyz = frame.raw if mode == "raw" else frame.xyz
    dist = frame.distance[:, 3] * frame.contract["pointcloud"]["length_scale"]
    fig = go.Figure()
    if mode != "vectors":
        rgb = (frame.raw_rgb / 255) if mode == "raw" else rgb_for_points(frame.xyz)
        color = [f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in rgb]
        marker = dict(size=1.3 if mode == "raw" else 2.8, color=color)
        if mode == "overlay":
            marker.update(
                color=dist,
                colorscale="Viridis",
                cmin=scale[0],
                cmax=scale[1],
                showscale=True,
                colorbar=dict(
                    title=dict(text="距离/m", side="top"),
                    orientation="v",
                    x=1.02,
                    y=0.5,
                    len=0.65,
                    thickness=16,
                ),
            )
        fig.add_trace(
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="markers",
                marker=marker,
                name="原始点云" if mode == "raw" else "FPS",
            )
        )
    if mode in ("overlay", "vectors"):
        chosen = vector_indices(dist, count if mode == "overlay" else len(dist))
        line = np.full((len(chosen), 3, 3), np.nan)
        line[:, 0] = frame.tcp
        line[:, 1] = frame.xyz[chosen]
        fig.add_trace(
            go.Scatter3d(
                x=line[:, :, 0].ravel(),
                y=line[:, :, 1].ravel(),
                z=line[:, :, 2].ravel(),
                mode="lines",
                name="末端到点的矢量",
                line=dict(
                    color=np.repeat(dist[chosen], 3),
                    colorscale="Viridis",
                    cmin=scale[0],
                    cmax=scale[1],
                    width=2,
                ),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[frame.tcp[0]],
                y=[frame.tcp[1]],
                z=[frame.tcp[2]],
                mode="markers+text",
                text=["末端"],
                marker=dict(color="#e74840", size=5),
                name="TCP",
            )
        )
    bounds = camera["limits"]
    font = dict(family=", ".join(plt.rcParams["font.family"]), size=14, color="black")
    names = dict(
        raw="原始点云",
        fps="最远点采样点云",
        overlay=f"点云与{count}条矢量",
        vectors=f"{len(frame.xyz)}条矢量",
    )
    axes = {
        f"{axis}axis": dict(
            title=f"{axis.upper()}/m",
            range=bounds[index],
            showbackground=True,
            backgroundcolor="white",
            gridcolor="#d8d8d8",
            zeroline=False,
            tickfont=font,
        )
        for index, axis in enumerate("xyz")
    }
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=font,
        title=None,
        annotations=[
            dict(
                text=names[mode],
                x=0.5,
                y=0,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=font,
            )
        ],
        scene=dict(
            bgcolor="white",
            aspectmode="data",
            camera=dict(eye=camera["plotly_eye"]),
            **axes,
        ),
        margin=dict(l=35, r=100, b=50, t=20),
        showlegend=False,
    )
    fig.write_html(str(path), include_plotlyjs="directory", full_html=True)


def render_four(frame, out, camera, count=32, scale=None, dpi=DPI, html=True):
    frame.validate()
    scale = scale or (
        0.0,
        max(
            0.01,
            float(
                frame.distance[:, 3].max()
                * frame.contract["pointcloud"]["length_scale"]
            ),
        ),
    )
    titles = (
        "原始点云",
        "最远点采样点云",
        f"点云与{count}条矢量",
        f"{len(frame.xyz)}条矢量",
    )
    combined, axes, captions, bar = panel_figure(2, 2, 156, colorbar=True)
    for index, (mode, title) in enumerate(zip(MODES, titles), 1):
        fig, single_axes, single_captions, single_bar = panel_figure(
            1, 1, 112, colorbar=mode in ("overlay", "vectors")
        )
        ax = single_axes[0]
        mapper = draw3d(ax, frame, mode, camera, count, scale)
        caption = f"({chr(96 + index)}) {title}"
        panel_caption(single_captions[0], caption)
        if mapper:
            distance_colorbar(fig, mapper, single_bar)
        for ext in ("png", "pdf"):
            save_figure(fig, out / f"{index:02d}_{mode}.{ext}", dpi)
        plt.close(fig)
        ax = axes[index - 1]
        mapper = draw3d(ax, frame, mode, camera, count, scale)
        panel_caption(captions[index - 1], caption)
        if html:
            render_html(
                frame, mode, out / f"{index:02d}_{mode}.html", camera, count, scale
            )
    distance_colorbar(combined, mapper, bar)
    for ext in ("png", "pdf"):
        save_figure(combined, out / f"comparison.{ext}", dpi)
    plt.close(combined)
    write_json(out / "camera.json", camera)
    manifest = dict(
        **frame.metadata,
        task=frame.contract["env_id"],
        frame_axes="robot_base",
        units="m",
        raw_points=len(frame.raw),
        fps_points=len(frame.xyz),
        raw_points_in_display=int(in_view(frame.raw, camera).sum()),
        fps_points_in_display=int(in_view(frame.xyz, camera).sum()),
        vector_indices=vector_indices(frame.distance[:, 3], count).tolist(),
        distance_limits=list(scale),
        display_camera=camera,
        plot_style={**STYLE, "dpi": dpi},
    )
    write_json(out / "manifest.json", manifest)
    frame.save(out / "frame.npz")
    return manifest
