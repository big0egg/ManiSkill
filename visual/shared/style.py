"""Thesis figure layout following item 15 of the supplied 2026 checklist."""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import IdentityTransform

FONT_SIZE = float(os.environ.get("VISUAL_FONT_SIZE_PT", "10.5"))
WIDTH_MM = float(os.environ.get("VISUAL_WIDTH_MM", "154"))
if FONT_SIZE not in (9.0, 10.5) or not 60 <= WIDTH_MM <= 250:
    raise ValueError("Use a 9/10.5 pt font and a final width between 60 and 250 mm")
DPI = 300
DISPLAY_AZIM = -135
AXIS_LABEL_GAP_PT = 2.0


def configure():
    font_dir = Path(__file__).resolve().parents[1] / "fonts"
    paths = [
        *font_dir.glob("*.ttf"),
        *font_dir.glob("*.ttc"),
        *font_dir.glob("*.otf"),
    ]
    for key in ("VISUAL_FONT_SIMSUN", "VISUAL_FONT_TIMES"):
        if os.environ.get(key):
            paths.append(Path(os.environ[key]))
    for path in paths:
        font_manager.fontManager.addfont(str(path))
    available = {face.name for face in font_manager.fontManager.ttflist}
    chinese = next(
        name
        for name in ("SimSun", "宋体", "Noto Serif CJK SC", "Noto Serif CJK JP")
        if name in available
    )
    latin = "Times New Roman" if "Times New Roman" in available else "Liberation Serif"
    mpl.rcParams.update(
        {
            "font.family": [latin, chinese],
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "figure.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "legend.title_fontsize": FONT_SIZE,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "savefig.dpi": DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path",
        }
    )
    return {
        "background": "white",
        "chinese_font": chinese,
        "latin_font": latin,
        "exact_required_fonts": chinese in ("SimSun", "宋体")
        and latin == "Times New Roman",
        "chinese_font_file": font_manager.findfont(
            font_manager.FontProperties(family=chinese), fallback_to_default=False
        ),
        "latin_font_file": font_manager.findfont(
            font_manager.FontProperties(family=latin), fallback_to_default=False
        ),
        "font_size_pt": FONT_SIZE,
        "max_width_mm": WIDTH_MM,
        "caption_language": "Chinese",
        "panel_caption_position": "below",
        "axis_unit_style": "quantity/unit",
        "colorbar_position": "right",
        "colorbar_orientation": "vertical",
        "z_axis_position": "left",
        "display_azim_deg": DISPLAY_AZIM,
        "axis_label_position": "projected_axis_outside_ticks",
        "axis_label_gap_pt": AXIS_LABEL_GAP_PT,
    }


STYLE = configure()


def _drawn_tick_labels(axis):
    # get_majorticklabels() updates ticks in 2D and discards their projected
    # positions. Read the already drawn ticks without triggering that update.
    low, high = sorted(axis.get_view_interval())
    return [
        label
        for tick in axis.majorTicks
        if low <= tick.get_loc() <= high
        for label in (tick.label1, tick.label2)
        if label.get_visible() and label.get_text()
    ]


class _AxisLabel3D(Text):
    """Follow the drawn axis and leave a physical gap outside its tick labels."""

    def __init__(self, axis, text, **kwargs):
        super().__init__(text=text, **kwargs)
        self.axis = axis

    def draw(self, renderer):
        if not self.get_visible():
            return
        # Axes3D draws its axes before its text artists. These endpoints and
        # tick extents therefore include the final view, zoom, layout and DPI.
        points = self.axis.line.get_transform().transform(
            self.axis.line.get_path().vertices
        )
        start, end = points[0], points[-1]
        midpoint = (start + end) / 2
        normal = np.array([start[1] - end[1], end[0] - start[0]])
        normal /= np.linalg.norm(normal)
        if np.dot(normal, midpoint - self.axes.bbox.get_points().mean(axis=0)) < 0:
            normal = -normal
        offset = 0.0
        for tick in _drawn_tick_labels(self.axis):
            box = tick.get_window_extent(renderer)
            corners = np.array(
                [
                    [box.x0, box.y0],
                    [box.x0, box.y1],
                    [box.x1, box.y0],
                    [box.x1, box.y1],
                ]
            )
            offset = max(offset, np.max((corners - midpoint) @ normal))
        box = self.get_window_extent(renderer)
        half_extent = np.dot(np.abs(normal), [box.width, box.height]) / 2
        gap = renderer.points_to_pixels(AXIS_LABEL_GAP_PT)
        self.set_position(midpoint + normal * (offset + half_extent + gap))
        super().draw(renderer)


def axis_labels3d(ax):
    for name, axis in zip("XYZ", (ax.xaxis, ax.yaxis, ax.zaxis)):
        axis.set_label_text("")
        label = _AxisLabel3D(
            axis,
            f"{name}/m",
            transform=IdentityTransform(),
            ha="center",
            va="center",
            rotation=90 if name == "Z" else 0,
            fontsize=FONT_SIZE,
            clip_on=False,
            zorder=10,
        )
        label.set_in_layout(False)
        ax.add_artist(label)


def white_axes3d(ax):
    ax.set_facecolor("white")
    columns = ax.get_subplotspec().get_gridspec().ncols
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo["grid"].update(color="#d8d8d8", linewidth=0.45)
        axis.set_major_locator(
            MaxNLocator(nbins=2 if columns == 3 else 3, min_n_ticks=2)
        )
        axis.label.set_size(FONT_SIZE)
    ax.tick_params(labelsize=FONT_SIZE, pad=0)


def panel_figure(rows, cols, height_mm, projection="3d", colorbar=False):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), layout="constrained")
    ratios = [1, 0.16] * rows
    grid = fig.add_gridspec(len(ratios), cols, height_ratios=ratios)
    if colorbar:
        # Reserve a fixed print margin for the bar, its ticks and Chinese title.
        # A nested narrow GridSpec can collapse under constrained_layout.
        fig.get_layout_engine().set(rect=(0, 0, 0.84, 1))
        bar = fig.add_axes((0.88, 0.25, 0.018, 0.5))
        bar.set_in_layout(False)
    else:
        bar = None
    axes, captions = [], []
    for row in range(rows):
        for col in range(cols):
            axes.append(fig.add_subplot(grid[2 * row, col], projection=projection))
            caption = fig.add_subplot(grid[2 * row + 1, col])
            caption.set_axis_off()
            captions.append(caption)
    return fig, axes, captions, bar


def distance_colorbar(fig, mapper, ax):
    bar = fig.colorbar(mapper, cax=ax, orientation="vertical")
    ax.set_title("距离/m", pad=7)
    bar.locator = MaxNLocator(nbins=4)
    bar.update_ticks()
    return bar


def panel_caption(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=FONT_SIZE)


def save_figure(fig, path, dpi=DPI):
    # These checks inspect the actual exported artists, including colorbar ticks.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    if any(abs(t.get_fontsize() - FONT_SIZE) > 1e-6 for t in texts):
        raise ValueError(f"All figure text must use the same {FONT_SIZE:g} pt size")
    for ax in fig.axes:
        if ax.get_facecolor() != (1, 1, 1, 1):
            raise ValueError("All axes must have an opaque white background")
        if ax.name == "3d":
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                if axis.pane.get_facecolor() != (1, 1, 1, 1):
                    raise ValueError("All 3D background panes must be white")
            line = ax.transData.transform(list(zip(*ax.zaxis.line.get_data())))
            if line[:, 0].mean() >= ax.bbox.x0 + ax.bbox.width / 2:
                raise ValueError("The Z axis must be drawn on the left")
            ticks = [
                t
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis)
                for t in _drawn_tick_labels(axis)
            ]
            for label in (t for t in ax.texts if isinstance(t, _AxisLabel3D)):
                box = label.get_window_extent(renderer)
                if any(box.overlaps(t.get_window_extent(renderer)) for t in ticks):
                    raise ValueError("3D axis labels must not overlap tick labels")
                if not (
                    fig.bbox.contains(box.x0, box.y0)
                    and fig.bbox.contains(box.x1, box.y1)
                ):
                    raise ValueError("3D axis labels must stay inside the figure")
        if hasattr(ax, "_colorbar"):
            if ax._colorbar.orientation != "vertical":
                raise ValueError("Colorbars must be vertical")
            data_axes = [a for a in fig.axes if a.name == "3d" or a.has_data()]
            if any(a is not ax and a.bbox.x1 > ax.bbox.x0 for a in data_axes):
                raise ValueError("Colorbars must be to the right of all data panels")
    # Keep the declared physical width; tight bounding-box cropping changes it.
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False)
