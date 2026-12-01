"""Thesis figure layout following item 15 of the supplied 2026 checklist."""

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

FONT_SIZE = 10.5
WIDTH_MM = 154
DPI = 300
DISPLAY_AZIM = -135


def configure():
    font_dir = Path(__file__).resolve().parent / "fonts"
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
        "font_size_pt": FONT_SIZE,
        "max_width_mm": WIDTH_MM,
        "caption_language": "Chinese",
        "panel_caption_position": "below",
        "axis_unit_style": "quantity/unit",
        "colorbar_position": "right",
        "colorbar_orientation": "vertical",
        "z_axis_position": "left",
        "display_azim_deg": DISPLAY_AZIM,
    }


STYLE = configure()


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
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    if any(abs(t.get_fontsize() - FONT_SIZE) > 1e-6 for t in texts):
        raise ValueError("All figure text must use the same 10.5 pt size")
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
        if hasattr(ax, "_colorbar"):
            if ax._colorbar.orientation != "vertical":
                raise ValueError("Colorbars must be vertical")
            data_axes = [a for a in fig.axes if a.name == "3d" or a.has_data()]
            if any(a is not ax and a.bbox.x1 > ax.bbox.x0 for a in data_axes):
                raise ValueError("Colorbars must be to the right of all data panels")
    # Keep the declared physical width; tight bounding-box cropping changes it.
    fig.savefig(path, dpi=dpi, facecolor="white", transparent=False)
