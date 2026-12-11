"""One look for every figure: thin marks, recessive axes, colour only where it carries meaning."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

INK = "#191919"        # primary text
INK_2 = "#666666"      # axis text, subtitles, reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c2c2c2"      # de-emphasised marks
SURFACE = "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # fixed order


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9.5,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 170,
    })


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """Left-aligned title with an optional subtitle in the secondary ink."""
    n_lines = subtitle.count("\n") + 1 if subtitle else 0
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8 + 13 * n_lines)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=INK_2, linespacing=1.3)


def figure_title(fig, title: str, subtitle: str | None = None, x: float = 0.02, y: float = 0.965) -> None:
    """Title block at the figure's left edge (for charts with a wide label column)."""
    fig.text(x, y, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(x, y - 0.075, subtitle, ha="left", va="top", fontsize=8.5, color=INK_2, linespacing=1.3)


def reference_line(ax, value: float, label: str, axis: str = "x", side: str = "right", at: float = 0.97) -> None:
    """A named threshold: dashed, in the secondary ink, never a series colour."""
    kw = dict(color=INK_2, linewidth=1.5, dashes=(4, 3), zorder=3)
    if axis == "x":
        ax.axvline(value, **kw)
        ax.annotate(label, xy=(value, at), xycoords=ax.get_xaxis_transform(),
                    xytext=(5 if side == "right" else -5, 0), textcoords="offset points",
                    ha="left" if side == "right" else "right", va="top", fontsize=8.5, color=INK_2,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=4)
    else:
        ax.axhline(value, **kw)
        ax.annotate(label, xy=(at, value), xycoords=ax.get_yaxis_transform(), xytext=(0, 4),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=INK_2)


def hbar(ax, y: float, value: float, height: float = 0.5, color: str = SERIES[0], radius_px: float = 4.0) -> None:
    """Horizontal bar from zero: square at the baseline, rounded at the data end.

    Call after the axis limits and the figure layout are final.
    """
    if value <= 0:
        return
    box = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    px_x, px_y = box.width / abs(x1 - x0), box.height / abs(y1 - y0)
    r = min(radius_px / px_x, value / 2)
    ax.add_patch(FancyBboxPatch((0, y - height / 2), value, height, boxstyle=f"round,pad=0,rounding_size={r}",
                                mutation_aspect=px_x / px_y, facecolor=color, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((0, y - height / 2), value - r, height, facecolor=color, edgecolor="none", zorder=2))


__all__ = ["plt", "style", "titled", "figure_title", "reference_line", "hbar", "INK", "INK_2", "GRID", "AXIS", "MUTED", "SERIES",
           "SURFACE"]
