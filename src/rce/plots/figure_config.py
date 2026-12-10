"""Applied Figure Standards - V8, the shared matplotlib theme and export helpers.

Vendored copy of transfer_learning/figure_config.py; keep the two in sync when the shared theme
changes.

Usage
-----
    from figure_config import apply_style, save, PANEL_LABEL

    C = apply_style('dark')          # or 'white'
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.plot(t, y, color=C['ees'], lw=2.0, label='EES')
    ax.fill_between(t, lo, hi, color=C['fill'], lw=0.6, edgecolor=C['ees'])
    ax.axhline(0, color=C['control'], lw=1.0)
    ax.legend(loc='upper right')
    save(fig, 'fig1_timeseries', C, mode='journal')

Notes
-----
* Fonts are never mixed - Helvetica / Arial family only.
* Grid lines are off in both themes (journal convention).
* C['brand'] (#5FCDFF, SCAI logo cyan) is a dark-theme accent only.
  It is not a fill and not a data line.
* C['rank'] / best_to_worst(n) is the ordered best -> worst scale. Use it
  only where categories genuinely rank; use the blue ladder otherwise.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "COLOURS",
    "LADDER",
    "BEST_TO_WORST_COLORS",
    "best_to_worst",
    "BEST_TO_WORST_TIERS",
    "best_to_worst_cmap",
    "TYPOGRAPHY",
    "LINE_WEIGHTS",
    "MARKERS",
    "EXPORT_MODES",
    "PANEL_LABEL",
    "apply_style",
    "save",
    "panel_label",
]

# ---------------------------------------------------------------------------
# Colour system
# ---------------------------------------------------------------------------

# Blue ladder: p1 -> brand -> p2 -> p3 -> p4 -> p5
# p1 doubles as the white-theme CI fill; p5 doubles as the dark-theme CI fill.
LADDER = {
    "p1": "#C8DFFA",  # lightest
    "brand": "#5FCDFF",  # SCAI logo cyan - dark-theme accents only
    "p2": "#7FB2E5",
    "p3": "#4A93D6",
    "p4": "#1478C8",  # == EES data line
    "p5": "#0C2E54",  # darkest
}

LADDER_ORDER = ("p1", "brand", "p2", "p3", "p4", "p5")

# Ordered rank scale for best -> worst comparisons. Theme-independent.
# Diverging teal -> green -> gold -> coral; use only where the ordering is
# meaningful (ranked methods, performance tiers), never for nominal categories.
# Teal, sage, gold, clay - similar luminance, so they read on either
# background. Index 0 is always "best"; do not reorder for aesthetics.
BEST_TO_WORST_COLORS = ("#2f8f7f", "#8fbc9a", "#d4b25c", "#c25a4a")

BEST_TO_WORST_TIERS = {
    "best": BEST_TO_WORST_COLORS[0],
    "good": BEST_TO_WORST_COLORS[1],
    "fair": BEST_TO_WORST_COLORS[2],
    "worst": BEST_TO_WORST_COLORS[3],
}


def best_to_worst_cmap(name: str = "best_to_worst"):
    """The same scale as a continuous colormap, for heatmaps / imshow."""
    return mpl.colors.LinearSegmentedColormap.from_list(name, list(BEST_TO_WORST_COLORS))


COLOURS = {
    "dark": {
        "ees": "#1478C8",  # EES data lines          (shared)
        "fill": "#0C2E54",  # CI / SD fills, lum 0.027 (theme)
        "brand": "#5FCDFF",  # accents only            (brand)
        "spr": "#F77A6C",  # significance only       (shared)
        "control": "#A8A8A8",  # mid-grey                (theme)
        "fg": "#FFFFFF",
        "bg": "#000000",
        "ladder": dict(LADDER),
        "rank": BEST_TO_WORST_COLORS,  # best -> worst (shared)
    },
    "white": {
        "ees": "#1478C8",  # EES data lines          (shared)
        "fill": "#C8DFFA",  # CI / SD fills, lum 0.720 (theme)
        "brand": None,  # brand cyan unused on white
        "spr": "#F77A6C",  # significance only       (shared)
        "control": "#1A1A1A",  # near-black              (theme)
        "fg": "#000000",
        "bg": "#FFFFFF",
        "ladder": dict(LADDER),
        "rank": BEST_TO_WORST_COLORS,  # best -> worst (shared)
    },
}

# ---------------------------------------------------------------------------
# Typography / weights / markers
# ---------------------------------------------------------------------------

TYPOGRAPHY = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
}

PANEL_LABEL = {"fontsize": 10, "fontweight": "bold"}  # (a), (b), (c)

LINE_WEIGHTS = {
    "data": 2.0,  # lines.linewidth
    "ci_edge": 0.6,  # fill edge where used
    "spine": 0.8,  # axes.linewidth
    "reference": 1.0,  # axhline / axvline / baseline
}

MARKERS = {
    "s": 28,  # ~4 pt diameter
    "alpha": 0.75,
    "edgecolors": "none",  # except open control markers
}

LEGEND_DEFAULT_LOC = "upper right"  # KM -> lower left; ROC -> lower right

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

EXPORT_MODES = {
    "journal": {"formats": ("pdf", "svg"), "dpi": 300},  # Nature / conference
    "poster": {"formats": ("pdf",), "dpi": 600},  # A0 / A1
    "slide": {"formats": ("png",), "dpi": 300},
}


# ---------------------------------------------------------------------------
# Style application
# ---------------------------------------------------------------------------


def apply_style(theme: str = "white") -> dict:
    """Apply the V8 rcParams for ``theme`` and return its colour dict ``C``."""
    if theme not in COLOURS:
        raise ValueError(f"theme must be one of {sorted(COLOURS)}, got {theme!r}")

    palette = COLOURS[theme]
    fg, bg = palette["fg"], palette["bg"]

    rc = dict(TYPOGRAPHY)
    rc.update(
        {
            # line weights
            "lines.linewidth": LINE_WEIGHTS["data"],
            "axes.linewidth": LINE_WEIGHTS["spine"],
            "xtick.major.width": LINE_WEIGHTS["spine"],
            "ytick.major.width": LINE_WEIGHTS["spine"],
            # markers
            "lines.markersize": 4,
            "scatter.edgecolors": MARKERS["edgecolors"],
            # grid - off in both themes, journal convention
            "axes.grid": False,
            # spines: left + bottom only
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            # legend
            "legend.loc": LEGEND_DEFAULT_LOC,
            "legend.frameon": False,
            # theme colours
            "figure.facecolor": bg,
            "figure.edgecolor": bg,
            "axes.facecolor": bg,
            "axes.edgecolor": fg,
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": fg,
            "ytick.color": fg,
            "savefig.facecolor": bg,
            "savefig.edgecolor": bg,
            # default cycle: first plotted colour == first legend item
            "axes.prop_cycle": mpl.cycler(
                color=[
                    palette["ees"],
                    palette["spr"],
                    palette["control"],
                    LADDER["p3"],
                    LADDER["p5"],
                ]
            ),
            "figure.constrained_layout.use": True,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # embed as TrueType, editable text
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    mpl.rcParams.update(rc)
    return palette


def best_to_worst(n: int | None = None, reverse: bool = False) -> list[str]:
    """Return ``n`` colours from the best-to-worst rank scale, best first.

    ``n`` up to 4 slices the anchors directly. Above 4, the scale is
    interpolated in RGB so the anchor hues stay at the ends and the midpoint.
    ``reverse=True`` returns worst-first.
    """
    anchors = list(BEST_TO_WORST_COLORS)
    if n is None:
        out = anchors
    elif n < 1:
        raise ValueError("n must be >= 1")
    elif n <= len(anchors):
        out = anchors[:n]
    else:
        cmap = mpl.colors.LinearSegmentedColormap.from_list("rank", anchors)
        out = [mpl.colors.to_hex(cmap(i / (n - 1))) for i in range(n)]
    return out[::-1] if reverse else out


def panel_label(ax, text: str, palette: dict, x: float = -0.18, y: float = 1.04):
    """Places a bold 10 pt panel label on ``ax``.

    Example: ``panel_label(ax, 'a', C)``.
    """
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        color=palette["fg"],
        ha="left",
        va="bottom",
        **PANEL_LABEL,
    )


def save(fig, name: str, palette: dict, mode: str = "journal", outdir="figures"):
    """Write ``fig`` to disk per ``mode``. Returns the list of paths written."""
    if mode not in EXPORT_MODES:
        raise ValueError(f"mode must be one of {sorted(EXPORT_MODES)}, got {mode!r}")

    spec = EXPORT_MODES[mode]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    written = []
    for ext in spec["formats"]:
        path = outdir / f"{name}.{ext}"
        fig.savefig(
            path,
            dpi=spec["dpi"],
            format=ext,
            facecolor=palette["bg"],
            edgecolor=palette["bg"],
            bbox_inches="tight",
            pad_inches=0.02,
            transparent=False,
        )
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------


def _self_check():
    """Render the two self-check figures in both themes."""
    for theme in ("white", "dark"):
        palette = apply_style(theme)
        t = np.linspace(0, 10, 200)
        y = np.sin(t)

        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.fill_between(
            t,
            y - 0.25,
            y + 0.25,
            color=palette["fill"],
            lw=LINE_WEIGHTS["ci_edge"],
            edgecolor=palette["ees"],
            zorder=1,
        )
        ax.plot(t, y, color=palette["ees"], label="EES", zorder=3)
        ax.axhline(0, color=palette["control"], lw=LINE_WEIGHTS["reference"], zorder=2)
        ax.scatter(
            t[::20],
            y[::20],
            s=MARKERS["s"],
            alpha=MARKERS["alpha"],
            edgecolors=MARKERS["edgecolors"],
            color=palette["spr"],
            label="SPR",
            zorder=4,
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Response")
        ax.legend()
        panel_label(ax, "a", palette)

        print(theme, "->", save(fig, f"selfcheck_{theme}", palette, mode="slide"))
        plt.close(fig)

        # best -> worst scale
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        labels = ["Best", "Good", "Fair", "Worst"]
        ax.bar(labels, [0.82, 0.66, 0.48, 0.31], color=best_to_worst(4), edgecolor="none")
        ax.set_ylabel("AUC")
        panel_label(ax, "b", palette)
        print(theme, "->", save(fig, f"selfcheck_rank_{theme}", palette, mode="slide"))
        plt.close(fig)


if __name__ == "__main__":
    _self_check()
