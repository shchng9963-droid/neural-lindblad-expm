"""Shared publication style for every figure in the revised PRA manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


COLORS = {
    "expm": "#0072B2",
    "rk4_1": "#D55E00",
    "rk4_2": "#E69F00",
    "rk4_3": "#009E73",
    "rk4_10": "#56B4E9",
    "rk4_100": "#CC79A7",
    "dopri5_relaxed": "#5F6875",
    "navy": "#24435C",
    "purple": "#7B61A8",
    "grid": "#D7DCE2",
    "text": "#20252B",
}

LABELS = {
    "expm": "expm",
    "rk4_1": "RK4-1",
    "rk4_2": "RK4-2",
    "rk4_3": "RK4-3",
    "rk4_10": "RK4-10",
    "rk4_100": "RK4-100",
    "dopri5_relaxed": "DOPRI5",
}

METHOD_STYLES = {
    "expm": {"linestyle": "-", "marker": "o"},
    "rk4_1": {"linestyle": "--", "marker": "^"},
    "rk4_2": {"linestyle": "--", "marker": "D"},
    "rk4_3": {"linestyle": "-.", "marker": "s"},
    "rk4_10": {"linestyle": "-.", "marker": "v"},
    "rk4_100": {"linestyle": ":", "marker": "P"},
    "dopri5_relaxed": {"linestyle": (0, (5, 2)), "marker": "X"},
}

BAR_HATCHES = {
    "expm": "",
    "rk4_10": "///",
    "rk4_100": "...",
    "dopri5_relaxed": "xx",
}

SINGLE_COLUMN_WIDTH = 3.38
DOUBLE_COLUMN_WIDTH = 7.05


def apply_style() -> None:
    """Set a compact, vector-friendly style matched to REVTeX output."""

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 7.4,
            "axes.labelsize": 7.6,
            "axes.titlesize": 7.8,
            "axes.titleweight": "semibold",
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": "#59636E",
            "axes.linewidth": 0.7,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "legend.fontsize": 6.5,
            "legend.handlelength": 2.2,
            "legend.handletextpad": 0.45,
            "legend.columnspacing": 0.9,
            "lines.linewidth": 1.25,
            "lines.markersize": 3.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def polish_axis(ax, *, grid_axis: str = "y") -> None:
    """Apply common axes cleanup without obscuring data."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=COLORS["grid"], linewidth=0.55, alpha=0.72)
    ax.set_axisbelow(True)
    ax.margins(x=0.035)


def panel_title(ax, letter: str, title: str) -> None:
    ax.set_title(rf"$\mathbf{{({letter})}}$ {title}", loc="left", pad=4.0)


def method_kwargs(method: str, index: int = 0) -> dict:
    return {
        "color": COLORS[method],
        "label": LABELS[method],
        "linestyle": METHOD_STYLES[method]["linestyle"],
        "marker": METHOD_STYLES[method]["marker"],
        "markevery": (index, 6 + index % 3),
        "markerfacecolor": "white",
        "markeredgewidth": 0.75,
        "linewidth": 1.25,
        "markersize": 3.4,
    }


def save_figure(fig, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(
            outdir / f"{stem}.{suffix}",
            dpi=360,
            bbox_inches="tight",
            pad_inches=0.025,
        )
