"""Redraw the two original manuscript figures in the shared PRA style.

The arrays below were recovered from the original vector PDFs.  Replotting them
preserves the reported data while making typography, color, and spacing match
the new matched-seed figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pra_figure_style import (
    COLORS,
    SINGLE_COLUMN_WIDTH,
    apply_style,
    panel_title,
    polish_axis,
    save_figure,
)


KAPPA = np.asarray(
    [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
        1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 7.5, 10.0,
        12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0,
        50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 150.0, 200.0,
        300.0, 500.0,
    ]
)
SPECTRAL_SCALE = np.asarray(
    [
        3.8126, 3.8392, 3.8851, 3.9531, 4.0482, 4.1790, 4.3580,
        4.5976, 4.8966, 5.2407, 7.2526, 9.4245, 11.6455, 13.8885,
        16.1436, 18.4058, 20.6729, 22.9431, 34.3204, 45.7167,
        57.1206, 68.5282, 79.9380, 91.3491, 114.1738, 137.0003,
        159.8279, 182.6562, 205.4849, 228.3140, 273.9726, 319.6319,
        365.2914, 410.9512, 456.6111, 684.9120, 913.2138, 1369.8185,
        2283.0287,
    ]
)
MIN_STEPS = np.asarray(
    [
        *([10] * 24), *([50] * 6), *([100] * 5), 200, 500, 500, 1000,
    ]
)

D4_EPOCHS = np.asarray([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100])
D4_SIGMA_MAX = np.asarray([0.5103, 4.2432, 16.7870, 14.0343, 10.2550, 10.1843, 10.4726, 9.6455, 7.8757, 7.4431, 7.5889, 7.4097, 7.4533, 7.3391, 7.4390, 7.4460, 7.3981, 7.4325, 7.4190, 7.3894, 7.3955])
D8_EPOCHS = np.asarray([1, 5, 10, 15, 20, 25])
D8_SIGMA_MAX = np.asarray([0.52, 1.43, 10.28, 41.75, 67.12, 78.40])


def norm_evolution(outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE_COLUMN_WIDTH, 1.72))
    panels = [
        (axes[0], D4_EPOCHS, D4_SIGMA_MAX, 20, r"$d=4$ cavity"),
        (axes[1], D8_EPOCHS, D8_SIGMA_MAX, 100, r"$d=8$ cavity"),
    ]
    for i, (ax, epoch, sigma_max, ymax, title) in enumerate(panels):
        ax.plot(
            epoch, sigma_max, color=COLORS["rk4_1"], marker="o",
            markevery=2, label=r"$\sigma_{\max}(L_\theta)$",
        )
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Training epoch")
        ax.set_ylabel(r"Spectral scale $\sigma_{\max}(L_\theta)$")
        panel_title(ax, chr(97 + i), title)
        polish_axis(ax)
    true_scale = 7.4
    axes[0].axhline(true_scale, color=COLORS["navy"], linestyle=":", linewidth=1.05, label="True scale")
    warning = 2.785 / 0.05
    axes[1].axhspan(warning, 100, color=COLORS["rk4_1"], alpha=0.045, zorder=0)
    axes[1].axhline(warning, color=COLORS["purple"], linestyle=(0, (4, 2)), linewidth=1.05, label="RK4-100 guide")
    axes[0].legend(loc="upper right", frameon=False, borderaxespad=0.15)
    axes[1].legend(loc="upper left", frameon=False, borderaxespad=0.15)
    fig.subplots_adjust(left=0.12, right=0.995, bottom=0.25, top=0.84, wspace=0.37)
    save_figure(fig, outdir, "fig2_norm_evolution")
    plt.close(fig)


def stiffness_sweep(outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE_COLUMN_WIDTH, 1.76))
    ax = axes[0]
    threshold = 280.0
    stable = SPECTRAL_SCALE <= threshold
    ax.plot(KAPPA, SPECTRAL_SCALE, color=COLORS["navy"], linewidth=1.25, label=r"$\sigma_{\max}(L)$")
    ax.scatter(KAPPA[stable], SPECTRAL_SCALE[stable], s=10, facecolor="white", edgecolor=COLORS["rk4_3"], linewidth=0.8, zorder=3, label="PSD retained")
    ax.scatter(KAPPA[~stable], SPECTRAL_SCALE[~stable], s=12, color=COLORS["rk4_1"], marker="x", linewidth=0.9, zorder=3, label="PSD violated")
    ax.axhline(threshold, color=COLORS["purple"], linestyle=(0, (4, 2)), linewidth=1.0, label="RK4-100 guide")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Dissipation strength $\kappa$")
    ax.set_ylabel(r"Spectral scale $\sigma_{\max}(L)$")
    panel_title(ax, "a", "Cavity sweep")
    polish_axis(ax, grid_axis="both")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="none", borderaxespad=0.15, labelspacing=0.25)

    ax = axes[1]
    ax.step(SPECTRAL_SCALE, MIN_STEPS, where="mid", color=COLORS["rk4_1"], marker="o", markersize=2.8, markevery=3, label="Observed minimum")
    guide_x = np.geomspace(max(2.8, SPECTRAL_SCALE.min()), SPECTRAL_SCALE.max(), 160)
    ax.plot(guide_x, guide_x / 2.8, color=COLORS["purple"], linestyle=(0, (4, 2)), linewidth=1.0, label=r"Guide: $\sigma_{\max}(L)/2.8$")
    ax.axhline(1.0, color=COLORS["expm"], linestyle=":", linewidth=1.1, label="expm")
    ax.set_yscale("log")
    ax.set_xlim(0, 2400)
    ax.set_ylim(0.8, 1600)
    ax.set_xlabel(r"Spectral scale $\sigma_{\max}(L)$")
    ax.set_ylabel("Minimum substeps")
    panel_title(ax, "b", "Step requirement")
    polish_axis(ax)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.07),
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="none",
        borderaxespad=0.15,
        labelspacing=0.25,
    )
    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.25, top=0.84, wspace=0.40)
    save_figure(fig, outdir, "fig1_stiff_sweep")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    norm_evolution(args.outdir)
    stiffness_sweep(args.outdir)


if __name__ == "__main__":
    main()
