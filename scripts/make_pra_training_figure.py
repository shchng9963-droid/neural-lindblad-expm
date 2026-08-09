"""Plot matched-seed optimization paths from the final PRA result records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "expm": "#0072B2",
    "rk4_1": "#D55E00",
    "rk4_2": "#E69F00",
    "rk4_3": "#009E73",
    "rk4_10": "#56B4E9",
    "rk4_100": "#CC79A7",
    "dopri5_relaxed": "#5F5F5F",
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


def load(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in payload["runs"].values() if r.get("status") == "complete"]


def curves(runs, method, metric):
    selected = [r for r in runs if r["integrator"] == method]
    epochs = np.asarray([c["epoch"] for c in selected[0]["history"]["checkpoints"]])
    matrix = np.asarray(
        [[float(c[metric]) for c in r["history"]["checkpoints"]] for r in selected]
    )
    return epochs, matrix.mean(axis=0), matrix.std(axis=0, ddof=1)


def draw(ax, runs, methods, metric, ylabel, log=False):
    for method in methods:
        epoch, mean, sd = curves(runs, method, metric)
        ax.plot(epoch, mean, lw=1.25, color=COLORS[method], label=LABELS[method])
        ax.fill_between(epoch, mean - sd, mean + sd, color=COLORS[method], alpha=0.12, linewidth=0)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2, lw=0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.2,
            "axes.labelsize": 8.5,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    cavity = load(args.results / "cavity_d8_solver_envelope.json")
    tc = load(args.results / "tc_d16_complete.json")
    rabi = load(args.results / "rabi_d16_complete.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.4))
    cavity_methods = ["expm", "rk4_1", "rk4_2", "rk4_3", "rk4_10"]
    cross_methods = ["expm", "rk4_10", "rk4_100", "dopri5_relaxed"]
    draw(axes[0, 0], cavity, cavity_methods, "heldout_grid_td", "Cavity held-out TD", log=True)
    draw(axes[0, 1], cavity, cavity_methods, "sigma_proxy", r"Cavity $\sigma_{\max}$ proxy")
    draw(axes[1, 0], tc, cross_methods, "heldout_grid_td", "TC held-out TD", log=True)
    draw(axes[1, 1], rabi, cross_methods, "heldout_grid_td", "Rabi held-out TD", log=True)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper right")
    axes[1, 0].legend(frameon=False, ncol=2, loc="upper right")
    for index, ax in enumerate(axes.flat):
        ax.text(-0.15, 1.04, f"({chr(97 + index)})", transform=ax.transAxes, fontweight="bold")
    fig.tight_layout(w_pad=1.2, h_pad=1.3)
    for suffix in ("pdf", "png"):
        fig.savefig(args.outdir / f"fig_final_training_paths.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
