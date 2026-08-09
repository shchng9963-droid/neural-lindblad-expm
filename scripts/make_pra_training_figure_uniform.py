"""Plot matched-seed optimization paths without legend/data collisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pra_figure_style import (
    COLORS,
    DOUBLE_COLUMN_WIDTH,
    LABELS,
    apply_style,
    method_kwargs,
    panel_title,
    polish_axis,
    save_figure,
)


def load(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in payload["runs"].values() if r.get("status") == "complete"]


def curves(runs, method, metric):
    selected = [r for r in runs if r["integrator"] == method]
    epochs = np.asarray([c["epoch"] for c in selected[0]["history"]["checkpoints"]])
    matrix = np.asarray([[float(c[metric]) for c in r["history"]["checkpoints"]] for r in selected])
    return epochs, matrix.mean(axis=0), matrix.std(axis=0, ddof=1)


def draw(ax, runs, methods, metric, ylabel, *, log=False):
    handles = []
    for index, method in enumerate(methods):
        epoch, mean, sd = curves(runs, method, metric)
        line, = ax.plot(epoch, mean, **method_kwargs(method, index), zorder=3 + index * 0.02)
        lower = np.maximum(mean - sd, np.finfo(float).tiny) if log else mean - sd
        ax.fill_between(epoch, lower, mean + sd, color=COLORS[method], alpha=0.065, linewidth=0, zorder=1)
        handles.append(line)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    polish_axis(ax)
    return handles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    cavity = load(args.results / "cavity_d8_solver_envelope.json")
    tc = load(args.results / "tc_d16_complete.json")
    rabi = load(args.results / "rabi_d16_complete.json")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_WIDTH, 4.35))
    cavity_methods = ["expm", "rk4_1", "rk4_2", "rk4_3", "rk4_10"]
    cross_methods = ["expm", "rk4_10", "rk4_100", "dopri5_relaxed"]
    handles = {}
    for line in draw(axes[0, 0], cavity, cavity_methods, "heldout_grid_td", "Held-out trace distance", log=True):
        handles[line.get_label()] = line
    for line in draw(axes[0, 1], cavity, cavity_methods, "sigma_proxy", r"$\sigma_{\max}(L)$ proxy"):
        handles[line.get_label()] = line
    for line in draw(axes[1, 0], tc, cross_methods, "heldout_grid_td", "Held-out trace distance", log=True):
        handles[line.get_label()] = line
    for line in draw(axes[1, 1], rabi, cross_methods, "heldout_grid_td", "Held-out trace distance", log=True):
        handles[line.get_label()] = line
    for ax, letter, title in zip(
        axes.flat, "abcd",
        ("Cavity prediction", "Cavity spectral scale", "Tavis-Cummings prediction", "Rabi prediction"),
    ):
        panel_title(ax, letter, title)
    order = [LABELS[m] for m in ("expm", "rk4_1", "rk4_2", "rk4_3", "rk4_10", "rk4_100", "dopri5_relaxed")]
    fig.legend(
        [handles[label] for label in order], order, frameon=False, ncol=7,
        loc="upper center", bbox_to_anchor=(0.5, 0.995),
    )
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.11, top=0.88, wspace=0.27, hspace=0.40)
    save_figure(fig, args.outdir, "fig_final_training_paths")
    plt.close(fig)


if __name__ == "__main__":
    main()
