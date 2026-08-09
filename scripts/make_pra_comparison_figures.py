"""Generate the cavity and cross-system comparison figures in one style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pra_figure_style import (
    BAR_HATCHES,
    COLORS,
    DOUBLE_COLUMN_WIDTH,
    LABELS,
    apply_style,
    panel_title,
    polish_axis,
    save_figure,
)


def load_runs(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in payload["runs"].values() if r.get("status") == "complete"]


def values(runs, method, path):
    selected = [r for r in runs if r["integrator"] == method]
    out = []
    for record in selected:
        value = record
        for key in path:
            value = value[key]
        out.append(float(value))
    return np.asarray(out)


def mean_sd(array):
    return float(array.mean()), float(array.std(ddof=1))


def cavity_figure(runs, outdir: Path):
    methods = ["rk4_1", "rk4_2", "rk4_3", "rk4_10", "expm"]
    labels = ["1", "2", "3", "10", "expm"]
    x = np.arange(len(methods))
    metrics = [
        (("final", "heldout_grid_td"), "Held-out trace distance", None, "Prediction error"),
        (("final", "final_sigma"), r"Final $\sigma_{\max}(L)$", None, "Learned scale"),
        (("core_training_time_s",), "Core training time (s)", "log", "Training cost"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.18))
    for panel, (ax, (path, ylabel, scale, title)) in enumerate(zip(axes, metrics)):
        means, sds = zip(*(mean_sd(values(runs, method, path)) for method in methods))
        ax.plot(x, means, color="#707982", linewidth=0.9, zorder=1)
        for i, method in enumerate(methods):
            ax.errorbar(
                i, means[i], yerr=sds[i], fmt="o", color=COLORS[method],
                ecolor=COLORS[method], markerfacecolor="white", markeredgewidth=1.0,
                markersize=4.6, elinewidth=0.9, capsize=2.2, capthick=0.8, zorder=3,
            )
        ax.set_xticks(x, labels)
        ax.set_xlabel("Propagator setting")
        ax.set_ylabel(ylabel)
        if scale:
            ax.set_yscale(scale)
        panel_title(ax, chr(97 + panel), title)
        polish_axis(ax)
    for index, path in [(0, ("final", "heldout_grid_td")), (1, ("final", "final_sigma"))]:
        ref = mean_sd(values(runs, "expm", path))[0]
        axes[index].axhline(ref, color=COLORS["expm"], linestyle=(0, (4, 2)), linewidth=0.9, zorder=0)
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.22, top=0.88, wspace=0.34)
    save_figure(fig, outdir, "fig_final_cavity_sweep")
    plt.close(fig)


def cross_system_figure(system_runs, outdir: Path):
    systems = ["XXZ", "TC", "Rabi"]
    system_labels = ["XXZ", "Tavis-Cummings", "Rabi"]
    methods = ["expm", "rk4_10", "rk4_100", "dopri5_relaxed"]
    x = np.arange(len(systems))
    width = 0.185
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 2.42))
    legend_handles = []
    for mi, method in enumerate(methods):
        offset = (mi - 1.5) * width
        td_stats = [mean_sd(values(system_runs[s], method, ("final", "heldout_grid_td"))) for s in systems]
        time_stats = [mean_sd(values(system_runs[s], method, ("core_training_time_s",))) for s in systems]
        for ax, stats in zip(axes, (td_stats, time_stats)):
            bars = ax.bar(
                x + offset, [v[0] for v in stats], width, yerr=[v[1] for v in stats],
                capsize=1.9, color=COLORS[method], edgecolor="white", linewidth=0.55,
                hatch=BAR_HATCHES[method],
                error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#40464D"},
                label=LABELS[method], zorder=2,
            )
            if ax is axes[0]:
                legend_handles.append(bars[0])
    axes[0].set_ylabel("Held-out trace distance")
    axes[1].set_ylabel("Core training time (s)")
    axes[1].set_yscale("log")
    for panel, (ax, title) in enumerate(zip(axes, ("Prediction error", "Training cost"))):
        ax.set_xticks(x, system_labels)
        panel_title(ax, chr(97 + panel), title)
        polish_axis(ax)
    fig.legend(
        legend_handles, [LABELS[m] for m in methods], frameon=False, ncol=4,
        loc="upper center", bbox_to_anchor=(0.5, 0.995),
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.18, top=0.76, wspace=0.29)
    save_figure(fig, outdir, "fig_final_cross_system")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    apply_style()
    cavity = load_runs(args.results / "cavity_d8_solver_envelope.json")
    cross = {
        "XXZ": load_runs(args.results / "xxz_d16_equal_seed.json"),
        "TC": load_runs(args.results / "tc_d16_complete.json"),
        "Rabi": load_runs(args.results / "rabi_d16_complete.json"),
    }
    cavity_figure(cavity, args.outdir)
    cross_system_figure(cross, args.outdir)


if __name__ == "__main__":
    main()
