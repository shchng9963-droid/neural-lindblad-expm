"""Generate the final matched-seed figures used in the revised PRA paper."""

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
    "dopri5_relaxed": "#7F7F7F",
}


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


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.2,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def cavity_figure(runs, outdir: Path):
    methods = ["rk4_1", "rk4_2", "rk4_3", "rk4_10", "expm"]
    labels = ["RK4-1", "RK4-2", "RK4-3", "RK4-10", "expm"]
    x = np.arange(len(methods))
    metrics = [
        (("final", "heldout_grid_td"), "Held-out grid TD", None),
        (("final", "final_sigma"), r"Final $\sigma_{\max}(L)$", None),
        (("core_training_time_s",), "Core training time (s)", "log"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.2))
    for panel, (ax, (path, ylabel, scale)) in enumerate(zip(axes, metrics)):
        means, sds = zip(*(mean_sd(values(runs, method, path)) for method in methods))
        ax.errorbar(
            x,
            means,
            yerr=sds,
            fmt="o-",
            color="#222222",
            ecolor="#555555",
            capsize=2.5,
            lw=1.2,
            ms=4.2,
        )
        for i, method in enumerate(methods):
            ax.plot(i, means[i], "o", color=COLORS[method], ms=5.2, zorder=4)
        ax.set_xticks(x, labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        if scale:
            ax.set_yscale(scale)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        ax.text(-0.18, 1.04, f"({chr(97 + panel)})", transform=ax.transAxes, fontweight="bold")
    axes[0].axhline(mean_sd(values(runs, "expm", ("final", "heldout_grid_td")))[0], color=COLORS["expm"], ls="--", lw=0.8)
    axes[1].axhline(mean_sd(values(runs, "expm", ("final", "final_sigma")))[0], color=COLORS["expm"], ls="--", lw=0.8)
    fig.tight_layout(w_pad=1.2)
    for suffix in ("pdf", "png"):
        fig.savefig(outdir / f"fig_final_cavity_sweep.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def cross_system_figure(system_runs, outdir: Path):
    systems = ["XXZ", "TC", "Rabi"]
    methods = ["expm", "rk4_10", "rk4_100", "dopri5_relaxed"]
    labels = ["expm", "RK4-10", "RK4-100", "DOPRI5"]
    x = np.arange(len(systems))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45))
    for mi, (method, label) in enumerate(zip(methods, labels)):
        offset = (mi - 1.5) * width
        td_stats = [mean_sd(values(system_runs[s], method, ("final", "heldout_grid_td"))) for s in systems]
        time_stats = [mean_sd(values(system_runs[s], method, ("core_training_time_s",))) for s in systems]
        axes[0].bar(
            x + offset,
            [v[0] for v in td_stats],
            width,
            yerr=[v[1] for v in td_stats],
            capsize=2,
            label=label,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.4,
        )
        axes[1].bar(
            x + offset,
            [v[0] for v in time_stats],
            width,
            yerr=[v[1] for v in time_stats],
            capsize=2,
            label=label,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.4,
        )
    axes[0].set_ylabel("Held-out grid TD")
    axes[1].set_ylabel("Core training time (s)")
    axes[1].set_yscale("log")
    for panel, ax in enumerate(axes):
        ax.set_xticks(x, systems)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        ax.text(-0.14, 1.04, f"({chr(97 + panel)})", transform=ax.transAxes, fontweight="bold")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout(w_pad=1.6)
    for suffix in ("pdf", "png"):
        fig.savefig(outdir / f"fig_final_cross_system.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    style()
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
