#!/usr/bin/env python
"""Regenerate fig4_speedup.pdf with correct numbers (29.8x, 29.9x, 1.24x).
Numbers verified against Table II in paper/main.tex (lines 645/650/655).
Wall-clock seconds (expm vs rk4_100):
    d=4  : 315  vs 9398  -> 29.83x
    d=8  : 330  vs 9854  -> 29.86x
    d=16 : 1080 vs 1334  -> 1.235x
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

dims = [r"$d=4$", r"$d=8$", r"$d=16$"]
speeds = [29.8, 29.9, 1.24]
bar_color = "#34A5DC"

fig, ax = plt.subplots(figsize=(5, 4))

bars = ax.bar(dims, speeds,
              color=bar_color,
              edgecolor="black",
              linewidth=1.0,
              width=0.7,
              zorder=3)

# Log y-axis: 1.24x vs 30x is too disparate for linear
ax.set_yscale("log")
ax.set_ylim(0.5, 100)

# Horizontal gridlines (major + minor) behind bars
ax.yaxis.grid(True, which="major", color="gray", alpha=0.4,
              linewidth=0.7, zorder=0)
ax.yaxis.grid(True, which="minor", color="gray", alpha=0.18,
              linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

# Reference line at y=1 (no speedup), more visible on log scale
ax.axhline(1.0, color="gray", linewidth=1.0, linestyle="--",
           alpha=0.7, zorder=2)
ax.text(-0.45, 1.22, r"no speedup ($1\times$)",
        ha="left", va="bottom", color="gray", fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", pad=1))

# Value labels above bars (offset for log scale)
for bar, v in zip(bars, speeds):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.10,
            f"{v:.2f}" + r"$\times$" if v < 5 else f"{v:.1f}" + r"$\times$",
            ha="center", va="bottom",
            fontweight="bold", fontsize=11)

ax.set_title(r"Matrix Exponential Speedup over RK4 ($n_s{=}100$)")
ax.set_xlabel(r"Hilbert space dimension $d$")
ax.set_ylabel(r"GPU training speedup (expm $/$ RK4)")

plt.tight_layout()
out = Path(__file__).resolve().parents[1] / "figures" / "fig4_speedup.pdf"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, bbox_inches="tight")
print(f"Saved: {out}")
