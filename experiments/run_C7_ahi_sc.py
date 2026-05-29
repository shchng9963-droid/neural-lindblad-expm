"""
C7 — AHI short-circuit measurement on cavity d=4 and d=8.

Compares wall-clock and TD of:
  - 'ahi'    : always-on dual-evaluation reference (existing)
  - 'ahi_sc' : short-circuit (alpha>=0.95 -> expm only; alpha<=0.05 -> rk4 only)

Output: results/C7_ahi_sc.json with per-(d, integrator, seed) metrics.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import json, os, sys, time
from neural_lindblad import train_model

OUT = os.path.join(_REPO_ROOT, "results", "C7_ahi_sc.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

dims = [4, 8]
seeds = [42, 123, 456]
integrators = ["ahi", "ahi_sc"]

results = {}
for d in dims:
    for ig in integrators:
        for seed in seeds:
            key = f"d{d}_{ig}_seed{seed}"
            print(f"\n{'#'*60}\n# {key}\n{'#'*60}", flush=True)
            t0 = time.time()
            m = train_model(d=d, integrator=ig, use_sar=False,
                            epochs=500, n_traj=20, n_times=10, T=5.0,
                            lr=1e-2, seed=seed, verbose=True)
            wall = time.time() - t0
            results[key] = {
                "d": d, "integrator": ig, "seed": seed,
                "final_td": m["final_trace_distance"],
                "max_sigma": m["max_sigma"],
                "wall_time": m["wall_time"],
                "wall_outer": wall,
                "alpha_history": m.get("alpha_history", []),
                "sigma_max_history": m.get("sigma_max_history", []),
                "trace_distances": m.get("trace_distances", []),
                "n_steps_rk4": m["config"]["n_steps_rk4"],
            }
            with open(OUT, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n[saved] {OUT}  ({len(results)} runs)", flush=True)

print("\n=== ALL DONE ===")
