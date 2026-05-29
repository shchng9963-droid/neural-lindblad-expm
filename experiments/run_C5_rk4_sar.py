"""
C5 — RK4 + SAR ablation. Reviewer claim: SAR's primary use case is to keep RK4
within its stability boundary when n_steps_rk4 is too small.

We pick rk4 with n_steps_rk4 set by the auto-formula (which gives ~10 for d=4
and similar for d=8 -- below crossover 2d^2=32/128). With SAR, sigma_max should
stay below the RK4 stability threshold and TD should be acceptable.

Output: results/C5_rk4_sar.json with per-(d, use_sar, seed) metrics.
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

OUT = os.path.join(_REPO_ROOT, "results", "C5_rk4_sar.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

dims = [4, 8]
seeds = [42, 123, 456]
sar_settings = [False, True]  # baseline rk4 vs rk4+SAR

results = {}
for d in dims:
    for use_sar in sar_settings:
        for seed in seeds:
            key = f"d{d}_rk4{'_sar' if use_sar else ''}_seed{seed}"
            print(f"\n{'#'*60}\n# {key}\n{'#'*60}", flush=True)
            t0 = time.time()
            m = train_model(d=d, integrator="rk4", use_sar=use_sar,
                            epochs=500, n_traj=20, n_times=10, T=5.0,
                            lr=1e-2, seed=seed, verbose=True)
            wall = time.time() - t0
            results[key] = {
                "d": d, "integrator": "rk4", "use_sar": use_sar, "seed": seed,
                "final_td": m["final_trace_distance"],
                "max_sigma": m["max_sigma"],
                "wall_time": m["wall_time"],
                "wall_outer": wall,
                "sigma_max_history": m.get("sigma_max_history", []),
                "trace_distances": m.get("trace_distances", []),
                "n_steps_rk4": m["config"]["n_steps_rk4"],
            }
            with open(OUT, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\n[saved] {OUT}  ({len(results)} runs)", flush=True)

print("\n=== ALL DONE ===")
