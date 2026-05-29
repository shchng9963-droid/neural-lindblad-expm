"""Run d=16 comparison (spin chain, slower due to 512x512 Liouvillian)."""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import sys
from neural_lindblad import *

# d=16 is expensive, use fewer trajectories and shorter epochs
results = {}
results[16] = {}

configs = [
    ("expm", False),
    ("expm", True),   # expm + SAR
    ("rk4", False),
    ("rk4", True),    # rk4 + SAR
    ("ahi", False),
    ("ahi", True),    # ahi + SAR
]

seeds = [42, 123, 456]

for integrator, use_sar in configs:
    key = f"{integrator}{'_sar' if use_sar else ''}"
    results[16][key] = {"seeds": []}
    
    for seed in seeds:
        print(f"\n{'#'*60}")
        print(f"# d=16, {key}, seed={seed}")
        print(f"{'#'*60}")
        
        try:
            metrics = train_model(
                d=16, integrator=integrator, use_sar=use_sar,
                epochs=300, n_traj=10, n_times=5, T=2.0,
                seed=seed, verbose=True
            )
            results[16][key]["seeds"].append(metrics)
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[16][key]["seeds"].append({"error": str(e)})
    
    # Aggregate
    valid = [s for s in results[16][key]["seeds"] if "error" not in s]
    if valid:
        tds = [s["final_trace_distance"] for s in valid]
        times = [s["wall_time"] for s in valid]
        sigmas = [s["max_sigma"] for s in valid]
        results[16][key]["mean_td"] = np.mean(tds)
        results[16][key]["std_td"] = np.std(tds)
        results[16][key]["mean_time"] = np.mean(times)
        results[16][key]["std_time"] = np.std(times)
        results[16][key]["mean_max_sigma"] = np.mean(sigmas)

print_results_table(results)

# Save
import json
json_results = {"16": {}}
for key in results[16]:
    r = results[16][key]
    json_results["16"][key] = {k: v for k, v in r.items() if k != "seeds"}
    if "seeds" in r:
        json_results["16"][key]["per_seed"] = []
        for s in r["seeds"]:
            if "error" not in s:
                json_results["16"][key]["per_seed"].append({
                    "final_td": s["final_trace_distance"],
                    "wall_time": s["wall_time"],
                    "max_sigma": s["max_sigma"],
                    "sigma_history": s["sigma_max_history"][::10],
                })

with open("results_d16.json", "w") as f:
    json.dump(json_results, f, indent=2)
print("\nSaved to results_d16.json")
