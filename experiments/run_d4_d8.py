"""Run d=4 and d=8 comparison."""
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

results = run_full_comparison(dims=[4, 8], epochs=500, seeds=[42, 123, 456])
print_results_table(results)

# Save
import json
from pathlib import Path
json_results = {}
for d in results:
    json_results[str(d)] = {}
    for key in results[d]:
        r = results[d][key]
        json_results[str(d)][key] = {k: v for k, v in r.items() if k != "seeds"}
        # Also save per-seed sigma history
        if "seeds" in r:
            json_results[str(d)][key]["per_seed"] = []
            for s in r["seeds"]:
                if "error" not in s:
                    json_results[str(d)][key]["per_seed"].append({
                        "final_td": s["final_trace_distance"],
                        "wall_time": s["wall_time"],
                        "max_sigma": s["max_sigma"],
                        "sigma_history": s["sigma_max_history"][::10],  # every 10th
                    })

with open("results_d4_d8.json", "w") as f:
    json.dump(json_results, f, indent=2)
print("\nSaved to results_d4_d8.json")
