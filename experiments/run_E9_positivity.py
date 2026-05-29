"""
E9: Positivity & trace audit
=============================
Track λ_min(ρ_pred) and |Tr(ρ_pred) − 1| every val_every epochs across
all 4 integrators on cavity-d=8 with the same seed.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

from dataclasses import asdict
from v2.train import TrainConfig, train_one

def main():
    out = {}
    base = dict(system="cavity", d=8, epochs=200, n_traj=20, n_times=10, T=5.0,
                val_every=10, verbose=False, n_steps_rk4=8, seed=42,
                track_positivity=True)
    integrators = ["expm", "rk4", "ahi", "dopri5_direct"]
    for integ in integrators:
        cfg = TrainConfig(**{**base, "integrator": integ})
        print(f"  {integ} ...", end=" ", flush=True)
        r = train_one(cfg)
        out[integ] = {
            "eigmin_history": r.eigmin_history,
            "tracedev_history": r.tracedev_history,
            "trace_distances": r.trace_distances,
            "final_td": r.final_trace_distance,
            "max_sigma": r.max_sigma,
            "wall_time": r.wall_time,
        }
        print(f"TD={r.final_trace_distance:.3e}  λmin range=[{min(x[1] for x in r.eigmin_history):.2e},"
              f" {max(x[1] for x in r.eigmin_history):.2e}]  "
              f"|Tr-1| max={max(x[1] for x in r.tracedev_history):.2e}")

    out_path = os.path.join(_REPO_ROOT, "results", "E9_positivity.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E9] saved to {out_path}")

if __name__ == "__main__":
    main()
