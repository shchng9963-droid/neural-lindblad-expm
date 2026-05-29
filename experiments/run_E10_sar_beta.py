"""
E10: SAR β sensitivity sweep
=============================
β ∈ {1.0, 1.2, 1.5, 2.0, 5.0} on cavity-d=8 with the AHI integrator.
Plot final TD vs realized σ_max (Pareto frontier).
3 seeds per β.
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
                val_every=40, verbose=False, integrator="ahi", n_steps_rk4=8,
                use_sar=True, sar_lambda=0.05)
    seeds = [42, 123, 456]
    betas = [1.0, 1.2, 1.5, 2.0, 5.0]

    for beta in betas:
        out[str(beta)] = []
        for s in seeds:
            cfg = TrainConfig(**{**base, "sar_beta": beta, "seed": s})
            print(f"  β={beta} seed={s} ...", end=" ", flush=True)
            r = train_one(cfg)
            out[str(beta)].append({
                "seed": s,
                "final_td": r.final_trace_distance,
                "max_sigma": r.max_sigma,
                "sigma_ref": r.sigma_ref,
                "sigma_true": r.sigma_true,
                "wall_time": r.wall_time,
            })
            print(f"TD={r.final_trace_distance:.3e}  σ_max={r.max_sigma:.2f}  "
                  f"σ_target={beta * r.sigma_ref:.2f}  σ_true={r.sigma_true:.2f}")

    # also a no-SAR baseline for context
    out["no_sar"] = []
    for s in seeds:
        cfg = TrainConfig(**{**base, "use_sar": False, "seed": s})
        print(f"  no-SAR seed={s} ...", end=" ", flush=True)
        r = train_one(cfg)
        out["no_sar"].append({
            "seed": s,
            "final_td": r.final_trace_distance,
            "max_sigma": r.max_sigma,
            "sigma_ref": r.sigma_ref,
            "sigma_true": r.sigma_true,
        })
        print(f"TD={r.final_trace_distance:.3e}  σ_max={r.max_sigma:.2f}")

    out_path = os.path.join(_REPO_ROOT, "results", "E10_sar_beta.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E10] saved to {out_path}")

if __name__ == "__main__":
    main()
