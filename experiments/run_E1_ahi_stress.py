"""
E1: AHI stress-test
====================
Force the cavity-d=8 generator into the stiff regime by using too few RK4
substeps (n_steps_rk4 = 4, dt = 0.5 ⇒ s ≈ σ_true*0.5/2.8). We expect:
- pure RK4: training collapses (TD diverges, σ pinned by clipping)
- AHI: α(epoch) rises from ~0 to >0.5 as σ grows past the boundary
- pure expm: trains fine (control)

This is the correctness check that AHI's switching mechanism actually moves
when stiffness demands it.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

from v2.train import TrainConfig, train_one
from dataclasses import asdict

def main():
    out_dir = os.path.join(_REPO_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    # Stiff regime: short n_steps_rk4 forces s to be large
    base = dict(system="cavity", d=8, epochs=200, n_traj=20, n_times=10, T=5.0,
                val_every=20, verbose=True, n_steps_rk4=4)
    seeds = [42, 123, 456]

    runs = [
        ("expm",  dict(integrator="expm")),
        ("rk4",   dict(integrator="rk4")),
        ("ahi",   dict(integrator="ahi")),
    ]

    all_results = {}
    for name, kwargs in runs:
        all_results[name] = []
        for s in seeds:
            cfg = TrainConfig(**{**base, **kwargs, "seed": s})
            print(f"\n========== E1: {name} seed={s} ==========")
            r = train_one(cfg)
            d = asdict(r)
            all_results[name].append(d)
            print(f"  -> TD={r.final_trace_distance:.4e}  σ_max={r.max_sigma:.2f}  "
                  f"time={r.wall_time:.1f}s")
            if r.alphas:
                a = r.alphas
                print(f"  α: first={a[0]:.3f}  mid={a[len(a)//2]:.3f}  last={a[-1]:.3f}  "
                      f"max={max(a):.3f}")

    out_path = os.path.join(out_dir, "E1_ahi_stress.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[E1] saved to {out_path}")

if __name__ == "__main__":
    main()
