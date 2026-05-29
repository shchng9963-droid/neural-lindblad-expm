"""
E11: Learned vs true Liouvillian spectrum
==========================================
Train a neural Lindblad model on cavity-d=8 with each integrator,
then compare eigenvalues of L_θ to L_true. Output:
- eigenvalue scatter plot data (real, imag pairs)
- spectral metrics: max real-part error, max sigma error, top-k eigenvalue
  matching error
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import numpy as np
import torch
from v2.train import TrainConfig, train_one
from v2.core import build_liouvillian, get_target, DEVICE
from v2.model import NeuralLindblad

def main():
    out = {}
    integrators = ["expm", "rk4", "ahi"]
    cfg_base = dict(system="cavity", d=8, epochs=300, n_traj=20, n_times=10, T=5.0,
                    val_every=50, verbose=False, seed=42, n_steps_rk4=8)

    H_true, V_true = get_target("cavity", 8, device=DEVICE)
    L_true = build_liouvillian(H_true, V_true, 8)
    eig_true = torch.linalg.eigvals(L_true).cpu().numpy()
    out["L_true_eigs"] = [(float(e.real), float(e.imag)) for e in eig_true]

    for integ in integrators:
        cfg = TrainConfig(**{**cfg_base, "integrator": integ})
        print(f"\n========== E11: training {integ} ==========")
        r = train_one(cfg)
        # rebuild trained L_θ deterministically: re-run model, but we don't keep
        # state; instead we re-train (it's deterministic with seed 42). For
        # simplicity, store final TD and eigenvalues by retraining and capturing.

        # Retrain capturing model
        torch.manual_seed(42)
        np.random.seed(42)
        from v2.train import _step_predict
        from v2.core import generate_trajectories, power_iter_spectral_norm
        from v2.integrators import C_RK4

        H_true, V_true = get_target("cavity", 8, device=DEVICE)
        L_true_t = build_liouvillian(H_true, V_true, 8)
        n_jump = len(V_true)
        d = 8
        data, _ = generate_trajectories(L_true_t, d, 20, 10, 5.0, seed=42)
        dt = 5.0 / 10
        sigma_ref = 2.5  # rough; just for ahi
        n_steps_rk4 = 8

        model = NeuralLindblad(d, n_jump=n_jump, device=DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300)
        v_power = None
        for ep in range(300):
            model.train()
            opt.zero_grad()
            H, V_list = model()
            L = build_liouvillian(H, V_list, d)
            sigma_max, v_power = power_iter_spectral_norm(L, n_iter=5, v_prev=v_power)
            if integ in ("expm", "ahi"):
                P = torch.linalg.matrix_exp(dt * L)
            else:
                P = None
            loss = torch.zeros((), dtype=torch.float64, device=DEVICE)
            for i in range(20):
                for t in range(10):
                    v0 = data[i, t]
                    v_pred, _ = _step_predict(L, v0, integ, dt, n_steps_rk4,
                                               sigma_max, prop_expm=P)
                    loss = loss + (v_pred - data[i, t + 1]).pow(2).sum()
            loss = loss / 200
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        with torch.no_grad():
            H_th, V_th = model()
            L_th = build_liouvillian(H_th, V_th, d)
            eig_th = torch.linalg.eigvals(L_th).cpu().numpy()

        # Sort by real then imag for matching
        def sort_key(e): return (round(e.real, 3), round(e.imag, 3))
        et = sorted(eig_true, key=sort_key)
        ep_sorted = sorted(eig_th, key=sort_key)
        diffs = [abs(a - b) for a, b in zip(et, ep_sorted)]

        out[integ] = {
            "eigs": [(float(e.real), float(e.imag)) for e in eig_th],
            "max_eigvalue_match_err": float(max(diffs)),
            "mean_eigvalue_match_err": float(np.mean(diffs)),
            "max_realpart_err": float(max(abs(a.real - b.real) for a, b in zip(et, ep_sorted))),
            "final_td": r.final_trace_distance,
            "max_sigma": r.max_sigma,
            "wall_time": r.wall_time,
        }
        print(f"  {integ}: final TD={r.final_trace_distance:.3e}  "
              f"max-eig-err={out[integ]['max_eigvalue_match_err']:.3e}  "
              f"mean-eig-err={out[integ]['mean_eigvalue_match_err']:.3e}")

    out_path = os.path.join(_REPO_ROOT, "results", "E11_spectrum.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E11] saved to {out_path}")

if __name__ == "__main__":
    main()
