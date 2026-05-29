"""
run_baselines_table3.py
========================
Run the dopri5 / dopri5_relaxed / rk4_100 baselines using the SAME framework
that produced results_d4_d8.json and results_d16.json (direct H/V parameterization
via NeuralLindblad in neural_lindblad.py).

Output: results/baselines_d{d}.json with per-seed metrics for each baseline.

Args:
    --dim 4 | 8 | 16
    --epochs 500 (default; matches existing main runs)
    --seeds 42,123,456 (default)
    --integrators dopri5,dopri5_relaxed,rk4_100  (CSV)
    --out PATH

Stiffness comparison vs existing expm/rk4/ahi data is then a one-liner.

Note: rk4_100 uses fixed 100 substeps regardless of stiffness, matching paper
Table III description.  The existing 'rk4' integrator in neural_lindblad uses
stability-aware substeps; we keep that as-is for the AHI/SAR experiments
(reported in Tables IV, V, VI), and add rk4_100 here as a controlled baseline.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import sys, os, time, json, argparse
import numpy as np
import torch
from torchdiffeq import odeint_adjoint

import neural_lindblad as nl
from neural_lindblad import (
    DEVICE, DTYPE, NeuralLindblad, build_liouvillian,
    get_target_system, generate_training_data,
    compute_spectral_norm_power_iter, vec_to_rho,
)

class _ODEFunc(torch.nn.Module):
    def __init__(self, L):
        super().__init__()
        self.L = L  # (2d², 2d²)

    def forward(self, t, y):
        return self.L @ y

def propagate_dopri5(L, v0, ts, atol, rtol):
    """torchdiffeq.odeint_adjoint, returns y at ts (T, 2d²) for a single trajectory."""
    func = _ODEFunc(L)
    out = odeint_adjoint(func, v0, ts, method="dopri5",
                         atol=atol, rtol=rtol,
                         adjoint_params=tuple(func.parameters()) + (L,))
    return out  # (T, 2d²)

def propagate_rk4_fixed(L, v0, dt_total, n_sub):
    """Fixed-step RK4, n_sub substeps over dt_total."""
    h = dt_total / n_sub
    v = v0
    for _ in range(n_sub):
        k1 = L @ v
        k2 = L @ (v + 0.5 * h * k1)
        k3 = L @ (v + 0.5 * h * k2)
        k4 = L @ (v + h * k3)
        v = v + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return v

def train_one(d, integrator, epochs, seed, n_traj, n_times, T, lr=1e-2,
              verbose=True, log_every=20, system="auto"):
    """Train NeuralLindblad with one of: dopri5, dopri5_relaxed, rk4_100."""
    torch.manual_seed(seed); np.random.seed(seed)
    H_true, V_true = get_target_system(d, name=system)
    n_jump = len(V_true)
    data, times, L_true = generate_training_data(H_true, V_true, d, n_traj, n_times, T)
    dt_data = T / n_times
    sigma_true = float(torch.linalg.svdvals(L_true)[0].item())

    rk4_n_sub = None
    if integrator.startswith("rk4_"):
        try:
            rk4_n_sub = int(integrator.split("_", 1)[1])
        except ValueError:
            raise ValueError(integrator)
    elif integrator == "dopri5":
        atol, rtol = 1e-8, 1e-6
    elif integrator == "dopri5_relaxed":
        atol, rtol = 1e-5, 1e-4
    elif integrator == "expm":
        pass  # propagate via torch.linalg.matrix_exp(dt_data * L) @ v
    else:
        raise ValueError(integrator)

    model = NeuralLindblad(d, n_jump=n_jump)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"loss": [], "sigma_max": [], "td_history": []}
    v_power = None
    t0 = time.time()

    # Single-step propagator times for dopri5
    if integrator in ("dopri5", "dopri5_relaxed"):
        ts_step = torch.tensor([0.0, dt_data], dtype=DTYPE, device=DEVICE)
    if verbose:
        print(f"\n=== d={d}, integrator={integrator}, seed={seed}, "
              f"epochs={epochs}, n_traj={n_traj}, n_times={n_times}, T={T} ===",
              flush=True)
        if rk4_n_sub is not None:
            print(f"  rk4 n_sub={rk4_n_sub}, dt_sub={dt_data/rk4_n_sub:.5f}", flush=True)
        elif integrator == "expm":
            print(f"  expm propagator, dt_data={dt_data}", flush=True)
        else:
            print(f"  atol={atol}, rtol={rtol}", flush=True)

    for ep in range(epochs):
        model.train(); opt.zero_grad()
        H, V_list = model()
        L = build_liouvillian(H, V_list, d)
        sigma_max, v_power = compute_spectral_norm_power_iter(L, n_iter=5, v_prev=v_power)

        loss_traj = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
        # For expm we precompute the per-step propagator once per epoch
        if integrator == "expm":
            Phi = torch.linalg.matrix_exp(dt_data * L)
        for i in range(n_traj):
            for t in range(n_times):
                v0 = data[i, t]; v_target = data[i, t + 1]
                if rk4_n_sub is not None:
                    v_pred = propagate_rk4_fixed(L, v0, dt_data, rk4_n_sub)
                elif integrator == "expm":
                    v_pred = Phi @ v0
                else:  # dopri5 variants
                    v_pred = propagate_dopri5(L, v0, ts_step, atol, rtol)[1]
                loss_traj = loss_traj + (v_pred - v_target).pow(2).sum()
        loss_traj = loss_traj / (n_traj * n_times)

        loss_traj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # always clip for non-expm
        opt.step(); sch.step()
        history["loss"].append(float(loss_traj.item()))
        history["sigma_max"].append(float(sigma_max.item()))

        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                H_e, V_e = model()
                L_e = build_liouvillian(H_e, V_e, d)
                td_sum = 0.0
                n_val = min(5, n_traj)
                for i in range(n_val):
                    v_p = data[i, 0]; v_t = data[i, 0]
                    Phi_p = torch.linalg.matrix_exp(dt_data * L_e)
                    Phi_t = torch.linalg.matrix_exp(dt_data * L_true)
                    for _ in range(n_times):
                        v_p = Phi_p @ v_p; v_t = Phi_t @ v_t
                    rho_p = vec_to_rho(v_p, d); rho_t = vec_to_rho(v_t, d)
                    diff = rho_p - rho_t
                    td_sum += float(0.5 * torch.linalg.svdvals(diff).sum().real.item())
                avg_td = td_sum / n_val
                history["td_history"].append((ep + 1, avg_td))
            if verbose:
                wall = time.time() - t0
                print(f"  ep={ep+1:4d}  loss={loss_traj.item():.4e}  "
                      f"σ_max={sigma_max.item():.2f}  TD={avg_td:.4e}  "
                      f"wall={wall:.1f}s", flush=True)
    wall = time.time() - t0
    return {
        "d": d, "integrator": integrator, "seed": seed,
        "epochs": epochs, "n_traj": n_traj, "n_times": n_times, "T": T,
        "sigma_true": sigma_true,
        "wall_time": wall,
        "final_td": history["td_history"][-1][1] if history["td_history"] else None,
        "max_sigma": float(max(history["sigma_max"])),
        "history": history,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--n_traj", type=int, default=20)
    ap.add_argument("--n_times", type=int, default=10)
    ap.add_argument("--T", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seeds", type=str, default="42,123,456")
    ap.add_argument("--integrators", type=str,
                    default="dopri5,dopri5_relaxed,rk4_100")
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--system", type=str, default="auto",
                    choices=["auto", "cavity", "xxz", "tc", "rabi"])
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    integrators = args.integrators.split(",")
    out = {"d": args.dim, "epochs": args.epochs, "n_traj": args.n_traj,
           "n_times": args.n_times, "T": args.T, "lr": args.lr,
           "system": args.system,
           "seeds": seeds, "results": {}}
    for ig in integrators:
        per_seed = []
        for s in seeds:
            r = train_one(args.dim, ig, args.epochs, s, args.n_traj,
                          args.n_times, args.T, lr=args.lr,
                          log_every=args.log_every, system=args.system)
            per_seed.append(r)
        # aggregate
        tds = [r["final_td"] for r in per_seed]
        tims = [r["wall_time"] for r in per_seed]
        sgs = [r["max_sigma"] for r in per_seed]
        out["results"][ig] = {
            "mean_td": float(np.mean(tds)), "std_td": float(np.std(tds)),
            "mean_time": float(np.mean(tims)), "std_time": float(np.std(tims)),
            "mean_max_sigma": float(np.mean(sgs)),
            "per_seed": per_seed,
        }
        # write incrementally
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n[checkpoint] saved {args.out} with results for {list(out['results'].keys())}",
              flush=True)
    print(f"\n=== DONE ===  saved -> {args.out}", flush=True)
