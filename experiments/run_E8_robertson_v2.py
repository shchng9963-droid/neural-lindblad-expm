"""
E8 (v2): Robertson stiff ODE — neural Jacobian learning
========================================================
Train a learnable Jacobian-like model A so that the linearized exponential
propagator e^(A·dt) approximates the local dynamics around y(t).

Goal: show that even for SHORT propagation steps, RK4 with dt larger
than the stiffness limit explodes, while expm and AHI remain stable.

We use the local dynamics around y_ref(t≈1e-3) where Robertson is
stiffest: y2 ~ 1e-5, so J has eigenvalue ~ -2*3e7*y2 = -600.
We then test integrators with various dt ∈ {1e-4, 1e-3, 5e-3, 1e-2}.

Training task: given linearization point y* and target y(t* + dt),
predict using A learnable. RK4 will fail when dt*σ(A) > 2.785.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import sys, os, json, time
import numpy as np
import torch
from scipy.integrate import solve_ivp

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def robertson(t, y):
    return [
        -0.04 * y[0] + 1e4 * y[1] * y[2],
         0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                                            3e7 * y[1] ** 2,
    ]

def jacobian(y):
    return np.array([
        [-0.04,            1e4 * y[2],            1e4 * y[1]],
        [ 0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]      ],
        [ 0.0,   6e7 * y[1],              0.0              ],
    ])

def step_rk4(A, y, dt, n_sub=1):
    h = dt / n_sub
    for _ in range(n_sub):
        k1 = A @ y
        k2 = A @ (y + 0.5 * h * k1)
        k3 = A @ (y + 0.5 * h * k2)
        k4 = A @ (y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return y

def step_expm(A, y, dt):
    return torch.linalg.matrix_exp(dt * A) @ y

def step_ahi(A, y, dt, n_sub=1):
    s = float(dt * float(torch.linalg.svdvals(A.detach())[0]) / 2.785)
    alpha = 0.5 * (1.0 + float(np.tanh(5.0 * (s - 1.0))))
    yr = step_rk4(A, y, dt, n_sub=n_sub)
    ye = step_expm(A, y, dt)
    return (1 - alpha) * yr + alpha * ye, alpha

def main():
    # Run reference Robertson with LSODA to get a stiff trajectory
    t_max = 2e-3
    n_pts = 100
    t_eval = np.linspace(0, t_max, n_pts)
    sol = solve_ivp(robertson, [0, t_max], [1.0, 0.0, 0.0], t_eval=t_eval,
                     method="LSODA", rtol=1e-12, atol=1e-14)
    t_ref, Y_ref = sol.t, sol.y.T   # (n_pts, 3)

    # For each dt to test, create training pairs (y(t), y(t+dt)) using
    # nearest-neighbor in t_ref
    out = {}
    test_dts = [1e-4, 5e-4, 1e-3]   # all ≤ horizon
    n_pairs = 50
    for dt in test_dts:
        sigmas = []
        for k in range(n_pairs):
            t_k = (k + 1) / n_pairs * (t_max - dt)
            i = np.argmin(np.abs(t_ref - t_k))
            sigmas.append(np.linalg.svd(jacobian(Y_ref[i]), compute_uv=False)[0])
        sigma_med = float(np.median(sigmas))
        rk4_limit = 2.785 / dt

        # Build pairs
        pairs_y0, pairs_y1 = [], []
        for k in range(n_pairs):
            t0 = (k + 1) / n_pairs * (t_max - dt)
            i0 = np.argmin(np.abs(t_ref - t0))
            i1 = np.argmin(np.abs(t_ref - (t0 + dt)))
            pairs_y0.append(Y_ref[i0]); pairs_y1.append(Y_ref[i1])
        Y0 = torch.tensor(np.array(pairs_y0), dtype=DTYPE, device=DEVICE)
        Y1 = torch.tensor(np.array(pairs_y1), dtype=DTYPE, device=DEVICE)

        out[f"dt_{dt:.0e}"] = {
            "dt": dt,
            "sigma_median_J": sigma_med,
            "rk4_stability_limit": rk4_limit,
            "stiff_factor": sigma_med * dt / 2.785,
            "integrators": {},
        }

        for integ in ["expm", "rk4_n1", "rk4_n4", "ahi_n1"]:
            torch.manual_seed(42)
            np.random.seed(42)
            A = torch.nn.Parameter(0.01 * torch.randn(3, 3, dtype=DTYPE, device=DEVICE))
            opt = torch.optim.AdamW([A], lr=1e-2)
            n_sub = int(integ.split("_n")[-1]) if "_n" in integ else 1
            kind = integ.split("_n")[0] if "_n" in integ else integ

            losses = []
            blew = False
            t_start = time.time()
            for ep in range(300):
                opt.zero_grad()
                loss = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
                for k in range(n_pairs):
                    if kind == "expm":
                        y_pred = step_expm(A, Y0[k], dt)
                    elif kind == "rk4":
                        y_pred = step_rk4(A, Y0[k], dt, n_sub=n_sub)
                    elif kind == "ahi":
                        y_pred, _ = step_ahi(A, Y0[k], dt, n_sub=n_sub)
                    loss = loss + (y_pred - Y1[k]).pow(2).sum()
                loss = loss / n_pairs
                loss.backward()
                if not torch.isfinite(loss):
                    blew = True
                    break
                torch.nn.utils.clip_grad_norm_([A], 5.0)
                opt.step()
                losses.append(loss.item())
            wall = time.time() - t_start

            with torch.no_grad():
                sigma_A = float(torch.linalg.svdvals(A)[0])
                # forward sim error after 5 steps
                y_pred = Y0[0].clone()
                y_true = Y0[0].clone()
                for k in range(5):
                    if kind == "expm":
                        y_pred = step_expm(A, y_pred, dt)
                    elif kind == "rk4":
                        y_pred = step_rk4(A, y_pred, dt, n_sub=n_sub)
                    elif kind == "ahi":
                        y_pred, _ = step_ahi(A, y_pred, dt, n_sub=n_sub)
                # 5-step true:
                y_truth = torch.tensor(
                    Y_ref[np.argmin(np.abs(t_ref - 5 * dt))],
                    dtype=DTYPE, device=DEVICE,
                )
                trajerr = (y_pred - y_truth).abs().max().item()

            out[f"dt_{dt:.0e}"]["integrators"][integ] = {
                "blew_up": blew,
                "final_loss": losses[-1] if losses else float("inf"),
                "sigma_A_final": sigma_A,
                "traj5_err": trajerr,
                "wall_time": wall,
                "n_epochs_trained": len(losses),
            }
            print(f"  dt={dt:.0e}  {integ:<8s}  loss={losses[-1] if losses else float('inf'):.3e}  "
                  f"σ_A={sigma_A:.2e}  trajerr={trajerr:.3e}  blew_up={blew}  t={wall:.1f}s")
        print(f"  [dt={dt:.0e}] σ_J(median)={sigma_med:.2e}  RK4 limit dt·σ<2.785: stiff_factor={sigma_med*dt/2.785:.3f}\n")

    out_path = os.path.join(_REPO_ROOT, "results", "E8_robertson_v2.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E8 v2] saved to {out_path}")

if __name__ == "__main__":
    main()
