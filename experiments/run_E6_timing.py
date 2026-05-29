"""
E6: d=32 forward timing + Krylov sketch
========================================
Validate the O(d^6) scaling claim and quantify when expm becomes prohibitive.
Forward propagation only (no training) — timing the per-step cost of each method.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import sys, os, time, json
import torch
import numpy as np
from v2.core import build_liouvillian, get_target, DEVICE, DTYPE
from v2.integrators import propagate_expm, propagate_rk4, ahi_propagate, C_RK4

def time_op(fn, n_warmup=2, n_iter=5):
    for _ in range(n_warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iter):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) / n_iter

def krylov_step(L, v0, dt, m=20):
    """Arnoldi-Lanczos style Krylov approximation to exp(dt L) v.
    Builds an m-dim Krylov subspace, projects, expm on small matrix.
    """
    n = v0.shape[0]
    V = torch.zeros(n, m + 1, dtype=DTYPE, device=DEVICE)
    H = torch.zeros(m + 1, m, dtype=DTYPE, device=DEVICE)
    beta = v0.norm()
    if beta < 1e-30:
        return v0
    V[:, 0] = v0 / beta
    for j in range(m):
        w = L @ V[:, j]
        for i in range(j + 1):
            H[i, j] = (V[:, i] @ w)
            w = w - H[i, j] * V[:, i]
        H[j + 1, j] = w.norm()
        if H[j + 1, j] < 1e-12:
            m = j + 1
            break
        V[:, j + 1] = w / H[j + 1, j]
    Hsmall = H[:m, :m]
    eHe = torch.linalg.matrix_exp(dt * Hsmall)[:, 0]
    out = beta * (V[:, :m] @ eHe)
    return out

def main():
    out = {}
    dims = [4, 8, 16, 24, 32]
    dt = 0.5
    for d in dims:
        H, V = get_target("cavity", d, device=DEVICE)
        L = build_liouvillian(H, V, d)
        v0 = torch.randn(2 * d * d, dtype=DTYPE, device=DEVICE)
        v0 = v0 / v0.norm()
        sigma_max = float(torch.linalg.svdvals(L)[0])
        n_steps_rk4 = max(4, int(np.ceil(dt * sigma_max / C_RK4)) * 2)

        # expm: precompute then apply
        def fn_expm():
            P = torch.linalg.matrix_exp(dt * L)
            return P @ v0
        # rk4
        def fn_rk4():
            return propagate_rk4(L, v0, dt / n_steps_rk4, n_steps_rk4)
        # krylov m=10, 20
        def fn_kry10():
            return krylov_step(L, v0, dt, m=min(10, 2 * d * d - 1))
        def fn_kry20():
            return krylov_step(L, v0, dt, m=min(20, 2 * d * d - 1))

        t_expm = time_op(fn_expm)
        t_rk4 = time_op(fn_rk4)
        t_kry10 = time_op(fn_kry10)
        t_kry20 = time_op(fn_kry20)

        # Accuracy of Krylov vs expm
        with torch.no_grad():
            P = torch.linalg.matrix_exp(dt * L)
            v_true = P @ v0
            v_k10 = krylov_step(L, v0, dt, m=min(10, 2 * d * d - 1))
            v_k20 = krylov_step(L, v0, dt, m=min(20, 2 * d * d - 1))
            err_k10 = (v_k10 - v_true).norm().item() / v_true.norm().item()
            err_k20 = (v_k20 - v_true).norm().item() / v_true.norm().item()

        out[str(d)] = dict(
            d=d, sigma_max=sigma_max, n_steps_rk4=n_steps_rk4,
            t_expm=t_expm, t_rk4=t_rk4,
            t_kry10=t_kry10, t_kry20=t_kry20,
            err_kry10=err_k10, err_kry20=err_k20,
            d2=d * d, d4=d ** 4, d6=d ** 6,
        )
        print(f"d={d:3d}  σ={sigma_max:6.2f}  expm={t_expm*1e3:7.2f}ms  rk4={t_rk4*1e3:7.2f}ms  "
              f"kry10={t_kry10*1e3:6.2f}ms (err={err_k10:.2e})  kry20={t_kry20*1e3:6.2f}ms (err={err_k20:.2e})")

    out_path = os.path.join(_REPO_ROOT, "results", "E6_timing.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E6] saved to {out_path}")

if __name__ == "__main__":
    main()
