"""
E5: Implicit / stiff SciPy baselines (BDF, Radau, LSODA)
=========================================================
For the cavity Liouvillian at d ∈ {4, 8, 16, 32} we propagate
ρ(0) → ρ(T) by 1 full step (T=5) and compare against the expm
reference, measuring:
  - wall time
  - trace distance vs expm reference
across:
  - expm        (reference, dense matrix exponential)
  - RK4         (n_steps from E6 setup)
  - SciPy BDF   (implicit, variable order)
  - SciPy Radau (implicit RK, 5th order, L-stable)
  - SciPy LSODA (Adams/BDF auto)

This contextualizes the ‘why expm and not an implicit solver’ point:
implicit baselines are fine on a single forward pass, but they do not
provide differentiable propagators of the form ∂(e^{Lt})/∂L that the
training loop needs.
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

from v2.core import (
    DTYPE, build_liouvillian, get_target,
    rho_to_vec, vec_to_rho, trace_distance,
)

def time_method(fn, n_warm=1, n_runs=3):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_runs):
        t0 = time.time()
        fn()
        ts.append(time.time() - t0)
    return float(np.median(ts))

def main():
    out = {}
    Ds = [4, 8, 16, 32]
    T = 5.0
    n_traj_test = 5  # eval set
    seed = 42

    for d in Ds:
        print(f"\n=== d={d} ===", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        H, V_list = get_target("cavity", d, device=torch.device("cpu"))
        L_torch = build_liouvillian(H, V_list, d).double()
        L_np = L_torch.numpy()
        sigma_max = float(np.linalg.svd(L_np, compute_uv=False)[0])
        m = 2 * d * d

        # build initial states
        rng = np.random.default_rng(seed)
        v0_list = []
        for _ in range(n_traj_test):
            psi = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            psi /= np.linalg.norm(psi)
            rho0 = np.outer(psi, psi.conj())
            v0 = np.concatenate([rho0.flatten().real, rho0.flatten().imag])
            v0_list.append(v0)
        v0s = np.stack(v0_list)  # (n_traj, m)

        # reference: expm
        prop = torch.linalg.matrix_exp(T * L_torch).numpy()
        v_ref = v0s @ prop.T  # (n_traj, m)

        # ---------- expm timing ----------
        def run_expm():
            P = torch.linalg.matrix_exp(T * L_torch).numpy()
            return v0s @ P.T

        t_expm = time_method(run_expm)
        # error vs itself = 0
        td_expm = 0.0

        # ---------- RK4 timing & error ----------
        n_steps = max(d, 8)
        h = T / n_steps

        def run_rk4():
            v = v0s.copy()
            for _ in range(n_steps):
                k1 = v @ L_np.T
                k2 = (v + 0.5 * h * k1) @ L_np.T
                k3 = (v + 0.5 * h * k2) @ L_np.T
                k4 = (v + h * k3) @ L_np.T
                v = v + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            return v

        t_rk4 = time_method(run_rk4)
        v_rk4 = run_rk4()
        td_rk4 = float(np.mean([
            trace_distance(torch.from_numpy(v_rk4[k]),
                           torch.from_numpy(v_ref[k]), d)
            for k in range(n_traj_test)
        ]))

        # ---------- SciPy implicit / stiff solvers ----------
        jac_callable = lambda t, v: L_np  # constant Jacobian

        def make_runner(method, rtol, atol, jac_kind="callable"):
            def run():
                outs = []
                for k in range(n_traj_test):
                    kwargs = dict(method=method, rtol=rtol, atol=atol,
                                  t_eval=[T], vectorized=False)
                    if jac_kind == "array":
                        kwargs["jac"] = L_np
                    elif jac_kind == "callable":
                        kwargs["jac"] = jac_callable
                    sol = solve_ivp(
                        lambda t, v: L_np @ v, (0, T), v0s[k], **kwargs,
                    )
                    outs.append(sol.y[:, -1])
                return np.stack(outs)
            return run

        scipy_results = {}
        # LSODA wants a callable jac; BDF/Radau accept array.
        for label, method, rtol, atol, jac_kind in [
            ("bdf",        "BDF",   1e-9, 1e-12, "array"),
            ("radau",      "Radau", 1e-9, 1e-12, "array"),
            ("lsoda",      "LSODA", 1e-9, 1e-12, "callable"),
            ("dopri5",     "RK45",  1e-9, 1e-12, "none"),
        ]:
            run_fn = make_runner(method, rtol, atol, jac_kind=jac_kind)
            try:
                t_med = time_method(run_fn, n_warm=1, n_runs=3)
                v_out = run_fn()
                td = float(np.mean([
                    trace_distance(torch.from_numpy(v_out[k]),
                                   torch.from_numpy(v_ref[k]), d)
                    for k in range(n_traj_test)
                ]))
                scipy_results[label] = {"t": t_med, "td": td}
                print(f"  {label:<6s}  t={t_med:.4f}s  td={td:.3e}", flush=True)
            except Exception as e:
                scipy_results[label] = {"t": float("nan"), "td": float("nan"),
                                        "error": str(e)}
                print(f"  {label:<6s}  FAILED: {e}", flush=True)

        out[str(d)] = {
            "d": d,
            "sigma_max": sigma_max,
            "n_steps_rk4": n_steps,
            "t_expm": t_expm, "td_expm": td_expm,
            "t_rk4":  t_rk4,  "td_rk4":  td_rk4,
            **{f"t_{k}":  v["t"]  for k, v in scipy_results.items()},
            **{f"td_{k}": v["td"] for k, v in scipy_results.items()},
        }
        print(f"  expm    t={t_expm:.4f}s  td=0", flush=True)
        print(f"  rk4     t={t_rk4:.4f}s  td={td_rk4:.3e}", flush=True)

    out_path = os.path.join(_REPO_ROOT, "results",
                             "E5_implicit_baseline.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E5] saved to {out_path}")

if __name__ == "__main__":
    main()
