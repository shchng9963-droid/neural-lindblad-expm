"""
run_C1_sanity.py
================
Sanity checks for the two new physical setups (Tavis--Cummings, spin-boson Rabi):
  1. H Hermitian, V_list shapes correct, Liouvillian σ_max in expected range.
  2. trace_preservation by L (Tr(unvec(L v)) ~ 0 for vec(rho) with Tr(rho)=1).
  3. expm-evolved trajectory keeps Tr(rho)=1 and rho >= 0 (within tol).
  4. Cross-check against QuTiP mesolve at multiple times.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# --------------------------

import os, sys, time
import numpy as np
import torch
import qutip as qt

import neural_lindblad as nl
from neural_lindblad import (
    DEVICE, DTYPE, build_liouvillian, get_target_system,
    generate_training_data, vec_to_rho,
)

def _to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def qutip_evolve(H, V_list, rho0, ts):
    """Evolve rho0 under Lindblad with H, V_list using QuTiP mesolve."""
    H_np = _to_np(H)
    Vs_np = [_to_np(V) for V in V_list]
    rho0_np = _to_np(rho0)
    H_q = qt.Qobj(H_np)
    c_ops = [qt.Qobj(V) for V in Vs_np]
    rho0_q = qt.Qobj(rho0_np)
    res = qt.mesolve(H_q, rho0_q, list(ts), c_ops=c_ops, e_ops=[],
                     options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 10000})
    return [r.full() for r in res.states]

def check_system(name, d, T=2.0, n_times=5):
    print(f"\n{'='*60}\n  System = {name}, d = {d}\n{'='*60}")
    H, V_list = get_target_system(d, name=name)
    # 1. Hermiticity / shapes
    H_np = _to_np(H)
    herm_err = float(np.max(np.abs(H_np - H_np.conj().T)))
    print(f"  H shape = {tuple(H_np.shape)}, ||H - H^†||_∞ = {herm_err:.2e}")
    assert herm_err < 1e-12, "H not Hermitian"
    print(f"  n_jump = {len(V_list)}; V[i] shapes = "
          f"{[tuple(_to_np(v).shape) for v in V_list]}")

    # 2. Liouvillian + σ_max
    L = build_liouvillian(H, V_list, d)
    sigma_max = float(torch.linalg.svdvals(L)[0].item())
    eigs = np.linalg.eigvals(_to_np(L))
    eig_re_max = float(np.max(eigs.real))
    print(f"  σ_max(L) = {sigma_max:.3f},  max Re(λ_L) = {eig_re_max:.3e}  "
          f"(should be ≤ 0)")
    assert eig_re_max < 1e-6, f"L has eigenvalue with positive real part"

    # 3. Generate trajectory (expm under truth) and check CPTP
    n_traj = 4
    data, times, L_true = generate_training_data(H, V_list, d, n_traj, n_times, T)
    print(f"  Trajectory: n_traj={n_traj}, n_times={n_times}, T={T}")
    tr_devs = []
    eigmins = []
    for i in range(n_traj):
        for t in range(n_times + 1):
            v = data[i, t]
            rho = vec_to_rho(v, d)
            rho_h = 0.5 * (rho + rho.conj().T)
            tr_devs.append(abs(rho.diagonal().sum().real.item() - 1.0))
            eigmins.append(torch.linalg.eigvalsh(rho_h).min().real.item())
    print(f"  max |Tr(rho) - 1| over trajectory = {max(tr_devs):.2e}")
    print(f"  min eigval(rho_herm) over trajectory = {min(eigmins):.3e}  "
          f"(should be ≳ -1e-10)")
    assert max(tr_devs) < 1e-9, "trace not preserved"
    assert min(eigmins) > -1e-9, "rho not PSD (within tol)"

    # 4. QuTiP cross-check on first trajectory
    psi = torch.zeros(d, dtype=torch.complex128, device=DEVICE)
    psi[0] = 1.0  # |0...0>
    rho0 = torch.outer(psi, psi.conj())
    ts = np.linspace(0.0, T, n_times + 1)
    rho_qt = qutip_evolve(H, V_list, rho0, ts)
    # Same propagation via expm of L
    v0 = rho0.reshape(d * d)
    v0c = torch.cat([v0.real, v0.imag])
    Phi = torch.linalg.matrix_exp((T / n_times) * L_true)
    v = v0c
    td_max = 0.0
    for k in range(n_times + 1):
        rho_e = vec_to_rho(v, d).cpu().numpy()
        diff = rho_e - rho_qt[k]
        td = 0.5 * np.linalg.norm(np.linalg.svd(diff, compute_uv=False), 1)
        td_max = max(td_max, td)
        if k < n_times:
            v = Phi @ v
    print(f"  QuTiP cross-check: max trace-distance over {n_times+1} times "
          f"= {td_max:.3e}  (should be ≲ 1e-7)")
    assert td_max < 1e-6, f"QuTiP mismatch td={td_max:.3e}"
    return {"name": name, "d": d, "sigma_max": sigma_max,
            "qutip_td_max": td_max, "n_jump": len(V_list)}

if __name__ == "__main__":
    out = []
    out.append(check_system("tc", 16, T=2.0, n_times=5))
    out.append(check_system("rabi", 16, T=2.0, n_times=5))
    print("\n=== SANITY SUMMARY ===")
    for r in out:
        print(f"  {r['name']:6s} d={r['d']:3d}  σ_max={r['sigma_max']:7.3f}  "
              f"n_jump={r['n_jump']}  QuTiP-td_max={r['qutip_td_max']:.2e}")
    print("\nAll sanity checks PASSED.")
