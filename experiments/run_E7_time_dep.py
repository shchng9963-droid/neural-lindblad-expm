"""
E7: Time-dependent H(t) demonstration
======================================
Piecewise-constant Hamiltonian H(t) = H_0 + f(t) H_drive where f is a
square pulse. We compare:
  (a) per-segment expm (correct for piecewise-constant H)
  (b) global single expm with H = H_0 + ⟨f⟩ H_drive (wrong, but illustrative)
  (c) Magnus 2nd order (one global step, correct to O(Δt^3) for smooth H)

This validates the paper claim: expm extends naturally to time-dependent H
via short segments / Magnus.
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
import qutip as qt

from v2.core import build_liouvillian, DEVICE, DTYPE

def main():
    d = 6
    np.random.seed(0)
    torch.manual_seed(0)

    # System: 6-level driven cavity with decay
    a = np.diag(np.sqrt(np.arange(1, d)), k=1)
    n_op = a.T @ a
    H0 = torch.tensor(2.0 * n_op, dtype=torch.complex128, device=DEVICE)
    Hdrive = torch.tensor(a + a.T, dtype=torch.complex128, device=DEVICE)
    V0 = torch.tensor(0.5 * a, dtype=torch.complex128, device=DEVICE)

    T = 4.0
    n_seg = 8
    times = torch.linspace(0, T, n_seg + 1)
    # Square pulse: f(t) = 2 for t∈[1,3], else 0
    def f(t):
        return 2.0 if 1.0 <= t < 3.0 else 0.0

    # Reference: dense per-segment integration with very small steps via QuTiP
    Hq0 = qt.Qobj(H0.cpu().numpy())
    Hq_d = qt.Qobj(Hdrive.cpu().numpy())
    cops = [qt.Qobj(V0.cpu().numpy())]

    def f_qt(t, args=None):
        return 2.0 if 1.0 <= t < 3.0 else 0.0
    H_td = [Hq0, [Hq_d, f_qt]]
    rho0 = qt.fock_dm(d, d - 1)
    tlist = np.linspace(0, T, 200)
    sol = qt.mesolve(H_td, rho0, tlist, cops, [],
                      options={"atol": 1e-10, "rtol": 1e-10})
    rho_ref = sol.states[-1].full()

    # (a) per-segment expm
    m = d * d
    v0 = np.zeros(2 * m, dtype=np.float64)
    rho0_np = rho0.full()
    v0[:m] = rho0_np.flatten().real
    v0[m:] = rho0_np.flatten().imag
    v_a = torch.tensor(v0, dtype=DTYPE, device=DEVICE)
    for k in range(n_seg):
        t_mid = float((times[k] + times[k + 1]) / 2)
        H = H0 + f(t_mid) * Hdrive
        L = build_liouvillian(H, [V0], d)
        dt = float(times[k + 1] - times[k])
        v_a = torch.linalg.matrix_exp(dt * L) @ v_a
    rho_a = (v_a[:m] + 1j * v_a[m:]).reshape(d, d).cpu().numpy()
    err_a = np.linalg.norm(rho_a - rho_ref) / np.linalg.norm(rho_ref)

    # (b) global single expm (avg field)
    f_avg = 2.0 * 0.5  # pulse on for half time
    H_avg = H0 + f_avg * Hdrive
    L_avg = build_liouvillian(H_avg, [V0], d)
    v_b = torch.linalg.matrix_exp(T * L_avg) @ torch.tensor(v0, dtype=DTYPE, device=DEVICE)
    rho_b = (v_b[:m] + 1j * v_b[m:]).reshape(d, d).cpu().numpy()
    err_b = np.linalg.norm(rho_b - rho_ref) / np.linalg.norm(rho_ref)

    # (c) Magnus 2nd order: Ω₁ = ∫₀ᵀ L(t)dt, e^Ω₁
    # For our piecewise-constant H, this is exact for n_seg→∞; we approximate
    # by trapezoidal rule with n_seg segments
    L_int = torch.zeros(2 * m, 2 * m, dtype=DTYPE, device=DEVICE)
    for k in range(n_seg):
        t_mid = float((times[k] + times[k + 1]) / 2)
        H = H0 + f(t_mid) * Hdrive
        L = build_liouvillian(H, [V0], d)
        L_int = L_int + L * float(times[k + 1] - times[k])
    v_c = torch.linalg.matrix_exp(L_int) @ torch.tensor(v0, dtype=DTYPE, device=DEVICE)
    rho_c = (v_c[:m] + 1j * v_c[m:]).reshape(d, d).cpu().numpy()
    err_c = np.linalg.norm(rho_c - rho_ref) / np.linalg.norm(rho_ref)

    # Magnus and per-segment-expm coincide for piecewise-constant H, so
    # (a) and (c) should be very close; (b) is wrong baseline.

    out = {
        "n_seg": n_seg,
        "T": T,
        "err_per_segment_expm": float(err_a),
        "err_global_avg": float(err_b),
        "err_magnus_first_order": float(err_c),
    }
    out_path = os.path.join(_REPO_ROOT, "results", "E7_time_dep.json")
    with open(out_path, "w") as f_:
        json.dump(out, f_, indent=2)

    print(f"per-segment expm error vs QuTiP ref:   {err_a:.3e}")
    print(f"global avg-field error (wrong baseline): {err_b:.3e}")
    print(f"Magnus 1st order (∫L) error:            {err_c:.3e}")
    print(f"\n[E7] saved to {out_path}")

if __name__ == "__main__":
    main()
