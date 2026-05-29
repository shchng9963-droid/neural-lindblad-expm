"""
E12: QuTiP mesolve baseline timing
===================================
Compare native QuTiP mesolve (Fortran-backed adaptive) on the same cavity
systems for context.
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
import numpy as np
import torch
import qutip as qt

from v2.core import get_target, build_liouvillian, DEVICE

def to_qutip(H, V_list, d):
    H_np = H.detach().cpu().numpy()
    Hq = qt.Qobj(H_np)
    cops = [qt.Qobj(V.detach().cpu().numpy()) for V in V_list]
    return Hq, cops

def main():
    out = {}
    dims = [4, 8, 16, 24, 32]
    T = 5.0
    n_times = 10
    tlist = np.linspace(0, T, n_times + 1)
    for d in dims:
        H, V = get_target("cavity", d, device=DEVICE)
        Hq, cops = to_qutip(H, V, d)
        rho0 = qt.fock_dm(d, 0)

        # warmup
        _ = qt.mesolve(Hq, rho0, tlist, cops, [],
                       options={"atol": 1e-8, "rtol": 1e-6})

        n_iter = 5
        t0 = time.time()
        for _ in range(n_iter):
            sol = qt.mesolve(Hq, rho0, tlist, cops, [],
                             options={"atol": 1e-8, "rtol": 1e-6})
        t_mesolve = (time.time() - t0) / n_iter

        # Verify final state matches our expm
        L = build_liouvillian(H, V, d)
        m = d * d
        with torch.no_grad():
            P = torch.linalg.matrix_exp(T * L)
            v0 = torch.zeros(2 * m, dtype=torch.float64, device=DEVICE)
            v0[0] = 1.0   # ρ = |0><0| in row-major has rho[0,0]=1 at index 0
            v_T = P @ v0
            rho_T = (v_T[:m] + 1j * v_T[m:]).reshape(d, d).cpu().numpy()
        rho_qt = sol.states[-1].full()
        err = np.linalg.norm(rho_T - rho_qt) / np.linalg.norm(rho_qt)

        out[str(d)] = dict(d=d, t_mesolve=t_mesolve, agreement=float(err))
        print(f"d={d:3d}  qutip mesolve = {t_mesolve*1e3:8.2f} ms / trajectory  "
              f"agreement err vs expm = {err:.2e}")

    out_path = os.path.join(_REPO_ROOT, "results", "E12_qutip.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[E12] saved to {out_path}")

if __name__ == "__main__":
    main()
