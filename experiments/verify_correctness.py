"""Strict physics and numerical regression checks for the experiment code."""

import sys as _sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import time

import numpy as np
import torch

from neural_lindblad import (
    DEVICE,
    DTYPE,
    build_liouvillian,
    compute_spectral_norm_power_iter,
    make_driven_dissipative_cavity,
    make_spin_chain,
    propagate_expm,
    propagate_rk4,
    rho_to_vec,
    vec_to_rho,
)


def report(name, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}" + (f": {detail}" if detail else ""))
    return bool(passed)


checks = []

# With H=(omega/2)sigma_z, |0> is the higher-energy state and
# sigma_minus=|1><0|.  This is the convention used by the repository.
d = 2
omega = 1.0
gamma = 0.5
H = torch.tensor(
    [[omega / 2, 0], [0, -omega / 2]],
    dtype=torch.complex128,
    device=DEVICE,
)
sigma_minus = torch.tensor(
    [[0, 0], [1, 0]], dtype=torch.complex128, device=DEVICE
)
L = build_liouvillian(H, [np.sqrt(gamma) * sigma_minus], d)

rho_excited = torch.tensor(
    [[1, 0], [0, 0]], dtype=torch.complex128, device=DEVICE
)
drho = vec_to_rho(L @ rho_to_vec(rho_excited), d)
population_ok = (
    abs(drho[0, 0].real + gamma) < 1e-10
    and abs(drho[1, 1].real - gamma) < 1e-10
)
checks.append(
    report(
        "amplitude-damping populations",
        population_ok,
        f"d00={drho[0,0].real:.6g}, d11={drho[1,1].real:.6g}",
    )
)

rho_coh = torch.tensor(
    [[0, 1], [0, 0]], dtype=torch.complex128, device=DEVICE
)
drho_coh = vec_to_rho(L @ rho_to_vec(rho_coh), d)
expected_coh = -1j * omega - gamma / 2
coherence_ok = abs(drho_coh[0, 1] - expected_coh) < 1e-10
checks.append(
    report(
        "amplitude-damping coherence",
        coherence_ok,
        f"observed={drho_coh[0,1]}, expected={expected_coh}",
    )
)

d = 4
H_true, V_true = make_driven_dissipative_cavity(d)
L_true = build_liouvillian(H_true, V_true, d)
dt = 0.5
psi = torch.randn(d, dtype=torch.complex128, device=DEVICE)
psi = psi / psi.norm()
rho0 = torch.outer(psi, psi.conj())
v0 = rho_to_vec(rho0)
rho1 = vec_to_rho(propagate_expm(L_true, v0, dt), d)
trace_error = abs(float(rho1.trace().real.item()) - 1.0)
min_eig = float(torch.linalg.eigvalsh(0.5 * (rho1 + rho1.conj().T)).min().real.item())
herm_error = float((rho1 - rho1.conj().T).norm().item())
checks.append(report("expm trace preservation", trace_error < 1e-8, f"error={trace_error:.3e}"))
checks.append(report("expm positivity", min_eig > -1e-10, f"min_eig={min_eig:.3e}"))
checks.append(report("expm Hermiticity", herm_error < 1e-10, f"error={herm_error:.3e}"))

v_expm = propagate_expm(L_true, v0, dt)
v_rk4_100 = propagate_rk4(L_true, v0, dt / 100, 100)
v_rk4_1000 = propagate_rk4(L_true, v0, dt / 1000, 1000)
err_100 = float((v_rk4_100 - v_expm).norm().item())
err_1000 = float((v_rk4_1000 - v_expm).norm().item())
checks.append(
    report(
        "RK4 fourth-order convergence",
        err_1000 < err_100 / 1000,
        f"err100={err_100:.3e}, err1000={err_1000:.3e}",
    )
)

n_traj, n_times = 20, 10
t0 = time.time()
for _ in range(3):
    for _ in range(n_traj * n_times):
        _ = propagate_expm(L_true, v0, dt)
uncached = (time.time() - t0) / 3
t0 = time.time()
for _ in range(3):
    Phi = torch.linalg.matrix_exp(dt * L_true)
    for _ in range(n_traj * n_times):
        _ = Phi @ v0
cached = (time.time() - t0) / 3
checks.append(
    report(
        "cached propagator speed",
        cached < uncached,
        f"uncached={uncached:.4f}s, cached={cached:.4f}s",
    )
)

rho_a = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
rho_b = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
rho_a[0, 0] = 1
rho_b[1, 1] = 1
td = float(0.5 * torch.linalg.svdvals(rho_a - rho_b).sum().real.item())
checks.append(report("trace distance", abs(td - 1.0) < 1e-10, f"TD={td:.6g}"))

sigma_svd = float(torch.linalg.svdvals(L_true)[0].item())
torch.manual_seed(1234)
sigma_power, _ = compute_spectral_norm_power_iter(L_true, n_iter=100)
rel_error = abs(float(sigma_power.item()) - sigma_svd) / sigma_svd
checks.append(report("spectral-norm power iteration", rel_error < 0.01, f"rel_error={rel_error:.3e}"))

# Exercise the moderate-dimensional constructor as a final shape/device check.
H16, V16 = make_spin_chain(16)
L16 = build_liouvillian(H16, V16, 16)
checks.append(report("d=16 Liouvillian shape", tuple(L16.shape) == (512, 512), str(tuple(L16.shape))))

passed = all(checks)
print(f"All checks passed: {passed}")
raise SystemExit(0 if passed else 1)