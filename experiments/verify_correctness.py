"""
Verification script: check correctness of Neural Lindblad experiment code.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
# --------------------------

import torch
import numpy as np
import sys
import time
from neural_lindblad import *

print("="*60)
print("VERIFICATION 1: Liouvillian construction correctness")
print("="*60)

# Build a simple 2-level system and verify against known formula
d = 2
omega = 1.0
gamma = 0.5

# Manual construction: H = omega/2 * sigma_z, V = sqrt(gamma) * sigma_minus
H = torch.tensor([[omega/2, 0], [0, -omega/2]], dtype=torch.complex128, device=DEVICE)
sm = torch.tensor([[0, 0], [1, 0]], dtype=torch.complex128, device=DEVICE)
V = np.sqrt(gamma) * sm

L = build_liouvillian(H, [V], d)

# Verify: apply L to vec(|1><1|)
rho_excited = torch.tensor([[0, 0], [0, 1]], dtype=torch.complex128, device=DEVICE)
v_excited = rho_to_vec(rho_excited)
dv = L @ v_excited
drho = vec_to_rho(dv, d)

# Expected: V = sqrt(gamma)*|0><1|, so V|1> = sqrt(gamma)|0>
# drho/dt for rho=|1><1|: V rho V† - 1/2{V†V, rho} = gamma|0><0| - gamma|1><1|
print(f"drho for |1><1| state:")
print(f"  drho[0,0] = {drho[0,0].real:.4f} (expected: {gamma:.4f})")
print(f"  drho[1,1] = {drho[1,1].real:.4f} (expected: {-gamma:.4f})")
print(f"  Correct: {abs(drho[0,0].real - gamma) < 1e-10 and abs(drho[1,1].real + gamma) < 1e-10}")

# Check off-diagonal: for rho = |0><1|, drho/dt = -i*omega*|0><1| - gamma/2*|0><1|
rho_coh = torch.tensor([[0, 1], [0, 0]], dtype=torch.complex128, device=DEVICE)
v_coh = rho_to_vec(rho_coh)
dv_coh = L @ v_coh
drho_coh = vec_to_rho(dv_coh, d)
expected_01 = (-1j*omega - gamma/2)
print(f"  drho[0,1] = {drho_coh[0,1]:.6f} (expected: {expected_01:.6f})")
print(f"  Correct: {abs(drho_coh[0,1] - expected_01) < 1e-10}")

print("\n" + "="*60)
print("VERIFICATION 2: CPTP preservation by expm")
print("="*60)

d = 4
H_true, V_true = make_driven_dissipative_cavity(d)
L_true = build_liouvillian(H_true, V_true, d)
dt = 0.5

# Start from a valid density matrix
psi = torch.randn(d, dtype=torch.complex128, device=DEVICE)
psi = psi / psi.norm()
rho0 = torch.outer(psi, psi.conj())
v0 = rho_to_vec(rho0)

# Propagate with expm
v1 = propagate_expm(L_true, v0, dt, n_steps=1)
rho1 = vec_to_rho(v1, d)

# Check trace preservation
tr0 = rho0.trace().real.item()
tr1 = rho1.trace().real.item()
print(f"Trace before: {tr0:.10f}")
print(f"Trace after:  {tr1:.10f}")
print(f"Trace preserved: {abs(tr1 - 1.0) < 1e-8}")

# Check positivity (eigenvalues >= 0)
eigvals = torch.linalg.eigvalsh(rho1).real
min_eig = eigvals.min().item()
print(f"Min eigenvalue after propagation: {min_eig:.2e}")
print(f"Positive: {min_eig > -1e-10}")

# Check Hermiticity
herm_err = (rho1 - rho1.conj().T).norm().item()
print(f"Hermiticity error: {herm_err:.2e}")
print(f"Hermitian: {herm_err < 1e-10}")

print("\n" + "="*60)
print("VERIFICATION 3: RK4 vs expm accuracy")
print("="*60)

# Compare RK4 with many steps to expm (should agree)
v_expm = propagate_expm(L_true, v0, dt, n_steps=1)
v_rk4_100 = propagate_rk4(L_true, v0, dt/100, 100)
v_rk4_1000 = propagate_rk4(L_true, v0, dt/1000, 1000)

err_100 = (v_rk4_100 - v_expm).norm().item()
err_1000 = (v_rk4_1000 - v_expm).norm().item()
print(f"RK4(100 steps) vs expm error: {err_100:.2e}")
print(f"RK4(1000 steps) vs expm error: {err_1000:.2e}")
print(f"Convergence ratio (should be ~10^4 for RK4): {err_100/err_1000:.1f}")

print("\n" + "="*60)
print("VERIFICATION 4: CRITICAL TIMING BUG CHECK")
print("="*60)

# Current code: computes matrix_exp INSIDE the loop (200 times per epoch)
n_traj, n_times = 20, 10

# Method A: expm computed every time (current code)
t0 = time.time()
for rep in range(5):
    for i in range(n_traj):
        for t in range(n_times):
            v_pred = propagate_expm(L_true, v0, dt, n_steps=1)
t_current = (time.time() - t0) / 5

# Method B: expm computed once, reused (correct approach)
t0 = time.time()
for rep in range(5):
    prop = torch.linalg.matrix_exp(dt * L_true)
    for i in range(n_traj):
        for t in range(n_times):
            v_pred = prop @ v0
t_fixed = (time.time() - t0) / 5

print(f"Current code (expm per call): {t_current*1000:.1f} ms per epoch")
print(f"Fixed code (expm once):       {t_fixed*1000:.1f} ms per epoch")
print(f"Speedup from fix: {t_current/t_fixed:.1f}x")
print(f"\n*** BUG: expm is computed {n_traj*n_times} times per epoch instead of once! ***")

# Now test at d=16
print("\n--- Same test at d=16 ---")
d16 = 16
H16, V16 = make_spin_chain(d16)
L16 = build_liouvillian(H16, V16, d16)
m16 = 2 * d16 * d16
v0_16 = torch.randn(m16, dtype=DTYPE, device=DEVICE)

t0 = time.time()
for i in range(10):
    _ = propagate_expm(L16, v0_16, 0.4, n_steps=1)
t_expm_10 = time.time() - t0

t0 = time.time()
prop16 = torch.linalg.matrix_exp(0.4 * L16)
for i in range(100):
    _ = prop16 @ v0_16
t_matvec_100 = time.time() - t0

t0 = time.time()
for i in range(10):
    _ = propagate_rk4(L16, v0_16, 0.04, 10)
t_rk4_10 = time.time() - t0

print(f"d=16: 10x expm calls: {t_expm_10*1000:.1f} ms")
print(f"d=16: 1x expm + 100x matvec: {t_matvec_100*1000:.1f} ms")
print(f"d=16: 10x RK4(10 steps): {t_rk4_10*1000:.1f} ms")
print(f"Single expm cost: {t_expm_10/10*1000:.2f} ms")
print(f"Single matvec cost: {t_matvec_100/100*1000:.2f} ms")
print(f"Single RK4(10) cost: {t_rk4_10/10*1000:.2f} ms")

print("\n" + "="*60)
print("VERIFICATION 5: Trace distance computation")
print("="*60)

d = 4
rho_0 = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
rho_0[0,0] = 1.0
rho_1 = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
rho_1[1,1] = 1.0
diff = rho_0 - rho_1
td = 0.5 * torch.linalg.svdvals(diff).sum().real.item()
print(f"TD(|0><0|, |1><1|) = {td:.6f} (expected: 1.0)")
print(f"Correct: {abs(td - 1.0) < 1e-6}")

print("\n" + "="*60)
print("VERIFICATION 6: sigma_max via power iteration vs SVD")
print("="*60)

sigma_svd = torch.linalg.svdvals(L_true)[0].item()
sigma_power, _ = compute_spectral_norm_power_iter(L_true, n_iter=20)
print(f"sigma_max (SVD):   {sigma_svd:.6f}")
print(f"sigma_max (power): {sigma_power.item():.6f}")
print(f"Relative error: {abs(sigma_power.item() - sigma_svd)/sigma_svd:.2e}")
print(f"Accurate (< 1%): {abs(sigma_power.item() - sigma_svd)/sigma_svd < 0.01}")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print("""
CRITICAL BUG FOUND:
  propagate_expm() computes torch.linalg.matrix_exp() on EVERY call.
  In the training loop, it's called n_traj * n_times = 200 times per epoch.
  But since L doesn't change within an epoch, expm should be computed ONCE.
  
  This makes expm appear MUCH slower than it actually is.
  The reported timing comparison (expm vs RK4) is INVALID.
  
  FIX: Compute prop = matrix_exp(dt * L) once per epoch, then use prop @ v.
""")
