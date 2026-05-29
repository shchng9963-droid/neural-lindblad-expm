"""
Core utilities for Neural Lindblad experiments
================================================
- Liouvillian construction (real-doubled form)
- vec / unvec
- Reference systems (cavity, XXZ chain)
- Spectral norm via power iteration (warm-startable, differentiable)
- Trace distance, positivity, trace metrics
"""

from __future__ import annotations

import numpy as np
import torch

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Liouvillian (real-doubled)
# ============================================================

def build_liouvillian(H: torch.Tensor, V_list, d: int) -> torch.Tensor:
    """Build the Liouvillian superoperator as a real (2d^2 x 2d^2) matrix.
    Uses row-major vec; real-doubled = [[Re(L), -Im(L)], [Im(L), Re(L)]].
    """
    I = torch.eye(d, dtype=torch.complex128, device=H.device)
    L = -1j * (torch.kron(H, I) - torch.kron(I, H.T.contiguous()))
    for V in V_list:
        Vdag = V.conj().T
        VdV = Vdag @ V
        L = L + (
            torch.kron(V, V.conj().contiguous())
            - 0.5 * torch.kron(VdV, I)
            - 0.5 * torch.kron(I, VdV.T.contiguous())
        )
    m = d * d
    L_real = torch.zeros(2 * m, 2 * m, dtype=DTYPE, device=H.device)
    L_real[:m, :m] = L.real
    L_real[:m, m:] = -L.imag
    L_real[m:, :m] = L.imag
    L_real[m:, m:] = L.real
    return L_real


def vec_to_rho(v: torch.Tensor, d: int) -> torch.Tensor:
    m = d * d
    return (v[:m] + 1j * v[m:]).reshape(d, d)


def rho_to_vec(rho: torch.Tensor) -> torch.Tensor:
    flat = rho.reshape(-1)
    return torch.cat([flat.real, flat.imag])


# ============================================================
# Reference systems
# ============================================================

def make_cavity(d: int, omega: float = 2.0, kappa: float = 1.5,
                epsilon: float = 1.0, device=DEVICE) -> tuple:
    """Driven-dissipative cavity: H = w n + eps(a + a†), V = sqrt(k) a"""
    a = torch.zeros(d, d, dtype=torch.complex128, device=device)
    for n in range(1, d):
        a[n - 1, n] = np.sqrt(n)
    adag = a.conj().T
    n_op = adag @ a
    H = omega * n_op + epsilon * (a + adag)
    V = np.sqrt(kappa) * a
    return H, [V]


def make_xxz_chain(d: int, Jx: float = 1.0, Jy: float = 1.0,
                   Jz: float = 0.5, gamma: float = 1.0, device=DEVICE):
    """Heisenberg XXZ chain with boundary dissipation. d must be 2^N."""
    N = int(np.log2(d))
    assert 2 ** N == d, f"d={d} must be a power of 2"
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128, device=device)
    sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128, device=device)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=device)
    sp = torch.tensor([[0, 1], [0, 0]], dtype=torch.complex128, device=device)
    sm = torch.tensor([[0, 0], [1, 0]], dtype=torch.complex128, device=device)
    I2 = torch.eye(2, dtype=torch.complex128, device=device)

    def embed(op, site):
        result = torch.eye(1, dtype=torch.complex128, device=device)
        for i in range(N):
            result = torch.kron(result, op if i == site else I2)
        return result

    H = torch.zeros(d, d, dtype=torch.complex128, device=device)
    for i in range(N - 1):
        H = H + Jx * embed(sx, i) @ embed(sx, i + 1)
        H = H + Jy * embed(sy, i) @ embed(sy, i + 1)
        H = H + Jz * embed(sz, i) @ embed(sz, i + 1)
    V_list = [
        np.sqrt(gamma) * embed(sm, 0),
        np.sqrt(gamma) * embed(sp, N - 1),
        np.sqrt(0.5 * gamma) * embed(sz, N // 2),
    ]
    return H, V_list


def get_target(name: str, d: int, device=DEVICE):
    if name == "cavity":
        return make_cavity(d, device=device)
    if name == "xxz":
        return make_xxz_chain(d, device=device)
    raise ValueError(f"unknown system {name}")


# ============================================================
# Data generation
# ============================================================

def generate_trajectories(L_true: torch.Tensor, d: int, n_traj: int = 20,
                           n_times: int = 10, T: float = 5.0, seed: int = 0):
    """Generate exact trajectories using expm of L_true.
    Returns (data: (n_traj, n_times+1, 2d^2), times: (n_times+1,))."""
    g = torch.Generator(device=L_true.device).manual_seed(seed)
    m = 2 * d * d
    dt = T / n_times
    prop = torch.linalg.matrix_exp(dt * L_true)
    trajs = []
    for _ in range(n_traj):
        psi = torch.randn(d, dtype=torch.complex128, device=L_true.device,
                           generator=None)
        psi = psi / psi.norm()
        rho0 = torch.outer(psi, psi.conj())
        v = rho_to_vec(rho0)
        traj = [v]
        for _ in range(n_times):
            v = prop @ v
            traj.append(v)
        trajs.append(torch.stack(traj))
    times = torch.linspace(0, T, n_times + 1, device=L_true.device, dtype=DTYPE)
    return torch.stack(trajs), times


# ============================================================
# Spectral norm (power iteration, warm-startable)
# ============================================================

def power_iter_spectral_norm(L: torch.Tensor, n_iter: int = 5,
                              v_prev: torch.Tensor | None = None):
    m = L.shape[0]
    v = (torch.randn(m, dtype=L.dtype, device=L.device)
         if v_prev is None else v_prev.detach().clone())
    v = v / (v.norm() + 1e-30)
    LtL = L.T @ L
    for _ in range(n_iter):
        v_new = LtL @ v
        nrm = v_new.norm()
        v = v_new / nrm if nrm > 0 else (
            (lambda x: x / x.norm())(torch.randn(m, dtype=L.dtype, device=L.device)))
    return (L @ v).norm(), v


# ============================================================
# Quantum metrics
# ============================================================

def trace_distance(v_pred: torch.Tensor, v_true: torch.Tensor, d: int) -> float:
    """0.5 * ||rho_pred - rho_true||_1, returned as float."""
    diff = vec_to_rho(v_pred, d) - vec_to_rho(v_true, d)
    return 0.5 * torch.linalg.svdvals(diff).sum().real.item()


def density_eigenmin(v: torch.Tensor, d: int) -> float:
    """Smallest eigenvalue of the Hermitian part of unvec(v)."""
    rho = vec_to_rho(v, d)
    rho_h = 0.5 * (rho + rho.conj().T)
    return torch.linalg.eigvalsh(rho_h).min().real.item()


def trace_deviation(v: torch.Tensor, d: int) -> float:
    """|Tr(rho) - 1|."""
    rho = vec_to_rho(v, d)
    return abs(rho.diagonal().sum().real.item() - 1.0)
