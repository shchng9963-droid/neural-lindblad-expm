"""
Integrators: expm, RK4, DOPRI5 (direct & adjoint via torchdiffeq), AHI,
plus an implicit BDF baseline (SciPy backed; non-differentiable, only
suitable for forward-only timing/accuracy measurements).
"""

from __future__ import annotations

from typing import Callable
import torch

C_RK4 = 2.8


# ============================================================
# Linear Liouvillian propagators (differentiable)
# ============================================================

def propagate_expm(L: torch.Tensor, v0: torch.Tensor, dt: float, n_steps: int = 1):
    P = torch.linalg.matrix_exp(dt * L)
    v = v0
    for _ in range(n_steps):
        v = P @ v
    return v


def propagate_rk4(L: torch.Tensor, v0: torch.Tensor, dt: float, n_steps: int):
    v = v0
    for _ in range(n_steps):
        k1 = L @ v
        k2 = L @ (v + 0.5 * dt * k1)
        k3 = L @ (v + 0.5 * dt * k2)
        k4 = L @ (v + dt * k3)
        v = v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return v


def propagate_dopri5_direct(L: torch.Tensor, v0: torch.Tensor, dt: float,
                             rtol: float = 1e-6, atol: float = 1e-8):
    """Adaptive Dormand-Prince via torchdiffeq with **direct** (non-adjoint)
    backprop -- gradients flow through the entire ODE solver tape."""
    from torchdiffeq import odeint

    def f(t, v):
        return L @ v

    t = torch.tensor([0.0, dt], dtype=v0.dtype, device=v0.device)
    out = odeint(f, v0, t, method="dopri5", rtol=rtol, atol=atol)
    return out[-1]


def propagate_dopri5_adjoint(L: torch.Tensor, v0: torch.Tensor, dt: float,
                              rtol: float = 1e-6, atol: float = 1e-8):
    """Adaptive Dormand-Prince with the adjoint method (memory efficient)."""
    from torchdiffeq import odeint_adjoint

    class _F(torch.nn.Module):
        def __init__(self, L_):
            super().__init__()
            self.L_ = L_

        def forward(self, t, v):
            return self.L_ @ v

    f = _F(L)
    t = torch.tensor([0.0, dt], dtype=v0.dtype, device=v0.device)
    out = odeint_adjoint(f, v0, t, method="dopri5", rtol=rtol, atol=atol,
                         adjoint_params=(L,))
    return out[-1]


# ============================================================
# Adaptive Hybrid Integrator (AHI)
# ============================================================

def ahi_propagate(L: torch.Tensor, v0: torch.Tensor, dt: float,
                  n_steps_rk4: int, sigma_max: torch.Tensor,
                  c_rk4: float = C_RK4, kappa: float = 5.0,
                  prop_expm: torch.Tensor | None = None):
    """AHI = alpha * expm + (1-alpha) * RK4, alpha = 0.5(1 + tanh(kappa*(s-1))).

    sigma_max may be a scalar tensor or float. Returns (v_pred, alpha_value).
    Optionally accepts a pre-computed expm propagator P = exp(dt L).
    """
    s_val = float(dt * float(sigma_max.detach() if torch.is_tensor(sigma_max)
                              else sigma_max) / c_rk4)
    alpha = 0.5 * (1.0 + torch.tanh(torch.tensor(kappa * (s_val - 1.0)))).item()

    if prop_expm is None:
        prop_expm = torch.linalg.matrix_exp(dt * L)
    v_e = prop_expm @ v0

    if alpha < 1.0 - 1e-9:
        v_r = propagate_rk4(L, v0, dt / n_steps_rk4, n_steps_rk4)
    else:
        v_r = v_e
    v = alpha * v_e + (1.0 - alpha) * v_r
    return v, alpha


# ============================================================
# Implicit BDF (SciPy, non-differentiable -- forward only)
# ============================================================

def propagate_bdf_forward(L: torch.Tensor, v0: torch.Tensor, dt: float,
                           rtol: float = 1e-6, atol: float = 1e-8):
    """BDF on the linear ODE dot v = L v. Returns torch tensor on v0's device.

    Not differentiable. Use only for accuracy/timing comparisons in the
    forward pass."""
    import numpy as np
    from scipy.integrate import solve_ivp

    L_np = L.detach().cpu().numpy()
    v0_np = v0.detach().cpu().numpy()

    def f(t, y):
        return L_np @ y

    def jac(t, y):
        return L_np

    sol = solve_ivp(f, (0.0, dt), v0_np, method="BDF", t_eval=[dt],
                    rtol=rtol, atol=atol, jac=jac)
    return torch.tensor(sol.y[:, -1], dtype=v0.dtype, device=v0.device)
