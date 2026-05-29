"""
Unified training loop for Neural Lindblad models.

Supports integrators: expm, rk4, dopri5_direct, dopri5_adjoint, ahi.
Tracks: loss, sigma_max, trace_distance, alpha (AHI), lambda_min(rho),
|Tr(rho)-1|, wall time, gradient norm.
"""

from __future__ import annotations

import time
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import torch

from .core import (
    DEVICE, DTYPE,
    build_liouvillian, get_target, generate_trajectories,
    power_iter_spectral_norm, trace_distance, density_eigenmin, trace_deviation,
    vec_to_rho,
)
from .integrators import (
    C_RK4, propagate_expm, propagate_rk4,
    propagate_dopri5_direct, propagate_dopri5_adjoint,
    ahi_propagate,
)
from .model import NeuralLindblad


# ============================================================
# Config
# ============================================================

@dataclass
class TrainConfig:
    # System
    system: str = "cavity"          # cavity | xxz
    d: int = 4
    # Data
    n_traj: int = 20
    n_times: int = 10
    T: float = 5.0
    # Integrator
    integrator: str = "expm"        # expm | rk4 | dopri5_direct | dopri5_adjoint | ahi
    n_steps_rk4: Optional[int] = None  # if None, auto from sigma_ref
    rtol: float = 1e-6
    atol: float = 1e-8
    # Regularization
    use_sar: bool = False
    sar_lambda: float = 0.01
    sar_beta: float = 5.0
    sar_kappa_curr: float = 2.0     # curriculum exponent
    # AHI
    ahi_kappa: float = 5.0
    # Optimization
    epochs: int = 200
    lr: float = 1e-2
    weight_decay: float = 1e-5
    grad_clip: Optional[float] = None  # set per integrator below if None
    seed: int = 42
    # Diagnostics
    val_every: int = 10
    track_positivity: bool = True
    verbose: bool = True


@dataclass
class TrainResult:
    config: dict = field(default_factory=dict)
    sigma_true: float = 0.0
    sigma_ref: float = 0.0
    n_steps_rk4: int = 0
    losses: list = field(default_factory=list)
    sigmas: list = field(default_factory=list)
    alphas: list = field(default_factory=list)
    grad_norms: list = field(default_factory=list)
    trace_distances: list = field(default_factory=list)
    eigmin_history: list = field(default_factory=list)   # (epoch, lam_min)
    tracedev_history: list = field(default_factory=list)
    wall_time: float = 0.0
    final_trace_distance: float = float("nan")
    max_sigma: float = 0.0


# ============================================================
# Training
# ============================================================

def _default_grad_clip(integrator: str, override: Optional[float]):
    if override is not None:
        return override
    return {
        "rk4": 1.0,
        "dopri5_direct": 1.0,
        "dopri5_adjoint": 1.0,
    }.get(integrator, None)


def _step_predict(L, v0, integrator, dt, n_steps_rk4, sigma_max,
                  prop_expm=None, rtol=1e-6, atol=1e-8, ahi_kappa=5.0):
    if integrator == "expm":
        return prop_expm @ v0, None
    if integrator == "rk4":
        return propagate_rk4(L, v0, dt / n_steps_rk4, n_steps_rk4), None
    if integrator == "dopri5_direct":
        return propagate_dopri5_direct(L, v0, dt, rtol=rtol, atol=atol), None
    if integrator == "dopri5_adjoint":
        return propagate_dopri5_adjoint(L, v0, dt, rtol=rtol, atol=atol), None
    if integrator == "ahi":
        v, a = ahi_propagate(L, v0, dt, n_steps_rk4, sigma_max,
                             c_rk4=C_RK4, kappa=ahi_kappa, prop_expm=prop_expm)
        return v, a
    raise ValueError(f"unknown integrator {integrator}")


def train_one(cfg: TrainConfig) -> TrainResult:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    H_true, V_true = get_target(cfg.system, cfg.d, device=DEVICE)
    n_jump = len(V_true)
    L_true = build_liouvillian(H_true, V_true, cfg.d)
    sigma_true = torch.linalg.svdvals(L_true)[0].item()

    data, times = generate_trajectories(
        L_true, cfg.d, cfg.n_traj, cfg.n_times, cfg.T, seed=cfg.seed
    )
    dt = cfg.T / cfg.n_times

    # Reference sigma from data (lower bound)
    diffs = data[:, 1:] - data[:, :-1]
    norms_diff = diffs.norm(dim=-1)
    norms_state = data[:, :-1].norm(dim=-1)
    sigma_ref = (norms_diff / (dt * norms_state + 1e-12)).max().item()

    n_steps_rk4 = cfg.n_steps_rk4 or max(10, int(np.ceil(sigma_ref * dt / C_RK4)) * 5)

    if cfg.verbose:
        print(f"[train] sys={cfg.system} d={cfg.d} integrator={cfg.integrator} "
              f"SAR={cfg.use_sar} seed={cfg.seed}")
        print(f"        sigma_true={sigma_true:.2f}  sigma_ref={sigma_ref:.2f}  "
              f"n_steps_rk4={n_steps_rk4}")

    model = NeuralLindblad(cfg.d, n_jump=n_jump, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    grad_clip = _default_grad_clip(cfg.integrator, cfg.grad_clip)

    res = TrainResult(
        config=asdict(cfg),
        sigma_true=sigma_true,
        sigma_ref=sigma_ref,
        n_steps_rk4=n_steps_rk4,
    )
    v_power = None
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()

        H, V_list = model()
        L = build_liouvillian(H, V_list, cfg.d)
        sigma_max, v_power = power_iter_spectral_norm(L, n_iter=5, v_prev=v_power)

        if cfg.integrator in ("expm", "ahi"):
            prop = torch.linalg.matrix_exp(dt * L)
        else:
            prop = None

        loss = torch.zeros((), dtype=DTYPE, device=DEVICE)
        last_alpha = None
        for i in range(cfg.n_traj):
            for t in range(cfg.n_times):
                v0 = data[i, t]
                v_target = data[i, t + 1]
                v_pred, a = _step_predict(
                    L, v0, cfg.integrator, dt, n_steps_rk4, sigma_max,
                    prop_expm=prop, rtol=cfg.rtol, atol=cfg.atol,
                    ahi_kappa=cfg.ahi_kappa,
                )
                if a is not None:
                    last_alpha = a
                loss = loss + (v_pred - v_target).pow(2).sum()
        loss = loss / (cfg.n_traj * cfg.n_times)

        # SAR penalty (curriculum)
        if cfg.use_sar:
            curric = (1.0 - epoch / cfg.epochs) ** cfg.sar_kappa_curr
            excess = torch.relu(sigma_max - cfg.sar_beta * sigma_ref)
            loss = loss + cfg.sar_lambda * curric * excess.pow(2)

        loss.backward()

        # gradient norm (raw, before clip)
        gn = math.sqrt(sum(p.grad.detach().pow(2).sum().item()
                           for p in model.parameters() if p.grad is not None))
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()

        res.losses.append(loss.detach().item())
        res.sigmas.append(sigma_max.detach().item())
        res.grad_norms.append(gn)
        if last_alpha is not None:
            res.alphas.append(last_alpha)

        # Validation block
        if (epoch + 1) % cfg.val_every == 0 or epoch == cfg.epochs - 1:
            model.eval()
            with torch.no_grad():
                H_e, V_e = model()
                L_e = build_liouvillian(H_e, V_e, cfg.d)
                P_pred = torch.linalg.matrix_exp(dt * L_e)
                P_true = torch.linalg.matrix_exp(dt * L_true)
                td_sum = 0.0
                eig_sum = 0.0
                tr_sum = 0.0
                n_val = min(5, cfg.n_traj)
                for i in range(n_val):
                    v_pred = data[i, 0]
                    v_true = data[i, 0]
                    for _ in range(cfg.n_times):
                        v_pred = P_pred @ v_pred
                        v_true = P_true @ v_true
                    td_sum += trace_distance(v_pred, v_true, cfg.d)
                    if cfg.track_positivity:
                        eig_sum += density_eigenmin(v_pred, cfg.d)
                        tr_sum += trace_deviation(v_pred, cfg.d)
                td = td_sum / n_val
                res.trace_distances.append(td)
                if cfg.track_positivity:
                    res.eigmin_history.append((epoch + 1, eig_sum / n_val))
                    res.tracedev_history.append((epoch + 1, tr_sum / n_val))

            if cfg.verbose:
                el = time.time() - t0
                extra = f" α={last_alpha:.3f}" if last_alpha is not None else ""
                print(f"  ep {epoch+1:4d}/{cfg.epochs} loss={loss.item():.6e} "
                      f"σ={sigma_max.item():.2f} TD={td:.4e} t={el:.1f}s{extra}")

    res.wall_time = time.time() - t0
    res.final_trace_distance = res.trace_distances[-1] if res.trace_distances else float("nan")
    res.max_sigma = max(res.sigmas) if res.sigmas else 0.0
    return res


# ============================================================
# Multi-seed driver
# ============================================================

def run_multi_seed(cfg_base: TrainConfig, seeds: list[int]) -> list[TrainResult]:
    out = []
    for s in seeds:
        c = TrainConfig(**{**asdict(cfg_base), "seed": s})
        out.append(train_one(c))
    return out


def aggregate(results: list[TrainResult]) -> dict:
    """Mean / std across seeds for headline metrics."""
    valid = [r for r in results if not math.isnan(r.final_trace_distance)]
    if not valid:
        return {"valid": 0}
    tds = np.array([r.final_trace_distance for r in valid])
    times = np.array([r.wall_time for r in valid])
    sigmas = np.array([r.max_sigma for r in valid])
    return {
        "valid": len(valid),
        "td_mean": float(tds.mean()),
        "td_std": float(tds.std()),
        "time_mean": float(times.mean()),
        "time_std": float(times.std()),
        "sigma_mean": float(sigmas.mean()),
        "sigma_std": float(sigmas.std()),
        "sigma_true": valid[0].sigma_true,
    }


def save_result(result: TrainResult, path: str):
    with open(path, "w") as f:
        json.dump(asdict(result), f, indent=2)
