"""Strict, resumable experiments for the revised PRA manuscript.

This driver fixes two ambiguities in the historical experiment scripts:

1. validation uses independently generated initial states, not training states;
2. the converged spectral norm is reported separately from its training peak.

It also records the exact RK4 eigenmode diagnostic

    q_RK4(L, h) = max_j |R4(h lambda_j(L))|

and, for an RK4-trained model, the induced two-norm of its actual one-substep
map. Results are checkpointed after every seed so long jobs can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torchdiffeq import odeint_adjoint

import sys as _sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from neural_lindblad import (  # noqa: E402
    DEVICE,
    DTYPE,
    NeuralLindblad,
    build_liouvillian,
    compute_spectral_norm_power_iter,
    generate_training_data,
    get_target_system,
    vec_to_rho,
)


class _ODEFunc(torch.nn.Module):
    def __init__(self, L: torch.Tensor):
        super().__init__()
        self.L = L

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.L @ y


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dataset(H, V, d: int, n_traj: int, n_times: int, T: float, seed: int):
    _seed_all(seed)
    return generate_training_data(H, V, d, n_traj, n_times, T)


def _rk4_step(L: torch.Tensor, v: torch.Tensor, h: float) -> torch.Tensor:
    k1 = L @ v
    k2 = L @ (v + 0.5 * h * k1)
    k3 = L @ (v + 0.5 * h * k2)
    k4 = L @ (v + h * k3)
    return v + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _propagate_rk4(L: torch.Tensor, v: torch.Tensor, dt: float, n_sub: int):
    h = dt / n_sub
    for _ in range(n_sub):
        v = _rk4_step(L, v, h)
    return v


def _propagate_dopri5(L, v, dt: float, atol: float, rtol: float):
    func = _ODEFunc(L)
    ts = torch.tensor([0.0, dt], dtype=DTYPE, device=DEVICE)
    return odeint_adjoint(
        func,
        v,
        ts,
        method="dopri5",
        atol=atol,
        rtol=rtol,
        adjoint_params=(L,),
    )[1]


def _parse_integrator(name: str):
    if name.startswith("rk4_"):
        return "rk4", int(name.split("_", 1)[1]), None, None
    if name == "expm":
        return "expm", None, None, None
    if name == "dopri5":
        return "dopri5", None, 1e-8, 1e-6
    if name == "dopri5_relaxed":
        return "dopri5", None, 1e-5, 1e-4
    raise ValueError(f"unsupported integrator: {name}")


def _trace_distance(v_a: torch.Tensor, v_b: torch.Tensor, d: int) -> float:
    diff = vec_to_rho(v_a, d) - vec_to_rho(v_b, d)
    return float(0.5 * torch.linalg.svdvals(diff).sum().real.item())


@torch.no_grad()
def _heldout_metrics(L: torch.Tensor, data: torch.Tensor, d: int, dt: float):
    Phi = torch.linalg.matrix_exp(dt * L)
    grid_tds = []
    final_tds = []
    for trajectory in data:
        v = trajectory[0]
        for j in range(1, trajectory.shape[0]):
            v = Phi @ v
            td = _trace_distance(v, trajectory[j], d)
            grid_tds.append(td)
            if j == trajectory.shape[0] - 1:
                final_tds.append(td)
    return {
        "heldout_grid_td": float(np.mean(grid_tds)),
        "heldout_grid_td_std": float(np.std(grid_tds)),
        "heldout_final_td": float(np.mean(final_tds)),
        "heldout_final_td_std": float(np.std(final_tds)),
    }


@torch.no_grad()
def _spectral_diagnostics(L: torch.Tensor, dt: float, substeps: list[int]):
    eigvals = torch.linalg.eigvals(L)
    abs_eigs = eigvals.abs()
    sigma = torch.linalg.svdvals(L)[0].real
    q = {}
    for n_sub in substeps:
        z = (dt / n_sub) * eigvals
        R = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
        q[str(n_sub)] = float(R.abs().max().item())
    return {
        "final_sigma": float(sigma.item()),
        "spectral_radius": float(abs_eigs.max().item()),
        "q_rk4_by_substeps": q,
    }


@torch.no_grad()
def _actual_step_diagnostics(
    L: torch.Tensor,
    data: torch.Tensor,
    d: int,
    dt: float,
    n_sub: int | None,
):
    if n_sub is None:
        return {}
    h = dt / n_sub
    I = torch.eye(L.shape[0], dtype=L.dtype, device=L.device)
    hL = h * L
    R = I + hL + hL @ hL / 2 + hL @ hL @ hL / 6 + hL @ hL @ hL @ hL / 24
    step_norm = torch.linalg.svdvals(R)[0].real.item()
    min_eig = float("inf")
    max_trace_error = 0.0
    for trajectory in data:
        v = _propagate_rk4(L, trajectory[0], dt, n_sub)
        rho = vec_to_rho(v, d)
        rho_h = 0.5 * (rho + rho.conj().T)
        min_eig = min(min_eig, float(torch.linalg.eigvalsh(rho_h).min().real.item()))
        max_trace_error = max(max_trace_error, float(abs(torch.trace(rho) - 1).item()))
    return {
        "actual_rk4_substeps": n_sub,
        "actual_rk4_h": h,
        "actual_rk4_step_norm_2": float(step_norm),
        "actual_rk4_min_state_eigenvalue": min_eig,
        "actual_rk4_max_trace_error": max_trace_error,
    }


def _environment_metadata():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    return {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": commit,
    }


def _atomic_json_dump(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=True)
    os.replace(tmp, path)


def train_one(args, integrator: str, seed: int):
    family, n_sub, atol, rtol = _parse_integrator(integrator)
    H_true, V_true = get_target_system(args.dim, name=args.system)
    train_data, _, L_true = _dataset(
        H_true, V_true, args.dim, args.n_traj, args.n_times, args.T, seed
    )
    heldout_data, _, _ = _dataset(
        H_true,
        V_true,
        args.dim,
        args.n_val_traj,
        args.n_times,
        args.T,
        seed + args.validation_seed_offset,
    )
    _seed_all(seed + args.model_seed_offset)

    dt = args.T / args.n_times
    model = NeuralLindblad(args.dim, n_jump=len(V_true))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    history = {
        "loss": [],
        "sigma_proxy": [],
        "checkpoints": [],
    }
    power_vector = None
    started = time.time()
    core_training_time = 0.0

    print(
        f"START system={args.system} d={args.dim} method={integrator} seed={seed} "
        f"epochs={args.epochs} train={args.n_traj} heldout={args.n_val_traj}",
        flush=True,
    )

    for epoch in range(args.epochs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        core_tick = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        H, V = model()
        L = build_liouvillian(H, V, args.dim)
        sigma_proxy, power_vector = compute_spectral_norm_power_iter(
            L, n_iter=5, v_prev=power_vector
        )

        Phi = torch.linalg.matrix_exp(dt * L) if family == "expm" else None
        loss = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
        for trajectory in train_data:
            for j in range(args.n_times):
                v0 = trajectory[j]
                if family == "expm":
                    pred = Phi @ v0
                elif family == "rk4":
                    pred = _propagate_rk4(L, v0, dt, n_sub)
                else:
                    pred = _propagate_dopri5(L, v0, dt, atol, rtol)
                loss = loss + (pred - trajectory[j + 1]).pow(2).sum()
        loss = loss / (args.n_traj * args.n_times)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
        optimizer.step()
        scheduler.step()

        history["loss"].append(float(loss.item()))
        history["sigma_proxy"].append(float(sigma_proxy.item()))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        core_training_time += time.perf_counter() - core_tick

        do_check = (epoch + 1) % args.log_every == 0 or epoch == args.epochs - 1
        if do_check:
            model.eval()
            with torch.no_grad():
                H_e, V_e = model()
                L_e = build_liouvillian(H_e, V_e, args.dim)
                heldout = _heldout_metrics(L_e, heldout_data, args.dim, dt)
                q_actual = None
                if n_sub is not None:
                    eigvals = torch.linalg.eigvals(L_e)
                    z = (dt / n_sub) * eigvals
                    R = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
                    q_actual = float(R.abs().max().item())
                checkpoint = {
                    "epoch": epoch + 1,
                    "elapsed_s": time.time() - started,
                    "core_training_elapsed_s": core_training_time,
                    "loss": float(loss.item()),
                    "sigma_proxy": float(sigma_proxy.item()),
                    "q_rk4_actual": q_actual,
                    **heldout,
                }
                history["checkpoints"].append(checkpoint)
            print(json.dumps(checkpoint, sort_keys=True), flush=True)

    model.eval()
    with torch.no_grad():
        H_e, V_e = model()
        L_e = build_liouvillian(H_e, V_e, args.dim)
        final = {
            **_heldout_metrics(L_e, heldout_data, args.dim, dt),
            **_spectral_diagnostics(L_e, dt, args.diagnostic_substeps),
            **_actual_step_diagnostics(L_e, heldout_data, args.dim, dt, n_sub),
        }
        final["true_sigma"] = float(torch.linalg.svdvals(L_true)[0].real.item())

    wall_time = time.time() - started
    result = {
        "status": "complete",
        "system": args.system,
        "d": args.dim,
        "integrator": integrator,
        "seed": seed,
        "epochs": args.epochs,
        "n_traj": args.n_traj,
        "n_val_traj": args.n_val_traj,
        "n_times": args.n_times,
        "T": args.T,
        "dt_data": dt,
        "lr": args.lr,
        "clip_norm": args.clip_norm,
        "train_data_seed": seed,
        "validation_data_seed": seed + args.validation_seed_offset,
        "model_seed": seed + args.model_seed_offset,
        "wall_time_s": wall_time,
        "core_training_time_s": core_training_time,
        "diagnostics_and_overhead_time_s": wall_time - core_training_time,
        "peak_sigma_proxy": float(max(history["sigma_proxy"])),
        "final": final,
        "history": history,
    }
    print(
        f"DONE method={integrator} seed={seed} wall={result['wall_time_s']:.1f}s "
        f"core={result['core_training_time_s']:.1f}s "
        f"heldout_grid_td={final['heldout_grid_td']:.6g} "
        f"final_sigma={final['final_sigma']:.6g}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=["cavity", "xxz", "tc", "rabi"])
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--n-traj", type=int, required=True)
    parser.add_argument("--n-val-traj", type=int, default=20)
    parser.add_argument("--n-times", type=int, required=True)
    parser.add_argument("--T", type=float, required=True)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--seeds", default="42,123,456")
    parser.add_argument("--integrators", required=True)
    parser.add_argument("--diagnostic-substeps", default="1,2,3,10,100")
    parser.add_argument("--validation-seed-offset", type=int, default=100000)
    parser.add_argument("--model-seed-offset", type=int, default=200000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.seeds = [int(x) for x in args.seeds.split(",")]
    args.integrators = [x.strip() for x in args.integrators.split(",") if x.strip()]
    args.diagnostic_substeps = [int(x) for x in args.diagnostic_substeps.split(",")]

    if args.out.exists():
        with args.out.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {
            "schema_version": 1,
            "created_at_unix": time.time(),
            "environment": _environment_metadata(),
            "config": {
                k: v
                for k, v in vars(args).items()
                if k != "out"
            },
            "runs": {},
        }

    for integrator in args.integrators:
        for seed in args.seeds:
            key = f"{integrator}:seed={seed}"
            if payload["runs"].get(key, {}).get("status") == "complete":
                print(f"SKIP completed {key}", flush=True)
                continue
            try:
                payload["runs"][key] = train_one(args, integrator, seed)
            except Exception as exc:
                payload["runs"][key] = {
                    "status": "error",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                _atomic_json_dump(payload, args.out)
                raise
            _atomic_json_dump(payload, args.out)

    payload["completed_at_unix"] = time.time()
    _atomic_json_dump(payload, args.out)


if __name__ == "__main__":
    main()
