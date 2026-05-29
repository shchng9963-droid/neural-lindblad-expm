"""
Neural Lindblad Dynamics Experiment
====================================
Compares integrators (expm, RK4, DOPRI5, AHI) with/without SAR regularization
on driven-dissipative quantum systems of dimension d=4, 8, 16.

Usage:
    python neural_lindblad.py --dim 4 --integrator expm --epochs 200
    python neural_lindblad.py --run-all  # run full comparison
"""

import torch
import torch.nn as nn
import numpy as np
import time
import argparse
import json
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64  # double precision for quantum


# ============================================================
# Lindblad Generator Construction
# ============================================================

def build_liouvillian(H, V_list, d):
    """
    Build the Liouvillian superoperator L from Hamiltonian H and jump operators V_k.
    L acts on vec(rho) in the REAL-DOUBLED formulation.
    
    Input: H (d,d) complex Hermitian, V_list: list of (d,d) complex matrices
    Output: L_real (2d^2, 2d^2) real matrix
    """
    I = torch.eye(d, dtype=torch.complex128, device=H.device)
    
    # Hamiltonian part: -i(H⊗I - I⊗H^T)
    L = -1j * (torch.kron(H, I) - torch.kron(I, H.T.contiguous()))
    
    # Dissipator part
    for V in V_list:
        Vdag = V.conj().T
        VdV = Vdag @ V
        L = L + (torch.kron(V, V.conj().contiguous())
                 - 0.5 * torch.kron(VdV, I)
                 - 0.5 * torch.kron(I, VdV.T.contiguous()))
    
    # Convert to real-doubled form: [Re(L), -Im(L); Im(L), Re(L)]
    m = d * d
    L_real = torch.zeros(2*m, 2*m, dtype=torch.float64, device=H.device)
    L_real[:m, :m] = L.real
    L_real[:m, m:] = -L.imag
    L_real[m:, :m] = L.imag
    L_real[m:, m:] = L.real
    
    return L_real


def vec_to_rho(v, d):
    """Convert real-doubled vector (2d^2,) to complex density matrix (d,d)."""
    m = d * d
    rho = (v[:m] + 1j * v[m:]).reshape(d, d)
    return rho


def rho_to_vec(rho):
    """Convert complex density matrix (d,d) to real-doubled vector (2d^2,)."""
    v_complex = rho.reshape(-1)
    return torch.cat([v_complex.real, v_complex.imag])


# ============================================================
# Target Systems
# ============================================================

def make_driven_dissipative_cavity(d, omega=2.0, kappa=1.5, epsilon=1.0):
    """Driven-dissipative cavity: H = omega*n + epsilon*(a + a†), V = sqrt(kappa)*a
    
    Parameters chosen to produce moderate stiffness (||L|| ~ 10-50 for d=4-8).
    """
    # Annihilation operator
    a = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
    for n in range(1, d):
        a[n-1, n] = np.sqrt(n)
    adag = a.conj().T
    n_op = adag @ a
    
    H = omega * n_op + epsilon * (a + adag)
    V = np.sqrt(kappa) * a
    
    return H, [V]


def make_spin_chain(d):
    """
    Heisenberg XXZ spin chain with boundary dissipation.
    d must be a power of 2: d = 2^N_qubits.
    """
    N = int(np.log2(d))
    assert 2**N == d, f"d={d} must be power of 2"
    
    # Pauli matrices
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128, device=DEVICE)
    sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128, device=DEVICE)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=DEVICE)
    sp = torch.tensor([[0, 1], [0, 0]], dtype=torch.complex128, device=DEVICE)
    sm = torch.tensor([[0, 0], [1, 0]], dtype=torch.complex128, device=DEVICE)
    I2 = torch.eye(2, dtype=torch.complex128, device=DEVICE)
    
    def embed(op, site, N):
        """Embed single-site operator into N-qubit space."""
        result = torch.eye(1, dtype=torch.complex128, device=DEVICE)
        for i in range(N):
            if i == site:
                result = torch.kron(result, op)
            else:
                result = torch.kron(result, I2)
        return result
    
    # XXZ Hamiltonian: sum_i (Jx*Xi*Xi+1 + Jy*Yi*Yi+1 + Jz*Zi*Zi+1)
    Jx, Jy, Jz = 1.0, 1.0, 0.5  # XXZ anisotropy
    H = torch.zeros(d, d, dtype=torch.complex128, device=DEVICE)
    for i in range(N - 1):
        H = H + Jx * embed(sx, i, N) @ embed(sx, i+1, N)
        H = H + Jy * embed(sy, i, N) @ embed(sy, i+1, N)
        H = H + Jz * embed(sz, i, N) @ embed(sz, i+1, N)
    
    # Boundary dissipation
    gamma = 1.0
    V_list = [
        np.sqrt(gamma) * embed(sm, 0, N),      # decay at site 0
        np.sqrt(gamma) * embed(sp, N-1, N),     # pump at site N-1
        np.sqrt(0.5 * gamma) * embed(sz, N//2, N),  # dephasing at center
    ]
    
    return H, V_list


def make_tavis_cummings(d=16, omega_c=2.0, omega_a=2.0, g=1.0,
                        kappa=1.5, gamma=0.5, n_atoms=2):
    """Tavis--Cummings: N two-level atoms collectively coupled to a single cavity.
    Default d=16 = 2^n_atoms * n_fock with n_atoms=2, n_fock=4.
    H = omega_c a†a + (omega_a/2) Σ σ_z^i + g Σ (a σ_+^i + a† σ_-^i)   (RWA)
    V_list = [√κ a, √γ σ_-^1, ..., √γ σ_-^N]
    """
    n_fock = d // (2 ** n_atoms)
    assert d == n_fock * 2 ** n_atoms, (
        f"TC requires d = n_fock * 2^n_atoms; got d={d}, n_atoms={n_atoms}, "
        f"n_fock={n_fock}")
    # Cavity ops on n_fock space
    a = torch.zeros(n_fock, n_fock, dtype=torch.complex128, device=DEVICE)
    for n in range(1, n_fock):
        a[n-1, n] = np.sqrt(n)
    adag = a.conj().T.contiguous()
    n_op = (adag @ a).contiguous()
    # Atomic ops (single-atom 2x2)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=DEVICE)
    sp = torch.tensor([[0, 1], [0, 0]], dtype=torch.complex128, device=DEVICE)
    sm = torch.tensor([[0, 0], [1, 0]], dtype=torch.complex128, device=DEVICE)
    I_atom = torch.eye(2, dtype=torch.complex128, device=DEVICE)
    I_fock = torch.eye(n_fock, dtype=torch.complex128, device=DEVICE)

    def kron_atoms(op_per_atom):
        """op_per_atom: list of n_atoms 2x2 operators -> (2^n_atoms, 2^n_atoms)."""
        out = torch.eye(1, dtype=torch.complex128, device=DEVICE)
        for op in op_per_atom:
            out = torch.kron(out.contiguous(), op.contiguous())
        return out

    def lift(cavity_op, atomic_op):
        return torch.kron(cavity_op.contiguous(), atomic_op.contiguous())

    # Atomic identity on full atomic Hilbert space
    I_atoms = kron_atoms([I_atom] * n_atoms)
    # H_cavity ⊗ I_atoms
    H = omega_c * lift(n_op, I_atoms)
    # Atomic free + JC-RWA coupling
    for i in range(n_atoms):
        sz_i = kron_atoms([sz if k == i else I_atom for k in range(n_atoms)])
        sp_i = kron_atoms([sp if k == i else I_atom for k in range(n_atoms)])
        sm_i = kron_atoms([sm if k == i else I_atom for k in range(n_atoms)])
        H = H + 0.5 * omega_a * lift(I_fock, sz_i)
        H = H + g * (lift(a, sp_i) + lift(adag, sm_i))
    # Dissipators
    V_list = [np.sqrt(kappa) * lift(a, I_atoms)]
    for i in range(n_atoms):
        sm_i = kron_atoms([sm if k == i else I_atom for k in range(n_atoms)])
        V_list.append(np.sqrt(gamma) * lift(I_fock, sm_i))
    return H, V_list


def make_spin_boson_rabi(d=16, omega_c=2.0, omega_s=2.0, g=0.5,
                         kappa=1.0, gamma_phi=0.3, gamma_1=0.5):
    """NV-style spin-boson (Rabi model, non-RWA) at d = 2 * n_fock.
    Default d=16: spin(2) ⊗ cavity(8).
    H = omega_c a†a + (omega_s/2) σ_z + g σ_x (a + a†)
    V_list = [√κ a, √γ_φ σ_z, √γ_1 σ_-]
    Differs from Tavis--Cummings: single spin (no collective coupling),
    full Rabi (no RWA, counter-rotating terms preserved), multi-channel
    dissipation (cavity decay + spin dephasing + spin relaxation).
    """
    n_fock = d // 2
    assert d == 2 * n_fock, f"spin-boson requires d=2*n_fock; got d={d}"
    a = torch.zeros(n_fock, n_fock, dtype=torch.complex128, device=DEVICE)
    for n in range(1, n_fock):
        a[n-1, n] = np.sqrt(n)
    adag = a.conj().T.contiguous()
    n_op = (adag @ a).contiguous()
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128, device=DEVICE)
    sz = torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128, device=DEVICE)
    sm = torch.tensor([[0, 0], [1, 0]], dtype=torch.complex128, device=DEVICE)
    I_fock = torch.eye(n_fock, dtype=torch.complex128, device=DEVICE)
    I_spin = torch.eye(2, dtype=torch.complex128, device=DEVICE)

    H = omega_c * torch.kron(n_op, I_spin)
    H = H + 0.5 * omega_s * torch.kron(I_fock, sz)
    H = H + g * torch.kron((a + adag).contiguous(), sx)  # full Rabi
    V_list = [
        np.sqrt(kappa) * torch.kron(a, I_spin),
        np.sqrt(gamma_phi) * torch.kron(I_fock, sz),
        np.sqrt(gamma_1) * torch.kron(I_fock, sm),
    ]
    return H, V_list


def get_target_system(d, name="auto"):
    """Get target system. name in {auto,cavity,xxz,tc,rabi}.
    auto: cavity for d<=8, xxz otherwise (back-compat).
    """
    if name == "auto":
        if d <= 8:
            return make_driven_dissipative_cavity(d)
        return make_spin_chain(d)
    if name == "cavity":
        return make_driven_dissipative_cavity(d)
    if name == "xxz":
        return make_spin_chain(d)
    if name == "tc":
        return make_tavis_cummings(d)
    if name == "rabi":
        return make_spin_boson_rabi(d)
    raise ValueError(f"unknown system name={name}")


# ============================================================
# Data Generation
# ============================================================

def generate_training_data(H_true, V_true, d, n_traj=20, n_times=10, T=1.0):
    """Generate training trajectories from the true system."""
    L_true = build_liouvillian(H_true, V_true, d)
    m = 2 * d * d
    dt_data = T / n_times
    
    trajectories = []
    for _ in range(n_traj):
        # Random initial pure state
        psi = torch.randn(d, dtype=torch.complex128, device=DEVICE)
        psi = psi / psi.norm()
        rho0 = torch.outer(psi, psi.conj())
        v0 = rho_to_vec(rho0)
        
        # Propagate with exact expm
        traj = [v0]
        v = v0
        prop = torch.linalg.matrix_exp(dt_data * L_true)
        for t in range(n_times):
            v = prop @ v
            traj.append(v)
        
        trajectories.append(torch.stack(traj))  # (n_times+1, 2d^2)
    
    times = torch.linspace(0, T, n_times + 1, device=DEVICE, dtype=DTYPE)
    return torch.stack(trajectories), times, L_true  # (n_traj, n_times+1, 2d^2)


# ============================================================
# Neural Network Model
# ============================================================

class NeuralLindblad(nn.Module):
    """Neural network that outputs Lindblad operators (H, {V_k}).
    
    Uses direct parameterization: learnable matrices for H and V_k,
    with H enforced Hermitian via H = (A + A†)/2.
    """
    
    def __init__(self, d, n_jump=1, hidden=128, n_layers=4):
        super().__init__()
        self.d = d
        self.n_jump = n_jump
        
        # Direct parameterization (more effective than MLP for this problem)
        # H: parameterized as real symmetric + imaginary antisymmetric
        self.H_real = nn.Parameter(torch.randn(d, d, dtype=DTYPE, device=DEVICE) * 0.5)
        self.H_imag = nn.Parameter(torch.randn(d, d, dtype=DTYPE, device=DEVICE) * 0.5)
        
        # V_k: free complex matrices
        self.V_real = nn.ParameterList([
            nn.Parameter(torch.randn(d, d, dtype=DTYPE, device=DEVICE) * 0.3)
            for _ in range(n_jump)
        ])
        self.V_imag = nn.ParameterList([
            nn.Parameter(torch.randn(d, d, dtype=DTYPE, device=DEVICE) * 0.3)
            for _ in range(n_jump)
        ])
    
    def forward(self):
        """Output H (Hermitian) and V_list."""
        d = self.d
        
        # Make H Hermitian: H = (A + A†)/2 where A = H_real + i*H_imag
        A = self.H_real + 1j * self.H_imag
        H = ((A + A.conj().T) / 2).to(torch.complex128)
        
        # V_k: free complex matrices
        V_list = []
        for k in range(self.n_jump):
            V = (self.V_real[k] + 1j * self.V_imag[k]).to(torch.complex128)
            V_list.append(V)
        
        return H, V_list


# ============================================================
# Integrators
# ============================================================

def propagate_expm(L, v0, dt, n_steps=1):
    """Matrix exponential propagator (exact for linear ODE)."""
    prop = torch.linalg.matrix_exp(dt * L)
    v = v0
    for _ in range(n_steps):
        v = prop @ v
    return v


def propagate_rk4(L, v0, dt, n_steps):
    """Fixed-step RK4 propagator."""
    v = v0
    for _ in range(n_steps):
        k1 = L @ v
        k2 = L @ (v + 0.5 * dt * k1)
        k3 = L @ (v + 0.5 * dt * k2)
        k4 = L @ (v + dt * k3)
        v = v + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return v


def propagate_ahi(L, v0, dt_total, n_steps_rk4, sigma_max, C_RK4=2.8, kappa=5.0):
    """
    Adaptive Hybrid Integrator.
    Uses stiffness indicator to blend expm and RK4.
    s = dt_total * sigma_max / C_RK4 measures whether the full interval is stiff.
    """
    dt_rk4 = dt_total / n_steps_rk4
    
    # Stiffness indicator (based on full interval, not substep)
    s = (dt_total * sigma_max) / C_RK4
    
    # Mixing coefficient (sigmoid)
    alpha = 0.5 * (1.0 + torch.tanh(kappa * (s - 1.0)))
    
    # Both propagators
    v_expm = propagate_expm(L, v0, dt_total, n_steps=1)
    v_rk4 = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
    
    # Blend (detach alpha from graph for simplicity)
    alpha_val = alpha.detach()
    v = alpha_val * v_expm + (1.0 - alpha_val) * v_rk4
    
    return v, alpha_val.item()


# ============================================================
# SAR Regularization
# ============================================================

def compute_spectral_norm_power_iter(L, n_iter=5, v_prev=None):
    """
    Estimate sigma_max(L) via power iteration on L^T @ L.
    Returns sigma_max and the leading singular vector (for warm-starting).
    """
    m = L.shape[0]
    if v_prev is None:
        v = torch.randn(m, dtype=L.dtype, device=L.device)
    else:
        v = v_prev.detach().clone()
    v = v / v.norm()
    
    LtL = L.T @ L
    for _ in range(n_iter):
        v_new = LtL @ v
        v_new_norm = v_new.norm()
        if v_new_norm > 0:
            v = v_new / v_new_norm
        else:
            v = torch.randn(m, dtype=L.dtype, device=L.device)
            v = v / v.norm()
    
    # sigma_max = sqrt(v^T L^T L v)
    Lv = L @ v
    sigma_max = Lv.norm()
    
    return sigma_max, v


def sar_penalty(sigma_max, sigma_ref, beta=2.0):
    """SAR hinge penalty: [max(0, sigma_max - beta*sigma_ref)]^2"""
    excess = sigma_max - beta * sigma_ref
    return torch.relu(excess) ** 2


# ============================================================
# Training Loop
# ============================================================

def train_model(d, integrator="expm", use_sar=False, epochs=200, 
                n_traj=20, n_times=10, T=5.0, lr=1e-2, seed=42,
                verbose=True, system="auto"):
    """
    Train a Neural Lindblad model.
    
    Args:
        d: Hilbert space dimension
        integrator: 'expm', 'rk4', 'ahi'
        use_sar: whether to apply SAR regularization
        epochs: number of training epochs
        system: target system name ('auto', 'cavity', 'xxz', 'tc', 'rabi')
    
    Returns:
        dict with training metrics
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Target system
    H_true, V_true = get_target_system(d, name=system)
    n_jump = len(V_true)
    
    # Generate data
    data, times, L_true = generate_training_data(H_true, V_true, d, n_traj, n_times, T)
    dt_data = T / n_times
    
    # Estimate sigma_ref from data
    diffs = (data[:, 1:] - data[:, :-1])  # (n_traj, n_times, 2d^2)
    norms_diff = diffs.norm(dim=-1)  # (n_traj, n_times)
    norms_state = data[:, :-1].norm(dim=-1)  # (n_traj, n_times)
    sigma_ref_est = (norms_diff / (dt_data * norms_state + 1e-10)).max().item()
    
    # True sigma for reference
    sigma_true = torch.linalg.svdvals(L_true)[0].item()
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Training: d={d}, integrator={integrator}, SAR={use_sar}")
        print(f"sigma_true={sigma_true:.2f}, sigma_ref_est={sigma_ref_est:.2f}")
        print(f"{'='*60}")
    
    # Model
    model = NeuralLindblad(d, n_jump=n_jump)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # RK4 step count (stability-aware)
    C_RK4 = 2.8
    n_steps_rk4 = max(10, int(np.ceil(sigma_ref_est * dt_data / C_RK4)) * 5)
    dt_rk4 = dt_data / n_steps_rk4
    
    if verbose:
        print(f"RK4 steps per interval: {n_steps_rk4}, dt_rk4={dt_rk4:.6f}")
    
    # Training metrics
    metrics = {
        "losses": [],
        "sigma_max_history": [],
        "trace_distances": [],
        "alpha_history": [],  # for AHI
        "wall_time": 0,
        "config": {
            "d": d, "integrator": integrator, "use_sar": use_sar,
            "epochs": epochs, "seed": seed, "sigma_true": sigma_true,
            "sigma_ref_est": sigma_ref_est, "n_steps_rk4": n_steps_rk4,
        }
    }
    
    # SAR params
    lambda_sar = 0.01  # reduced weight
    beta_sar = 5.0     # allow more headroom (5x sigma_ref before penalty)
    v_power = None  # warm-start vector for power iteration
    kappa_ahi = 5.0  # AHI sigmoid steepness
    
    t_start = time.time()
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        # Get Lindblad operators
        H, V_list = model()
        L = build_liouvillian(H, V_list, d)
        
        # Compute sigma_max (for SAR and monitoring)
        sigma_max, v_power = compute_spectral_norm_power_iter(L, n_iter=5, v_prev=v_power)
        
        # Propagate all trajectories (one-step prediction from ground truth)
        loss_traj = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
        
        # Pre-compute propagator for expm (L is fixed within epoch)
        if integrator in ["expm", "ahi"]:
            prop_matrix = torch.linalg.matrix_exp(dt_data * L)
        
        alpha_val = 0.0
        for i in range(n_traj):
            for t in range(n_times):
                v0 = data[i, t]
                v_target = data[i, t+1]
                
                if integrator == "expm":
                    v_pred = prop_matrix @ v0
                elif integrator == "rk4":
                    v_pred = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
                elif integrator == "ahi" or integrator == "ahi_sc":
                    # AHI: blend pre-computed expm with RK4
                    s = (dt_data * sigma_max.detach()) / C_RK4
                    alpha_t = 0.5 * (1.0 + torch.tanh(torch.tensor(kappa_ahi * (s.item() - 1.0))))
                    alpha_val = alpha_t.item()
                    if integrator == "ahi_sc":
                        # Short-circuit: only run the dominant branch
                        if alpha_val >= 0.95:
                            v_pred = prop_matrix @ v0
                        elif alpha_val <= 0.05:
                            v_pred = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
                        else:
                            v_expm = prop_matrix @ v0
                            v_rk4 = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
                            v_pred = alpha_val * v_expm + (1.0 - alpha_val) * v_rk4
                    else:
                        v_expm = prop_matrix @ v0
                        v_rk4 = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
                        v_pred = alpha_val * v_expm + (1.0 - alpha_val) * v_rk4
                else:
                    raise ValueError(f"Unknown integrator: {integrator}")
                
                # MSE loss on state vector
                loss_traj = loss_traj + (v_pred - v_target).pow(2).sum()
        
        if integrator in ("ahi", "ahi_sc"):
            metrics["alpha_history"].append(alpha_val)
        
        loss_traj = loss_traj / (n_traj * n_times)
        
        # SAR penalty
        loss_sar = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
        if use_sar:
            curriculum = (1.0 - epoch / epochs) ** 2
            loss_sar = lambda_sar * curriculum * sar_penalty(
                sigma_max, sigma_ref_est, beta=beta_sar)
        
        loss = loss_traj + loss_sar
        
        # Gradient clipping for RK4 (not needed for expm)
        loss.backward()
        if integrator in ["rk4"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        # Record metrics
        metrics["losses"].append(loss_traj.item())
        metrics["sigma_max_history"].append(sigma_max.item())
        
        # Validation trace distance every 10 epochs
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                H_eval, V_eval = model()
                L_eval = build_liouvillian(H_eval, V_eval, d)
                
                # Compute trace distance on validation trajectories
                td_sum = 0.0
                n_val = min(5, n_traj)
                for i in range(n_val):
                    v0 = data[i, 0]
                    prop_pred = torch.linalg.matrix_exp(dt_data * L_eval)
                    prop_true = torch.linalg.matrix_exp(dt_data * L_true)
                    v_pred = v0
                    v_true = v0
                    for t in range(n_times):
                        v_pred = prop_pred @ v_pred
                        v_true = prop_true @ v_true
                    # Trace distance
                    rho_pred = vec_to_rho(v_pred, d)
                    rho_true = vec_to_rho(v_true, d)
                    diff = rho_pred - rho_true
                    td = 0.5 * torch.linalg.svdvals(diff).sum().real
                    td_sum += td.item()
                
                avg_td = td_sum / n_val
                metrics["trace_distances"].append(avg_td)
            
            if verbose:
                elapsed = time.time() - t_start
                print(f"  Epoch {epoch+1:4d} | loss={loss_traj.item():.6f} | "
                      f"σ_max={sigma_max.item():.2f} | TD={avg_td:.6f} | "
                      f"t={elapsed:.1f}s"
                      + (f" | α={metrics['alpha_history'][-1]:.3f}" if integrator == "ahi" else ""))
    
    metrics["wall_time"] = time.time() - t_start
    metrics["final_trace_distance"] = metrics["trace_distances"][-1] if metrics["trace_distances"] else None
    metrics["max_sigma"] = max(metrics["sigma_max_history"])
    
    if verbose:
        print(f"\nDone! Wall time: {metrics['wall_time']:.1f}s, "
              f"Final TD: {metrics['final_trace_distance']:.6f}, "
              f"Max σ: {metrics['max_sigma']:.2f}")
    
    return metrics


# ============================================================
# Full Comparison
# ============================================================

def run_full_comparison(dims=[4, 8, 16], epochs=500, seeds=[42, 123, 456]):
    """Run full comparison across dimensions, integrators, and seeds."""
    
    results = {}
    
    configs = [
        ("expm", False),
        ("expm", True),   # expm + SAR
        ("rk4", False),
        ("rk4", True),    # rk4 + SAR
        ("ahi", False),
        ("ahi", True),    # ahi + SAR
    ]
    
    for d in dims:
        results[d] = {}
        for integrator, use_sar in configs:
            key = f"{integrator}{'_sar' if use_sar else ''}"
            results[d][key] = {"seeds": []}
            
            for seed in seeds:
                print(f"\n{'#'*60}")
                print(f"# d={d}, {key}, seed={seed}")
                print(f"{'#'*60}")
                
                try:
                    metrics = train_model(
                        d=d, integrator=integrator, use_sar=use_sar,
                        epochs=epochs, seed=seed, verbose=True
                    )
                    results[d][key]["seeds"].append(metrics)
                except Exception as e:
                    print(f"  FAILED: {e}")
                    results[d][key]["seeds"].append({"error": str(e)})
            
            # Aggregate
            valid = [s for s in results[d][key]["seeds"] if "error" not in s]
            if valid:
                tds = [s["final_trace_distance"] for s in valid]
                times = [s["wall_time"] for s in valid]
                sigmas = [s["max_sigma"] for s in valid]
                results[d][key]["mean_td"] = np.mean(tds)
                results[d][key]["std_td"] = np.std(tds)
                results[d][key]["mean_time"] = np.mean(times)
                results[d][key]["std_time"] = np.std(times)
                results[d][key]["mean_max_sigma"] = np.mean(sigmas)
    
    return results


def print_results_table(results):
    """Print results as a formatted table."""
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    for d in sorted(results.keys()):
        print(f"\n--- d = {d} ---")
        print(f"{'Method':<15} {'Trace Dist':<20} {'Time (s)':<15} {'Max σ':<12}")
        print("-" * 62)
        for key in sorted(results[d].keys()):
            r = results[d][key]
            if "mean_td" in r:
                print(f"{key:<15} {r['mean_td']:.6f} ± {r['std_td']:.6f}  "
                      f"{r['mean_time']:.1f} ± {r['std_time']:.1f}   "
                      f"{r['mean_max_sigma']:.1f}")
            else:
                print(f"{key:<15} FAILED")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--integrator", type=str, default="expm",
                        choices=["expm", "rk4", "ahi"])
    parser.add_argument("--sar", action="store_true")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-all", action="store_true",
                        help="Run full comparison across all configs")
    parser.add_argument("--output", type=str, default="results.json")
    args = parser.parse_args()
    
    if args.run_all:
        results = run_full_comparison(
            dims=[4, 8, 16], epochs=args.epochs, seeds=[42, 123, 456]
        )
        print_results_table(results)
        
        # Save (convert non-serializable items)
        out_path = Path(__file__).parent / args.output
        # Simplify for JSON
        json_results = {}
        for d in results:
            json_results[str(d)] = {}
            for key in results[d]:
                r = results[d][key]
                json_results[str(d)][key] = {
                    k: v for k, v in r.items() 
                    if k != "seeds"
                }
        with open(out_path, "w") as f:
            json.dump(json_results, f, indent=2)
        print(f"\nResults saved to {out_path}")
    else:
        metrics = train_model(
            d=args.dim, integrator=args.integrator, use_sar=args.sar,
            epochs=args.epochs, seed=args.seed
        )
