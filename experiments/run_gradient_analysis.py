"""
Direction 2: Gradient Quality Analysis
Compare gradient statistics between expm and RK4 during training.
Measures: gradient norm, gradient variance, cosine similarity between consecutive gradients.
"""
# --- repo path bootstrap ---
import sys as _sys, os as _os
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os
import sys
# --------------------------

import sys
import neural_lindblad as nl
import torch
import numpy as np
import json

def train_with_gradient_logging(d, method, n_rk4_steps=10, epochs=500, seed=42):
    """Train and log gradient statistics at every epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Setup system
    H_true, V_true = nl.make_driven_dissipative_cavity(d, omega=2.0, kappa=1.5, epsilon=1.0)
    
    # Generate data
    T = 5.0
    n_times = 10
    n_traj = 20
    data, times, L_true = nl.generate_training_data(H_true, V_true, d, 
                                                     n_traj=n_traj, n_times=n_times, T=T)
    
    # data shape: (n_traj, n_times+1, m) where m = 2*d^2
    m = 2 * d * d
    dt_data = T / n_times
    
    # Initialize learnable parameters (real parameterization)
    # H: symmetric real part + antisymmetric imaginary part -> Hermitian
    device = nl.DEVICE
    H_re = torch.nn.Parameter(torch.randn(d, d, dtype=torch.float64, device=device) * 0.1)
    H_im = torch.nn.Parameter(torch.randn(d, d, dtype=torch.float64, device=device) * 0.1)
    V_re = torch.nn.Parameter(torch.randn(d, d, dtype=torch.float64, device=device) * 0.1)
    V_im = torch.nn.Parameter(torch.randn(d, d, dtype=torch.float64, device=device) * 0.1)
    
    params = [H_re, H_im, V_re, V_im]
    optimizer = torch.optim.Adam(params, lr=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Logging
    log = {
        'method': method,
        'd': d,
        'n_rk4_steps': n_rk4_steps,
        'epochs': [],
        'loss': [],
        'grad_norm': [],
        'grad_max': [],
        'grad_var': [],
        'grad_cos_sim': [],
        'sigma_max': [],
    }
    
    prev_grad = None
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # Build H (Hermitian) and V from real params
        H = (H_re + H_re.T) / 2 + 1j * (H_im - H_im.T) / 2  # Hermitian
        H = H.to(torch.complex128)
        V = (V_re + 1j * V_im).to(torch.complex128)
        
        # Build Liouvillian
        L = nl.build_liouvillian(H, [V], d)  # L is real (2d^2 x 2d^2)
        
        # Compute sigma_max
        sigma_max, _ = nl.compute_spectral_norm_power_iter(L, n_iter=5)
        
        # Forward propagation
        if method == 'expm':
            P = torch.linalg.matrix_exp(dt_data * L)
            loss = torch.tensor(0.0, dtype=torch.float64, device=device)
            for traj_idx in range(n_traj):
                v = data[traj_idx, 0]
                for t_idx in range(1, n_times + 1):
                    v = P @ v
                    target = data[traj_idx, t_idx]
                    loss = loss + ((v - target) ** 2).sum()
            loss = loss / (n_traj * n_times * m)
            
        elif method == 'rk4':
            dt_rk4 = dt_data / n_rk4_steps
            loss = torch.tensor(0.0, dtype=torch.float64, device=device)
            for traj_idx in range(n_traj):
                v = data[traj_idx, 0]
                for t_idx in range(1, n_times + 1):
                    for _ in range(n_rk4_steps):
                        k1 = L @ v
                        k2 = L @ (v + 0.5 * dt_rk4 * k1)
                        k3 = L @ (v + 0.5 * dt_rk4 * k2)
                        k4 = L @ (v + dt_rk4 * k3)
                        v = v + (dt_rk4 / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
                    target = data[traj_idx, t_idx]
                    loss = loss + ((v - target) ** 2).sum()
            loss = loss / (n_traj * n_times * m)
        
        # Backward
        loss.backward()
        
        # Collect gradient stats
        grads = []
        for p in params:
            if p.grad is not None:
                grads.append(p.grad.detach().cpu().flatten())
        
        if grads:
            grad_vec = torch.cat(grads)
            grad_norm = grad_vec.norm().item()
            grad_max = grad_vec.abs().max().item()
            grad_var = grad_vec.var().item()
            
            cos_sim = None
            if prev_grad is not None:
                cos_sim = (torch.dot(grad_vec, prev_grad) / 
                           (grad_vec.norm() * prev_grad.norm() + 1e-12)).item()
            
            prev_grad = grad_vec.clone()
            
            log['epochs'].append(epoch)
            log['loss'].append(loss.item())
            log['grad_norm'].append(grad_norm)
            log['grad_max'].append(grad_max)
            log['grad_var'].append(grad_var)
            log['grad_cos_sim'].append(cos_sim)
            log['sigma_max'].append(sigma_max.item())
        
        # Gradient clipping for RK4
        if method == 'rk4':
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        if epoch % 100 == 0:
            cs = f", cos_sim={cos_sim:.4f}" if cos_sim else ""
            print(f"  Epoch {epoch:4d} | loss={loss.item():.6f} | "
                  f"grad_norm={grad_norm:.4f} | σ_max={sigma_max.item():.2f}{cs}")
    
    return log

def main():
    results = {}
    
    for d in [4, 8]:
        print(f"\n{'='*70}")
        print(f"  GRADIENT ANALYSIS: d = {d}")
        print(f"{'='*70}")
        
        # expm
        print(f"\n  --- expm ---")
        results[f'd{d}_expm'] = train_with_gradient_logging(d, 'expm', epochs=500, seed=42)
        
        # RK4 with 10 steps
        print(f"\n  --- rk4 (n_s=10) ---")
        results[f'd{d}_rk4_10'] = train_with_gradient_logging(d, 'rk4', n_rk4_steps=10, epochs=500, seed=42)
        
        # RK4 with 1 step (stiff regime)
        print(f"\n  --- rk4 (n_s=1) ---")
        results[f'd{d}_rk4_1'] = train_with_gradient_logging(d, 'rk4', n_rk4_steps=1, epochs=500, seed=42)
    
    # Save results
    with open('results_gradient_analysis.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"\n  {'Config':<20} {'Grad Norm (mean)':<18} {'Grad Norm (max)':<18} "
          f"{'Cos Sim (mean)':<16} {'Final σ_max':<12}")
    print(f"  {'-'*84}")
    
    for key, log in results.items():
        norms = log['grad_norm']
        cos_sims = [c for c in log['grad_cos_sim'] if c is not None]
        mean_cos = np.mean(cos_sims) if cos_sims else 0
        print(f"  {key:<20} {np.mean(norms):<18.4f} {np.max(norms):<18.4f} "
              f"{mean_cos:<16.4f} {log['sigma_max'][-1]:<12.2f}")

if __name__ == '__main__':
    main()
