"""
Supplementary experiment: RK4 instability with insufficient substeps.
Shows that RK4 fails when dt_rk4 * sigma_max > C_RK4.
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
from neural_lindblad import *
import json

def train_rk4_coarse(d, n_steps_rk4, epochs=500, seed=42):
    """Train with RK4 using a fixed (potentially insufficient) number of substeps."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    T = 5.0
    n_times = 10
    dt_data = T / n_times  # 0.5
    
    H_true, V_true = get_target_system(d)
    n_jump = len(V_true)
    data, times, L_true = generate_training_data(H_true, V_true, d, 20, n_times, T)
    
    sigma_true = torch.linalg.svdvals(L_true)[0].item()
    dt_rk4 = dt_data / n_steps_rk4
    
    print(f"\n{'='*60}")
    print(f"RK4 coarse: d={d}, n_steps={n_steps_rk4}, dt_rk4={dt_rk4:.4f}")
    print(f"sigma_true={sigma_true:.2f}")
    print(f"Stability limit: sigma_max < C_RK4/dt_rk4 = {2.8/dt_rk4:.2f}")
    print(f"{'='*60}")
    
    model = NeuralLindblad(d, n_jump=n_jump)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    losses = []
    sigmas = []
    tds = []
    nan_epoch = None
    
    v_power = None
    t_start = time.time()
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        
        H, V_list = model()
        L = build_liouvillian(H, V_list, d)
        sigma_max, v_power = compute_spectral_norm_power_iter(L, n_iter=5, v_prev=v_power)
        
        loss_traj = torch.tensor(0.0, dtype=DTYPE, device=DEVICE)
        n_traj = 20
        
        for i in range(n_traj):
            for t in range(n_times):
                v0 = data[i, t]
                v_target = data[i, t+1]
                v_pred = propagate_rk4(L, v0, dt_rk4, n_steps_rk4)
                loss_traj = loss_traj + (v_pred - v_target).pow(2).sum()
        
        loss_traj = loss_traj / (n_traj * n_times)
        
        # Check for NaN/Inf
        if torch.isnan(loss_traj) or torch.isinf(loss_traj):
            nan_epoch = epoch
            print(f"  *** NaN/Inf at epoch {epoch}! σ_max={sigma_max.item():.2f}, "
                  f"dt_rk4*σ={dt_rk4*sigma_max.item():.3f}")
            break
        
        loss_traj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        losses.append(loss_traj.item())
        sigmas.append(sigma_max.item())
        
        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                H_eval, V_eval = model()
                L_eval = build_liouvillian(H_eval, V_eval, d)
                prop_pred = torch.linalg.matrix_exp(dt_data * L_eval)
                prop_true = torch.linalg.matrix_exp(dt_data * L_true)
                td_sum = 0.0
                for i in range(5):
                    v_pred = data[i, 0]
                    v_true = data[i, 0]
                    for t in range(n_times):
                        v_pred = prop_pred @ v_pred
                        v_true = prop_true @ v_true
                    rho_pred = vec_to_rho(v_pred, d)
                    rho_true = vec_to_rho(v_true, d)
                    diff = rho_pred - rho_true
                    td = 0.5 * torch.linalg.svdvals(diff).sum().real
                    td_sum += td.item()
                avg_td = td_sum / 5
                tds.append(avg_td)
            
            elapsed = time.time() - t_start
            print(f"  Epoch {epoch+1:4d} | loss={loss_traj.item():.6f} | "
                  f"σ_max={sigma_max.item():.2f} | TD={avg_td:.6f} | "
                  f"dt*σ={dt_rk4*sigma_max.item():.3f} | t={elapsed:.1f}s")
    
    wall_time = time.time() - t_start
    return {
        "d": d,
        "n_steps_rk4": n_steps_rk4,
        "dt_rk4": dt_rk4,
        "nan_epoch": nan_epoch,
        "final_loss": losses[-1] if losses else None,
        "max_sigma": max(sigmas) if sigmas else None,
        "final_td": tds[-1] if tds else None,
        "wall_time": wall_time,
        "stability_limit": 2.8 / dt_rk4,
        "sigma_history": sigmas[::10],
    }

if __name__ == "__main__":
    results = {}
    
    for d in [4, 8]:
        results[d] = {}
        # Test different substep counts
        # Stability requires: n_steps > dt_data * sigma_max / C_RK4
        # For d=4: sigma_max ~ 14, dt_data=0.5 -> need n_steps > 0.5*14/2.8 = 2.5
        # For d=8: sigma_max ~ 25, dt_data=0.5 -> need n_steps > 0.5*25/2.8 = 4.5
        
        step_counts = [1, 2, 3, 5, 10]
        for n_steps in step_counts:
            key = f"rk4_steps{n_steps}"
            metrics = train_rk4_coarse(d, n_steps, epochs=500, seed=42)
            results[d][key] = metrics
            
            if metrics["nan_epoch"] is not None:
                print(f"\n  >>> RK4 DIVERGED at epoch {metrics['nan_epoch']} "
                      f"with {n_steps} steps (stability limit: σ<{metrics['stability_limit']:.1f})")
    
    # Summary
    print("\n" + "="*80)
    print("RK4 STABILITY ANALYSIS")
    print("="*80)
    for d in results:
        print(f"\n--- d={d} (σ_true={8.94 if d==4 else 19.97:.2f}) ---")
        print(f"{'Steps':<8} {'dt_rk4':<10} {'σ_limit':<10} {'Max σ':<10} "
              f"{'NaN epoch':<12} {'Final TD':<12} {'Time':<8}")
        print("-" * 70)
        for key in sorted(results[d].keys()):
            r = results[d][key]
            nan_str = str(r['nan_epoch']) if r['nan_epoch'] else "stable"
            td_str = f"{r['final_td']:.6f}" if r['final_td'] else "N/A"
            sigma_str = f"{r['max_sigma']:.2f}" if r['max_sigma'] else "N/A"
            print(f"{r['n_steps_rk4']:<8} {r['dt_rk4']:<10.4f} "
                  f"{r['stability_limit']:<10.1f} {sigma_str:<10} "
                  f"{nan_str:<12} {td_str:<12} {r['wall_time']:.0f}s")
    
    # Save
    json_results = {}
    for d in results:
        json_results[str(d)] = {k: v for k, v in results[d].items()}
    with open("results_rk4_stability.json", "w") as f:
        json.dump(json_results, f, indent=2, default=str)
    print("\nSaved to results_rk4_stability.json")
