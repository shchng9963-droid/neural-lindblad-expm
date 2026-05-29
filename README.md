# Neural Lindblad with Exponential Propagation

Reference implementation for the paper
**"Unconditionally Stable Integration for Neural Lindblad Dynamics:
Matrix-Exponential Propagation, Stiffness Diagnostics, and an Adaptive
Hybrid Integrator"**.

This repository contains the source code, training scripts, experiment
runners, and figure-generation utilities used to produce all numerical
results in the paper. Computed JSON outputs and the LaTeX manuscript are
not redistributed here; every table and figure can be regenerated end to
end from the scripts below under the documented environment.

## Layout

```
neural-lindblad-expm/
├── neural_lindblad.py     # v1 library: direct H/V parameterization + integrators (used for main tables)
├── v2/                    # v2 package: refactored core / model / train / integrators
│   ├── __init__.py
│   ├── core.py            # Liouvillian builder, target dynamics, device handling
│   ├── model.py           # NeuralLindblad torch.nn.Module
│   ├── integrators.py     # expm, RK4 (fixed/adaptive substeps), AHI (alpha-blend), DOPRI5 hooks
│   └── train.py           # TrainConfig + train_one(); records sigma/alpha trajectories
├── experiments/           # 18 run scripts; each writes its own JSON to results/
├── scripts/               # Plotting / aggregation helpers (e.g. make_fig4.py)
├── requirements.txt
├── LICENSE                # MIT
└── README.md
```

`results/` is created on first run (it is git-ignored and not tracked
here). All experiment scripts write JSON outputs to `<repo>/results/`.

## Quick start

```bash
# 1) create env (CUDA build optional; CPU works for d <= 8)
conda create -n no-lindblad python=3.10 -y && conda activate no-lindblad
pip install -r requirements.txt

# 2) sanity check (Liouvillian construction, integrator agreement, QuTiP cross-check)
python experiments/verify_correctness.py

# 3) reproduce a Table III row (cavity d=4 and d=8, 3 seeds, ~5 min on RTX 3090)
python experiments/run_d4_d8.py

# 4) reproduce the AHI stress test (Section V.F)
python experiments/run_E1_ahi_stress.py

# 5) regenerate Fig. 4 (reads the JSON dropped by the experiment runs above)
python scripts/make_fig4.py
```

All scripts auto-detect CUDA via `v2.core.DEVICE` (or the cuda/cpu
fallback in `neural_lindblad.py`).

## Mapping: paper artifact -> code

| Paper item                              | Script                                           | Output JSON                          |
| --------------------------------------- | ------------------------------------------------ | ------------------------------------ |
| Table III (cavity d=4, d=8)             | `experiments/run_d4_d8.py`                       | `results/main_d4_d8.json`            |
| Table III (XXZ d=16, b2 schedule)       | `experiments/run_d16.py`                         | `results/main_d16.json`              |
| Table III baselines (RK4_100 / DOPRI5)  | `experiments/run_baselines_table3.py`            | `results/baseline_*.json`            |
| Sec V.E RK4 substep sweep               | `experiments/run_rk4_stability.py`               | `results/rk4_stability.json`         |
| Table IV gradient analysis              | `experiments/run_gradient_analysis.py`           | `results/gradient_analysis_v2.json`  |
| Table V SAR beta-sweep                  | `experiments/run_E10_sar_beta.py`                | `results/E10_sar_beta.json`          |
| Sec V.F AHI stress test                 | `experiments/run_E1_ahi_stress.py`               | `results/E1_ahi_stress.json`         |
| Sec V.D Robertson                       | `experiments/run_E8_robertson_v2.py`             | `results/E8_robertson_v2.json`       |
| Sec V.B implicit baselines (LSODA/BDF)  | `experiments/run_E5_implicit_baseline.py`        | `results/E5_implicit_baseline.json`  |
| Sec V.B forward-only timing (Krylov)    | `experiments/run_E6_timing.py`                   | `results/E6_timing.json`             |
| Limitation: H(t) per-segment expm       | `experiments/run_E7_time_dep.py`                 | `results/E7_time_dep.json`           |
| Sec V.E positivity & trace audit        | `experiments/run_E9_positivity.py`               | `results/E9_positivity.json`         |
| Sec V.E spectrum recovery               | `experiments/run_E11_spectrum.py`                | `results/E11_spectrum.json`          |
| Setup: QuTiP cross-check                | `experiments/run_E12_qutip.py`                   | `results/E12_qutip.json`             |
| Sec V.G Tavis-Cummings + Rabi           | `experiments/run_C1_sanity.py`                   | `results/cross_system_*.json`        |

Numbering may shift in revisions, but caption strings should match the
paper.

## Hardware / runtime

Most experiments run in minutes on a single RTX 3090 Ti. The full
`d=16` schedule in Table III takes about 1 day per seed; the abbreviated
b2 schedule actually used in the paper finishes in about 20 minutes per
seed. CPU is fine for `d <= 8`.

## Notes / caveats

- `neural_lindblad.py` (v1) and the `v2/` package produce numerically
  equivalent training dynamics. The main paper tables use v1 for legacy
  reasons; newer ablations (E1, E5-E12, SAR beta-sweep) use v2 because
  it exposes the alpha trajectory for AHI and the data-driven sigma_hat
  for SAR.
- All `run_*.py` scripts auto-create `results/` if missing and write
  JSON there. Multiple runs overwrite by filename.
- Determinism: the figures and table values in the paper were produced
  on a Linux + CUDA 12 + PyTorch 2.x stack. Bit-exact reproduction
  across hardware is not guaranteed; reported metrics are within seed
  variance of the published numbers.

## Citation

A BibTeX entry will be added once the paper appears. Until then, please
cite the paper title and the arXiv version.

## License

MIT - see [`LICENSE`](LICENSE).
