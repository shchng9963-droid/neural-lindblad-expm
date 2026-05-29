Reference implementation for the paper
**"Unconditionally Stable Integration for Neural Lindblad Dynamics:
Matrix-Exponential Propagation, Stiffness Diagnostics, and an Adaptive
Hybrid Integrator"**.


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
conda create -n no-lindblad python=3.10 -y && conda activate no-lindblad
pip install -r requirements.txt

python experiments/verify_correctness.py

python experiments/run_d4_d8.py

python experiments/run_E1_ahi_stress.py

python scripts/make_fig4.py

All scripts auto-detect CUDA via `v2.core.DEVICE` (or the cuda/cpu
fallback in `neural_lindblad.py`).

## Citation

A BibTeX entry will be added once the paper appears. Until then, please
cite the paper title and the arXiv version.

## License

MIT - see [`LICENSE`](LICENSE).
