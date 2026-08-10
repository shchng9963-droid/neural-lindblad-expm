# Integrator-Induced Spectral Bias in Lindblad Generator Learning

This repository contains the experimental source code and numerical regression
checks supporting the Physical Review A manuscript.

## Contents

    neural_lindblad.py
        GKSL models, target systems, Liouvillian construction, and propagators.
    experiments/run_pra_strengthening.py
        Strict matched-seed experiment driver used for the revised study.
    experiments/verify_correctness.py
        Physics and numerical regression checks.
    experiments/
        Additional experiment and diagnostic drivers used during development.
    v2/
        Modular implementations of the model, integrators, and training loop.

Generated result files, figures, plotting utilities, bytecode, logs, and
machine-local paths are not distributed in this code-only repository.

## Installation

    conda create -n neural-lindblad python=3.10 -y
    conda activate neural-lindblad
    pip install -r requirements.txt

CUDA is selected automatically when available. The published cavity and XXZ
runs used PyTorch 2.10 with CUDA 12.8 on an NVIDIA RTX 3090 Ti. The TC and Rabi
runs used PyTorch 2.11 with CUDA 13.0 on an NVIDIA RTX 5090. Timing comparisons
should only be made within the same target system and hardware environment.

## Correctness checks

    python experiments/verify_correctness.py

The script exits with a nonzero status if a check fails. It covers the
amplitude-damping convention, trace preservation, Hermiticity, positivity,
fourth-order RK4 convergence, cached exponential reuse, trace distance,
spectral-norm estimation, and the production Liouvillian shape.

## Reproducing the experiments

Controlled d=8 cavity sweep:

    python experiments/run_pra_strengthening.py \
      --system cavity --dim 8 --epochs 500 \
      --n-traj 20 --n-val-traj 20 --n-times 10 --T 5 \
      --seeds 42,123,456 \
      --integrators expm,rk4_1,rk4_2,rk4_3,rk4_10 \
      --log-every 25 \
      --out results/pra_strengthening/cavity_d8_solver_envelope.json

Equal-seed d=16 XXZ comparison:

    python experiments/run_pra_strengthening.py \
      --system xxz --dim 16 --epochs 300 \
      --n-traj 10 --n-val-traj 20 --n-times 5 --T 2 \
      --seeds 42,123,456 \
      --integrators expm,rk4_10,rk4_100,dopri5_relaxed \
      --log-every 25 \
      --out results/pra_strengthening/xxz_d16_equal_seed.json

Equal-seed d=16 Tavis-Cummings comparison:

    python experiments/run_pra_strengthening.py \
      --system tc --dim 16 --epochs 500 \
      --n-traj 20 --n-val-traj 20 --n-times 10 --T 5 \
      --seeds 42,123,456 \
      --integrators expm,rk4_10,rk4_100,dopri5_relaxed \
      --log-every 25 \
      --out results/pra_strengthening/tc_d16_complete.json

Equal-seed d=16 Rabi comparison:

    python experiments/run_pra_strengthening.py \
      --system rabi --dim 16 --epochs 500 \
      --n-traj 20 --n-val-traj 20 --n-times 10 --T 5 \
      --seeds 42,123,456 \
      --integrators expm,rk4_10,rk4_100,dopri5_relaxed \
      --log-every 25 \
      --out results/pra_strengthening/rabi_d16_complete.json

Long jobs checkpoint after every completed method-seed pair and resume completed
pairs automatically.

## Result interpretation

Every learned generator is evaluated on independently generated held-out states
with exact exponential propagation. Core training time contains synchronized
forward propagation, backpropagation, gradient clipping, and the optimizer
step. It excludes dataset generation and diagnostic checkpoints.

Each run writes a JSON record containing its configuration, seed mapping,
diagnostic history, final metrics, and software and hardware metadata. The
driver resumes completed method-seed pairs when an existing output file is
supplied.

## License and citation

The software is released under the MIT License. Citation metadata are provided
in CITATION.cff.
