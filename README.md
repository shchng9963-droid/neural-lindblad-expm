# Integrator-Induced Spectral Bias in Lindblad Generator Learning

This repository contains the code, completed numerical records, aggregation tools,
and figure scripts supporting the revised Physical Review A manuscript.

## Contents

    neural_lindblad.py
        GKSL models, target systems, Liouvillian construction, and propagators.
    experiments/run_pra_strengthening.py
        Strict matched-seed experiment driver used for the revised study.
    experiments/verify_correctness.py
        Physics and numerical regression checks.
    scripts/
        Aggregation and publication-figure scripts.
    results/pra_strengthening/
        Four completed JSON records and their combined CSV summary.
    figures/
        PDF and PNG versions of the five manuscript figures.

The public data bundle excludes unfinished checkpoints, smoke-test output,
bytecode, and machine-local paths. Server hostnames have been removed
from the public JSON copies. Software versions, CUDA versions, GPU models,
configuration values, seeds, histories, and final metrics remain recorded.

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

## Completed records

The distributed result files contain 51 completed runs:

    cavity_d8_solver_envelope.json    15 runs
    xxz_d16_equal_seed.json           12 runs
    tc_d16_complete.json              12 runs
    rabi_d16_complete.json            12 runs

Each solver has three seeds. The cavity sweep contains expm and RK4 with 1, 2,
3, and 10 substeps. Each d=16 comparison contains expm, RK4-10, RK4-100, and
the relaxed DOPRI5 configuration.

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

## Aggregating results

    python scripts/summarize_pra_strengthening.py \
      results/pra_strengthening/cavity_d8_solver_envelope.json \
      results/pra_strengthening/xxz_d16_equal_seed.json \
      results/pra_strengthening/tc_d16_complete.json \
      results/pra_strengthening/rabi_d16_complete.json \
      --out results/pra_strengthening/final_summary.csv

The reported standard deviations are sample standard deviations over the three
base seeds.

## Regenerating the figures

    python scripts/make_pra_comparison_figures.py \
      --results results/pra_strengthening --outdir figures

    python scripts/make_pra_training_figure_uniform.py \
      --results results/pra_strengthening --outdir figures

    python scripts/make_pra_legacy_figures.py --outdir figures

The commands generate the cavity sweep, cross-system comparison,
optimization-path figure, and two diagnostic figures.

## Result interpretation

Every learned generator is evaluated on independently generated held-out states
with exact exponential propagation. Core training time contains synchronized
forward propagation, backpropagation, gradient clipping, and the optimizer
step. It excludes dataset generation and diagnostic checkpoints.

The distributed JSON files are the source records for the reported means,
standard deviations, optimization paths, map norms, and state-physicality
diagnostics.

## License and citation

The software is released under the MIT License. Citation metadata are provided
in CITATION.cff.
