# RaptQA Technical Reference

This document provides a technical overview of the `selex_rbm` package architecture for developers and advanced users.

## Module Structure

| Module | Purpose | Key Classes / Functions |
|--------|---------|----------------------|
| `selex_rbm/models.py` | Multi-temperature RBM model | `MultiTemperatureRBM` |
| `selex_rbm/training/` | Training engine and services | `Trainer`, `run_training` |
| `selex_rbm/eval/` | Evaluation and AIS log-likelihood | `EvaluationEngine`, `EvaluationResult` |
| `selex_rbm/qubo/` | QUBO formulation and solvers | `QuboProblem`, `QuboEngine` |
| `selex_rbm/analysis/` | Hidden unit analysis, energy–enrichment plots | `hidden_units`, `energy_vs_enrichment` |
| `selex_rbm/baselines/` | Potts DCA baseline model | `potts_dca`, `potts_dca_ais` |
| `selex_rbm/preprocess/` | FASTQ → CSV preprocessing, structural features (optional) | `batch_fastq_to_csv`, `StructFeaturePipeline` |
| `selex_rbm/data/` | Dataset loading and caching | `RnaSeqBetaDataset` |
| `selex_rbm/cli/` | CLI entry points | `train`, `eval`, `qubo`, `preprocess`, `sample` |

## CLI Commands

All CLI commands accept TOML configuration files:

```bash
python -m selex_rbm.cli.train      --config <TOML>  # Train multi-β RBM
python -m selex_rbm.cli.eval       --config <TOML>  # Evaluate model
python -m selex_rbm.cli.qubo       --config <TOML>  # Generate QUBO and solve
python -m selex_rbm.cli.sample     --config <TOML>  # Sample sequences from RBM
python -m selex_rbm.cli.preprocess <subcommand>      # Preprocess FASTQ/CSV
```

See `config/templates/default_config.toml` for a fully annotated configuration reference.

## Multi-β RBM Model

The `MultiTemperatureRBM` in `selex_rbm/models.py` implements:

- **Energy function**: E(s) = −Σ_μ softplus(I_μ(s)) with sparse group-lasso (L₂,₁) regularization
- **Background term**: G(s) = −Σ_j g_j · s_j (position-wise biases absorbing experimental noise)
- **Boltzmann weights**: P_r(s) ∝ exp(−β_r · E(s) − G(s)) for each SELEX round r
- **Inverse temperatures**: {β_r} learned jointly via gradient descent with monotonicity constraint

Training uses Persistent Contrastive Divergence (PCD) with block Gibbs sampling.

## QUBO Formulation

The QUBO module (`selex_rbm/qubo/`) maps the RBM energy to a binary optimization problem:

- One-hot encoding: each position × nucleotide → binary variable
- One-hot constraints enforced via penalty terms
- Hidden variables marginalized exactly for small hidden layers or approximated
- Compatible with SQBM+, Fujitsu Digital Annealer, Fixstars Amplify, and simulated annealing

## Configuration System

All experiments are driven by TOML files. Key sections:

- `[data]` — Dataset paths, sequence length, train/test split
- `[pretrain]` / `[main]` — Learning rates, epochs, regularization
- `[model]` — Hidden units, architecture choices
- `[qubo]` — Solver selection, constraint weights, number of reads
- `[runtime]` — Device, logging, structural features toggle
