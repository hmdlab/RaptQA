# RaptQA

**Aptamer design via multi-temperature Restricted Boltzmann Machine and quantum annealing on HT-SELEX data.**

RaptQA is a computational framework for designing functional nucleic acid aptamers from High-Throughput SELEX (HT-SELEX) time-series data. It combines a multi-temperature RBM (multi-β RBM) that jointly models enrichment dynamics across SELEX rounds with QUBO-based combinatorial optimization to generate novel candidate sequences.

## Overview

The pipeline consists of four stages:

1. **Preprocessing** — Extract random regions from raw FASTQ and compute read-count tables
2. **Training** — Fit a multi-β RBM to the count data, learning an adaptive fitness landscape *E(s)* and a background term *G(s)* that absorbs experimental biases
3. **QUBO optimization** — Map the learned energy function to a Quadratic Unconstrained Binary Optimization problem and sample low-energy candidate sequences via Ising machines (e.g., SQBM+) or classical solvers
4. **Evaluation** — Assess model quality (NLL, reconstruction error, partial correlations with experimental enrichment) and analyze candidate sequences

## Installation

```bash
git clone https://github.com/hmdlab/RaptQA.git
cd RaptQA
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e .
```

**PyTorch** must be installed separately. The paper models were built with
PyTorch 2.7.1 (CUDA 12.6); any build `>=2.4` works:
```bash
# GPU (CUDA 12.6, as used for the paper)
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
# CPU only
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
```

**For QUBO functionality** (requires Amplify SDK):
```bash
pip install -e ".[qubo]"
```

**For development** (linting, testing):
```bash
pip install -e ".[ci]"
```

## Quick Start (toy data)

A minimal dataset (`selex_data/toy_data_10/`) is included so you can verify the
full pipeline in under a minute without GPU or real data:

```bash
# 1. Train a small multi-β RBM (toy data, ~30 s on CPU)
raptqa-train --config config/tests/toy_smoke.toml

# 2. Evaluate the trained model (NLL, reconstruction error)
raptqa-eval --config config/reference/eval_toy.toml

# 3. Generate candidate sequences via QUBO (simulated solver)
raptqa-qubo --config config/reference/qubo_toy.toml
```

Each command prints its progress to stdout. Training creates a `Result_*/`
directory under `selex_data/toy_data_10/` containing checkpoints and logs.
Evaluation and QUBO outputs are saved in subdirectories of the same run.

To run the complete smoke test in one shot:

```bash
PYTHONPATH=. python tests/run_smoke_suite.py
```

## Reproducing Paper Results

See **[docs/REPRODUCTION.md](docs/REPRODUCTION.md)** for the complete
artifact→config/script mapping, environment and hardware details, solver-access
requirements, and known caveats (e.g. the RAPT3 candidate pool).

### Data

Pre-processed count CSVs for both datasets are included in `selex_data/`:

| Dataset | Target | Random region | Rounds | DRA accession |
|---------|--------|--------------|--------|---------------|
| RAPT3 | Integrin αVβ3 | 40 nt | 3–6 | [DRA009384](https://ddbj.nig.ac.jp/resource/sra-submission/DRA009384) |
| RAPT4 | hFGF9 | 35 nt | 1–6 | [DRA019577](https://ddbj.nig.ac.jp/resource/sra-submission/DRA019577) |

The pre-processed count CSVs above are sufficient to reproduce all paper results,
so this step is **optional**. To regenerate them from raw FASTQ (requires
[SRA Toolkit](https://github.com/ncbi/sra-tools)) — the script downloads the runs
and converts them with `raptqa-preprocess fastq-to-csv`:
```bash
bash scripts/download_raw_data.sh all
```

### Trained models and results

All trained model checkpoints, QUBO-generated candidate sequences, and solver benchmark data are in `paper_results/`:

```
paper_results/
├── models/          # Trained multi-β and single-β RBM checkpoints
│   ├── RAPT3/
│   └── RAPT4/
├── candidates/      # Filtered candidate sequences (edit distance ≥ 5 from training data)
├── generated/       # Raw QUBO solution CSVs
├── benchmarks/      # Solver comparison data (Table S6)
└── SHA256SUMS.txt   # Checksums for integrity verification
```

### Training from scratch

```bash
# Integrin αVβ3 (RAPT3), 1000 epochs (quick verification; use rapt3_prod.toml for full run)
raptqa-train --config config/reference/rapt3_main_1000.toml --device cuda:0

# hFGF9 (RAPT4), 20k epochs (matches paper)
raptqa-train --config config/reference/rapt4_main.toml --device cuda:0

# Evaluation (uses pre-trained checkpoints in paper_results/)
raptqa-eval --config config/reference/eval_rapt3.toml
raptqa-eval --config config/reference/eval_rapt4.toml

# QUBO candidate generation (simulated solver by default)
raptqa-qubo --config config/reference/qubo_rapt3.toml
raptqa-qubo --config config/reference/qubo_rapt4.toml

# Filter candidates by edit-distance diversity
# (reproduces paper_results/candidates/RAPT4_filtered_ed5.csv bit-for-bit)
python scripts/filter_rna_sequences.py config/reference/filter_rapt4.toml
```

Configuration files are in `config/reference/` (production) and `config/tests/` (CI/smoke tests). All options are documented in `config/templates/default_config.toml`.

## Repository Structure

```
RaptQA/
├── selex_rbm/          # Core Python package
│   ├── cli/            #   CLI entry points (train, eval, qubo, preprocess, sample)
│   ├── models.py       #   MultiTemperatureRBM model
│   ├── training/       #   Training engine and services
│   ├── eval/           #   Evaluation metrics and reporting
│   ├── qubo/           #   QUBO formulation and solvers
│   ├── analysis/       #   Hidden unit analysis, energy–enrichment correlation
│   ├── data/           #   Dataset loading and augmentation
│   ├── baselines/      #   Potts DCA baseline
│   └── preprocess/     #   FASTQ preprocessing and structural features
├── scripts/            # Analysis and utility scripts
│   ├── analysis/       #   Benchmark comparisons, DCA evaluation
│   └── download_raw_data.sh  # Download raw FASTQ from DDBJ
├── config/             # TOML configuration files
│   ├── reference/      #   Production configurations
│   ├── tests/          #   Smoke test configurations
│   └── templates/      #   Annotated default config
├── selex_data/         # HT-SELEX datasets
│   ├── RAPT3/          #   Integrin αVβ3 (processed counts + metadata)
│   ├── RAPT4/          #   hFGF9 (processed counts + metadata)
│   └── toy_data_10/    #   Minimal test dataset
├── paper_results/      # Trained models and paper results
├── tests/              # Test suite (pytest)
├── docs/               # Additional documentation
├── pyproject.toml      # Package configuration
└── LICENSE             # CC BY-NC 4.0
```

## Optional: Structural Features

The framework supports optional structural feature expansion (MSA, dot-bracket,
per-base features). These are **not required** for the core RBM training or any
paper results. Enable them via configuration flags when external tools are available:

- [ViennaRNA](https://www.tbi.univie.ac.at/RNA/) — RNAfold, RNAalifold
- [LocARNA](https://locarna.github.io/) — Multiple structural alignment
- [CapR](https://github.com/satoken/capr) — Per-base structural state estimation

See `config/templates/default_config.toml` (`[runtime.struct_features]` section)
for configuration options.

## Testing

```bash
# Unit tests
pytest -q

# Full smoke suite (toy data — trains, evaluates, and generates candidates)
PYTHONPATH=. python tests/run_smoke_suite.py
```

## Citation

If you use RaptQA in your research, please cite:

> [Paper citation — to be added upon publication]

## License

This project is licensed under [CC BY-NC 4.0](LICENSE). Research and non-commercial use is permitted.

Third-party license information: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
