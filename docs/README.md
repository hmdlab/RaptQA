# RaptQA Toolkit Overview

This repository contains the code and curated datasets used to model HT-SELEX enrichment dynamics with multi-β Restricted Boltzmann Machines (RBMs) and to design RNA aptamers via QUBO optimisation. The implementation distils the workflow described in the original RaptQA LaTeX manuscript (`/home/uno/Work/AIST-RNA-annealer/250717_doc`) into an end-to-end, reproducible software stack.

## 1. Scientific Background

### 1.1 HT-SELEX as an annealing process
High-throughput SELEX iteratively enriches functional aptamer sequences through alternating selection and amplification. Each selection round sharpens the distribution over sequence space and can be interpreted as raising an inverse-temperature parameter β. Modelling all rounds jointly therefore resembles learning an annealing trajectory over the underlying fitness landscape.

### 1.2 Multi-β RBM formulation
To capture higher-order epistasis beyond pairwise models (e.g. DCA), we employ an RBM with:

- **Fitness energy** \(E(s; \theta_E)\) parameterised by hidden units that couple to arbitrary-order multinucleotide patterns.
- **Background energy** \(G(s; \theta_G)\) absorbing β-independent effects such as initial library biases or PCR/sequencing skews.
- **Round-specific inverse temperature** \(β_r\) so the observed probability of sequence \(s\) at round \(r\) follows:
  \[
  P_r(s) \propto \exp\{β_r E(s; \theta_E) + G(s; \theta_G)\}.
  \]

Learning proceeds in three stages:
1. **Pretraining** to initialise the energy component on the terminal round.
2. **Multi-β joint training** using Contrastive Divergence / Persistent CD with scheduling over \(β_r\).
3. **Monitoring** via reconstruction error, pseudo-likelihood increments, AIS estimates, and round-wise metrics to ensure the learnt fitness landscape generalises across rounds.

### 1.3 QUBO-driven sequence design
The learnt fitness energy is mapped to a quadratic unconstrained binary optimisation (QUBO) problem. Each nucleotide position is one-hot encoded; hidden-unit activations generate quadratic coupling terms. Solving the QUBO (with quantum annealers or classical quantum-inspired solvers) yields low-energy candidate sequences that extend beyond the training distribution while avoiding local minima that would confound Gibbs sampling.

### 1.4 Model interpretation
The hidden units act as motif detectors. By analysing weight tensors, activation statistics, and energy contributions we recover cooperative sequence features (e.g. G-quadruplex patterns) that explain functional activity—closing the “Learn → Design → Understand” loop emphasised in the RaptQA manuscript.

### 1.5 Regularisation and diagnostics
The model is trained on read-count–weighted log-likelihood. Persistent Contrastive
Divergence (PCD) chains track the annealing schedule, while auxiliary losses stabilise
learning:

- **L2 terms** on weights, β drift, and visible biases to prevent runaway energies.
- **Activation sparsity** and diversity penalties that encourage complementary hidden-unit
  motifs instead of redundant detectors.
- **Non-negativity constraints** (optional) for interpretability when mapping hidden weights
  back to sequence logos.

Diagnostic hooks mirror the derivations in the manuscript: reconstruction errors, pseudo
likelihood increments, AIS estimates, per-round KL divergences, and marginal nucleotide
distributions are logged after both light and heavy evaluation intervals. These metrics are
written alongside configuration snapshots so every experimental run is reproducible.

### 1.6 From RBM energy to deployable QUBO models
A learned RBM energy defines a Gibbs distribution over one-hot nucleotides. To design new
aptamers we freeze β at the terminal round, translate visible/hidden interactions into a QUBO,
and solve it with either the SQBM or Fujitsu Digital Annealer back-ends. Linear terms capture
single-nucleotide preferences; quadratic couplings encode cooperative motifs induced by hidden
units. The procedure matches the analytical bridge described in `main.tex`: gauge offsets keep
absolute energies comparable, and solution batches are post-filtered against the training set to
surface genuinely novel candidates.

## 2. Repository Layout

```
data/
  <dataset>/
    raw/
      fastq/             # Original sequencing reads (if available)
      archives/          # Optional zipped archives
      csv/               # Raw count tables from SELEX rounds (toy data)
    processed/
      counts/            # Canonical per-round count tables (CSV/FASTA/XLSX manifestations)
      csv/               # Derived metrics, QC summaries, or cache artefacts (.gitkeep when empty)
    metadata/
      split_info.json    # Train/test split metadata used in training scripts
scripts/
  selex_rbm-*.py         # Legacy wrappers kept for backwards compatibility
selex_rbm/
  cli/                   # Modern CLI entry points (train/preprocess/eval/qubo)
  eval/                  # New evaluation config & runner bridge
  legacy/                # Original standalone analysis scripts
config/
  eval_toy.toml          # Example evaluation run for toy_data_10
  qubo_toy.toml          # Example QUBO submission for toy_data_10
  toy_smoke.toml         # Lightweight training config for smoke tests
  toy_test.toml          # Medium-sized training recipe (200 epochs)
docs/
  README.md              # This document
```

Directories that are intentionally empty (for example when a dataset ships counts but
no raw FASTQ) include a `.gitkeep` placeholder so the tree structure stays aligned
across all datasets.

## 3. Datasets

The following curated datasets are provided under `data/`:

| Dataset    | Rounds | Raw FASTQ | Round-count CSV | Notes |
|------------|:------:|:---------:|:----------------:|-------|
| `CDga7`    | 2      | ✓         | ✓                | Early SELEX rounds and count summaries. |
| `RAPT3`    | 4      | ✓         | ✓                | Full multi-round data used in the manuscript. |
| `RAPT4`    | 6      | ✓         | ✓                | Includes optional archive of original FASTQ delivery. |
| `RAPT20`   | 8      | —         | ✓                | Only processed counts available. |
| `TBc10`    | 4      | ✓         | ✓                | Additional benchmarking dataset. |
| `toy_data_10` | 3   | ✓         | ✓                | Minimal subset for automated testing. |

“Round-count CSV” indicates that the dataset ships canonical per-round tables in
`processed/counts`, ready for immediate consumption by the training and QUBO pipelines.

All derived figures, result dumps, and historical `Result_*` directories have been removed from version control to keep the repository focused on reproducible inputs.

## 4. Data Flow & Reproducibility

1. **Raw ingestion.** Sequencing deliveries (FASTQ/FASTA archives) live under
   `raw/fastq` or `raw/archives`; count tables exported from upstream pipelines can be
   cached in `raw/csv`. The preprocessing CLI (`python -m selex_rbm.cli.preprocess`)
   consolidates these inputs, performs filtering/log transforms, and writes canonical
   round-count CSV files into `processed/counts` alongside QC summaries in
   `processed/csv`.
2. **Training inputs.** All training/evaluation/QUBO configs now point to
   `processed/counts`. Corresponding `metadata/split_info.json` defines the deterministic
   train/test split; setting `data.split_file` in TOML keeps the split stable across reruns.
3. **Experiment artefacts.** Each training run emits a `Result_{hyperparams}` folder next to
   the dataset; resolved configs, RNG seeds, and metric logs are copied there before model
   checkpoints are written. Downstream evaluation/QUBO stages append their own sub-folders
   (e.g. `eval_*`, `qubo_*`) inside the run directory.
4. **External solvers.** The repository expects the SQBM token in
   `AMPLIFY_TOKEN_SQBM` and the Fujitsu Digital Annealer token in
   `AMPLIFY_TOKEN_DA`. Leaving these unset triggers informative errors instead of silent
   failures, making it obvious when an annealing backend must be run manually.
5. **Regression harness.** `tests/run_smoke_suite.py` orchestrates the full pipeline on the
   `toy_data_10` dataset (training → evaluation → QUBO → legacy analytics). Keep this suite
   green whenever a refactor touches shared utilities.

## 5. Command-line Workflows

### 5.1 Training a multi-β RBM
```bash
python -m selex_rbm.cli.train --config config/toy_test.toml
```
Key configuration sections:
- `[data]` : dataset directory and split parameters.
- `[pretrain]` : E/G pretraining schedule.
- `[main]` : multi-β training epochs, learning rates, and sampling options.

### 5.2 Evaluation
```bash
python -m selex_rbm.cli.eval --config config/eval_toy.toml
```
The TOML schema (see `selex_rbm/eval/config.py`) supports overrides for sampling density, AIS hyperparameters, hidden-unit factors, and output directories while automatically copying the resolved configuration alongside results.

### 5.3 QUBO Generation and Submission
```bash
export AMPLIFY_TOKEN_SQBM=SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF
python -m selex_rbm.cli.qubo --config config/qubo_toy.toml
```
`num_solves` defaults to 10 for rapid iteration. The runner writes the resolved config and Amplify results under the checkpoint directory.

### 5.4 Smoke-test the full pipeline
```bash
python tests/run_smoke_suite.py
```
This command executes:
1. Smoke-scale training (`config/toy_smoke.toml`).
2. Evaluation with reduced sampling.
3. QUBO conversion (5 solves, configurable via environment token).
4. Legacy analyses: RBM sampling, contribution analysis, energy/enrichment plotting, QUBO metrics, hidden-unit inspection, and diversity visualisation.

Successful completion confirms that every major script remains functional against `toy_data_10`.

## 6. Software Architecture

### 6.1 Modular training stack

- **`selex_rbm/training/engine.py`** — home of the `Trainer` class orchestrating pretraining and multi-β epochs. All filesystem interactions route through the artifact manager and helper modules, keeping the engine focused on high-level control flow.
- **`selex_rbm/training/config.py`** — dataclasses, validation, and CLI override helpers. `resolve_training_config` normalises defaults (e.g. `lr_beta`, split paths) so downstream code never has to patch configs on the fly.
- **`selex_rbm/training/artifacts.py`** — `ArtifactManager` wrapper around run directories. Pretrain outputs, debug dumps, and heavy-eval artefacts are all generated via this class to maintain a predictable layout.
- **Helper modules** (`metrics.py`, `plots.py`, `reporting.py`, `sampling.py`) expose focused, testable functions. Unit tests live under `tests/` and can be executed with `python -m unittest discover tests`.
- **CLI layer** (`selex_rbm/cli/*.py`) parses arguments, applies runtime overrides, and instantiates the relevant engine/config objects.

### 6.2 Testing cadence

1. Run unit tests: `python -m unittest discover tests`.
2. Run the smoke suite: `python tests/run_smoke_suite.py`.
3. Stage, commit, and push once both pass (see `docs/refactoring_plan.md` for the living roadmap and git cadence expectations).

## 7. Legacy Scripts

The original standalone utilities now live in `selex_rbm/legacy/`. They are still accessible through the wrappers in `scripts/` but the recommended path is to call them programmatically (as demonstrated in the smoke suite) so configuration can be set without editing globals.

The `selex_rbm.analysis` package provides thin dataclass-based adapters around the legacy entry points:
- `run_sample_rbm`, `run_qubo_contribution`, and `run_qubo_metrics` cover sampling, contribution analysis, and QUBO reporting.
- `run_energy_vs_enrichment`, `run_hidden_unit_plots`, and `run_sequence_diversity` bridge the plotting utilities.

Each helper normalises paths, avoids reliance on hard-coded directories from the original scripts, and can load TOML payloads when you prefer configuration files over imperative setup.

## 8. Extending the Toolkit

1. **New datasets** – place raw FASTQ/CSV files under `data/<dataset>/raw/` following the established layout and provide `metadata/split_info.json` if train/test splits are fixed.
2. **Custom training recipes** – copy `config/toy_test.toml` and adjust `[pretrain]` / `[main]` parameters (e.g. hidden-unit factors, learning rates).
3. **Evaluation & QUBO** – clone and edit the sample TOML files for new checkpoints.
4. **Advanced analysis** – the legacy modules may be invoked directly for bespoke visualisations; the smoke suite serves as a usage reference.

## 9. Further Reading

The theoretical derivations, extended benchmarking, and biological case studies are documented in `/home/uno/Work/AIST-RNA-annealer/250717_doc/main.tex`. The conceptual highlights embedded here are:
- Interpreting SELEX enrichment as annealing over an RBM-based fitness landscape.
- Decomposing round-specific abundance into fitness and background energies.
- Mapping RBM energies to QUBO objectives solvable by quantum annealers / digital annealers.
- Extracting design motifs from hidden-unit statistics to rationalise aptamer activity.

Researchers familiar with bioinformatics and statistical physics should find enough context in this document to reproduce and extend the computational pipeline.
