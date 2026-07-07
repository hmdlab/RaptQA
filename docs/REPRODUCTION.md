# Reproducing Paper Results

This guide maps each artifact in `paper_results/` to the configuration and script
that produces it, and documents the environment and the steps to reproduce the
RaptQA manuscript results.

> **What can be reproduced from this repository alone**
>
> - **Model training** (RAPT3 / RAPT4 multi‑β and single‑β RBMs) from the shipped
>   processed count CSVs.
> - **Evaluation** (NLL / AIS log‑likelihood, reconstruction error, enrichment
>   correlations) using the shipped checkpoints in `paper_results/models/`.
> - **QUBO candidate generation** with the built‑in **simulated** solver.
> - **RAPT4 candidate filtering** (edit‑distance diversity selection) — bit‑for‑bit.
>
> **What requires external resources or is not fully reproducible from shipped files**
> is listed under [Caveats](#caveats) (e.g. hardware Ising‑machine benchmarks and
> the RAPT3 candidate solution pool).

---

## Environment

The paper models were trained and evaluated with:

| Component | Version |
|-----------|---------|
| Python | 3.11.3 |
| PyTorch | 2.7.1 (CUDA 12.6 build, `2.7.1+cu126`) |
| CUDA | 12.6 |
| OS | Linux (x86‑64) |

`pyproject.toml` pins the minimum supported PyTorch as `>=2.4`. Install exactly
the tested build for closest parity:

```bash
pip install -e .
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
# CPU-only (toy data, evaluation, simulated QUBO):
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
```

### Hardware

| Stage | Device | Notes |
|-------|--------|-------|
| Toy quick start | CPU | < 1 min |
| RAPT3 / RAPT4 training | CUDA GPU | Production configs use `batch_size = 65536`; this needs a **large‑memory GPU**. Reduce `main.batch_size` for smaller cards. |
| Evaluation | CPU or GPU | Minutes on CPU |
| QUBO (simulated solver) | CPU or GPU | Minutes |
| Hardware Ising‑machine benchmarks | External | Requires SQBM+ / Fujitsu DA / Fixstars Amplify access (see below) |

`raptqa-train` accepts `--device cpu` / `--device cuda:0`.

---

## Artifact → producing config / script

| Artifact (`paper_results/`) | Produced by | Reproducible from shipped data? |
|---|---|---|
| `models/RAPT3/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt3_prod.toml` (20k epochs) | ✅ (retrain) |
| `models/RAPT4/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt4_main.toml` (20k epochs) | ✅ (retrain) |
| `models/RAPT3/single_beta/*.pth` | `raptqa-train --config config/reference/rapt3_single_beta.toml` | ✅ (retrain) |
| `models/*/*/metrics.jsonl` | `raptqa-eval --config config/reference/eval_rapt{3,4}.toml` | ✅ (uses shipped checkpoints) |
| `generated/RAPT4_qubo_solutions_*.csv` | `raptqa-qubo --config config/reference/qubo_rapt4.toml` (simulated) | ✅ |
| `generated/RAPT3_qubo_solutions_*.csv` | `raptqa-qubo --config config/reference/qubo_rapt3.toml` (simulated) | ✅ (simulated sample; top-1000) |
| `generated/RAPT3_qubo_pool_ranklt7286.csv` | ranked SQBM pool actually fed to candidate selection (7285 seqs) | ✅ (shipped) |
| `candidates/RAPT4_filtered_ed5.csv` | `python scripts/filter_rna_sequences.py config/reference/filter_rapt4.toml` | ✅ **bit‑for‑bit** |
| `candidates/RAPT3_filtered_ed5.csv` | `python scripts/filter_rna_sequences.py config/reference/filter_rapt3.toml` | ⚠️ ~98/100 from compact pool (see [Caveats](#caveats)) |
| `benchmarks/*_rank_curve_merged.csv`, `benchmarks/table_min_energy_by_dataset.csv` | `scripts/analysis/compare_sqbm_*` + `merge_fair_protocol_with_annealers.py` | ⚠️ requires commercial solvers |
| Manuscript benchmark figures | `scripts/analysis/render_nature_figures_from_benchmark.py --input-dir <benchmark dir>` | ⚠️ renders from benchmark outputs (above) |

---

## Step‑by‑step

### 1. Data (already included)

Pre‑processed count CSVs and split metadata for both datasets ship under
`selex_data/RAPT3/` and `selex_data/RAPT4/`, so **no preprocessing is required**.
Regenerating counts from raw FASTQ is optional (see the main README): it downloads
the DDBJ runs and converts them with `raptqa-preprocess fastq-to-csv`.

### 2. Train the multi‑β RBM

```bash
# Full paper models (20,000 epochs) — GPU recommended
raptqa-train --config config/reference/rapt3_prod.toml --device cuda:0
raptqa-train --config config/reference/rapt4_main.toml --device cuda:0

# Quick verification (RAPT3, 1,000 epochs)
raptqa-train --config config/reference/rapt3_main_1000.toml --device cuda:0
```

Checkpoints are written to a `Result_*/` directory under the dataset's
`processed/counts/` folder.

### 3. Evaluate

Evaluation uses the shipped checkpoints in `paper_results/models/` by default:

```bash
raptqa-eval --config config/reference/eval_rapt3.toml
raptqa-eval --config config/reference/eval_rapt4.toml
```

### 4. Generate QUBO candidates

```bash
raptqa-qubo --config config/reference/qubo_rapt4.toml   # uses paper_results checkpoint
raptqa-qubo --config config/reference/qubo_rapt3.toml   # see note in that file re: checkpoint
```

Both configs default to the built‑in **simulated** solver. To use a hardware
Ising machine, set the solver mode/token (see [Solver access](#solver-access)).

### 5. Filter candidate sequences

The filter greedily selects sequences that are pairwise ≥ `distance_threshold`
(edit distance) apart and drops solutions identical to a training sequence:

```bash
python scripts/filter_rna_sequences.py config/reference/filter_rapt4.toml
python scripts/filter_rna_sequences.py config/reference/filter_rapt3.toml
```

`filter_rapt4.toml` reproduces `paper_results/candidates/RAPT4_filtered_ed5.csv`
exactly from the shipped RAPT4 solutions. See [Caveats](#caveats) for RAPT3.

### 6. Benchmarks and figures (external solvers)

The solver‑comparison data (`paper_results/benchmarks/`) and the manuscript
benchmark figures are produced by the `scripts/analysis/compare_sqbm_*` and
`render_nature_figures_from_benchmark.py` scripts. The raw benchmark runs require
access to commercial Ising machines and are **not** reproducible on stock CI
hardware; the merged rank‑curve / min‑energy CSVs are provided so the figures can
be re‑rendered without re‑running the solvers.

---

## Solver access

QUBO solver tokens are read from environment variables (never hard‑coded):

| Variable | Solver |
|----------|--------|
| `AMPLIFY_TOKEN_SQBM` / `AMPLIFY_TOKEN_FIXSTARS` | Fixstars Amplify / SQBM+ |
| `AMPLIFY_TOKEN_FUJITSU_DA` | Fujitsu Digital Annealer |
| `AMPLIFY_TOKEN` | Generic fallback |

Install the SDK with `pip install -e ".[qubo]"`. Without a token the simulated
solver is used.

---

## Caveats

- **RAPT3 candidate reproduction fidelity.** The RAPT3 candidates were selected
  from a large hardware SQBM sample pool (~11M reads). We ship the compact ranked
  pool actually fed to selection — `paper_results/generated/RAPT3_qubo_pool_ranklt7286.csv`
  (7285 unique solutions) — and `filter_rapt3.toml` reproduces **98/100** of the
  shipped candidates from it (`exclude_dist_zero` + pairwise edit‑distance ≥ 5,
  `max_selected = 100`, novelty from the RAPT3 split). The remaining 2 depend on
  the full ~11M‑sample SQBM pool (~286 MB), which is raw commercial‑hardware
  (Ising‑machine) output and is **not shipped** — available from the authors on
  request; it is not required to reproduce the pipeline. The **authoritative**
  candidate set is shipped in `paper_results/candidates/RAPT3_filtered_ed5.csv`.
  RAPT4 reproduces bit‑for‑bit. Note: `generated/RAPT3_qubo_solutions_*.csv` is
  the top‑1000 nearest‑neighbour‑annotated sample and is not the full selection pool.
- **Model config snapshots** under `paper_results/models/*/config_*.toml` record
  the original training run and reference a `data/…` path layout. Use the
  `config/reference/*.toml` files (which reference `selex_data/…`) to re‑run.
- **`qubo_rapt3.toml`** points at a self‑trained epoch‑999 checkpoint; run
  `rapt3_main_1000.toml` first, or repoint `checkpoint_dir` to
  `paper_results/models/RAPT3/multi_beta`.
