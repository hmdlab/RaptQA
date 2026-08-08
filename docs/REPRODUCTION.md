# Reproducing paper results

This is the authoritative guide to the configurations, commands, and external
inputs used for the RaptQA manuscript. Run commands from the repository root.

## Reproduction map

| Released artifact | Command or source | Additional requirement |
| --- | --- | --- |
| `models/RAPT1/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt1_prod.toml` | CUDA GPU recommended |
| `models/RAPT3/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt3_prod.toml` | CUDA GPU recommended |
| `models/RAPT4/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt4_main.toml` | CUDA GPU recommended |
| Independent single-beta checkpoints under `models/` | `scripts/analysis/train_single_beta.py` | CUDA GPU recommended |
| Representative AIS-NLL evaluation | `raptqa-eval --config config/reference/eval_<dataset>.toml` | Shipped checkpoints |
| `source_data/dca/` | Potts-PCD launcher and aggregator | Long CUDA workload |
| Integrin DCA partial correlation | `eval_potts_pcd_partial_correlation.py` | Pinned compressed FASTQ and DCA checkpoints |
| Recorded QUBO solver pools | `raptqa-qubo --config config/reference/qubo_*.toml` | Corresponding remote solver access |
| `qubo_inputs/` | `scripts/analysis/export_paper_qubo_inputs.py` | Shipped checkpoints; no solver access |
| Candidate tables | `scripts/filter_rna_sequences.py` with `filter_*.toml` | Shipped ranked pools |
| `source_data/` panels | `scripts/analysis/render_publication_figures.py` | Shipped source-data bundle |
| `source_data/solver/` | Released 280-seed aggregates | Raw reruns require solver access |

The recorded outputs are included in `paper_results/`, so figures and most
evaluations do not require retraining or renewed solver access.

## Environment

The paper computations used:

| Component | Version |
| --- | --- |
| Python | 3.11.3 |
| PyTorch | 2.7.1 (`2.7.1+cu126`) |
| CUDA | 12.6 |
| OS | Linux x86-64 |

Install PyTorch before the editable package to retain the selected CPU or CUDA
build:

```bash
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
pip install -e .
```

For CPU-only toy, evaluation, and simulated-QUBO runs, substitute the PyTorch
CPU index. Production training uses `batch_size = 65536`; reduce the batch size
for GPUs with less memory. Paper AIS evaluation is also substantially faster on
a GPU.

## 1. Data inputs

Processed count tables and fixed split metadata are released under
`selex_data/RAPT1/`, `selex_data/RAPT3/`, and `selex_data/RAPT4/`. They are the
model-training inputs and require no preprocessing.

| Dataset | Target | Public raw reads |
| --- | --- | --- |
| RAPT1 | TG2 | DRA009383, R0-R8 |
| RAPT3 | Integrin αVβ3 | DRA009384, R3-R6 |
| RAPT4 | hFGF9 | DRA019577, R1-R6 |

To replay extraction from DDBJ with SRA Toolkit installed:

```bash
bash scripts/download_raw_data.sh all
```

RAPT1 count tables retain extracted reads of 28-32 nt. The loader selects the
read-count-weighted modal length of 30 nt, giving 317,548 round-specific records
and 306,989 unique model-input sequences. The released tables and split hashes
in `selex_data/RAPT1/README.md` define the canonical byte-level inputs.

Raw DRA records remain third-party data. Licensing of contributor-authored
processing and derived artifacts is described in
[`DATA_LICENSE.md`](../DATA_LICENSE.md) and
[`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

## 2. Train the RBMs

Train the three representative multi-beta models for 20,000 epochs:

```bash
raptqa-train --config config/reference/rapt1_prod.toml --device cuda:0
raptqa-train --config config/reference/rapt3_prod.toml --device cuda:0
raptqa-train --config config/reference/rapt4_main.toml --device cuda:0
```

A shorter Integrin verification run is available as
`config/reference/rapt3_main_1000.toml`. Training outputs checkpoints, resolved
configuration, metadata, and metrics below the configured `Result_*/`
directory.

The independent single-beta baselines use only each target's final round (R8,
R6, and R6 for RAPT1, RAPT3, and RAPT4) and the settings below:

```bash
for dataset in RAPT1 RAPT3 RAPT4; do
  python scripts/analysis/train_single_beta.py \
    --data-dir "selex_data/${dataset}/processed/counts" \
    --split-json "selex_data/${dataset}/metadata/split_info.json" \
    --output-dir "artifacts/models/${dataset}/single_beta" \
    --round final --epochs 20000 --batch-size 65536 --cd-k 2 \
    --lr 0.0001 --hidden-factor 4 --l1-square-lambda 0.001 \
    --weight-decay 0.01 --adam-beta1 0.9 --adam-beta2 0.999 \
    --seed 27182818 --light-interval 200 --checkpoint-interval 1000 \
    --device cuda:0
done
```

The RAPT1 checkpoints in `paper_results/models/RAPT1/{multi_beta,single_beta}`
are the design/QUBO run. The later ten-seed model-comparison series is
distinct; checkpoint roles and the design-checkpoint hash are recorded in
[`paper_results/README.md`](../paper_results/README.md#rapt1-checkpoint-identity).
The seed-27182818 member used for the representative TG2 NLL analysis is
released separately under
`paper_results/models/RAPT1/model_comparison_seed27182818/`.

## 3. Evaluate representative models

The reference evaluation files point to the released multi- and single-beta
checkpoints:

```bash
raptqa-eval --config config/reference/eval_rapt1.toml
raptqa-eval --config config/reference/eval_rapt3.toml
raptqa-eval --config config/reference/eval_rapt4.toml
```

The paper settings evaluate the fixed validation split's final-round sequences
with raw read count >= 5 (`read_count_threshold = 5`): RAPT1/TG2 (n=58),
RAPT3/Integrin (n=69), and RAPT4/hFGF9 (n=79). AIS uses 128 chains, 1,000
intermediate distributions, and two Gibbs updates per intermediate
distribution. Each evaluation config names the independent single-beta
checkpoint explicitly and writes results under `artifacts/eval_reference/`.
The evaluator resets the random-number generators before each model's metrics,
matching the source-data calculation.

These commands evaluate the seed-27182818 representative checkpoints. Their
unweighted mean NLL values are recorded in
`paper_results/source_data/rbm/per_sequence_summary.json`; the main model-
comparison figure reports the corresponding ten-seed aggregates rather than
these representative values.

For auxiliary diagnostics on a fixed number of high-count sequences, override
the canonical threshold cohort with, for example, `--top-n 200`. This Top-N
cohort is not the main-paper NLL evaluation set.

## 4. Train and evaluate the Potts-PCD baseline

The launcher fixes the three targets, ten seeds, PCD and AIS settings,
evaluation cohorts, and output schema. The first command prints the job plan;
the second runs up to three jobs on each of two GPUs.

```bash
python scripts/analysis/launch_potts_pcd_paper_runs.py \
  --raw-output-root artifacts/potts_pcd_paper

python scripts/analysis/launch_potts_pcd_paper_runs.py \
  --raw-output-root artifacts/potts_pcd_paper \
  --gpus 0 1 --slots-per-gpu 3 --execute
```

Completed jobs are validated and skipped on restart. Per-target aggregates are
written below `artifacts/potts_pcd_paper/aggregates/`; the released aggregate,
seedwise, and per-sequence values are in `paper_results/source_data/dca/`.

The Integrin DCA partial-correlation workflow additionally requires the pinned
compressed R5/R6 FASTQ files, the canonical split, and all ten DCA checkpoints.
The hash contract is encoded in the script; inspect its command-line interface
with:

```bash
python scripts/analysis/eval_potts_pcd_partial_correlation.py --help
```

Its released results are under
`paper_results/source_data/dca/RAPT3/partial_correlation/`. Files under
`source_data/fairness/` are the separate RBM capacity/data-matching analysis.
Both analyses use the exact 36-nt forward extraction anchor
`AATACGACTCACTATAGGGAGAACTTCGACCAGAAG`, allow arbitrary upstream read bases,
and validate the resulting fixed-test R5/R6 cohort at n=61
(partial-correlation test df=58). The NLL cohort remains the independent
fixed-test, final-round read-count >=5 cohort at n=69.

The Integrin component-ablation and L1-squared sweep has a separate immutable
8-condition x 10-seed training/evaluation contract. Inspect the two entry
points before launching the long GPU run:

```bash
python scripts/analysis/launch_integrin_ablation_l1sq_sweep.py --help
python scripts/analysis/eval_integrin_ablation_l1_sweep.py --help
```

The training sweep must produce all 80 final checkpoints. The evaluator must
then complete both per-sequence analyses before its outputs can enter the
publication Source Data bundle.

## 5. Export or solve the QUBOs

Export the four solver-independent problems from the released checkpoints:

```bash
python scripts/analysis/export_paper_qubo_inputs.py
```

Each directory in `paper_results/qubo_inputs/` contains an upper-triangular
coefficient table, variable map, constant offset, and checkpoint/config
provenance for one protocol: Integrin SQBM+, hFGF9 SQBM+, TG2 SQBM+, or TG2
Fixstars.

The paper configs default to their recorded remote protocol. For example:

```bash
raptqa-qubo --config config/reference/qubo_rapt1.toml
raptqa-qubo --config config/reference/qubo_rapt1_fixstars.toml
raptqa-qubo --config config/reference/qubo_rapt3.toml
raptqa-qubo --config config/reference/qubo_rapt4.toml
```

The recorded TG2 SQBM+ and Fixstars penalties are `kappa=2.0` and `kappa=1.0`,
respectively. To check QUBO construction locally without reproducing the
hardware sampling protocol, append:

```text
--solver-mode simulated --num-solves 1
```

Install the remote integration with `pip install -e ".[qubo]"`. Tokens are read
from the environment:

| Variable | Backend |
| --- | --- |
| `AMPLIFY_TOKEN_SQBM` | SQBM+ |
| `AMPLIFY_TOKEN_FIXSTARS` | Fixstars Amplify AE |
| `AMPLIFY_TOKEN_FUJITSU_DA` or `AMPLIFY_TOKEN_DA` | Fujitsu Digital Annealer |
| `AMPLIFY_TOKEN` | Generic fallback |

An Amplify-compatible endpoint can instead be supplied through
`AMPLIFY_CLIENT_URL` or `AMPLIFY_URL`.

## 6. Filter candidate sequences

Candidate filtering greedily enforces pairwise edit-distance diversity.
Protocol-specific exact-match exclusion is encoded in each TOML.

```bash
python scripts/filter_rna_sequences.py config/reference/filter_rapt1_sqbm.toml
python scripts/filter_rna_sequences.py config/reference/filter_rapt1_fixstars.toml
python scripts/filter_rna_sequences.py config/reference/filter_rapt3.toml
python scripts/filter_rna_sequences.py config/reference/filter_rapt4.toml
```

The outputs reproduce the selected sequence order in:

- `paper_results/candidates/RAPT1_sqbm_filtered_ed5.csv` (100 TG2 SQBM+)
- `paper_results/candidates/RAPT1_filtered_ed5.csv` (100 TG2 Fixstars)
- `paper_results/candidates/RAPT3_spr_tested_candidates.csv` (ten Integrin SPR
  candidates)
- `paper_results/candidates/RAPT4_filtered_ed5.csv` (twelve hFGF9 candidates)

The TG2 SQBM+ protocol excludes exact matches to the all-round observed set.
The TG2 Fixstars, Integrin, and hFGF9 protocols use pairwise diversity for
selection and report distance to observed sequences afterward.

For Integrin, `generated/RAPT3_qubo_pool_ranklt7286.csv` is the compact ranked
pool used by `filter_rapt3.toml`. The larger raw hardware return is not needed
to reproduce the ten tested candidates. The separate top-1,000 annotated file
is an analysis artifact rather than the selection input.

## 7. Render source-data panels

`paper_results/source_data/figure_table_source_map.csv` maps figures and tables
to their numerical inputs. Render the supported panels with:

```bash
python scripts/analysis/render_publication_figures.py \
  --source-data paper_results/source_data \
  --output-dir reproduced_figures
```

The renderer reconstructs the data-driven panels. The final multi-panel layout,
conceptual artwork, and sensorgram graphics are separate presentation assets.
Current 280-seed solver aggregates and paired tests are under
`paper_results/source_data/solver/`; use those files rather than historical
wide-form benchmark exports.

Rebuild the curated bundle by supplying the stable bulk snapshot separately
from the four newly validated Integrin result directories:

```bash
python scripts/analysis/build_publication_source_data.py \
  --snapshot-root ../manuscript/outputs/analysis_completion_20260714 \
  --integrin-dca-root <recompute-root>/dca_partial_correlation \
  --integrin-fairness-root <recompute-root>/fairness \
  --integrin-ablation-root <recompute-root>/ablation_l1_evaluation \
  --integrin-preprocessing-root <recompute-root>/preprocessing_qc
```

## 8. Verify released artifacts

```bash
(cd paper_results && sha256sum -c SHA256SUMS.txt)
(cd selex_data/RAPT1 && sha256sum -c SHA256SUMS.txt)
```

The model `config_input_snapshot.toml` and `config_resolved.toml` files preserve
their original training paths. Reference configs under `config/reference/`
provide repository-relative paths for reruns.
