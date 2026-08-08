# Reproducing paper results

This guide describes the software environment, data, commands, and released
artifacts associated with the RaptQA manuscript. Run commands from the
repository root.

The reference configurations document the recorded training protocol.
Checkpoint provenance, exact file hashes, and the limit on byte-identical
retraining are documented in
[`paper_results/README.md`](../paper_results/README.md).

## Reproduction map

Paths in the first column are relative to `paper_results/`.

| Released artifact | Command or source | Additional requirement |
| --- | --- | --- |
| `models/RAPT1/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt1_prod.toml` | CUDA GPU recommended |
| `models/RAPT3/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt3_prod.toml` | CUDA GPU recommended |
| `models/RAPT4/multi_beta/checkpoint_epoch_19999.pth` | `raptqa-train --config config/reference/rapt4_main.toml` | CUDA GPU recommended |
| Independent single-beta checkpoints under `models/` | `scripts/analysis/train_single_beta.py` | CUDA GPU recommended |
| Negative log-likelihood (NLL) estimated by annealed importance sampling (AIS) | `raptqa-eval --config config/reference/eval_<dataset>.toml` | Shipped checkpoints |
| `source_data/dca/` | `scripts/analysis/launch_potts_pcd_paper_runs.py` | Long CUDA workload |
| Integrin direct coupling analysis (DCA) partial correlation | `scripts/analysis/eval_potts_pcd_partial_correlation.py` | Pinned compressed FASTQ and DCA checkpoints |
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

`constraints/paper-recorded.txt` lists the Python-package versions found in
released run metadata and analysis manifests. Other package versions were not
recorded, so this file is a partial environment record rather than a complete
lockfile. See `constraints/README.md` for the supporting artifacts and
installation scope.

Install PyTorch before the editable package to retain the selected CPU or CUDA
build:

```bash
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
pip install -c constraints/paper-recorded.txt -e .
```

For CPU-only toy, evaluation, and simulated-QUBO runs, install the PyTorch CPU
wheel and then use `pip install -e .`; the constraints file specifies the
recorded `+cu126` build and does not apply to a CPU installation. Production
training uses `batch_size = 65536`; reduce the batch size for GPUs with less
memory. AIS evaluation is also substantially faster on a GPU.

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

Replay output is written under each dataset's `raw/` directory for comparison;
the command does not overwrite the released count tables.

RAPT1 count tables retain extracted reads of 28-32 nt. The loader selects the
read-count-weighted modal length of 30 nt, giving 317,548 sequence–round records
and 306,989 unique model-input sequences. `selex_data/RAPT1/README.md`
identifies the exact released count tables and fixed split.

RAPT3 and RAPT4 likewise retain the complete processed length ranges and select
the read-count-weighted modal lengths of 40 nt and 35 nt, respectively. The
corresponding dataset notes give the source accessions, selected-length counts,
fixed split membership, and checksums. Because the historical split files do
not record how the seed was applied, the stored sequence lists define the
released membership.

Raw DRA records remain third-party data. Licensing of contributor-authored
processing and derived artifacts is described in
[`DATA_LICENSE.md`](../DATA_LICENSE.md) and
[`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

## 2. Train the restricted Boltzmann machines (RBMs)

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

RAPT1 has two checkpoint pairs with seed 27182818.
`paper_results/models/RAPT1/multi_beta/` and
`paper_results/models/RAPT1/single_beta/` contain the design-run checkpoints;
the multi-beta checkpoint was used for QUBO candidate generation.
`paper_results/models/RAPT1/model_comparison_seed27182818/` contains the pair
used for the representative NLL analysis and belongs to a
separate ten-seed model-comparison series. Checkpoint roles and hashes are
listed in
[`paper_results/README.md`](../paper_results/README.md#rapt1-checkpoint-identity).

The model `config_input_snapshot.toml` and `config_resolved.toml` files retain
the original run layout with private roots replaced by `<TRAIN_ROOT>` or
`<REDACTED>`; reference configurations use repository-relative paths.

## 3. Evaluate representative models

The reference evaluation files point to the released multi- and single-beta
checkpoints:

```bash
raptqa-eval --config config/reference/eval_rapt1.toml
raptqa-eval --config config/reference/eval_rapt3.toml
raptqa-eval --config config/reference/eval_rapt4.toml
```

The paper settings evaluate final-round sequences from the fixed validation
split with raw read count >= 5 (`read_count_threshold = 5`): RAPT1/TG2 (n=58),
RAPT3/Integrin (n=69), and RAPT4/hFGF9 (n=79). This held-out split is stored as
the `test_seqs` list in each dataset's `metadata/split_info.json`. Negative
log-likelihood (NLL) is estimated by annealed importance sampling (AIS), using
128 chains, 1,000 intermediate distributions, and two Gibbs updates per
intermediate distribution. Each evaluation config names the independent
single-beta checkpoint explicitly and writes results under
`artifacts/eval_reference/`. The evaluator resets the random-number generators
before each model's metrics, matching the source-data calculation.

These commands evaluate the seed-27182818 representative checkpoints. Their
unweighted mean NLL values are recorded in
`paper_results/source_data/rbm/per_sequence_summary.json`; the main
model-comparison figure reports the corresponding ten-seed aggregates rather
than these representative values.

The `--top-n 200` option evaluates an auxiliary cohort of 200 high-count
sequences. It replaces the read-count-threshold cohort and is not used for the
main-paper NLL comparison.

## 4. Train and evaluate the Potts DCA baseline

The Potts direct coupling analysis (DCA) baseline is trained with persistent
contrastive divergence (PCD). The launcher fixes the three targets, ten seeds,
PCD and AIS settings, evaluation cohorts, and output schema. The first command
prints the job plan; the second runs up to three jobs on each of two GPUs.

```bash
python scripts/analysis/launch_potts_pcd_paper_runs.py \
  --raw-output-root artifacts/potts_pcd_paper

python scripts/analysis/launch_potts_pcd_paper_runs.py \
  --raw-output-root artifacts/potts_pcd_paper \
  --gpus 0 1 --slots-per-gpu 3 --execute
```

On restart, the launcher checks existing outputs and skips completed jobs.
Per-target aggregates are written below
`artifacts/potts_pcd_paper/aggregates/`; the released aggregate, seedwise, and
per-sequence values are in `paper_results/source_data/dca/`.

The Integrin direct coupling analysis (DCA) partial-correlation workflow also
requires the pinned R5 (`DRR201872.fastq.bz2`) and R6
(`DRR201873.fastq.bz2`) files, the fixed split, and all ten DCA checkpoints.
Their accessions and SHA-256 values are recorded in
`paper_results/source_data/preprocessing/RAPT3_36nt_contract.json`. Download
the exact archived FASTQ files and verify their bytes with:

```bash
raptqa_r3_raw=selex_data/RAPT3/raw/canonical_fastq
mkdir -p "$raptqa_r3_raw"
curl --fail --location \
  --output "$raptqa_r3_raw/DRR201872.fastq.bz2" \
  https://ddbj.nig.ac.jp/public/ddbj_database/dra/fastq/DRA009/DRA009384/DRX192271/DRR201872.fastq.bz2
curl --fail --location \
  --output "$raptqa_r3_raw/DRR201873.fastq.bz2" \
  https://ddbj.nig.ac.jp/public/ddbj_database/dra/fastq/DRA009/DRA009384/DRX192272/DRR201873.fastq.bz2
(
  cd "$raptqa_r3_raw"
  printf '%s  %s\n' \
    ac43efcf2ce1764fd2b7616e4a1301697927ebaeded9dcd93bd72d760a86b84c DRR201872.fastq.bz2 \
    ea2f56e3b9cfbf9d135b62b442fe950f31bc23fb7df41c993280239cd81f69c3 DRR201873.fastq.bz2 \
    | sha256sum -c -
)
```

The general `scripts/download_raw_data.sh` helper uses `fasterq-dump` to
reconstruct uncompressed FASTQ. Its output is suitable for preprocessing
replay, but it is not byte-identical to these archived `.bz2` files and cannot
satisfy the canonical partial-correlation input check. Inspect the evaluation
interface with:

```bash
python scripts/analysis/eval_potts_pcd_partial_correlation.py --help
```

Its released results are under
`paper_results/source_data/dca/RAPT3/partial_correlation/`. Files under
`paper_results/source_data/fairness/` compare alternative single-beta training
cohorts and hidden-unit counts.
The partial-correlation and fairness analyses use the exact 36-nt forward
extraction anchor
`AATACGACTCACTATAGGGAGAACTTCGACCAGAAG`, allow arbitrary upstream read bases,
and evaluate the resulting R5/R6 cohort from the fixed validation split (n=61;
partial-correlation test: 58 degrees of freedom). The NLL analysis uses a
separate final-round cohort from the same split, defined by a read count of at
least 5 (n=69).

Here, 36 nt is the length of the forward read-extraction anchor; the random
region modeled by RaptQA remains 40 nt. The anchor is the 36-nt suffix of the
37-nt filtering motif reported with the source dataset and is not part of the
modeled random region.

The Integrin component-ablation and L1-squared analysis evaluates eight
conditions with ten seeds per condition, for a total of 80 final checkpoints.
Inspect the two entry points before launching the long GPU run:

```bash
python scripts/analysis/launch_integrin_ablation_l1sq_sweep.py --help
python scripts/analysis/eval_integrin_ablation_l1_sweep.py --help
```

After all checkpoints have completed, the evaluator computes the GC-controlled
score-enrichment partial correlation on the R5/R6 cohort (n=61) and the
AIS-estimated NLL on the final-round cohort (n=69) for each condition and seed.

## 5. Export or solve the QUBOs

Export the four solver-independent quadratic unconstrained binary optimization
(QUBO) problems from the released checkpoints:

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

The one-hot-encoding penalty multiplier `kappa` was 2.0 for the recorded TG2
SQBM+ protocol and 1.0 for the recorded TG2 Fixstars protocol. To check QUBO
construction locally without reproducing the hardware sampling protocol,
append:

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
- `paper_results/candidates/RAPT3_spr_tested_candidates.csv` (ten Integrin
  candidates measured by surface plasmon resonance (SPR))
- `paper_results/candidates/RAPT4_filtered_ed5.csv` (twelve filtered hFGF9
  candidates; the first ten were measured by SPR)

The TG2 SQBM+ protocol excludes exact matches to the all-round observed set.
The TG2 Fixstars, Integrin, and hFGF9 protocols use pairwise diversity for
selection and report distance to observed sequences afterward.

For Integrin, candidate selection uses the compact ranked pool
`paper_results/generated/RAPT3_qubo_pool_ranklt7286.csv`. The larger hardware
return is not needed to reproduce the ten tested candidates; the top-1,000
annotated file is provided for analysis only.

## 7. Render source-data panels

`paper_results/source_data/figure_table_source_map.csv` maps figures and tables
to their numerical inputs. Render the supported panels with:

```bash
python scripts/analysis/render_publication_figures.py \
  --source-data paper_results/source_data \
  --output-dir reproduced_figures
```

The renderer reconstructs the supported data-driven panels. It does not
assemble the final multi-panel layouts, conceptual artwork, or sensorgram
graphics, which are maintained with the manuscript materials outside this
source repository. Numerical SPR measurements are available under
`paper_results/source_data/spr/`. Current 280-seed solver aggregates and paired
tests are under `paper_results/source_data/solver/`.

### Maintainer-only Source Data assembly

The released Source Data can be inspected, rendered, and checksum-verified
from a standalone public clone using the commands above and below. Rebuilding
the bundle requires a maintainer-side bulk snapshot and four recomputation
output directories, which are not distributed in this repository. The command
below records the assembly interface.
It is not expected to run from a standalone public clone:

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
(cd selex_data/RAPT3 && sha256sum -c SHA256SUMS.txt)
(cd selex_data/RAPT4 && sha256sum -c SHA256SUMS.txt)
```
