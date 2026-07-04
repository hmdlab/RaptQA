# Technical Reference

This document summarizes the public package structure and the stable workflows.
Start with the repository-level `README.md` for setup.

## Package Map

| Path | Role |
| --- | --- |
| `selex_rbm/preprocess/` | FASTQ conversion, filtering, and count normalization. |
| `selex_rbm/training/` | RBM training, sampling resources, checkpointing, and reports. |
| `selex_rbm/training/services/` | Service-oriented trainer components used behind CLI flags. |
| `selex_rbm/eval/` | AIS, reconstruction, ranking, and evaluation reports. |
| `selex_rbm/sampling/` | Gibbs and annealing samplers. |
| `selex_rbm/qubo/` | QUBO builders, solver adapters, and post-processing. |
| `selex_rbm/analysis/` | Plotting and manuscript-oriented analysis helpers. |
| `selex_rbm/cli/` | Public CLI entry points: `train`, `eval`, `sample`, `preprocess`, `qubo`. |

## Data Layout

Datasets follow this structure:

```text
data/<dataset>/
  raw/                 # FASTQ or raw tabular inputs when distributed
  processed/counts/    # normalized count tables consumed by the package
  metadata/            # split metadata and dataset-level auxiliary files
```

Use `data/toy_data_10` for quick local checks. Larger datasets are included for
research reproducibility; confirm redistribution terms before mirroring raw
FASTQ files to a public data host.

## Reusable Data APIs

Use `selex_rbm.data.shared` for split and ranking behavior shared by training
and evaluation:

- `load_or_prepare_split` loads an existing `split_info.json` or creates a
  deterministic split.
- `validate_split_metadata` checks split metadata against current dataset
  files.
- `top_n_sequences` provides stable read-count ranking and tie-breaking.
- `counts_tensor` and `sequence_weight_vector` centralize count tensor
  materialization.

New code should call these helpers instead of duplicating split or ranking
logic.

## Structural Features

Structural-feature options can use external tools such as ViennaRNA, LocARNA,
RNAclust, MAFFT, and CapR. They are optional for the toy smoke workflow.

Configuration files can point to precomputed manifests under `artifacts/` or
write new caches to ignored artifact directories. Keep generated alignments,
logs, and tool probes out of commits unless they are small fixtures required by
tests.

Detailed installation notes are in
[`structural_toolchain_installation.md`](structural_toolchain_installation.md).

## Model and QUBO Workflow

1. Convert FASTQ to count tables with `selex_rbm.cli.preprocess`.
2. Train multi-temperature or single-temperature RBMs with
   `selex_rbm.cli.train`.
3. Evaluate checkpoints with `selex_rbm.cli.eval`.
4. Generate samples with `selex_rbm.cli.sample`.
5. Build QUBO inputs and solve with `selex_rbm.cli.qubo`.

Solver credentials must be supplied through environment variables. Do not store
credentials in TOML files, scripts, tests, or notebooks.

## Public Documentation Set

| Document | Purpose |
| --- | --- |
| `README.md` | Install, quick start, public layout, and quality gates. |
| `REPRODUCIBILITY.md` | Paper reproduction data layout and validation checklist. |
| `DATA_AVAILABILITY.md` | Dataset publication and redistribution notes. |
| `PUBLICATION.md` | Public release checklist and history-safe export procedure. |
| `docs/developer_guide.md` | Contribution workflow and test expectations. |
| `docs/rapt3_production_validation.md` | RAPT3-oriented production validation notes. |
| `docs/model_data_postprocess_runbook.md` | QUBO post-processing workflow. |
| `docs/schemas/filtered_sequences_with_details.md` | Filtered candidate CSV schema. |
