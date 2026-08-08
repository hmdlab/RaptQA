# Released paper artifacts

This directory contains representative checkpoints, candidate-design outputs,
and machine-readable values supporting the RaptQA manuscript. Detailed
regeneration commands are in [docs/REPRODUCTION.md](../docs/REPRODUCTION.md).

## Inventory

```text
paper_results/
|-- models/
|   |-- RAPT1/           # TG2, 30 nt
|   |-- RAPT3/           # Integrin αVβ3, 40 nt
|   `-- RAPT4/           # hFGF9, 35 nt
|-- generated/           # Recorded SQBM+ and Fixstars output pools
|-- candidates/          # Selected candidate tables
|-- source_data/         # Figure/table values and provenance map
|-- source_inputs/       # Minimal inputs used to assemble source_data
|-- qubo_inputs/         # Portable coefficients, offsets, and variable maps
`-- SHA256SUMS.txt
```

Each target under `models/` includes the checkpoints used for candidate design
and representative evaluation. RAPT1 additionally separates its design
checkpoint pair from the seed-27182818 member of the ten-seed model-comparison
series.

| Dataset | Target | Sequence length | Enrichment-associated hidden units | Rounds |
| --- | --- | ---: | ---: | --- |
| RAPT1 | Human transglutaminase 2 (TG2) | 30 | 120 | R0-R8 |
| RAPT3 | Integrin αVβ3 | 40 | 160 | R3-R6 |
| RAPT4 | hFGF9 | 35 | 140 | R1-R6 |

Each multi-beta model has the same number of hidden units in its separate
background component.

The repository-relative configurations in `config/reference/` reproduce the
recorded training protocol. The model snapshots preserve the historical run
layout with private roots redacted, and `run_metadata.json` records the source
revision and dirty-state flag. Because the corresponding uncommitted source diff
is unavailable, a rerun is not expected to reproduce the checkpoints byte for
byte.

### RAPT1 checkpoint identity

Two RAPT1 checkpoint pairs share seed 27182818. The design pair is stored under
`models/RAPT1/multi_beta/` and `models/RAPT1/single_beta/`. Its multi-beta
checkpoint was used for TG2 candidate generation through quadratic
unconstrained binary optimization (QUBO) and has SHA-256
`9c19024574dec48737331157013c1c6bfd13b0660ab2edb340f05860ca0c73f5`.
The checkpoint pair under `models/RAPT1/model_comparison_seed27182818/` is the
seed-27182818 member of the separately retrained ten-seed model-comparison
series. Its multi- and single-beta SHA-256 values are
`073d198c535c2199689f7df40f05d12f63628420cf1f7d31d0cc4b9775bf3ac8`
and
`0eabc2472b8ad42b9d55757b1e7e6ca746f47846bd24a78b661938c4647b6019`,
respectively. The reference negative log-likelihood (NLL) evaluation uses this
pair; the QUBO and candidate-design configurations use the design checkpoint.

## Candidate-design outputs

| File | Contents |
| --- | --- |
| `generated/RAPT1_qubo_solutions_20260122_044714.csv` | TG2 SQBM+ pool (`kappa=2.0`) |
| `generated/RAPT1_fixstars_solutions.csv` | TG2 Fixstars pool (`kappa=1.0`) |
| `generated/RAPT3_qubo_pool_ranklt7286.csv` | Ranked Integrin pool used for candidate selection |
| `generated/RAPT3_qubo_solutions_20260109_092803.csv` | Annotated Integrin top-1,000 sample |
| `generated/RAPT4_qubo_solutions_20260110_140347.csv` | hFGF9 SQBM+ pool |
| `candidates/RAPT1_sqbm_filtered_ed5.csv` | 100 TG2 SQBM+ candidates |
| `candidates/RAPT1_filtered_ed5.csv` | 100 TG2 Fixstars candidates |
| `candidates/RAPT3_spr_tested_candidates.csv` | Ten Integrin candidates measured by surface plasmon resonance (SPR) |
| `candidates/RAPT4_filtered_ed5.csv` | Twelve filtered hFGF9 candidates; the first ten were measured by SPR |

The filtering rules differ by protocol. The TG2 SQBM+ group excludes exact
matches to the observed set before pairwise-distance filtering; for the other
groups, distance to observed sequences is a reported property rather than a
selection criterion.

## Publication source data

`source_data/figure_table_source_map.csv` maps manuscript items to their
machine-readable inputs, and `source_data/manifest.json` records file hashes
and provenance. The bundle covers all three targets, including model
comparisons, direct coupling analysis (DCA), solver comparisons, distance
analyses, and SPR measurements.
Current solver aggregates are in `source_data/solver/`; compact assembly inputs
that do not belong to a manuscript panel are kept separately in
`source_inputs/`.

Rendering commands are in the
[reproduction guide](../docs/REPRODUCTION.md#7-render-source-data-panels).

## Solver-independent QUBO inputs

`qubo_inputs/` contains upper-triangular coefficient tables, variable maps,
constant offsets, and checkpoint/config provenance for the three SQBM+
protocols and TG2 Fixstars. These inputs specify the optimization problems
without requiring access to a remote solver.

See the [QUBO reproduction
instructions](../docs/REPRODUCTION.md#5-export-or-solve-the-qubos) for export
and solver commands.

## Rights and standalone archives

[`DATA_LICENSE.md`](../DATA_LICENSE.md) covers contributor-owned research
artifacts. It does not grant rights in raw sequence records, external solver
services, or other third-party material described in
[`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md). Redistribution of
provider-generated solver pools and SPR artifacts remains subject to any
applicable provider or institutional terms. Include both notices when
depositing this directory as a standalone archive. The solver-independent files
under `qubo_inputs/` can be distributed separately from recorded provider
outputs.

## Integrity

From the repository root, verify the released files with:

```bash
(cd paper_results && sha256sum -c SHA256SUMS.txt)
```

The source-data and QUBO-input bundles also contain file-level provenance
manifests.
