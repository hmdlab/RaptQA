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
and representative evaluation. RAPT1 additionally separates its design model
from the seed-27182818 member of the uniform model-comparison series.

| Dataset | Target | Sequence length | Fitness-side hidden units | Rounds |
| --- | --- | ---: | ---: | --- |
| RAPT1 | Human transglutaminase 2 (TG2) | 30 | 120 | R0-R8 |
| RAPT3 | Integrin αVβ3 | 40 | 160 | R3-R6 |
| RAPT4 | hFGF9 | 35 | 140 | R1-R6 |

The `config_input_snapshot.toml` and `config_resolved.toml` files record the
original run layout. Use the repository-relative files in `config/reference/`
when rerunning a protocol.

### RAPT1 checkpoint identity

`models/RAPT1/{multi_beta,single_beta}` is the seed-27182818 design run used for
TG2 candidate generation. Its multi-beta checkpoint has SHA-256
`9c19024574dec48737331157013c1c6bfd13b0660ab2edb340f05860ca0c73f5`.
The uniformly retrained ten-seed model-comparison series is a separate set of
models, including its member with the same numeric seed. The latter's
representative multi- and single-beta checkpoints are released under
`models/RAPT1/model_comparison_seed27182818/`; their SHA-256 values are
`073d198c535c2199689f7df40f05d12f63628420cf1f7d31d0cc4b9775bf3ac8`
and
`0eabc2472b8ad42b9d55757b1e7e6ca746f47846bd24a78b661938c4647b6019`,
respectively. The reference NLL evaluation uses this pair, whereas the QUBO
and candidate-design configurations continue to use the design checkpoint.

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
| `candidates/RAPT3_spr_tested_candidates.csv` | Ten Integrin candidates measured by SPR |
| `candidates/RAPT4_filtered_ed5.csv` | Twelve hFGF9 candidates |

The filtering rules differ by protocol. The TG2 SQBM+ group excludes exact
matches to the observed set before pairwise-distance filtering; for the other
groups, distance to observed sequences is a reported property rather than a
selection criterion.

## Publication source data

`source_data/figure_table_source_map.csv` maps manuscript items to their
machine-readable inputs, and `source_data/manifest.json` records file hashes
and provenance. The bundle covers all three targets, including model
comparisons, DCA, solver comparisons, distance analyses, and SPR measurements.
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

## Integrity

From the repository root, verify the released files with:

```bash
(cd paper_results && sha256sum -c SHA256SUMS.txt)
```

The source-data and QUBO-input bundles also contain file-level provenance
manifests.
