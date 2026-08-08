# Publication source data

This directory contains the machine-readable values underlying the empirical
figures and tables in the RaptQA manuscript. The bundle covers all three
targets (Integrin αVβ3, hFGF9, and TG2), including evaluations of restricted
Boltzmann machines (RBMs) and direct coupling analysis (DCA) models trained by
persistent contrastive divergence (PCD), threshold and distance analyses,
surface plasmon resonance (SPR) measurements, and the 280-seed solver comparison
reported in the manuscript.

`figure_table_source_map.csv` maps manuscript items to their data files.
`manifest.json` records the SHA-256 digest of every bundled file and the source
record used to assemble it. Full per-round count tables are available under
`selex_data/<dataset>/processed/counts/`, with a compact top-sequence view in
`preprocessing/top50_sequences_by_round.csv`.

Three model-comparison results are available only as ten-seed means and sample
standard deviations because their individual seed values were not retained.
`model_comparison/aggregate_only_values.json` records these summaries, their
reported precision, and the archived source record used during bundle
assembly.

`spr/spr_measurements.csv` contains all tabulated candidate-level SPR
measurements. `spr/sensorgram_provenance.json` identifies the selected
presentation deck and embedded TG2, Integrin, and hFGF9 graphics; numeric
sensorgram time series are not included in this bundle.

`ablation/integrin_component_ablation_aggregates.csv` and
`ablation/integrin_l1sq_sensitivity_aggregates.csv` come from the same
8-condition × 10-seed evaluation. Complete aggregate and seed-level outputs,
including the n=61 partial-correlation and n=69 negative log-likelihood (NLL)
analyses, are retained under `ablation/evaluator/`.

`preprocessing/RAPT3_36nt_contract.json` records the 36-nt forward extraction
motif, which is the suffix of the reported 37-nt filtering motif and is used to
locate the 40-nt variable region. `preprocessing/RAPT3_36nt_qc_by_round.csv`
contains the R3–R6 filtering counts and the unweighted mean GC fraction across
unique 40-nt sequences.

## Maintainer-only bundle assembly

Rebuilding the complete bundle requires maintainer-side analysis outputs that
are not included in this repository. A public clone can inspect the released
tables, verify their checksums with
`(cd paper_results && sha256sum -c SHA256SUMS.txt)`, and run the figure renderer
described below.

Maintainers can assemble the bundle with:

```bash
python scripts/analysis/build_publication_source_data.py \
  --manuscript-root ../manuscript \
  --snapshot-root ../manuscript/outputs/analysis_completion_20260714 \
  --integrin-dca-root <recompute-root>/dca_partial_correlation \
  --integrin-fairness-root <recompute-root>/fairness \
  --integrin-ablation-root <recompute-root>/ablation_l1_evaluation \
  --integrin-preprocessing-root <recompute-root>/preprocessing_qc
```

Author-owned source-data artifacts are provided under the repository's
`DATA_LICENSE.md`; third-party data and solver-service terms remain subject to
`THIRD_PARTY_LICENSES.md`. Include both notices when distributing this bundle
separately from the repository.

To regenerate data-driven figure panels from this public bundle:

```bash
python scripts/analysis/render_publication_figures.py \
  --source-data paper_results/source_data \
  --output-dir reproduced_figures
```
