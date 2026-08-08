# Publication source data

This directory contains the machine-readable values underlying the empirical
figures and tables in the RaptQA manuscript. The bundle covers all three
targets (Integrin alphaVbeta3, hFGF9, and TG2), including RBM and PCD-DCA
evaluations, threshold and distance analyses, SPR measurements, and the
canonical 280-seed solver benchmark.

`figure_table_source_map.csv` maps manuscript items to their data files.
`manifest.json` records the SHA-256 digest of every bundled file and its
canonical input. Full per-round count tables are available under
`selex_data/<dataset>/processed/counts/`, with a compact top-sequence view in
`preprocessing/top50_sequences_by_round.csv`.

`spr/spr_measurements.csv` contains all tabulated candidate-level SPR
measurements. `spr/sensorgram_provenance.json` identifies the selected
presentation deck and embedded Integrin and hFGF9 graphics; numeric sensorgram
time series are not included in this bundle.

`ablation/integrin_component_ablation_aggregates.csv` and
`ablation/integrin_l1sq_sensitivity_aggregates.csv` are selected directly from
the validated 8-condition x 10-seed evaluator output. The complete evaluator
aggregate, seedwise, n=61 partial-correlation, and n=69 NLL source rows are
retained under `ablation/evaluator/`.

`preprocessing/RAPT3_36nt_contract.json` records the operational 36-nt
extraction rule and its relationship to the reported 37-nt filtering motif.
`preprocessing/RAPT3_36nt_qc_by_round.csv` contains the independently
validated R3--R6 filtering counts and the unweighted mean GC fraction across
unique 40-nt sequences.

To rebuild the bundle:

```bash
python scripts/analysis/build_publication_source_data.py \
  --manuscript-root ../manuscript \
  --snapshot-root ../manuscript/outputs/analysis_completion_20260714 \
  --integrin-dca-root <recompute-root>/dca_partial_correlation \
  --integrin-fairness-root <recompute-root>/fairness \
  --integrin-ablation-root <recompute-root>/ablation_l1_evaluation \
  --integrin-preprocessing-root <recompute-root>/preprocessing_qc
```

To regenerate data-driven figure panels from this public bundle:

```bash
python scripts/analysis/render_publication_figures.py \
  --source-data paper_results/source_data \
  --output-dir reproduced_figures
```
