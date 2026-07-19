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
`ablation/integrin_l1sq_sensitivity_aggregates.csv` contain the manuscript's
ten-seed aggregate statistics. Seedwise rows are not part of this bundle.

To rebuild the bundle:

```bash
python scripts/analysis/build_publication_source_data.py \
  --manuscript-root ../manuscript
```

To regenerate data-driven figure panels from this public bundle:

```bash
python scripts/analysis/render_publication_figures.py \
  --source-data paper_results/source_data \
  --output-dir reproduced_figures
```
