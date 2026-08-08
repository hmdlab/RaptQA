# Manuscript workflow archive

This directory preserves the analysis and figure-generation programs used in
the manuscript working tree. Paths were adapted to accept repository roots and
output directories; the numerical procedures were retained for provenance.

For routine use, render the curated public tables with
`scripts/analysis/render_publication_figures.py`. The archived programs operate
closer to checkpoints and intermediate analysis artifacts, so they are
not self-contained.

## Script map

| Script | Role |
| --- | --- |
| `generate_beta_overlay.py` | Three-target inverse-temperature overlay |
| `generate_paper_figures.py` | Integrin/hFGF9 energy, model-comparison, QUBO, motif, and overview panels |
| `generate_rapt1_figures.py` | TG2 energy and model-comparison panels |
| `generate_per_sequence_model_scatter.py` | Three-target per-sequence comparison tables and panels |
| `generate_model_comparison_figure.py` | Model-comparison source data and Figure 3 summary |
| `build_figure_source_audit.py` | Learning, weight, energy, and QUBO source-data collection |
| `aggregate_solver_280.py` | 280-seed solver aggregation and rank curves |
| `plot_spr_main_figure.py` | Current two-panel main-text and two-panel TG2 supplementary SPR figures |
| `extract_experimental_figures.py` | Hash-validated extraction of TG2, Integrin, and hFGF9 sensorgram graphics |

The manuscript `overview.png` is the manually composed slide-1 export whose
source SHA-256 is
`74d52a2f933a23fe3432fe80b215924179ace73239ea40125e0917336767a2ab`.
It is distinct from the code-generated `overview.pdf` produced by
`generate_paper_figures.py`.

## External presentation inputs

Presentation source files are not distributed in this repository. Quantitative
SPR values are available in
`paper_results/source_data/spr/spr_measurements.csv` and
`paper_results/source_data/spr/candidate_source_data.csv`. The sensorgram
provenance record identifies the selected graphics and records whether numeric
time-series data are included.

`extract_experimental_figures.py` accepts the pinned source deck through
`--pptx` or `RAPTQA_SPR_PPTX`, verifies the deck and embedded-graphic hashes,
and converts the selected EMF files with `emf2svg-conv` and `rsvg-convert`.

## Running the archived programs

Run a program with `--help` to inspect its inputs. Repository and manuscript
roots can be supplied with the documented options or
`RAPTQA_REPOSITORY_ROOT`/`RAPTQA_MANUSCRIPT_ROOT`; figures default to
`reproduced_figures/manuscript_original/`. Importing a module does not execute
an analysis or write output.

Rendered PDF bytes can vary with Matplotlib, fonts, and vector converters.
These workflows request Type-42/TrueType text where applicable; validate the
source values and visible panels when comparing renderings.

## Preserved source hashes

The following SHA-256 values identify the files before path adaptation:

| Script | SHA-256 |
| --- | --- |
| `aggregate_solver_280.py` | `d07f2c5cbdb4948f8d1b86ebdec40db46145b0d72d3ff78e75bc373a5ed236de` |
| `build_figure_source_audit.py` | `cf1cf023cef082b524d59ea7b1917b3df1c2722a1d619d31fed82ae17e795186` |
| `extract_experimental_figures.py` | `2e5af7ac0c93cf612ace6d504677eaee6129e49b024ae17cce5bc4612314484f` |
| `generate_beta_overlay.py` | `d0db530d4dd7f45cab5378160028847c15e3625c24de7836adfa41a617a30da1` |
| `generate_model_comparison_figure.py` | `0e95252169b5c37b0c1dec26a4c68d7f83710ad876201a383786f6a311003254` |
| `generate_paper_figures.py` | `3f6885e0170d1d33cc5254e654797d6d8e391d2f5304be88ebcd564e850ea326` |
| `generate_per_sequence_model_scatter.py` | `89316dac9c2af9c9197ffb4a8da25bbcdfe4df3ee0d05af15b25cebc241a10fd` |
| `generate_rapt1_figures.py` | `ea59c8e723145897ad5467dfd9a45e018fee45cc6ee571502b5cb5844e8b3d0f` |
| `plot_spr_main_figure.py` | `7357f8e2d802fd0b027075ec474fe6da31108f3d2c5cd2950c849a02ca1483f8` |
