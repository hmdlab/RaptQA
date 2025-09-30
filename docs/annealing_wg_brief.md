# Annealing Schedule WG Brief (2025-10-01)

## Objective
Summarise current simulated annealing vs Gibbs sampling parity results on the RAPT3
processed-count checkpoint to inform the 2025-10-02 working-group decision on enabling the
annealing path by default.

## Key Data Points
- **Baseline (Gibbs vs default annealing)**: 59% overlap, annealing total counts 1 775 vs Gibbs 3 352.
- **Tempered s10 ladder (recommended)**:
  - Temperatures `2.4, 2.0, 1.6, 1.3, 1.1, 0.9, 0.7, 0.5`
  - Steps-per-temp 10, burn-in 250
  - 63.5% overlap (127/200); counts 3 275 vs 3 337 (Δ≈+2); KL 5.32.
- **Alternative ladders** (see `docs/annealing_sampler_summary.md` for full table):
  - s8 undershoots counts (2 272, Δ≈+7.8) with 62% overlap.
  - s12 reaches 63% overlap with 2 722 counts (Δ≈+5) and lower KL 4.98.
  - s20 hits 65% overlap but over-counts (8 908, Δ≈−30) and raises GPU time significantly.

## Recommendation
1. **Adopt the s10 tempered ladder** as the annealing default candidate once telemetry can
   monitor overlap shift and count deltas. It strikes the best balance between coverage, count
   parity, and complexity.
2. **Keep s20** as an opt-in exploratory mode for analysts requiring maximal overlap, noting the
   higher VRAM/runtime costs and skewed counts.
3. **Document s8/s12** as guardrails for low-step schedules that trade overlap for reduced GPU
   usage; useful when we need deterministic under-count behaviour (e.g., smoke tests).

## Next Actions
- Verify s10 ladder on GPU smoke hardware (V100 32 GiB) and capture VRAM/runtime metrics.
- Update the telemetry dashboard to ingest `artifacts/parity/dashboard.json` and the new
  annealing comparison summaries.
- Once parity is confirmed on smoke + nightly runs, stage a feature-flag change flipping
  `sampler_mode` default with a rollout playbook referencing this brief.

All supporting artefacts reside in
`artifacts/sampling_compare/20250930T190000Z/rapt3_tempered*`. Numerical details are
collated in `docs/annealing_sampler_summary.md`.
