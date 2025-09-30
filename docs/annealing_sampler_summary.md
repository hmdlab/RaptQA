# RAPT3 Annealing Schedule Summary (2025-10-01)

This note consolidates the overlap and count-delta metrics for the simulated annealing
schedules evaluated against the `config/tests/rapt3_sampling_compare.toml`
processed-count checkpoint (round 6, beta index 3). Artefacts referenced below are under
`artifacts/sampling_compare/20250930T190000Z/`.

| Schedule | Temperatures | Steps / Temp | Burn-in | Overlap (count) | Total Counts (Gibbs / Anneal) | Mean Δ (anneal − gibbs) | KL divergence | Path |
|----------|--------------|--------------|---------|-----------------|------------------------------|-------------------------|---------------|------|
| Baseline Gibbs vs Anneal | `2.0, 1.5, 1.0, 0.8, 0.6` | Gibbs N/A / Anneal 10 | 200 | 0.59 (118) | 3352 / 1775 | +11.17 | 5.69 | `rapt3/comparison_summary.json` |
| Tempered s8 | `2.4, 2.05, 1.65, 1.3, 1.05, 0.85, 0.7, 0.55` | 8 | 220 | 0.62 (124) | 3374 / 2272 | +7.81 | 5.57 | `rapt3_tempered_s8/comparison_summary.json` |
| Tempered s10 (recommended) | `2.4, 2.0, 1.6, 1.3, 1.1, 0.9, 0.7, 0.5` | 10 | 250 | 0.635 (127) | 3337 / 3275 | +2.11 | 5.32 | `rapt3_tempered_s10/comparison_summary.json` |
| Tempered s12 | `2.45, 2.1, 1.75, 1.4, 1.1, 0.9, 0.75, 0.6` | 12 | 260 | 0.65 (130) | 3436 / 3285 | +2.78 | 4.98 | `rapt3_tempered_s12/comparison_summary.json` |
| Tempered s15 | `2.5, 2.0, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5` | 15 | 300 | 0.645 (129) | 3411 / 5631 | −12.20 | 5.62 | `rapt3_tempered/comparison_summary.json` |
| Tempered s20 | `2.6, 2.1, 1.7, 1.3, 1.0, 0.8, 0.65, 0.5` | 20 | 350 | 0.65 (130) | 3397 / 8908 | −29.88 | 5.21 | `rapt3_tempered_s20/comparison_summary.json` |

## Recommendation for 2025-10-02 WG Review

1. Adopt the **s10 tempered ladder** as the candidate annealing default: maintains 63.5%
   overlap, keeps total counts within ~2% of Gibbs, and slightly lowers KL vs the baseline.
2. Keep the **25-step widened ladder** (s15) as an exploratory profile only—useful when
   maximum overlap is required, but it markedly inflates counts and GPU time.
3. Log s8/s12 runs as guardrails that demonstrate how reduced step budgets under-count
   reference sequences; share these when calibrating telemetry thresholds.

All csv/json artefacts listed above remain under the respective subdirectories for downstream
analysis or dashboard ingestion.
