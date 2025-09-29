# Trainer Parity Artefacts

This directory captures reproducible comparisons between the legacy trainer path and the
feature-flagged training services. Each subdirectory contains:

- `legacy/` – curated extracts (`metrics.jsonl`, `run_metadata.json`) from a legacy trainer run
- `service/` – telemetry emitted by the services path (`summary.json`, `epoch_history.jsonl`, `run_metadata.json`, `vram_decisions.jsonl`)
- `summary.json` / `summary.md` – output from `scripts/performance/trainer_parity.py`
- `dashboard.json` / `dashboard.md` – aggregated parity snapshot generated via `--dashboard-*` flags

## Reproducing the Comparisons

1. Run the legacy trainer with the target config:
   ```bash
   python -m selex_rbm.cli.train --config <CONFIG> --device cpu --no-trainer-services
   ```
2. Run the services path with the same config:
   ```bash
   python -m selex_rbm.cli.train --config <CONFIG> --device cpu --trainer-services
   ```
3. Copy the relevant artefacts into a fresh parity subdirectory (see examples below).
4. Generate the summary report:
   ```bash
   python scripts/performance/trainer_parity.py \
     --legacy artifacts/parity/<CASE>/legacy \
     --service artifacts/parity/<CASE>/service \
     --output-json artifacts/parity/<CASE>/summary.json \
     --output-markdown artifacts/parity/<CASE>/summary.md
   ```

The parity script reports the final epoch metrics observed in each run and highlights the gap
between the legacy and service implementations (epochs completed, loss deltas, VRAM status, etc.).

## Captured Runs (2025-09-29)

| Case | Config | Legacy Source | Service Source | Notes |
|------|--------|---------------|----------------|-------|
| `toy` | `config/tests/toy_smoke.toml` | `data/toy_data_10/processed/counts/Result_lrMain0.001_lrBeta0.0001_l1sq0.001_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100_epE2_epG_1_cdPre1_epMain5_usePCDTrue_hE2_hG2_batch512_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse` | `config/tests/telemetry` after `--trainer-services` run (copied into `artifacts/parity/toy/service/`) | Services path still reports placeholder `loss_estimate=1.0`, producing Δloss ≈ +1.81 vs. legacy `train_loss=-0.8145`. Aggregated dashboard updated under `artifacts/parity/dashboard.*`. |
| `rapt3` | `config/tests/rapt3_tiny_smoke.toml` | `data/RAPT3/processed/counts/Result_lrMain0.001_lrBeta0.0001_l1sq0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre1000_epE0_epG_0_cdPre1_epMain2_usePCDTrue_hE4_hG4_batch4096_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse` | `config/tests/telemetry` after the services run (copied into `artifacts/parity/rapt3/service/`) | VRAM guard reports `chunked` fallback (`chunk_size=256`); Δloss ≈ +0.79 pending full main-loop integration. |

`dashboard.json` and `dashboard.md` track the latest comparisons for downstream dashboards.
The large Δloss highlights that the service main loop still emits placeholder metrics—once
the full trainer loop lands, re-run these captures and expect |Δloss| < 1e-3 before flipping
the feature flag default.
