# RAPT3 Production Validation Runbook

This runbook documents how to reproduce the historical RAPT3 production training run
with the refactored `selex_rbm` package. It supplements Phase 3.5 of the refactoring
plan and should be kept in sync with the release readiness checklist.

## Dataset & Legacy Baseline
- Processed dataset location: `data/RAPT3/processed/counts`
- Sequence length mode: 40 nt
- Number of unique sequences: 117,423
- Total weighted records: 125,156 across rounds `[3, 4, 5, 6]`
- Split management: always access train/test sets via `selex_rbm.data.shared.load_or_prepare_split`, which reproduces the legacy `split_info.json` semantics and surfaces validation warnings (dataset file drift, cardinality mismatch). Example parity check:
  ```bash
  python - <<'PY'
  from pathlib import Path
  from selex_rbm.data import RnaSeqBetaDataset, shared

  dataset = RnaSeqBetaDataset("data/RAPT3/processed/counts")
  split_path = Path("data/RAPT3/processed/counts/split_info.json")
  result = shared.load_or_prepare_split(dataset, split_path, test_fraction=0.1, random_seed=1234)
  assert result.report.passed, result.report.warnings
  print(f"train={len(result.train_indices)} test={len(result.test_indices)}")
  PY
  ```
- Top-N reporting: use `shared.top_n_sequences` (training/evaluation already depend on it) when comparing against the legacy artefacts to ensure identical ordering/tie-breaking.
- Legacy artefacts for comparison: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM/RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse`
- Checkpoint fallback: if `RAPT3/.../checkpoint_epoch_200000.pth` is absent, copy or reference the processed-counts mirror under `data/RAPT3/processed/counts/Result_*/checkpoint_epoch_199999.pth`; the sampling engine (2025-09-29) now resolves this automatically.

## Configuration
- Canonical config: `config/reference/rapt3_prod.toml`
- Key hyper-parameters (mirrors the legacy script defaults):
  - Pretrain E: 100,000 epochs, learning rate 1e-3, CD-k = 2, top-k cap effectively disabled (`1e11`)
  - Pretrain G: disabled
  - Main training: 200,000 epochs, `lr_main=1e-3`, `lr_beta=1e-4`, CD steps = 2, batch size = 65,536, PCD enabled
  - Regularisation: `l1_square_lambda=5e-4`, `beta_reg_lambda=1e-6`, all sparsity/diversity knobs off, non-negative weights enabled
  - Hidden units: `hidden_factor_E=4`, `hidden_factor_G=4`
- Output directory will be created under `data/RAPT3/processed/counts/Result_*` to preserve the legacy naming scheme embedded in downstream tooling.

## Legacy Hyper-Parameter Map
| Component | Legacy Source | Notes |
|-----------|---------------|-------|
| Dataset | `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM/RAPT3` | Uses `split_info.json` with `test_fraction=0.1`, seed 1234 (`prepare_train_test_split`). |
| Pretrain (E) | `Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_100000_cdPre2_epMain0_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/pretrainE/` | `pretrained_E_in_MultiTemperatureRBM.pth` is loaded by the production run; parameters: epochs=100000, `lr_E=1e-3`, `cd_k=2`, hidden factor 4, N_top effectively unlimited. |
| Pretrain (G) | Disabled | No checkpoints for G are referenced in the production logs. |
| Main training | `Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/` | Epochs=200000, `lr_main=1e-3`, `lr_beta=1e-4`, `l1_square_lambda≈5e-4`, `beta_reg_lambda=1e-6`, `batch_size=65536`, CD steps=2, PCD sampling with GPU tensors, non-negative weights enforced, `pct_start=0.1`, `div_factor=10`, `final_div_factor=100`, `three_phase=False`. |
| Logging cadence | Inferred from PNG timestamps within the legacy run | Light interval 1000 epochs, heavy interval 10000 epochs; diagnostics include beta schedule, round-wise metrics, and distribution snapshots. |

When benchmarking the refactored trainer against the legacy implementation, load the `pretrained_E_in_MultiTemperatureRBM.pth` checkpoint above (or generate an equivalent one via the refactored pretrain routine) before starting the main-phase-only 1000-epoch timing run.

## Main-Phase Benchmark (1000 epochs)
- Config: `config/reference/rapt3_main_1000.toml` (reuses the legacy E-pretrain checkpoint, disables further pretrain epochs, and mirrors the main-phase hyper-parameters).
- Profiling configs: `config/reference/rapt3_main_profile.toml` (50 epochs, `enable_heavy_logging=false`) and `config/reference/rapt3_main_200.toml` (200 epochs, heavy diagnostics disabled) allow quick throughput checks without the expensive plotting/reporting stages.
- Command: `python -m selex_rbm.cli.train --config config/reference/rapt3_main_1000.toml --device cuda:0`
- Result (2025-09-23, RTX-class GPU):
  - Before optimisation: 29m35s wall-clock for 1000 epochs (≈1.55 s/epoch from `metrics.jsonl`).
  - After disabling heavy diagnostics but before kernel fixes: 200-epoch dry run ≈3m24s wall-clock (≈1.02 s/epoch).
  - After restoring the legacy vectorised pseudo-likelihood kernels: 50-epoch profile `python -m selex_rbm.cli.train --config config/reference/rapt3_main_profile.toml --device cuda:0` completes in 45.99 s wall-clock. Epoch-to-epoch deltas in `metrics.jsonl` (epochs 30–48) average ≈0.10 s/epoch, consistent with the legacy ≈0.15 s/epoch baseline and within the target “tens of percent” budget. The remaining wall-clock overhead is dominated by the initial light evaluation (epoch 0) and final checkpoint fan-out.
  - 1000-epoch production-scale sample with heavy diagnostics disabled (`config/reference/rapt3_main_1000_fast.toml`, same seed/checkpoint): 2m32.8s wall-clock, steady ≈0.091 s/epoch using the metrics slice starting at `2025-09-23T09:03:28Z`; 1000 checkpoints + light evals persisted.
  - 200-epoch heavy-diagnostics run (`config/reference/rapt3_main_200_heavy.toml`): 5m04s wall-clock on a Tesla V100-SXM2-32GB (2025-09-25, persistent buffer shards enabled). Epoch 0 cache rebuild + heavy diagnostics held the loop for ≈130 s (≈75 s captured between metrics), the final heavy evaluation took ≈75 s, and steady-state epochs settled around 0.12 s.
- Legacy baseline (file modification timestamps for `training_curves_epoch_0.png` → `_1000.png` in the 200k run directory): `≈0.15 s/epoch` during the first 1000 epochs.
- Profiling shows the remaining gap is dominated by heavy diagnostics (`print_distribution_comparison*`, Matplotlib `savefig`). Plan follow-up profiling before modifying the plotting/reporting stack.

### Profiling Summary (2025-09-23)
- Tooling: `python -m cProfile -o rapt3_profile_main.prof -m selex_rbm.cli.train --config config/reference/rapt3_main_profile.toml --device cuda:0` (50 epochs, legacy checkpoint loaded).
- Before optimisation: `compute_pseudo_likelihood_incr` consumed ≈59 s/50 epochs (≈26% runtime); heavy plotting (`print_distribution_comparison`, `savefig`) ≈44 s and ≈53 s respectively.
- After gating pseudo-likelihood metrics to evaluation-only (`return_metrics=True` callers), runtime dropped from 305 s → 232 s (≈23% faster). Plotting/reporting remained the dominant hotspot (≈42–53 s per heavy evaluation).
- After porting the legacy vectorised pseudo-likelihood kernels, the same 50-epoch profile reports ≤0.1 s per training epoch in `metrics.jsonl` while the naive implementation would have spent >3 s/epoch on the metric alone (≈2500× slowdown). The remaining wall-clock is now dominated by optional diagnostics; `main.enable_heavy_logging=false` keeps runtime close to the legacy baseline.
- 200-epoch sample with aligned logging intervals (`light_interval=1000`, `heavy_interval=10000`) still records ≈3m24s wall-clock; `metrics.jsonl` confirms the steady-state epoch duration falls below 0.12 s when heavy diagnostics are disabled.
- Heavy diagnostics impact: with persistent-buffer shards (2025-09-25 run), epoch-0 cache rebuild + diagnostics absorb ≈130 s wall-clock (≈75 s recorded post-metrics) and the final heavy interval consumes ≈75 s; between those events, per-epoch cadence stays near 0.12 s.

### Determinism & Metric Parity (2025-09-23)
- Seed determinism: two independent 50-epoch runs (`config/reference/rapt3_main_profile.toml`) produced identical `metrics.jsonl` contents apart from timestamps, confirming reproducibility under `runtime.seed=12345678` with the legacy E-pretrain checkpoint.
- Legacy comparison: parsing `nohup.out` from the historical run (epochs 0–48) shows positive `train_loss` values (≈0.4–0.9), whereas the refactored pipeline reports negative CD loss (≈−1.2) because the modern `compute_loss` returns signed contrastive divergence. Averaged magnitude differs by ≈2.7 across the first 49 epochs. Subsequent parity checks should focus on invariant quantities (free-energy histograms, enrichment trends) rather than raw loss sign.

## Dry-Run Sanity Check (GPU or CPU)
1. Copy the production config: `cp config/reference/rapt3_prod.toml config/reference/rapt3_prod_dryrun.toml`
2. Edit the copy to reduce workload (e.g. `main.epochs=200`, optionally `batch_size=8192`).
3. Launch: `python -m selex_rbm.cli.train --config config/reference/rapt3_prod_dryrun.toml --device cuda:0`
4. Verify outputs: ensure the run directory is created, `run_metadata.json` captures the resolved config, and `metrics.jsonl` receives updates without errors.

## Full Production Run
1. Ensure a dedicated GPU is available (the historical job ran for several days on a high-memory GPU).
2. Export any required environment tokens before launching downstream Amplify/QUBO workflows (e.g. `export SQBM='SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF'`).
3. Launch the job from the repository root:
   ```bash
   python -m selex_rbm.cli.train --config config/reference/rapt3_prod.toml --device cuda:0
   ```
4. Monitor GPU utilisation with `nvidia-smi` and tail `metrics.jsonl` to confirm steady progress. The logger records per-phase metrics, including loss snapshots and sampling diagnostics.
5. Checkpoint files (`checkpoint_epoch_*.pt`) and diagnostic plots will accumulate under the `Result_*` directory. Ensure adequate disk space (>200 GB recommended).

## Validation & Comparison Workflow
- Compare pretrain/main metric trajectories (`metrics.jsonl`) between the new run and the legacy directory.
- Recreate key plots (free-energy histograms, marginal distributions) and verify they match the historical PNGs within expected stochastic variation.
- Use `tests/run_smoke_suite.py --dataset RAPT3` (once extended) or bespoke analysis notebooks to sample sequences and confirm enrichment trends.
- When the run completes, execute the evaluation and QUBO pipelines against the new checkpoints and compare CSV outputs with the legacy artefacts above.

## Performance Spot-Checks
- Record training throughput by sampling successive entries from `metrics.jsonl` and computing `(epoch_delta * batch_size) / wall_time_delta`.
- Track the cadence of heavy logging events (e.g. distribution comparisons) to ensure they align with the configured `heavy_interval` (10,000 epochs).
- If throughput regresses markedly, capture profiler traces with `torch.autograd.profiler.record_function` hooks (see `selex_rbm/training/engine.py` instrumentation) and document findings before rolling back.

## Cleanup & Follow-Up
- Archive the resolved config (`config_resolved.toml`) and the new `Result_*` directory snapshot for reproducibility.
- Update `docs/refactoring_plan.md` and the release checklist with the run status (scheduled, in-progress, completed) and any deviations from the legacy behaviour.
- If additional test cases or smoke validations are created, ensure they are added to the automated test matrix before tagging the release.
