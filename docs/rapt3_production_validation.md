# RAPT3 Production Validation Runbook

This runbook documents how to reproduce the historical RAPT3 production training run
with the refactored `selex_rbm` package. It supplements Phase 3.5 of the refactoring
plan and should be kept in sync with the release readiness checklist.

## Dataset & Legacy Baseline
- Processed dataset location: `data/RAPT3/processed/counts`
- Sequence length mode: 40 nt
- Number of unique sequences: 117,423
- Total weighted records: 125,156 across rounds `[3, 4, 5, 6]`
- Legacy artefacts for comparison: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM/RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse`

## Configuration
- Canonical config: `config/rapt3_prod.toml`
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
| Pretrain (E) | `Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_100000_cdPre2_epMain0_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/pretrainE/` | `pretrained_E_in_BetaPottsRBM.pth` is loaded by the production run; parameters: epochs=100000, `lr_E=1e-3`, `cd_k=2`, hidden factor 4, N_top effectively unlimited. |
| Pretrain (G) | Disabled | No checkpoints for G are referenced in the production logs. |
| Main training | `Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/` | Epochs=200000, `lr_main=1e-3`, `lr_beta=1e-4`, `l1_square_lambda≈5e-4`, `beta_reg_lambda=1e-6`, `batch_size=65536`, CD steps=2, PCD sampling with GPU tensors, non-negative weights enforced, `pct_start=0.1`, `div_factor=10`, `final_div_factor=100`, `three_phase=False`. |
| Logging cadence | Inferred from PNG timestamps within the legacy run | Light interval 1000 epochs, heavy interval 10000 epochs; diagnostics include beta schedule, round-wise metrics, and distribution snapshots. |

When benchmarking the refactored trainer against the legacy implementation, load the `pretrained_E_in_BetaPottsRBM.pth` checkpoint above (or generate an equivalent one via the refactored pretrain routine) before starting the main-phase-only 1000-epoch timing run.

## Main-Phase Benchmark (1000 epochs)
- Config: `config/rapt3_main_1000.toml` (reuses the legacy E-pretrain checkpoint, disables further pretrain epochs, and mirrors the main-phase hyper-parameters).
- Command: `python -m selex_rbm.cli.train --config config/rapt3_main_1000.toml --device cuda:0`
- Result (2025-09-23, RTX-class GPU): 29m35s wall-clock, average `≈1.55 s/epoch` after warm-up (derived from `metrics.jsonl` train entries).
- Legacy baseline (file modification timestamps for `training_curves_epoch_0.png` → `_1000.png` in the 200k run directory): `≈0.15 s/epoch` during the first 1000 epochs.
- The refactored run currently shows ~10× slower per-epoch throughput. Follow-up tasks should profile the main loop (e.g., PyTorch autograd profiling) and align logging cadence (`light_interval`, heavy diagnostics) before declaring regression.

## Dry-Run Sanity Check (GPU or CPU)
1. Copy the production config: `cp config/rapt3_prod.toml config/rapt3_prod_dryrun.toml`
2. Edit the copy to reduce workload (e.g. `main.epochs=200`, optionally `batch_size=8192`).
3. Launch: `python -m selex_rbm.cli.train --config config/rapt3_prod_dryrun.toml --device cuda:0`
4. Verify outputs: ensure the run directory is created, `run_metadata.json` captures the resolved config, and `metrics.jsonl` receives updates without errors.

## Full Production Run
1. Ensure a dedicated GPU is available (the historical job ran for several days on a high-memory GPU).
2. Export any required environment tokens before launching downstream Amplify/QUBO workflows (e.g. `export SQBM='SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF'`).
3. Launch the job from the repository root:
   ```bash
   python -m selex_rbm.cli.train --config config/rapt3_prod.toml --device cuda:0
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
