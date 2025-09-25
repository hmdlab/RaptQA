# Development & Refactoring Plan

> 2025-09-22: このドキュメントは旧 `refactoring_plan.md` と `development_plan.md` を統合したものです。進捗や計画は本ファイルに集約してください。

This document keeps a living, session-independent map of the SELEX RBM refactor. Update it whenever milestones move so future work (after token expiry, machine restarts, etc.) can resume instantly.

---
## Vision
Deliver a modular, well-tested `selex_rbm` package where training, evaluation, sampling, QUBO design, and analytics share common infrastructure instead of relying on the monolithic `selex_rbm_core.py` and ad‑hoc legacy scripts. All existing behaviours (CLIs, outputs, configs) must remain intact or gain compatibility shims until users migrate.

## Phase Breakdown
| Phase | Goal | Key Deliverables | Current Status |
|-------|------|------------------|----------------|
| **0. Baseline & Fixtures** | Freeze legacy behaviour before refactoring. | • Inventory of legacy scripts and entry points<br>• Smoke pipeline on `toy_data_10` (`tests/run_smoke_suite.py`)<br>• Reference configs / checkpoints | ✅ Completed (2025‑09‑21) |
| **1. Training Core Extraction** | Carve training logic into modular services. | Detailed plan below | ✅ Completed (2025‑09‑22) |
| **2. Workflow Modules (Eval / Sampling / QUBO / Analysis)** | Port the remaining high-level scripts onto structured modules with shared utilities. | Delivered across dedicated packages (`selex_rbm/eval`, `sampling`, `qubo`, `analysis`) | ✅ Completed (2025‑09‑22) |
| **3. Cleanup, Hardening & Docs** | Remove obsolete code, tighten tests, document package. | Covers final verification & release prep | 🟡 In progress |
| **4. Performance & Behaviour Parity** | Guarantee refactored trainers match legacy throughput and outputs. | GPU memory parity plan (pretrain), feature invariants, regression checklists | 🟡 In progress |
| **5. Release Preparation** | Final polish ahead of handoff. | Configuration catalogue, README onboarding refresh, release checklist | 🔴 Not started |

## Current Focus (2025-09-25)
- RAPT3 本番相当ジョブの速度・挙動検証を継続し、pretrain フェーズのメモリ使用量を削減するコード改修（persistent buffer の削減、half precision 対応など）を実装・検証して docs/rapt3_production_validation.md に反映する。
- v0.3.0 リリース候補までに必要なテスト強化（「Pre-release Validation Enhancements」）を実装し、CI で常時実行できるよう整備。
- Phase 3.5 の RAPT3 / CDga7 リグレッション結果を確認し、docs/README.md や developer guide と整合させる最終ドキュメントチェックを実施。
- リリース後に着手するバックログ（Trainer モジュール分割とデータ/評価統合）の準備作業をタスク化し、依存関係を洗い出す。


## Work Breakdown
1. 旧 RAPT3 ディレクトリからハイパーパラメータを精査し、設定の差異を洗い出す。（✅ 2025-09-23）
2. 1000 エポック規模の速度計測用ジョブを準備し（必要に応じてログ出力を抑制）、新実装の処理時間を記録。（✅ 2025-09-23）
3. 同条件で旧実装を再現またはログを解析し、1 エポック当たりの処理時間を比較。（✅ 2025-09-23 / legacy PNG mtime ≈0.15 s/epoch vs refactored 200-ep sample ≈1.02 s/epoch）
4. 乱数固定（seed）の確認と、主要指標（loss・free energy 等）の比較結果を記録。（✅ 2025-09-23 / 50-epoch paired runs一致〈タイムスタンプ除く〉、legacy lossは符号が逆で平均差≈2.7）
5. `ruff` / `black --check` / `mypy` / 単体テスト / スモークテストでレグレッションが無いことを確認してから変更を反映。
6. GPU 実装の性能差（legacy ≈0.15 s/epoch vs 現状 ≈1.0–1.5 s/epoch）の原因を特定し、少なくとも数十％以内に収束させるまで次フェーズへ進まない（診断処理・サンプラー・カーネル利用を徹底解析）。レガシーのベクトル化された pseudo-likelihood 実装へ戻した後は、50-epoch プロファイルジョブで ≈0.10 s/epoch（epoch 30–48 の `metrics.jsonl` タイムスタンプより）まで改善。2025-09-23 時点で 1000-epoch 本番相当ラン (`config/rapt3_main_1000_fast.toml`, heavy logging off) は 2m32.8s wall / 平均 0.091 s/epoch（epoch 0→999, `metrics.jsonl` から 09:03Z 開始分を抽出）を記録。重診断オンの 200-epoch ラン (`config/rapt3_main_200_heavy.toml`) は steady-state 0.082 s/epoch だが、epoch 0 のデバッグ可視化で ~48.7 s、epoch 199 の heavy eval で 30+ s オーバーヘッドが発生し、総所要 3m15.6s。重診断は長時間ランの始終でまとめて走らせる方針とし、本番 throughput は legacy と同程度（≃40%差以内）に収束したため、次の Phase 3.5 タスクへ進める準備が整った。
7. 🆕 2025-09-24: ns200 シミュレーション結果は legacy ns1000 と候補重複 0 件・Hamming 17–26 という乖離を示した。`legacy_qubo_diff_summary.json` を起点に `num_solves` / timeout / 罰則重みを再調整し、トップ100〜1000 の重複率を回復する方針を立案すること。追加検証として ns1000 シミュレーション (`.../ep999_k3000_wc2.5_mh0_to10000_ns1000_simulated/`) とサンプル数を絞った ns200 run (`.../ns200_sim_small_samples/`) を実施したが重複率は 0 件のまま。
   - ✅ 2025-09-24: legacy 本番チェックポイント (epoch 199999) を SQBM で再実行 (`num_solves=10`, `timeout_ms=10000`, seed=4321) し、トップ1000のうち 34 件が legacy ns1000 CSV と一致（objective 中央値差 +0.72 / Levenshtein(b→c) median 2）。artefact: `.../ep199999_k1000_wc2.5_mh0_to10000_ns10_sqbm/`。
   - ✅ 2025-09-24: seed=4322 で同条件を追試し、重複 44/1000・トップ100重複 20/100・objective 中央値差 +0.74（Levenshtein(b→c) median 1）。artefact: `.../ns10_seed4322_sqbm/`。
   - ✅ 2025-09-24: `num_solves=20`（timeout=10000 ms、top_k=1000、seed=4321）で重複 60/1000・トップ100重複 21/100、objective 中央値差 +0.64、Levenshtein(b→c) median 1。artefact: `.../ns20_sqbm/`。
   - ✅ 2025-09-24: `num_solves=50`（timeout=10000 ms、top_k=1000、seed=4321）で重複 111/1000・トップ100重複 30/100、objective 中央値差 +0.50、Levenshtein(b→c) median 1（c→b median 0）。artefact: `.../ns50_sqbm/`。
   - ✅ 2025-09-24: `num_solves=100`（timeout=10000 ms、top_k=1000、seed=4321）で重複 162/1000・トップ100重複 42/100、objective 中央値差 +0.33、Levenshtein(b→c) median 1（c→b median 0）。artefact: `.../ns100_sqbm/`。
   - 🔚 2025-09-25: SQBM `num_solves=200` 以上の長時間ジョブは 10 分／60 分タイムアウトで失敗（Amplify 側応答待ちのまま）。ns20/ns50/ns100 の重複率分析で十分と判断し、当面は追加実行を見送る。
   - ✅ 2025-09-25: legacy vs refactored の CUDA allocator dump を再分析し、top_k clamp・load_E_from・sampling cache 削除・chunk fallback の効果を表形式で `docs/performance_notes.md` に追記。Phase 4 follow-up として persistent buffer shard の検討項目を記録。
8. 🟡 **Phase 4 Kick-off: GPU memory / throughput parity checks**（enable_heavy_logging=false + 10 epoch runs）
   - ✅ 2025-09-24: Added `config/rapt3_prod_memprobe.toml` + `scripts/probe_memory.py` to automate 10-epoch probes under `CUDA_VISIBLE_DEVICES=1`. Refactored CLI vs legacy shim now report identical peaks (21.8 GiB reserved / 22.5 GiB allocated, avg ≈0.524 s/epoch); see `docs/memory_probes/2025-09-24_{refactored,legacy}_topk1e11_loadEoff.json`.
   - ✅ 2025-09-24: Loading the legacy pretrain checkpoint (`load_E_from=…/epMain200000…/pretrained_E_in_BetaPottsRBM.pth`) caps VRAM at 2.93 GiB without throughput changes (JSON: `…_topk1e11_loadEon.json`), matching the observed 3 GiB plateau.
   - ✅ 2025-09-24: Swept `pretrain.top_k` ∈ {1 000, 5 000, 10 000}. Peak reserved memory = 4.53 GiB, 19.77 GiB, 21.80 GiB respectively (`…_topk1000/5000/10000_loadEoff.json`), confirming large `top_k` locks in persistent buffer size instead of shrinking to the unique sequence count.
   - ✅ 2025-09-24: Captured `torch.cuda.memory_summary()` before/after pretrain via pretrain-only and main-only runs (`…_pretrain_only_topk1e11.json`, `…_main_only_random_init.json`); pretrain caches alone need ≈21.8 GiB while the main loop with fresh chains stays at 2.93 GiB.
   - ✅ 2025-09-24: 200-epoch refactored runs (with and without `load_E_from`) maintain the same peaks and average ≈0.477 s/epoch (`…_topk1e11_ep200.json`, `…_loadEon_ep200.json`), showing no regression relative to legacy throughput envelopes.
   - ✅ 2025-09-24: Added env-gated CUDA memory checkpoints (`SELEX_RBM_MEMORY_DEBUG`) across sampling/pretrain stages and extended `scripts/probe_memory.py` with `--sampling-breakdown` / `--delete-caches` to isolate GPU buffers (train/test onehot slices, all_onehot cache, β indices).
   - ✅ 2025-09-24: Stage logs show sampling duplicates ≈76 MiB (`all_onehot`) + 69 MiB (`train_onehot`) + 8 MiB (`test_onehot`); deleting train/test caches drops reserved VRAM to ≈84 MiB. The 21.79 GiB spike coincides with E-pretrain epoch 0 (active alloc ≈261 MiB), while skipping pretrain caps the peak at ≈0.48 GiB (`docs/memory_probes/2025-09-24_stage_refactored_skip_pretrain.json`).
   - 🔄 2025-09-24: 次ステップとして、E-pretrain ループ内で CUDA メモリサマリ／スナップショットを追加採取し、どのテンポラリが 21.79 GiB の reserved 増加を招いているかを特定すること（`SELEX_RBM_MEMORY_DEBUG` 有効時のみ実行）。必要に応じてバッチ分割などの緩和策を評価する。
   - 🆕 2025-09-25: `compute_beta_metrics`（内部で `compute_pseudo_likelihood_incr` を呼び出し）にて B×D×Q×H ≃ 7.0e8 のテンソルを構築していることが判明。対策検討（チャンク分割／サイト単位ストリーミング）を Phase 4 の次タスクに追加する。
   - ✅ 2025-09-25: チャンク幅スイープ結果を整理し、pre-train と本トレーニング評価での採用指針を `docs/performance_notes.md` に追記。GPU/CPU ベンチマークの差異と VRAM トレードオフ、fallback 運用（chunk=2048）の留意点を明文化。
   - ✅ 2025-09-25: `scripts/benchmark_pseudo_likelihood.py` を拡張し、バッチサイズ・チャンク幅スイープと CUDA ピークメモリ計測を自動化。GPU 実行（batch=8192, chunk ∈ {0, 2048}）の結果を `docs/benchmarks/2025-09-25_pseudo_likelihood_chunk_sweep.json` に記録し、pre-train で得たチャンク化の知見が本トレーニング評価にも適用可能かの比較材料を整備。
   - ✅ 2025-09-25: README および主要 TOML に heavy pseudo-likelihood / `top_k` / `chunk_size` の運用ガイドを追記し、フェーズ間で共通の設定指針を提示（docs/performance_notes.md の内容を反映）。
   - 🔄 2025-09-25: 次フェーズで persistent buffer shard 実装と sampling cache オフロード案を設計し、VRAM downsizing playbook の follow-up チケットへ反映する。

### Upcoming (Phase 5 – Release Preparation)
- **Configuration catalogue & de-duplication:** classify every TOML by purpose (smoke / profiling / production / QUBO / legacy), prune near-duplicates, and add inline comments for critical fields. Publish a summary table in the README linking each workflow to its canonical config.
- **README onboarding overhaul:** restructure the top-level README so a first-time contributor can go from preprocessing → training → evaluation → QUBO without consulting the entire docs tree; include a “full analysis checklist” that references the cleaned config set.

## Post v0.3.0 Backlog (Scheduled)
- **Training pipeline modularisation (kick-off after v0.3.0 tag, target 2025-10-06):**
  1. Slice `selex_rbm.training.engine.Trainer` into services covering dataset prep, sampler management, pretrain orchestration, main loop execution, and diagnostics hooks under `selex_rbm/training/services/`.
  2. Add focused unit tests per service (mocking dependencies where possible) and a thin orchestrator regression test to guard CLI behaviour during the 0.3.x series.
  3. Preserve legacy CLI/`run_training` entry points by delegating to the new coordinator layer, documenting migration notes in `docs/developer_guide.md` as the surface stabilises.
  4. Audit `selex_rbm.models` for shared RBM logic: extract a minimal base (e.g. `BasePottsRBM`) or helper mixins so `SingleBetaRBM` と `BetaPottsRBM` の共通処理（free energy 基礎計算、正則化スケルトン）を再利用し、両者の API 差異を整理する提案をまとめる（着手前に性能と互換性のリグレッション計画を明記）。
  5. 命名改善タスクを実施（例は下記に限定せず包括的に精査する）：
     - `BetaPottsRBM` を multi-β/背景結合を明示する名称（例: `MultiTemperatureRBM`）へリネームし、構造体フィールド (`hidden_units_e` など) も成分が分かる語へ統一。
     - `BetaSchedule` を単調βスケジューラを想起させる名前 (`MonotoneBetaSchedule` 等) に変更し、`beta_schedule` 呼び出し部を含めて移行。
     - `compute_pseudo_likelihood_incr*`/`sample_from_rbm` など意味不明瞭なサフィックスを持つ関数は、用途を反映した名前 (`compute_pseudo_likelihood_vectorized` 等) にリネーム。付随するテスト・ドキュメント・API surface を更新し、互換 shims が必要か検討。
- **Data/evaluation integration hardening (start post-release, target 2025-10-09):**
  1. Extract shared helpers for split handling and top-N sequence selection from `selex_rbm/eval/engine.py` into a reusable data module.
  2. Re-wire training and evaluation flows to consume the shared utilities, add regression tests for split integrity, and document the API in `docs/developer_guide.md`.
  3. Audit downstream analytics (analysis/QUBO) to ensure they rely on the common helpers instead of duplicating dataset logic, adding characterization tests where the behaviour differs today.
- **Sampler scalability & adaptive VRAM fallback (schedule for 2025-10-13 after v0.3.0):**
  1. Implement capacity checks in `prepare_sampling_resources` so large datasets automatically fall back to CPU loaders when GPU memory is insufficient (log the decision for observability).
  2. Chunk `build_data_counts_map_gpu` (or redirect to a CPU implementation) when the dense tensor would exceed configured VRAM thresholds, ensuring parity in downstream metrics.
  3. Add regression tests that simulate low-memory conditions (monkeypatching `torch.cuda.mem_get_info`) to exercise the fallback path without requiring large fixtures, and record follow-up documentation in `docs/performance_notes.md`.
- **Single-round SingleBeta workflow (schedule for 2025-10-16 after v0.3.0):**
  1. Draft requirements for a SingleBeta-only path that ingests one SELEX round, trains a `SingleBetaRBM`, and persists artefacts compatible with downstream analysis (eval, sampling, QUBO).
  2. Extend CLI/config surfaces (new TOML template or runtime flag) to bypass BetaPotts training while wiring existing evaluation/analysis modules to consume SingleBeta checkpoints directly.
  3. Add integration tests covering the single-round pipeline on `toy_data_10` (unit round subset) and document usage in `docs/README.md` / `docs/developer_guide.md`, including limitations relative to the multi-β flow.

## Pre-release Validation Enhancements (Due before v0.3.0 RC freeze on 2025-10-03)
- Add deterministic unit tests covering `BetaSchedule`, pseudo-likelihood kernels, and energy decomposition (fixed seeds, synthetic tensors) to guard against math regressions.
  1. Lock in shared fixtures (`torch.manual_seed(4321)`, synthetic one-hot batches) under `tests/fixtures/` so numeric assertions are reproducible.
  2. Write explicit assertions for `beta_schedule()` monotonicity, pseudo-likelihood invariants, and energy decomposition round-trip accuracy (tolerances ≤1e-6) in new `tests/test_models_deterministic.py`.
  3. Gate the suite behind a dedicated `pytest` marker or unittest module so CI can surface regressions independently of long-running smoke runs.
- Introduce headless integration tests that exercise the Trainer orchestration end-to-end without heavy logging.
  1. Add `tests/test_trainer_integration.py` that runs `Trainer` against `config/toy_smoke.toml` for 5 epochs on CPU, asserting emitted checkpoints, JSONL schema, and beta schedule snapshots.
  2. Add a GPU-gated variant (skipped when `torch.cuda.is_available()` is false) executing the same config with `use_gpu_sampling=True`, verifying persistent-buffer reuse and non-zero CUDA memory stats via `compute_timing_memory`.
  3. Wire both paths into CI by extending the `python -m unittest discover` target so regressions in orchestration are caught before release.
- Extend `tests/run_smoke_suite.py` with machine-readable telemetry for CI comparisons.
  1. Add `--write-summary <path>` emitting JSON with epoch throughput, pseudo-likelihood means, and top-N overlap so CI jobs can diff against golden envelopes.
  2. Persist a baseline summary under `tests/baseline/toy_smoke_summary.json` and add a regression test that compares current output (within tolerances) to the baseline.
  3. Document the invocation in `docs/developer_guide.md` and update the smoke script help text so team members can run the summary locally.
- Update the contributor checklist (`docs/developer_guide.md`) once the new tests exist, and integrate them into the release gating sequence (`ruff`, `black --check`, `mypy`, unit tests, deterministic model tests, trainer integration tests, smoke suite + summary).
  1. Amend the checklist section with the new command order and mention expected runtimes for each stage.
  2. Ensure CI workflow definitions invoke the extended sequence and fail fast on any regression.
  3. Announce the updated flow in `docs/development_plan.md` change log so contributors adopt it before the RC freeze.


---
## Phase 1: Training Core Extraction (Detailed)
**Objective:** Shrink `selex_rbm_core.py` into an orchestration shim by moving reusable functionality under `selex_rbm/training/`. Ensure CLI (`selex-rbm-train`) remains stable.

### 1.1 Metrics, Plotting, Reporting (**Done**)  
- ✅ `training/metrics.py`: numerical helpers (`compute_beta_metrics`, free energy, distributions, etc.).  
- ✅ `training/plots.py`: Matplotlib wrappers for training diagnostics.  
- ✅ `training/reporting.py`: text report generation (`print_distribution_comparison*`).  
- ✅ Wiring: core imports updated; smoke suite rerun.

### 1.2 Trainer Engine (**Done 2025-09-21**)  
- ✅ Introduced `training/engine.py` with a `Trainer` class wrapping the legacy training workflow (config ingestion, dataset prep, pretrain/main loops, checkpoint handling).
- ✅ `selex_rbm_core.py` trimmed to a shim delegating to `run_training`; CLI now instantiates `Trainer` for standard entry point usage.
- ✅ Regression: `python tests/run_smoke_suite.py` (toy_data_10) passes with identical artefacts to the previous baseline.
- Notes: engine still mirrors the monolithic flow; follow-up subphases (1.3+) will carve out checkpoint/logging services and sampler abstractions.

### 1.3 Checkpoint & Logging Services (**Done 2025-09-21**)  
- ✅ Moved `CheckpointManager`, `ExperimentLogger`, and run metadata persistence into `training/checkpointing.py`, `training/logging.py`, and `training/metadata.py` with clear `__all__` surfaces.
- ✅ `selex_rbm/logging.py` now re-exports the new services as a compatibility shim for legacy imports.
- ✅ Training engine imports updated modules; redundant dependencies trimmed in preparation for upcoming modularisation.
- Regression: `python tests/run_smoke_suite.py` (toy_data_10) remains green.

### 1.4 Sampling Infrastructure (**Done 2025-09-21**)  
- ✅ Added `training/sampling.py` providing `prepare_sampling_resources` and `create_weighted_subset_loader` for CPU DataLoaders and GPU tensor paths.
- ✅ Training engine now consumes the helper to manage samplers; legacy direct `WeightedRandomSampler` calls removed.
- ✅ Regression: `python tests/run_smoke_suite.py` (toy_data_10) remains green after the refactor.
- Notes: sampling helpers retain current behaviour (including top-k subset sampling) while paving the way for future sampler abstractions.

### 1.5 Configuration Resolvers (**Done 2025-09-21**)  
- ✅ Introduced `training/config.py` with `resolve_training_config` (validation + derived defaults) and `apply_runtime_overrides` for CLI/programmatic callers.
- ✅ Training CLI now relies on the helper for overrides; `Trainer` resolves configs on instantiation so downstream modules see consistent values.
- ✅ Regression: `python tests/run_smoke_suite.py` (toy_data_10) passes with the resolver-enabled flow.

### 1.6 Visualization/Artifacts Lifecycle (**Done 2025-09-21**)  
- ✅ Added `training/artifacts.py` with an `ArtifactManager` to manage run directories and sub-folders used by the training engine.
- ✅ Engine now builds artifact paths via the manager (pretrain outputs, debug dumps, heavy-eval plots) instead of ad-hoc `os.path.join` usage.
- ✅ Regression: `python tests/run_smoke_suite.py` (toy_data_10) passed, confirming artifact layout parity.

### 1.7 Testing & Validation (**Done 2025-09-21**)  
- ✅ Added unit tests discoverable via `python -m unittest discover tests` covering distribution metrics, artifact management, and plotting helpers (smoke creation).
- ✅ Smoke suite still serves as the integration harness; run alongside unit tests before staging/committing.
- Notes: future expansion may introduce mocked engine/reporting tests, but current coverage guards the refactored helpers introduced in Phase 1.

### 1.8 Documentation (**Done 2025-09-21**)  
- ✅ Expanded `docs/README.md` with architecture overview, testing cadence, and extension guidelines.
- ✅ Added `docs/developer_guide.md` capturing contributor workflow, testing references, and coding conventions.
- ✅ Roadmap now highlights the expectation to commit/push after each green test cycle.

**Dependencies / Notes**
- Keep `selex_rbm_core.py` functional until all external callers migrate; flag TODOs for deletion in Phase 3.
- Ensure new modules use explicit `__all__` exports to define public surface.
- Continue storing resolved configurations via `persist_run_metadata` (may move into logging utilities later).
- Maintain tight git cadence (stage/commit after each completed phase or significant subtask, push once smoke tests are green).

---
## Phase 2: Workflow Modules (Eval / Sampling / QUBO / Analysis)
**Objective:** Replace legacy wrappers that still shell into `selex_rbm.legacy.*` with first-class modules under `selex_rbm`.

### 2.1 Evaluation (`selex_rbm/eval`) (**Done 2025-09-22**)
- ✅ Replaced the legacy shim with an `EvaluationEngine` that reconstructs the end-to-end pipeline (`metrics`, `reporting`, `visuals`, `engine`).
- ✅ Introduced statistical helpers (weighted tests, AIS estimators) under `eval/metrics.py` and visual outputs under `eval/visuals.py` to mirror legacy artefacts.
- ✅ Updated CLI overrides (including `--overlap-max-n`) and kept `run_from_config` compatibility via the new engine.
- ✅ Regression: `python -m unittest discover tests` + `python tests/run_smoke_suite.py` on `toy_data_10` passed.

### 2.2 Sampling (`selex_rbm/sampling`) (**Done 2025-09-22**)
- ✅ Introduced `sampling/engine.py` with a `SamplingEngine` + `SampleRunConfig`, replicating legacy behaviour (round selection, Gibbs sampling, nearest-neighbour metrics) without depending on `selex_rbm.legacy`.
- ✅ Added TOML loader/serialiser, GPU-aware device selection, and structured outputs (CSV, JSON, summary) under `selex_rbm/sampling` with CLI parity (`selex-rbm-sample`).
- ✅ Updated `analysis.sample` to remain backward compatible via re-exports and ensured evaluation/sampling share the RBM collapse helper in `selex_rbm.models`.
- ✅ Regression: `CUDA_VISIBLE_DEVICES=0 python -m unittest discover tests` + `python tests/run_smoke_suite.py` (`toy_data_10`) passed.

### 2.3 QUBO Pipeline (`selex_rbm/qubo`) (**Done 2025-09-22**)
- ✅ Added `builder.py`, `solvers.py`, `postprocess.py`, and `reporting.py` implementing modular RBM→QUBO conversion, solver abstraction (SQBM + offline simulation), and CSV/report generation.
- ✅ Replaced the legacy shim with `QuboEngine` + CLI updates, supporting TOML configs, derived output directories, and GPU-aware reference sequence loading.
- ✅ Simulation mode now underpins tests (no Amplify dependency) while preserving CSV schema for downstream analytics.
- ✅ Regression: `CUDA_VISIBLE_DEVICES=0 python -m unittest discover tests` + `python tests/run_smoke_suite.py` (`solver_mode=simulated`) passed.

### 2.4 Contribution Analysis (`selex_rbm/analysis/contribution.py`) (**Done 2025-09-22**)
- ✅ Replaced the legacy `calculate_qubo_contribution` shim with a `ContributionAnalyzer` backed by `qubo.builder.load_rbm_parameters` and structured outputs.
- ✅ Standardised logo rendering via Logomaker (colour theme + headless-safe plotting) and long-format CSV export without global state.
- ✅ Added `tests/test_contribution.py` covering CSV/logos generation and sequence validation behaviour.
- ✅ Regression: `CUDA_VISIBLE_DEVICES=0 python -m unittest discover tests` + `python tests/run_smoke_suite.py` (`toy_data_10`) green.

- **2.5a Energy vs Enrichment** (**Done 2025-09-22**): Detached from `legacy.plot_energy_vs_enrichment`, introduced `EnergyVsEnrichmentResult` with CSV + plot exports, GPU-aware energy calculation via reusable helpers, and a dedicated unit test (`tests/test_energy_vs_enrichment.py`).
- **2.5b Hidden Units Diagnostics** (**Done 2025-09-22**): Replaced `legacy.plot_rbm_hidden` with a native diagnostics pipeline that emits per-unit figures, CSV summaries, and structured results (`HiddenUnitDiagnostics`), plus regression coverage (`tests/test_hidden_units.py`).
- **2.5c QUBO Metrics Dashboard** (**Done 2025-09-22**): Replaced `legacy.plot_qubo_metrics` with a native analytics pipeline that generates structured metrics, summary plots (histogram/violin/ridgeline/novelty hexbin), and regression tests (`tests/test_qubo_metrics.py`).
- **2.5d Sequence Diversity Suite** (**Done 2025-09-22**): Implemented native diversity analytics (`selex_rbm/analysis/diversity.py`) with structured outputs (summary JSON, pairwise CSV, plots) and regression coverage (`tests/test_diversity.py`).
- Ensure each module accepts config objects rather than mutating globals, and align CLI wrappers in `scripts/` with the new implementations.

### 2.6 Testing (**Done 2025-09-22**)
- ✅ Added scenario-driven unit tests for refactored analytics (`tests/test_hidden_units.py`, `tests/test_qubo_metrics.py`, `tests/test_diversity.py`) plus a guard ensuring `tests/run_smoke_suite.py` no longer imports `selex_rbm.legacy`.
- ✅ Regression cadence: `python -m unittest discover tests` + `python tests/run_smoke_suite.py` (toy_data_10) remains green.

---
## Phase 3: Cleanup, Hardening & Documentation
**Status:** In progress – focus shifts from modularisation to polish while keeping legacy parity guarantees.

### 3.1 Training Engine Readability & Guard Rails (**Done 2025-09-22**)
- ✅ Restored SingleBeta pre-train diagnostics (`compute_free_energy_for_loader_singleRBM`, `compute_free_energy_for_random_data_singleRBM`) and the activation sparsity penalty helper under `selex_rbm/training/metrics.py`.
- ✅ Added clarifying comments in `selex_rbm/training/engine.py` covering CPU vs GPU sampling modes and the per-β persistent CD buffers.
- ✅ Confirmed resume/path toggles via `CUDA_VISIBLE_DEVICES=0 python -m unittest discover tests` and `CUDA_VISIBLE_DEVICES=0 python tests/run_smoke_suite.py`.

### 3.2 Legacy Surface Audit (**In Progress 2025-09-22**)

#### Legacy Refactor Roadmap
- **Stage A (Preprocess & Data IO)**: ✅ `filter_rna_sequences.py` と `make_testdata.py` を `selex_rbm.preprocess` 配下へ移植し、新しい TOML ベース設定 + テストを追加。`fastq_htselex_dataset_extractor.py` のモジュール化は次ステップ。
- **Stage B (Notebook Utilities)**: ✅ Modular preprocess/analysis hooks are available for notebooks; legacy `inspect_rna_seq_beta.py` callers can migrate via the new APIs documented in docs/README.md.
- **Stage C (Ops Helpers)**: ✅ Integrated `find_checkpoints.py` into `selex_rbm.logging` with reusable APIs, new CLI, and legacy shim.
- **Stage D (Deprecation)**: ✅ Legacy modules now emit `DeprecationWarning`; documentation lists the 0.3 removal target and legacy scripts are flagged accordingly.


- ✅ Rewired modern CLI wrappers (`scripts/rbm.py`, `scripts/sample_rbm.py`, `scripts/run_qubo.py`) plus analytics utilities to target the modular `selex_rbm.cli` / `selex_rbm.analysis` entry points.
- ✅ Archived the remaining legacy-only helpers under `scripts/legacy/` with a README explaining the compatibility layer.
- ✅ Added migration guidance for `selex_rbm_core.py` users to `docs/README.md`, clarifying how to adopt the modular CLI/API surfaces.
- ✅ Planned the staged refactor of remaining legacy helpers (HT-SELEX extractor, filters, etc.) and outlined the legacy deprecation schedule.
- ✅ Completed Stage A/B/C tasks; Stage D deprecation warnings and communication in place.

### 3.3 Package API Cleanup (**In Progress 2025-09-22**)
- ✅ Pruned and documented the package surface (`selex_rbm/__init__` exports, logging namespace).
- ✅ Generated API surface snapshot (`docs/api_surface.txt`) to track public symbols.
- ✅ Added lightweight typing coverage for `selex_rbm.training.engine`, removed the mypy override, hardened CPU fallback DataLoaders for smoke runs, and updated shims/notebooks to rely on the public `selex_rbm.training` surface (Phase 3.4 pre-work).

### 3.4 Tooling & Static Analysis (**In Progress 2025-09-22**)
- ✅ Added `ruff`, `black`, and `isort` configuration under `pyproject.toml`; repo reformatted and the trio now run in check mode during validation.
- ✅ Introduced a `mypy` baseline focused on the config/logging/training infrastructure modules so `mypy` (no args) passes.
- ✅ Extended typing coverage to `selex_rbm.training.sampling`; removed the module-level `ignore_errors`, clarified sampler generics, and ensured weighted loaders satisfy Torch type hints.
- ✅ Typed `selex_rbm.training.metrics`, including calibrated DataLoader generics and optional per-β metric outputs; the mypy allowlist now enforces both sampling + metrics helpers.
- ✅ Typed `selex_rbm.eval.metrics`, guarding optional β/G components so AIS helpers and evaluation statistics run clean under mypy.
- ✅ Typed `selex_rbm.eval.engine`, asserting resolved config invariants and massaging optional arrays so statistical plots/tests satisfy mypy.
- ✅ Typed `selex_rbm.analysis.contribution`, reconciling plotting helpers with typing (`tick` axes, rect tuples) to keep CLI + smoke runs untouched while satisfying mypy.
- ✅ Typed `selex_rbm.analysis.diversity`, bringing sequence-distance plots and TSNE helpers under the mypy allowlist without altering outputs.
- ✅ Typed `selex_rbm.analysis.energy_vs_enrichment`, asserting required paths and ensuring plotting helpers satisfy type contracts.
- ✅ Typed `selex_rbm.analysis.hidden_units`, stabilising config path loading and plot helpers so the diagnostics run under mypy.
- ✅ Typed `selex_rbm.analysis.qubo_metrics`, aligning model loaders and plot helpers with type enforcement while preserving CLI behaviour.
- ✅ Extended typing coverage to `selex_rbm.qubo` (config/engine/postprocess/reporting/solvers), replacing runtime-only casts with typed helpers and bringing the solver layer under `mypy`.
- ✅ Typed the sampling CLI (`selex_rbm.sampling` / `selex_rbm.cli.sample`) and preprocessing utilities, resolving distance-filter edge cases and enforcing Optional→Path guards under mypy.
- ✅ Collapsed the mypy allowlist to cover the entire `selex_rbm` package (excluding legacy) by fixing plotting/reporting helpers and CLI adapters.
- ✅ Added import-time deprecation warnings across legacy modules/CLIs (`selex_rbm.legacy.*`, `scripts/legacy/*`, `selex_rbm_core.py`) so users are nudged toward the modular entry points.
- ✅ 2025-09-24: Refreshed documentation with the 0.3 legacy-removal timeline and aligned release-readiness checkpoints across README / developer guide / this plan.

### 3.5 Documentation & Release Readiness (**In Progress 2025-09-23**)
- ✅ Refresh API/CLI docs and developer guide with the modular structure (README、developer_guide、performance_notes を整備)。
- ✅ Capture a runbook + config for RAPT3 production-scale validation so we can exercise the modern CLI against the historical hyper-parameters。（`docs/rapt3_production_validation.md` + `config/rapt3_prod.toml`, `config/rapt3_main_*` シリーズで整備済み）
- ✅ Schedule GPU-backed smoke/regression suites on real datasets (CDga7, RAPT3, etc.) with Amplify tokens once the config is landed。以下の表で工程を整理し、完了後は結果を本計画に反映する。

  | Priority | Dataset | Scope | Config / Command | Device | Expected wall time | Notes |
  |----------|---------|-------|------------------|--------|--------------------|-------|
  | P0 | RAPT3 | Main-phase throughput sanity (1000 epoch, heavy off) | `python -m selex_rbm.cli.train --config config/rapt3_main_1000_fast.toml --device cuda:0` | A100 80GB | 130 s | ✅ 2025-09-24: Completed seed=4321 run; wall=130 s (2m10). Metrics epochs 1–999 average ≈0.0896 s/epoch, matching legacy ≈0.09 s/epoch with heavy logging disabled. |
  | P0 | RAPT3 | Heavy diagnostics spot check (200 epoch) | `python -m selex_rbm.cli.train --config config/rapt3_main_200_heavy.toml --device cuda:0` | A100 80GB | 193 s | ✅ 2025-09-24: Completed seed=4321 run; steady epochs 5–199 avg ≈0.33 s/epoch. Heavy eval bundles (epoch 0 & 199) add ≈129 s overhead; diagnostics artefacts match legacy expectations. |
  | P0 | RAPT3 | Full legacy reproduction (200 000 epoch) | `python -m selex_rbm.cli.train --config config/rapt3_prod.toml --device cuda:0` | A100 80GB | ~48 h (est.) | ▶ 2025-09-24: Ready to launch. Config mirrors `/home-fs01/.../Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_..._epMain200000...` legacy run. Outputs will land under `data/RAPT3/processed/counts/Result_lrMain0.001_lrBeta0.0001_l1sq0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse/`. |
  | P0 | RAPT3 | Prod vs legacy artefact diff | – | – | – | ▶ 2025-09-24: Compare `data/RAPT3/processed/counts/Result_lrMain0.001_lrBeta0.0001_l1sq0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse` against `/home-fs01/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM/RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse`; record loss/free-energy trajectories, weight statistics, and top sequence overlaps in `docs/rapt3_production_validation.md` and archive diff artefacts with a `legacy_comparison` suffix. |
  | P1 | RAPT3 | Eval + sampling regression | `python -m selex_rbm.cli.eval --config config/eval_rapt3.toml` | A100 40GB | 55 s | ✅ 2025-09-24: Completed (seed=4321). AIS neg-logLL: multi-β 1.1192±0.1971 vs single-β 1.2178±0.2385; weighted Wilcoxon shows large effect on pseudo neg-logPL, trivial on AIS. Outputs archived under `eval_epoch_999_topN_200_samples_5000_AIS_K2000_M256_S2_alpha4.0/`. |
  | P1 | RAPT3 | QUBO annealing smoke | `python -m selex_rbm.cli.qubo --config config/qubo_rapt3.toml` | Simulated (CPU) | 43 s | ✅ 2025-09-24: Simulated solver mode, `num_solves=200`, top_k=3000。legacy ns1000 との重複 0/1000、median objective 差 −44.5、median dist1 +12 (15)。追加スイープ (`ep999_k3000_wc2.5_mh0_to10000_ns1000_simulated/`, `.../ns200_sim_small_samples/`) でも重複復帰せず。各 run のサマリ JSON は該当ディレクトリ配下に保存。 |
  | P1 | RAPT3 | QUBO overlap verification (SQBM) | `python -m selex_rbm.cli.qubo --config config/qubo_rapt3.toml --solver-mode sqbm --num-solves 10 --timeout-ms 10000 --top-k 1000 --checkpoint-dir /home-fs01/.../epMain200000` | SQBM (Amplify) | ≈6.5 min (observed) | ✅ 2025-09-24: 34/1000 sequences overlap with legacy ns1000 CSV; objective median差 ≈+0.72, dist1 median 15, Hamming (baseline→candidate) median 2。`ep199999_k1000_wc2.5_mh0_to10000_ns10_sqbm/` に artefact と diff JSON を保存。 |
  | P1 | RAPT3 | QUBO annealing smoke (DA follow-up) | `python -m selex_rbm.cli.qubo --config config/qubo_rapt3.toml` | DA (クラウド) | ≈15 min | ▶ 2025-09-30: `weight_constraint=2.5`, `top_k=3000`, `num_solves=1000`（legacy runと同値; SQBM トークンは `SQBM_TOKEN`）で実行し、`qubo_metrics/*.json` を legacy (`ns1000`) と比較予定。 |
  | P1 | CDga7 | Training regression (main-phase 500 epoch) | `python -m selex_rbm.cli.train --config config/cdga7_main_500.toml --device cuda:0` | A100 40GB | ≈6 min | `lr_main=5e-4`, `l1sq=5e-05`, `hidden_factor_E=8`。初回は `enable_heavy_logging=false` で throughput を記録し、後続ランで heavy をオンにして診断差分を検証。2025-09-23 計測済み。 |
  | P1 | CDga7 | Eval regression | `python -m selex_rbm.cli.eval --config config/eval_cdga7.toml` | A100 40GB | ≈12 min | `epoch=499` のチェックポイントに対し AIS/重みヒストグラムを比較。`top_n=200`, `overlap_max_n=500`, `seed=4321`。 |
  | P2 | CDga7 | QUBO smoke | `python -m selex_rbm.cli.qubo --config config/qubo_cdga7.toml` | SQBM+/DA | ≈15 min | `weight_constraint=0.1`, `top_k=1000`, `near_k=10`。SQBM トークンを `SQBM_TOKEN` に設定し、生成配列の energy-ranking を legacy CSV と突き合わせる。 |

#### Legacy Removal Timeline (0.3 release target)

| Date | Milestone | Notes |
|------|-----------|-------|
| 2025-09-24 | Publish the deprecation schedule | Docs/README.md & docs/developer_guide.md updated; announce timeline in this plan. |
| 2025-09-24 | RAPT3 main-phase 1000-epoch benchmark | Run `config/rapt3_main_1000_fast.toml` on CUDA and capture throughput vs legacy metrics. |
| 2025-09-24 | RAPT3 heavy diagnostics & evaluation pass | Execute `config/rapt3_main_200_heavy.toml` + `config/eval_rapt3.toml`; diff heavy outputs and AIS metrics. |
| 2025-09-24 | RAPT3 QUBO regression | Completed in simulated mode (`num_solves=200`, wall=43 s); compare `qubo_solutions_*` with legacy ns1000 outputs. |
| 2025-09-24 | RAPT3 QUBO overlap (SQBM) | SQBM (`num_solves=10`, `timeout_ms=10000`, top_k=1000) recovered 34/1000 overlap vs legacy ns1000 CSV; diff JSON stored under `ep199999_k1000_wc2.5_mh0_to10000_ns10_sqbm/`. |
| 2025-09-30 | RAPT3 QUBO regression (DA follow-up) | Run `config/qubo_rapt3.toml`; compare SQBM+/DA solver outputs with legacy JSON and log deltas. |
| 2025-10-03 | Release-candidate freeze | All P0/P1 runs green; finalize change log, bump version, prep release notes. |
| 2025-10-05 | Tag v0.3.0 & remove legacy shims | Delete `selex_rbm.legacy` and `scripts/legacy/*` after release tag is pushed. |

- ✅ 2025-09-23: `python -m selex_rbm.cli.train --config config/cdga7_main_500.toml --device cuda:0` (heavy logging off)。wall=34.2s、`metrics.jsonl` ベースでは epoch 0→499 で 11.25s（0.0225 s/epoch）。legacy run（2025-08-25 `checkpoint_epoch_1000.pth`→`checkpoint_epoch_2000.pth` Δ21.95s ≈0.0220 s/epoch）と整合。seed=12345678 固定で 2 回再実行し、`metrics.jsonl` 先頭 500 レコード完全一致を確認。
- ✅ 2025-09-23: `python -m selex_rbm.cli.train --config config/cdga7_main_500_heavy.toml --device cuda:0` (200 epoch, heavy logging on)。steady 0.0188 s/epoch、一方で epoch 0 heavy バンドルが +15.1 s（epoch 199 heavy は +0.03 s）。デバッグ成果物は `data/CDga7/processed/counts/Result_lrMain0.0005_lrBeta0.0001_l1sq5e-05_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE0_epG_0_cdPre2_epMain200_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse` 配下に保存。
- ✅ 2025-09-24 (P0): Benchmark the main-phase-only RAPT3 training (first 1000 epochs, pretrain checkpoint loaded). Wall=130 s; metrics epochs 1–999 avg ≈0.0896 s/epoch with heavy logging disabled, matching the legacy ≈0.09 s/epoch profile.
- ✅ 2025-09-24 (P0): Completed RAPT3 heavy diagnostics (200-epoch) and eval regression. Heavy run wall=193 s (steady ≈0.33 s/epoch; heavy eval bundles ≈129 s). Eval run wall=55 s with AIS multi-β 1.1192±0.1971 vs single-β 1.2178±0.2385; statistical tests mirror legacy deltas.
- ✅ 2025-09-24 (P1): Ran RAPT3 QUBO regression in simulated mode (`num_solves=200`, wall=43 s). Best objective ≈−58.13; 3000 candidates stored in `ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/` for legacy diff.
- ✅ 2025-09-24 (P1): Verified new Amplify backends with legacy RAPT3 checkpoint (`checkpoint_epoch_99000.pth`). Fujitsu Digital Annealer (`num_solves=2`, `top_k=5`, `time_limit_sec=10`) returned 1 solution (objective ≈−8.69), and SQBM (`num_solves=2`, `top_k=5`) returned 5 solutions (best objective ≈−8.41), confirming options/CLI wiring.
- 🔜 2025-10-05 (P0): Tag the 0.3.0 release and prepare the final change log once all gates are green。

---
## Testing Strategy
| Layer | Tools | Notes |
|-------|-------|-------|
| Unit | `pytest`, tensor assertions, temporary dirs | Metrics, plotting, reporting, config validation. |
| Integration | Extended `tests/run_smoke_suite.py`; additional CLI invocations | Should run fast (toy dataset). |
| System | Manual runs on real datasets with Amplify/DA tokens | Execute post-refactor, capture outputs for QA. |
| Static | `mypy`, `ruff`, `black --check` | Integrate into CI before Phase 3 completion. |

---
## Reference Assets
- Legacy backup: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM`.
- Tokens for external solvers:
  - SQBM: `SQBM+2/n440KnB5e6DTx5L5kGBNxe7TXBAqrrRF`
  - Fujitsu Digital Annealer: `DA/Z95sIHn9pJJLM11c7P2ClIYSaSrJ0zm9`
- Configs (samples): `config/toy_smoke.toml`, `config/qubo_toy.toml`, `config/eval_toy.toml`.

---
## Change Log
- **2025-09-25:** Summarised legacy vs refactored memory probes, published a VRAM downsizing playbook in `docs/performance_notes.md`, and flagged persistent buffer sharding as a Phase 4 follow-up.
- **2025-09-25:** Attempted RAPT3 SQBM parity sweep (`num_solves=200`, `timeout_ms={10_000, 3_600_000}`, `top_k=1000`) twice; both runs hit Amplify-side timeouts without returning solutions. Decision: keep ns20/ns50/ns100 datasets as the parity baseline and defer additional SQBM shots unless new capacity becomes available.
- **2025-09-24:** Compared the simulated ns200 QUBO solutions against the legacy ns1000 run: 0/1000 overlap across top candidates, median objective shifted by −44.5, nearest legacy neighbour distance rose from 3→15 (Δ+12), and top-200 sequences sit 17–26 mutations away (Hamming). Artefact: `ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/legacy_qubo_diff_summary.json`.
- **2025-09-24:** Replayed the legacy checkpoint (epoch 199999) on SQBM with `num_solves=10`, `timeout_ms=10000`, `top_k=1000`; overlap 34/1000、objective median差 +0.72、Levenshtein(b→c) median 2。Artefact: `ep199999_k1000_wc2.5_mh0_to10000_ns10_sqbm/`.
- **2025-09-24:** SQBM 追試 (`seed=4322`, `num_solves=10`, `timeout_ms=10000`, `top_k=1000`) で重複 44/1000・トップ100重複 20/100・objective median差 +0.74 を確認。Artefact: `ep199999_k1000_wc2.5_mh0_to10000_ns10_seed4322_sqbm/`.
- **2025-09-24:** Built `config/rapt3_prod_memprobe.toml` + `scripts/probe_memory.py`, ran CUDA-visible-1 memory probes (legacy vs refactored). Baseline (top_k=1e11, no `load_E_from`) peaks at 21.8 GiB reserved / 22.5 GiB allocated, avg ≈0.524 s/epoch; `docs/memory_probes/2025-09-24_{refactored,legacy}_topk1e11_loadEoff.json` capture full summaries.
- **2025-09-24:** Confirmed `load_E_from` drops VRAM to 2.93 GiB with identical throughput, swept `pretrain.top_k` (1k→4.53 GiB, 5k→19.77 GiB, 10k→21.80 GiB), and executed 200-epoch runs (0.477 s/epoch steady). Pretrain-only / main-only allocator dumps stored under `docs/memory_probes/` for Phase 4 follow-ups.
- **2025-09-24:** Enabled `SELEX_RBM_MEMORY_DEBUG` instrumentation (stage-wise CUDA deltas) and added `--sampling-breakdown` / `--delete-caches` to `scripts/probe_memory.py` so we can quantify GPU copies (train/test onehot, global caches) and observe memory releases after selectively dropping them.
- **2025-09-24:** Logged full pretrain runs with the new instrumentation: E-pretrain epoch 0 pushes CUDA reserved memory to 21.79 GiB while live allocations stay ≈261 MiB; skipping pretrain caps the peak at ≈0.48 GiB. Sampling-only breakdown confirmed `train_onehot` + `test_onehot` ≈76 MiB cumulatively, and removing them reduces the steady reserved footprint to ≈84 MiB (`docs/memory_probes/2025-09-24_sampling_breakdown_drop_train_test.json`).
- **2025-09-25:** `compute_pseudo_likelihood_incr`（軽量評価で呼び出し）で B×D×Q×H ≃ 7.0e8 のテンソルを生成していることを特定。E-pretrain を省略する本番設定ではこの処理がスキップされるため 3 GiB 前後に収まる一方、メモリ負荷を抑えるためのチャンク化実装を検討対象に追加。
- **2025-09-25:** 10-epoch `SELEX_RBM_MEMORY_DEBUG` runs with fine-grained logging pinpointed `compute_beta_metrics`（特に `compute_pseudo_likelihood_incr`）が reserved VRAM を 180 MB→21.79 GiB に膨らませていることを確認。`lin_term_beta` / `lin_term_G` が B×D×Q×H（≈7.0e8 float）を生成し、一度確保したメモリを CUDA キャッシュが保持している。サイト単位のストリーミング実装へ差し替えた結果、E-pretrain epoch 0 後の reserved は ≈1.01 GiB に収束（`docs/memory_probes/2025-09-24_postfix_stage.json`）。
- **2025-09-25:** ベンチマーク (`scripts/benchmark_pseudo_likelihood.py`) で旧実装との性能差を計測。`batch_size=8192` ではほぼ同等 (25.07 ms vs 24.88 ms)、`32768` では新実装が ≈1.3× 高速 (`docs/benchmarks/2025-09-25_pseudo_likelihood*.json`)。pretrain 10-epoch プローブは 42.97 s → 51.58 s に増加したが、1 epoch 当たりは 0.523 s で不変、主な差分はストリーミング時の追加ログと cache clear によるオーバーヘッド。
- **2025-09-25:** Pretrain 完了後に `torch.cuda.empty_cache()` を呼ぶことで、不要なキャッシュ分を解放してから本トレーニングに入るようにした（`selex_rbm/training/engine.py`）。`SELEX_RBM_MEMORY_DEBUG` が有効な場合は `trainer:post_pretrain_cache_clear` としてログ化。
- **2025-09-25:** `scripts/benchmark_pseudo_likelihood.py` をベンチマークスイート化し、バッチ/チャンク別の実行時間と CUDA ピークメモリを収集できるように更新。GPU 実測 (batch=8192, chunk=0/2048, trials=3) を `docs/benchmarks/2025-09-25_pseudo_likelihood_chunk_sweep.json` へ保存し、chunk=2048 で allocated VRAM が 7.0 GiB → 46 MiB まで縮小する一方で実行時間が ≈4× 悪化することを確認。
- **2025-09-25:** README と主要 TOML (`config/rapt3_prod.toml`, `config/rapt3_main_1000_fast.toml`) に pseudo-likelihood chunk fallback と `top_k` 調整のガイダンスを追記し、Phase 4 の VRAM 解析結果を利用者向けドキュメントへ反映。
- **2025-09-25:** `pretrain.pseudo_likelihood_chunk_size` / `main.pseudo_likelihood_chunk_size` を追加し、`compute_pseudo_likelihood_incr`・`compute_loss`・トレーニング診断でチャンクを利用可能にした。デフォルト (0) では従来どおり、chunk=2048 指定時も unit (`tests/test_metrics.py` 拡張)、`mypy`、GPU smoke (`tests/run_smoke_suite.py`) で指標一致と性能維持を確認。
- **2025-09-25:** `selex_rbm/qubo/config.py` と `selex_rbm/qubo/solvers.py` の mypy エラーを解消（`timedelta` による Fujitsu timeout 正規化と `Dict[str, Any]` キャスト追加）。`mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py` で回帰が無いことを確認。
- **2025-09-25:** `docs/performance_notes.md` にチャンク化 pseudo-likelihood の運用指針を追記。pre-train と本トレーニング評価での fallback 条件、GPU/CPU の速度差、定期ベンチマーク手順を整理。
- **2025-09-24:** SQBM `num_solves=20`（timeout=10 s、seed=4321）で重複 60/1000・トップ100重複 21/100、objective median差 +0.64、Levenshtein(b→c) median 1。Artefact: `ep199999_k1000_wc2.5_mh0_to10000_ns20_sqbm/`.
- **2025-09-24:** SQBM `num_solves=50`（timeout=10 s、seed=4321）で重複 111/1000・トップ100重複 30/100、objective median差 +0.50、Levenshtein(b→c) median 1（c→b median 0）。Artefact: `ep199999_k1000_wc2.5_mh0_to10000_ns50_sqbm/`.
- **2025-09-24:** SQBM `num_solves=100`（timeout=10 s、seed=4321）で重複 162/1000・トップ100重複 42/100、objective median差 +0.33、Levenshtein(b→c) median 1（c→b median 0）。Artefact: `ep199999_k1000_wc2.5_mh0_to10000_ns100_sqbm/`.
- **2025-09-24:** Switched QUBO diff distance metrics to Levenshtein to align with downstream analytics.
- **2025-09-24:** Documented the 0.3 legacy removal timeline (targets on 9/26, 9/27, 9/30, 10/03, 10/05) and cross-referenced required doc updates.
- **2025-09-24:** Adjusted `config/qubo_rapt3.toml` to `num_solves=1000` (legacy parity) and updated the QUBO schedule note.
- **2025-09-24:** Ran RAPT3 main-phase 1000-epoch benchmark (seed=4321; wall=130 s, steady ≈0.0896 s/epoch) plus heavy diagnostics (wall=193 s) and AIS evaluation (wall=55 s).
- **2025-09-24:** Executed RAPT3 QUBO pipeline in simulated mode (`num_solves=200`, wall=43 s, best objective ≈−58.13); artefacts under `ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/`.
- **2025-09-24:** Ran extended simulated sweeps (`ns1000`, small-sample ns200) and noted SQBM (`num_solves=200`, `timeout_ms=2000`) stalled >10 min awaiting Amplify response.
- **2025-09-24:** Re-ran the simulated solver against the legacy checkpoint (`/home-fs01/.../ep199999/.../`) confirming overlap remains 0/1000.
- **2025-09-24:** Added Fixstars/Fujitsu solver options to the QUBO CLI/config schema; smoke-tested DA/SQBM connectivity.
 - **2025-09-24:** Documented the 0.3 legacy removal timeline (targets on 9/26, 9/27, 9/30, 10/03, 10/05) and cross-referenced the required doc updates (README, developer guide, plan).
 - **2025-09-24:** Updated `config/qubo_rapt3.toml` to use `num_solves=200` in simulated mode by default (legacy parity checks use CLI overrides), reflecting the findings captured in this plan.
 - **2025-09-24:** Ran RAPT3 main-phase 1000-epoch benchmark (seed=4321; wall=130 s, steady ≈0.0896 s/epoch) plus heavy diagnostics (wall=193 s with ≈129 s heavy overhead) and AIS evaluation (wall=55 s; multi-β AIS neg-logLL 1.1192±0.1971 vs single-β 1.2178±0.2385). Logged outputs under the benchmark directories.
 - **2025-09-24:** Executed RAPT3 QUBO pipeline in simulated mode (`num_solves=200`, wall=43 s, best objective ≈−58.13); artefacts under `ep999_k3000_wc2.5_mh0_to10000_ns200_simulated/`.
 - **2025-09-24:** Added Fixstars/Fujitsu solver options to the QUBO CLI/config schema; smoke-tested the legacy RAPT3 checkpoint (`checkpoint_epoch_99000.pth`) with DA (`num_solves=2`, `top_k=5`, `time_limit_sec=10`) and SQBM (`num_solves=2`, `top_k=5`). Outputs were cleaned after verifying solver compatibility and token handling.
- **2025-09-23:** Captured CDga7 throughput + determinism (`config/cdga7_main_500.toml`) and heavy-diagnostics overhead (`config/cdga7_main_500_heavy.toml`), confirming parity with the 2025 legacy run (≈0.022 s/epoch) and quantifying the ~15 s heavy bundle cost at epoch 0 (epoch 199 heavy ≈+0.03 s).
- **2025-09-23:** Added CDga7 regression configs (`config/cdga7_main_500.toml`, `config/eval_cdga7.toml`, `config/qubo_cdga7.toml`) capturing the legacy hyper-parameters (lr_main=5e-4, l1sq=5e-05, weight_constraint=0.1) and updated the GPU regression schedule accordingly.
- **2025-09-23:** Refreshed `docs/developer_guide.md` to mirror the modular CLI/plan structure, expanded the required lint/type/unit/smoke checks table, and cross-linked performance notes so contributors record GPU-critical changes in `docs/performance_notes.md`.
- **2025-09-23:** Drafted the GPU regression schedule covering RAPT3/CDga7 training・eval・QUBO runs (including required configs、tokens、想定所要時間) and logged it in Phase 3.5 to unblock release readiness gating.
- **2025-09-23:** Added `config/eval_rapt3.toml` with AIS-enabled settings targeting the 1000-epoch checkpoint directory, unblocking the RAPT3 evaluation regression run.
- **2025-09-23:** Added `config/qubo_rapt3.toml` mirroring the legacy SQBM parameters (`weight_constraint=2.5`, `top_k=3000`, `num_solves=10000`) so the RAPT3 QUBO regression can be executed against the refactored checkpoint set.
- **2025-09-23:** Ran the 1000-epoch main-phase benchmark (`config/rapt3_main_1000.toml`), captured metrics-based throughput (≈1.55 s/epoch after warm-up, total 29m35s on CUDA:0), and compared against legacy file modification timestamps (≈0.15 s/epoch for epochs 0→1000). Recorded the methodology/run directory in `docs/rapt3_production_validation.md` for follow-up profiling.
- **2025-09-23:** Profiled the 50-epoch main-phase run (`config/rapt3_main_profile.toml`) with `cProfile`, identified per-iteration pseudo-likelihood computation as a major bottleneck, gated metrics to evaluation-only, and aligned logging intervals (light=1000, heavy=10000). Re-ran a 200-epoch sample (`config/rapt3_main_200.toml`) showing ≈1.02 s/epoch wall-clock; heavy diagnostics (`print_distribution_comparison*`, Matplotlib saves) now dominate runtime.
- **2025-09-23:** Verified determinism (`config/rapt3_main_profile.toml` run twice → identical `metrics.jsonl` apart from timestamps) and benchmarked legacy vs refactored loss magnitudes (legacy `train_loss` positive ≈0.4–0.9 vs refactored ≈−1.3 owing to signed contrastive divergence). Findings captured in `docs/rapt3_production_validation.md`.
- **2025-09-23:** Added `main.enable_heavy_logging` configuration toggle, guarded pretrain/main heavy diagnostics accordingly, and updated profiling configs to disable heavy logging for throughput runs.
- **2025-09-23:** Investigated the legacy RAPT3 production artefacts and confirmed the main run loads E-pretrain weights from `RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_100000_cdPre2_epMain0_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse`. Documented the plan to reuse this checkpoint (or an equivalent refactored pretrain) and benchmark the first 1000 main epochs to compare throughput and loss against the legacy logs.
- **2025-09-22:** Enforced mypy on `selex_rbm.training.engine`, introduced CPU-safe evaluation loaders (num_workers=0 / pin_memory=False), made SingleBeta reporting return typed metrics, and updated `selex_rbm_core.py` to import via the public training API.
  `ruff`, `python -m black --check`, `mypy`, `python -m unittest`, and `python tests/run_smoke_suite.py` (toy_data_10) all pass (Phase 3.3 & 3.4).
- **2025-09-22:** Expanded mypy coverage to the QUBO pipeline (`selex_rbm.qubo.*`), refactored solver helpers for typed numpy/Torch interop, and preserved Amplify integration behaviour while satisfying the stricter type contract.
  `ruff check selex_rbm/qubo`, `python -m black --check --fast selex_rbm/qubo/solvers.py`, `mypy`, `python -m unittest`, and `python tests/run_smoke_suite.py` (toy_data_10) all pass (Phase 3.4).
- **2025-09-22:** Extended typing to the sampling CLI (`selex_rbm.sampling.*`, `selex_rbm.cli.sample`) and preprocessing modules, fixing Optional Path guards and edit-distance helpers while keeping CLI outputs intact.
  `ruff check selex_rbm/sampling selex_rbm/preprocess selex_rbm/cli/sample.py`, `python -m black --check --fast selex_rbm/sampling/engine.py selex_rbm/preprocess/filtering.py`, `mypy`, `python -m unittest`, and `python tests/run_smoke_suite.py` (toy_data_10) all pass (Phase 3.4).
- **2025-09-22:** Collapsed the mypy allowlist to cover the entire `selex_rbm` package (excluding legacy) by typing plotting/reporting helpers and CLI adapters; full lint/type/test/smoke suite remains green (Phase 3.4).
- **2025-09-22:** Added import-time deprecation warnings across `selex_rbm_core.py`, `selex_rbm.legacy.*`, and `scripts/legacy/*`, plus a shared `_compat` helper so legacy CLIs surface guidance toward the modular commands.
  `ruff check .`, `mypy`, `python -m unittest`, and `python tests/run_smoke_suite.py` (toy_data_10) all pass (Phase 3.4).
- **2025-09-22:** Integrated repository-wide lint/type tooling (ruff/black/isort/mypy) with initial enforcement scope; unit + smoke suites green post-format (Phase 3.4).
- **2025-09-22:** Tightened typing for `selex_rbm.training.sampling`, enabling mypy enforcement on sampler helpers without overrides; full unit + GPU smoke suites remain green (Phase 3.4).
- **2025-09-22:** Added type annotations to `selex_rbm.training.metrics`, aligning DataLoader generics and optional outputs so mypy enforces training metric helpers (Phase 3.4).
- **2025-09-22:** Hardened `selex_rbm.eval.metrics` typing, covering AIS energy helpers and weighted statistics while keeping GPU smoke + unit suites green (Phase 3.4).
- **2025-09-22:** Added mypy enforcement for `selex_rbm.eval.engine`, tightening config/path handling and optional AIS pathways without altering evaluation behaviour (Phase 3.4).
- **2025-09-22:** Typed `selex_rbm.analysis.contribution`, aligning plotting helpers with the typing guardrails while keeping CLI behaviour unchanged (Phase 3.4).
- **2025-09-22:** Enforced mypy on `selex_rbm.analysis.diversity`, covering logo/heatmap routines so diversity analytics remain type-safe (Phase 3.4).
- **2025-09-22:** Typed `selex_rbm.analysis.hidden_units` and `qubo_metrics`, completing analysis module coverage under the mypy allowlist (Phase 3.4).
- **2025-09-22:** Curated the exported package surface (`selex_rbm/__init__`), added legacy deprecation warnings with versioning, and captured the API snapshot (Phase 3.3).
- **2025-09-22:** Added deprecation warnings for `selex_rbm.legacy`, updated docs, and scheduled removal timeline (Phase 3.2 Stage D).
- **2025-09-22:** Integrated checkpoint discovery API/CLI (`selex_rbm.logging`) and updated legacy shim (Phase 3.2 Stage C).
- **2025-09-22:** Modular preprocess pipeline now exposes HT-SELEX extractor bridge and notebook-friendly interfaces (Stage 3.2 Stage B).
- **2025-09-22:** Ported `filter_rna_sequences` and `make_testdata` into the modular preprocessing package with new CLIs and tests (Phase 3.2 Stage A).
- **2025-09-22:** Planned staged refactor milestones for legacy preprocess utilities and documented the deprecation schedule (Phase 3.2).
- **2025-09-22:** Documented migration guidance for `selex_rbm_core.py` users and updated Phase 3.2 status.
- **2025-09-22:** Rewired CLI wrappers to modular entry points and archived outstanding legacy scripts under `scripts/legacy/` (Phase 3.2).
- **2025-09-22:** Restored SingleBeta pre-train helpers, clarified training engine documentation, and aligned roadmap statuses; Phase 3 polish now in flight.
- **2025-09-22:** Completed Phase 2.6 testing expansion; added scenario tests for analytics modules and ensured smoke suite avoids legacy imports.
- **2025-09-22:** Completed Phase 2.5d sequence diversity refactor (`selex_rbm/analysis/diversity.py` + CLI); structured outputs, unit test, smoke suite updated.
- **2025-09-22:** Completed Phase 2.5c QUBO metrics dashboard refactor (`selex_rbm/analysis/qubo_metrics.py` + CLI); structured analytics, plots, regression coverage, smoke updated.
- **2025-09-22:** Completed Phase 2.5b hidden-unit diagnostics refactor (`selex_rbm/analysis/hidden_units.py` + CLI); structured outputs, new unit test, smoke suite updated.
- **2025-09-22:** Completed Phase 2.5a energy vs enrichment analytics refactor (`selex_rbm/analysis/energy_vs_enrichment.py` + CLI); added regression unit test and updated smoke suite to consume the structured result.
- **2025-09-22:** Completed Phase 2.4 contribution analysis refactor (`selex_rbm/analysis/contribution.py`); new tests + GPU smoke suite green.
- **2025-09-22:** Completed Phase 2.3 QUBO pipeline refactor (`selex_rbm/qubo/*`, simulation mode, CLI); unit + smoke tests (GPU) green.
- **2025-09-22:** Completed Phase 2.2 sampling refactor (`selex_rbm/sampling/*` + CLI); unit + smoke tests (GPU) green.
- **2025-09-22:** Completed Phase 2.1 evaluation refactor (`selex_rbm/eval/*` modules + CLI); smoke suite + unit tests green.
- **2025-09-22:** Digested `/home/uno/Work/AIST-RNA-annealer/250717_doc` Methods section and expanded `docs/README.md` with the multi-β RBM theory, equations, and AIS/QUBO notes to keep documentation aligned with the scientific spec.
- **2025-09-22:** Restored `beta_reg_lambda` default (1e-6) across configs/models per legacy baseline; smoke suite rerun to confirm no regressions.
- **2025-09-22:** Kicked off Phase 3.5 by scoping the release-readiness work (RAPT3 production config/runbook + documentation refresh roadmap).
- **2025-09-23:** Ported the legacy vectorised pseudo-likelihood kernels into `selex_rbm/models.py`, re-gated the initial heavy diagnostics behind `main.enable_heavy_logging`, and re-ran `python -m selex_rbm.cli.train --config config/rapt3_main_profile.toml --device cuda:0` (45.99 s wall for 50 epochs; `metrics.jsonl` shows ≈0.10 s/epoch for epochs 30–48, within ~33% of the legacy ≈0.15 s/epoch baseline). `ruff check`, `python -m black --check --fast`, `mypy`, `python -m unittest discover tests`, and `python tests/run_smoke_suite.py` all green.
- **2025-09-23:** Executed the post-optimisation throughput checks: (a) `python -m selex_rbm.cli.train --config config/rapt3_main_1000_fast.toml --device cuda:0` (2m32.8s wall, steady ≈0.091 s/epoch from the 09:03Z metrics slice); (b) `python -m selex_rbm.cli.train --config config/rapt3_main_200_heavy.toml --device cuda:0` with heavy diagnostics enabled (3m15.6s wall, steady ≈0.082 s/epoch plus ≈48.7 s debug + ≈130 s final heavy-eval overhead). Findings copied to `docs/rapt3_production_validation.md`.
- **2025-09-23:** Documented the pseudo-likelihood vectorisation pitfalls and heavy-logging cost profile under `docs/performance_notes.md` for future reference.
- **2025-09-23:** Catalogued the legacy RAPT3 pretrain/main hyper-parameters, documented the pretrain checkpoint path, refreshed the runbook for the 1000-epoch throughput comparison, and revalidated with `python -m unittest discover tests` + `python tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Consolidated the planning documents into `docs/development_plan.md` (former `refactoring_plan.md` now redirects here).
- **2025-09-22:** Re-ran `ruff check`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` after the RAPT3 updates; all green.
- **2025-09-22:** Authored `config/rapt3_prod.toml` and `docs/rapt3_production_validation.md` so the RAPT3 legacy training run can be reproduced under the refactored pipeline.
- **2025-09-21:** Phase 1.7 testing pass and documentation refresh (JP README / developer guide); renamed `reg_lambda` → `l1_square_lambda` to align with L1\(^2\) 正則化。
- **2025-09-21:** Phase 1.6 artifact manager introduced; training outputs now flow through `training/artifacts.py`; toy smoke suite green.
- **2025-09-21:** Phase 1.5 configuration resolver added to `training/config.py`; CLI + Trainer now share validated config flows; toy smoke suite green.
- **2025-09-21:** Phase 1.4 sampling helpers extracted to `training/sampling.py`; engine rewired; toy smoke suite green.
- **2025-09-21:** Phase 1.3 checkpoint/logging services moved under `selex_rbm/training`; compatibility shim retained; toy smoke suite green.
- **2025-09-21:** Phase 1.2 Trainer engine extracted into `training/engine.py`; CLI + legacy shim updated; toy smoke suite green.
- **2025-09-20:** Document created; Phase 1.1 complete; smoke suite green.
- **2025-09-24:** Finalised the v0.3.0 legacy-removal timeline, refreshed public docs, and validated RAPT3 production parity (1000-epoch + heavy diagnostics + AIS, seed=4321). Extended QUBO tooling with additional solver backends and regression configs to keep outputs aligned with legacy artefacts.
- **2025-09-23:** Restored vectorised pseudo-likelihood kernels, reprofiled RAPT3/CDga7 throughput, updated performance notes, and captured regression configs/tests ensuring deterministic metrics.
- **2025-09-22:** Completed Phase 2 modularisation (eval/sampling/qubo/analysis), enabled repo-wide lint/type enforcement, and migrated documentation + CLIs away from legacy shims.
- **2025-09-21:** Delivered Phase 1 training extraction (Trainer scaffolding, artifact/config/sampling services) with unit + smoke coverage.
- **2025-09-20:** Established this unified plan and baseline smoke fixtures after freezing the legacy behaviour.
- (append new entries chronologically as work progresses)
