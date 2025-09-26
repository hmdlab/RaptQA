# Development & Refactoring Plan

> 2025-09-22: このドキュメントは旧 `refactoring_plan.md` と `development_plan.md` を統合したものです。進捗や計画は本ファイルに集約してください。

This document tracks long-lived refactoring and release goals for `selex_rbm`. Update it whenever objectives change so future sessions resume with full context.

---
## Vision
Deliver a modular, well-tested `selex_rbm` package where training, evaluation, sampling, QUBO design, and analytics share common infrastructure instead of relying on the monolithic `selex_rbm_core.py`. Preserve legacy behaviour (CLIs, outputs, configs) until consumers migrate or compatibility shims are no longer required.

## Phase Status (2025-09-25)
| Phase | Goal | Status | Next Gate |
|-------|------|--------|-----------|
| **0. Baseline & Fixtures** | Freeze legacy behaviour and record reference smoke jobs. | ✅ Done (2025-09-21) | No additional work planned. |
| **1. Training Core Extraction** | Modular trainer, config, checkpoint plumbing. | ✅ Done (2025-09-22) | Maintain regressions coverage. |
| **2. Workflow Modules** | Eval / Sampling / QUBO / Analysis on shared utilities. | ✅ Done (2025-09-22) | Keep CLIs aligned with new APIs. |
| **3. Cleanup, Hardening & Docs** | Remove obsolete code, tighten tests, sync docs. | 🟡 In progress | Docs refresh + legacy surface audit, see below. |
| **4. Performance & Behaviour Parity** | Match legacy throughput / outputs on GPU + CPU. | 🟡 In progress | Verify first GPU smoke CI run using `.github/workflows/gpu-smoke.yml`. |
| **5. Release Preparation** | Final onboarding docs, release checklist, packaging. | 🟡 In progress | Packaging smoke validated; finalize tagging + stakeholder sign-off. |

## Current Focus (2025-09-26)
1. Finalise documentation refresh (docs/README.md, developer guide, plan) so onboarding and legacy migration guidance are consistent with refactored CLIs. _Acceptance_: redundant sections removed, cross-links verified, and progress logged. _Status_: docs/README.md re-synced with plan/developer guide on 2025-09-25; monitor developer guide drift as CLI evolves.
2. Close out Phase 4 GPU memory parity by implementing and validating persistent buffer shard handling for recycled caches. _Acceptance_: reproducible training runs show ≤10% VRAM delta vs legacy and tests cover recycling toggles once GPU CI is available. _Status (2025-09-26)_: implementation + unit tests merged; the short GPU smoke (`config/tests/rapt3_gpu_ci.toml`, `python scripts/probe_memory.py --config config/tests/rapt3_gpu_ci.toml --device cuda:0 --json-out docs/memory_probes/2025-09-26_recycle_on_probe.json`) recorded `max_reserved about 1.8 GiB` and `wall about 210 s`. `.github/workflows/gpu-smoke.yml` now schedules Tue/Fri probes and uploads artefacts; awaiting the first hosted runner execution.
3. Stage Phase 5 release preparation: define release checklist scope, capture outstanding validation (integration test for `main.recycle_gpu_sampling_caches`) and document owners / dependencies.
   _Acceptance_: reproducible packaging/build workflow documented, smoke evidence captured, and release checklist reflects owners + artefact locations.
   _Status (2025-09-26)_: `.venv_release` を再構築し、Torch 2.4.0 (CPU) を固定した上で `dist/selex_rbm-0.3.0-*.whl` をインストール。`PYTHONPATH= pytest -q`（38 件成功, 2 件 skip, 26.71 s）と `PYTHONPATH= python tests/run_smoke_suite.py`（toy_data_10, seed=4321）を通過し、ログ/ハッシュを `artifacts/release/0.3.0/` に更新済み。進捗ログ（2025-09-26）にも記録し、`dist/` のローカルコピーをタグ付けまで保持する方針を明示。GPU CI 用のスモークスクリプト（`scripts/run_gpu_ci_smoke.py`）は準備済みで、実行環境側のスケジューリングと artefact 自動アップロード整備が残タスク。利害関係者サインオフ・タグ付け準備も継続。

## Remaining Work Breakdown
### Phase 3 – Cleanup, Hardening & Documentation
- [x] Merge docs/README.md restructure once cross-checked with development plan and developer guide. (2025-09-25)
- [x] Complete legacy surface audit: confirm remaining `selex_rbm.legacy` shims emit deprecation guidance and identify removal date in docs. (2025-09-25)
- [x] Refresh public docs after each major CLI change (ensure release notes draft stays current). (2025-09-25)
  - _Status (2025-09-25)_: README/Developer Guide now document `main.recycle_gpu_sampling_caches`; release notes link back to the guidance.

### Phase 4 – Performance & Behaviour Parity
- [x] Implement persistent buffer shard recycling (successor to "Phase 4 follow-up" backlog). Document configuration toggles and default behaviour.
 - [x] Add integration test (GPU-enabled) that executes trainer with `main.recycle_gpu_sampling_caches=true` once GPU CI resources are available; add deterministic seed documentation.
 - [x] Monitor heavy logging cost: capture updated benchmarks post-buffer work and publish in `docs/performance_notes.md`.
  - _Status (2025-09-25)_: 200-epoch heavy run (`python -m selex_rbm.cli.train --config config/reference/rapt3_main_200_heavy.toml --device cuda:0`) took 5m04s wall-clock; heavy diagnostics held the loop for ≈75 s per bundle (≈130 s including cache prep) and docs/performance_notes.md now reflects the updated numbers.
  - _Status (2025-09-25)_: `BufferShardManager` landed with opt-in `main.recycle_buffer_shards`, CPU fallback (`torch.cuda.mem_get_info` + OOM) is wired through `SamplingResources.fallback_reason`, docs refreshed. Unit tests cover shard reuse + forced fallback. **New:** `tests/test_training_gpu_shards.py` now runs a CUDA smoke of `Trainer` with both recycling flags enabled; manual execution on V100 (CUDA 12.9) confirmed. Benchmarks (RAPT3 main/heavy VRAM deltas) captured; enforcement via `.github/workflows/gpu-smoke.yml` begins once the hosted runner is online.
- [x] Evaluate switching SimulatedSolver default device to GPU-first auto mode. _Gate_: obtain ops sign-off for shared GPU nodes and confirm GPU-enabled smoke (`python tests/run_smoke_suite.py`) + targeted unit coverage once CUDA CI is available. Implementation steps: (a) change `SolverConfig.simulation_device` default to `"auto"`, (b) add auto → `cuda:0` / CPU fallback logic, (c) extend `tests/test_qubo_solver_backends.py`, (d) document observed resolver outputs in release notes.
  - _Status (2025-09-25)_: Default switched to auto with defensive CUDA discovery, unit tests cover GPU detection, fallback, and explicit CPU overrides. Docs/release draft updated; scheduled GPU smoke workflow will verify the path when the runner is provisioned.
- [x] Stream Levenshtein nearest-neighbour annotation to avoid dense distance matrices and document tunables. (2025-09-25)
  - _Status (2025-09-25)_: `annotate_nearest_neighbours` now chunks RapidFuzz `cdist` calls (`SELEX_RBM_QUBO_CDIST_CHUNK`, default 2048) and keeps only top candidates in a heap. Synthetic 3k×5k run now increases RSS by <1 MiB (previously ≈+58 MiB with the dense matrix); production config `config/reference/qubo_rapt3.toml` pins the simulated solver to CPU to prevent GPU thrash.
- [x] Capture modern vs legacy QUBO parity evidence.
  - _Status (2025-09-26)_: Diff summaries generated for the 1000-epoch simulator run (`ep999_k3000_wc2.5_mh0_to10000_ns1000_simulated`) and the 200k-epoch SQBM sweeps (`ep199999_k1000_wc2.5_mh0_to10000_ns{10,100}_sqbm`). Median objective deltas stay within ±0.72 (SQBM) and simulated runs retain consistent objective ordering despite solver-sample differences. Top-k intersections and Hamming statistics logged under each run directory.
- [x] Provide GPU CI smoke runner for cache recycling parity (2025-09-26).
  - _Status (2025-09-26)_: `scripts/run_gpu_ci_smoke.py` wraps `scripts/probe_memory.run_probe` with threshold checks (reserved ≤2 GiB, wall ≤300 s) and stores JSON artefacts under `artifacts/gpu_smoke/<timestamp>/`. Unit tests mock CUDA availability to cover skip/fail/pass paths; `.github/workflows/gpu-smoke.yml` now runs the probe on schedule once the GPU runner is available.

### Phase 5 – Release Preparation
- [x] Draft v0.3.0 release checklist (artifacts, configs, documentation sign-off, regression evidence).
  - _Status (2025-09-25)_: Detailed checklist with owners/status/evidence added to `docs/release_notes_draft.md` (Release Checklist section); packaging, sign-off, and tagging tasks now tracked there.
- [x] Prepare migration guide appendix summarising legacy → modular CLI mapping.
  - _Status (2025-09-25)_: `docs/README.md` に付録セクション (Section 12) を追加し、legacy CLI → modular CLI/スクリプト対応表を掲載。README/Release Draft から参照可能。
- [x] Plan smoke + regression suite cadence for post-release maintenance.
  - _Status (2025-09-25)_: Post-release maintenance cadence defined; owners listed below with commands and artefact locations. Scheduled GPU smoke workflow is committed; continue manual runs until the hosted runner begins producing CI artefacts.
  - Cadence overview:
    | Trigger | Scope & Commands | Owner | Artefacts / Notes |
    |---------|------------------|-------|-------------------|
    | Every PR / merge to `main` | `ruff check .` → `python -m black --check --fast .` → `mypy` → `PYTHONPATH=. pytest -q` | Author + Reviewer | Mandatory gate; CI mirrors the sequence once GPU runners are provisioned.
    | Nightly (UTC 02:00) on CPU runner | `PYTHONPATH=. pytest -q`; `PYTHONPATH=. python tests/run_smoke_suite.py` | QA automation | Upload JUnit + smoke summaries to `artifacts/nightly/YYYYMMDD/`. Seeds recorded in log headers.
    | Tuesdays & Fridays on dedicated GPU node | GitHub Actions `gpu-smoke` workflow (`.github/workflows/gpu-smoke.yml`, 06:00 UTC) running `python -m scripts.ci.run_gpu_smoke`; manual fallback: `CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests/run_smoke_suite.py` + `python -m selex_rbm.cli.qubo --config config/reference/qubo_toy.toml --solver.simulation_device auto` | Training/Ops rotation | Capture VRAM/throughput via GPU smoke artefacts (≤2 GiB / ≤300 s thresholds). Upload JSON to `artifacts/gpu_smoke/` and block release if deltas >10% vs baseline.
    | 1st business day of each month | `python -m selex_rbm.cli.train --config config/reference/rapt3_main_200_heavy.toml --device cuda:0`; `python tests/run_smoke_suite.py`; `python -m selex_rbm.cli.eval --config config/reference/eval_rapt3.toml` | Performance WG | Append metrics to `docs/rapt3_production_validation.md` + `artifacts/monthly/YYYYMM`. Re-run RapidFuzz post-processing checks.
    | Pre-release (within 24 h of tag) | Full suite above + packaging smoke (`python -m build`, `pip install dist/*.whl`) | Release lead | Results linked in `docs/release_notes_draft.md` Release Checklist.
- [x] Rehearse packaging smoke in clean `.venv_release` (2025-09-26).
  - _Status (2025-09-26)_: Recreated virtualenv, installed Torch 2.4.0 (CPU wheel) before `pip install dist/selex_rbm-0.3.0-py3-none-any.whl`, pruned unintended CUDA wheels, and captured `PYTHONPATH= pytest -q` / `PYTHONPATH= python tests/run_smoke_suite.py` output under `artifacts/release/0.3.0/`. `sha256.txt` regenerated for `dist/` artefacts; repo retains `dist/` copy for convenience ahead of tagging.
- [x] Publish commented config catalog and reorganise templates/tests.
  - _Status (2025-09-26)_: `config/reference/` now hosts production/eval/QUBO templates with per-option comments (legacy artefact links, tuning guidance); `config/templates/default_config.toml` enumerates every knob; test fixtures moved to `config/tests/`. Docs/README & developer guide updated; release checklist references the new structure.
- [x] Finalise release notes & changelog for v0.3.0.
  - _Status (2025-09-26)_: `docs/release_notes_draft.md` now captures upgrade steps, known issues, and pre-tag action items; `CHANGELOG.md` added with the 0.3.0 entry mirrored from the release notes.
- [x] Prepare stakeholder sign-off tracking template.
  - _Status (2025-09-26)_: `docs/release_signoff.md` introduced with role-based approval table, Go/No-Go criteria, and post-tag actions; release notes checklist now links to the template.
- [x] Document tagging & artefact publication workflow.
  - _Status (2025-09-26)_: `docs/release_tagging.md` describes pre-tag validations, tagging commands, release publishing, rollback, and post-release steps; release checklist references the runbook.
- [x] Finalise release notes & changelog for v0.3.0.
  - _Status (2025-09-26)_: `docs/release_notes_draft.md` now captures upgrade steps, known issues, and pre-tag action items; `CHANGELOG.md` added with the 0.3.0 entry mirrored from the release notes.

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

## Recently Completed
- **2025-09-25:** Completed legacy surface audit; warning messaging updated with v0.3.0 (2025-10-05) removal date guidance.
- **2025-09-25:** Synced `docs/README.md` with development/developer guides, cleaned numbering, and reinforced cross-links.
- **2025-09-25:** Reorganised this development plan for clarity (phase summary, active objectives, concise backlog).
- **2025-09-24:** Added GPU sampling cache recycling with lazy reuse, updated performance notes, and confirmed repo sync.
- **2025-09-23:** Restored vectorised pseudo-likelihood kernels, profiled RAPT3/CDga7 throughput (0.091 s/epoch steady), and updated RAPT3 validation notes.

## Risks & Follow-ups
- GPU integration test coverage for cache recycling remains outstanding; prioritise verification once `.github/workflows/gpu-smoke.yml` produces artefacts from the hosted GPU runner.
- Ensure release documentation highlights that `main.recycle_gpu_sampling_caches` defaults to `false` to avoid surprise memory usage changes.

## Progress Log
| Date | Work | Validation / Notes |
|------|------|--------------------|
| 2025-09-26 | Created `docs/release_signoff.md`, linked it from release notes, and documented sign-off expectations in the plan. | Docs only; validation deferred to benchmarking after first sign-off. |
| 2025-09-26 | Authored `docs/release_tagging.md` (tag/publish runbook) and wired it into the release checklist. | Docs only; rely on future tagging dry-run for command validation. |
| 2025-09-26 | Finalised v0.3.0 release notes, introduced CHANGELOG.md 0.3.0 entry, and flipped release checklist status to completed. | Docs only; cross-checked links + artefact references. |
| 2025-09-26 | `.github/workflows/gpu-smoke.yml` を追加し、CI ガイド (docs/ci_gpu_smoke.md)、developer guide、release draft、development plan を GPU 自動化に合わせて更新。 | `PYTHONPATH=. pytest -q` (46 passed; expected seaborn cluster warnings) |
| 2025-09-26 | `selex-rbm-gpu-smoke` console script公開に合わせ、README / Developer Guide / Release Draft を更新（エイリアスと fallback コマンド、Artefact 保存先を明記）。 | `PYTHONPATH=. pytest -q` (43 passed) |
| 2025-09-26 | CI 用ラッパー `python -m scripts.ci.run_gpu_smoke` を追加し、環境変数ベースの引数組み立てとテストを整備。 | `PYTHONPATH=. pytest -q`（`tests/test_ci_gpu_smoke_runner.py` 含む 43 passed） |
| 2025-09-26 | README に GPU スモーク (`scripts/run_gpu_ci_smoke.py`) の手順と閾値管理を追加し、artefact 保存先とスキップ方法を明文化。 | `PYTHONPATH=. pytest -q` (43 passed) |
| 2025-09-26 | Developer guide の GPU スモーク手順を `scripts/run_gpu_ci_smoke.py` ベースに更新し、artefact 収集ルールを整理。 | `PYTHONPATH=. pytest -q` (43 passed) |
| 2025-09-26 | GPU CI スモークスクリプトを追加し、CUDA 有無に応じたスキップや閾値判定（VRAM ≤2 GiB, wall ≤300 s）を実装。テストでモックしつつ artefact 書き込みを検証。 | `PYTHONPATH=. pytest -q`（新規 `tests/test_gpu_ci_smoke_script.py` 含む, 43 passed） |
| 2025-09-26 | Release notes の Migration Checklist を棚卸しし、CLI 置き換え・`selex_rbm_core` import 掃除・Config 参照更新・GPU recycle オプションの周知を完了。 | `rg "python scripts/legacy"`; `rg "import selex_rbm_core"`; `PYTHONPATH=. pytest -q` |
| 2025-09-26 | GPU スモーク CI 手順を `docs/ci_gpu_smoke.md` として整備し、developer guide / release notes から参照リンクを追加。 | `PYTHONPATH=. pytest -q`; 文書追加のみ |
| 2025-09-26 | Cache recycling GPU smoke を手動で実行し、`docs/memory_probes/2025-09-26_recycle_on*.json` に VRAM / wall 時間を保存。`docs/performance_notes.md` を更新し、閾値（reserved <=2 GiB, wall <=300 s）を検証。 | `python scripts/probe_memory.py --config config/tests/rapt3_gpu_ci.toml --device cuda:0 --json-out docs/memory_probes/2025-09-26_recycle_on_probe.json`; `python scripts/probe_memory.py --config config/reference/rapt3_main_200_heavy.toml --device cuda:0 --json-out docs/memory_probes/2025-09-26_recycle_on.json` |
| 2025-09-26 | `.venv_release` を再構築し、Torch 2.4.0 (CPU) でパッケージングスモークを実施。Wheel を再インストールし、CUDA 依存物を削除した上で artefact ログ/ハッシュを更新。 | `source .venv_release/bin/activate && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.0 --extra-index-url https://pypi.org/simple --force-reinstall --no-deps`; `pip install dist/selex_rbm-0.3.0-py3-none-any.whl`; `PYTHONPATH= pytest -q` (38 passed, 2 skipped); `PYTHONPATH= python tests/run_smoke_suite.py` (toy_data_10, seed=4321); `sha256sum dist/selex_rbm-0.3.0* > artifacts/release/0.3.0/sha256.txt`; `PYTHONPATH=. pytest -q` (40 passed). |
| 2025-09-26 | Expanded inline comments across template/reference configs (per-option guidance, legacy pointer clean-up). | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-26 | Refined README/developer guide/migration docs for beginner readiness; pruned release checklist & logged packaging workflow. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-26 | Documented packaging workflow (developer guide §3.3, release checklist references) covering version bump → build → checksum → install smoke. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-26 | Finalised legacy→modular migration guidance (README appendix, developer guide §3.2, release checklist). | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-26 | Reorganised config templates (reference/tests/templates), added full inline commentary, and updated docs/release checklist. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-26 | Reviewed legacy vs modern QUBO outputs (ns200/ns1000 simulator + SQBM ns10/ns100) and summarised diff metrics in plan. | Analysis only; results stored under corresponding `legacy_qubo_diff_summary.json` |
| 2025-09-25 | Documented post-release smoke/regression cadence (Phase 5 table + developer guide §3.1) and updated release checklist. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-25 | Planning post-release smoke/regression cadence: reviewing current automation coverage and stakeholder expectations. | Planning; no code changes yet. |
| 2025-09-25 | Switched SimulatedSolver default to GPU-first auto with defensive fallback; updated docs/release draft and unit tests. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-25 | Began SimulatedSolver auto-device default work: confirmed current behaviour, outlined implementation/test/doc updates. | Planning; no code changes yet. |
| 2025-09-25 | Added legacy→modular CLI migration appendix (docs/README.md §12) and synced release checklist notes. | `ruff check .`, `PYTHONPATH=. pytest -q`, `mypy` |
| 2025-09-25 | Authored detailed v0.3.0 release checklist with owners/status/evidence; synced plan status and docs. | `ruff check .`, `PYTHONPATH=. pytest -q`, `mypy` |
| 2025-09-25 | Re-measured heavy logging cost post-buffer shards; updated performance/release docs and adjusted sampling tests for persistent shard reuse. | `python -m selex_rbm.cli.train --config config/reference/rapt3_main_200_heavy.toml --device cuda:0`, `PYTHONPATH=. pytest -q`, `ruff check .`, `mypy` (wall-clock 5m04s from `time`). |
| 2025-09-25 | Added CUDA integration test (`tests/test_training_gpu_shards.py`) and re-ran RAPT3 profile/heavy probes with/without buffer shards; documented VRAM deltas (−64 MiB / −62 MiB) and updated release/performance notes. | `python -m unittest discover tests` (including CUDA test), `python tests/run_smoke_suite.py`, `python scripts/probe_memory.py --config config/reference/rapt3_main_profile.toml …`, `python scripts/probe_memory.py --config config/reference/rapt3_main_200_heavy.toml …` |
| 2025-09-25 | Implemented `BufferShardManager`, auto GPU→CPU fallback, and documented `main.recycle_buffer_shards`; added shard reuse + forced fallback tests. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py` |
| 2025-09-25 | Chunked RapidFuzz Levenshtein calls to cap memory, added unit coverage and env hook for chunk sizing. | `ruff check .`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`; synthetic 3k×5k scan now adds <1 MiB RSS (was ≈+58 MiB). |
| 2025-09-25 | Re-ran `python -m selex_rbm.cli.qubo --config config/reference/qubo_rapt3.toml`; solver stayed on CPU and peak RSS ≈774 MiB (baseline RSS ≈470 MiB, Δ≈304 MiB). Logged chunked behaviour and simulator device in summary. | `python - <<'PY'` (psutil sampler). |
| 2025-09-25 | Forced QUBO simulated solver to default to CPU, exposed `simulation_device` override, and logged the runtime device to avoid GPU thrash. | `ruff check .`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Documented `main.recycle_gpu_sampling_caches` in README/developer guide and linked release notes; marked Phase 3 doc refresh complete. | `ruff check .`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py` (Seaborn cluster distance warnings expected). |
| 2025-09-25 | Authored persistent buffer shard design note and drafted v0.3.0 release checklist. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Created release notes draft, expanded developer guidance, and documented Phase 3/4 status checkpoints. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Completed legacy surface audit; updated deprecation warnings to reference v0.3.0 (2025-10-05). | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Restored detailed post v0.3.0 backlog (multi-step tasks, timelines) to match pre-refresh plan. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Synced `docs/README.md` with development/developer guides; updated legacy timeline notes. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Restructured `docs/development_plan.md` (this edit) to reflect active roadmap and backlog. | Docs only; no code/tests affected. |
| 2025-09-24 | Implemented GPU sampling cache recycling & VRAM playbook. | `python -m unittest`, `tests/run_smoke_suite.py`, lint/type suite green. |
| 2025-09-23 | Restored vectorised pseudo-likelihood, reprofiled RAPT3/CDga7 jobs, updated performance docs. | `ruff check .`, `black --check --fast`, `mypy`, `python -m unittest`, `tests/run_smoke_suite.py`. |
| 2025-09-22 | Completed Phase 2 modularisation (eval/sampling/qubo/analysis) and repo-wide typing/linting. | Same validation stack as above, smoke suite on `toy_data_10`. |
| 2025-09-21 | Finalised Phase 1 trainer extraction; introduced config/artifact/sampling services. | Smoke + unit tests on `toy_data_10`. |
| 2025-09-20 | Established unified plan and froze legacy baseline fixtures. | `tests/run_smoke_suite.py` reference run stored. |

(追加の作業が発生した場合は、必ず本ログに日付と検証内容を追記してください。)
- **SimulatedSolver annealing mode (post v0.3.0 exploratory work):**
  1. Introduce optional `use_annealing` flag plus configurable `annealing_schedule` in solver config/CLI with defaults preserving fixed-temperature behaviour.
  2. Implement staged-temperature sampling in `SimulatedSolver.solve`, documenting scaling strategy and ensuring determinism hooks remain intact.
  3. Add regression tests covering annealing-on scheduling and device reporting, then update README/Developer Guide/release notes to describe the feature.
