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
| **3. Cleanup, Hardening & Docs** | Remove obsolete code, tighten tests, sync docs. | ✅ Done (2025-09-26) | Keep documentation in sync with future CLI changes. |
| **4. Performance & Behaviour Parity** | Match legacy throughput / outputs on GPU + CPU. | ✅ Done (2025-09-26) | Continue monitoring scheduled GPU smoke artefacts for regressions. |
| **5. Release Preparation** | Final onboarding docs, release checklist, packaging. | ✅ Done (2025-09-26) | Follow post-release runbook for telemetry & comms. |
| **6. Post-Release & v0.4.0 Kick-off** | Transition to modular services and scalability improvements. | 🟡 In progress | Track progress via v0.4.0 objectives. |

## Current Focus (2025-09-26)
1. **Trainer modularisation design (Week of 2025-09-29)** — Finalise the service boundary proposal and stub the `selex_rbm/training/services/` package (Objective A.1/A.2).
2. **Shared data utilities** — Draft the `data/shared.py` helper specification and enumerate required regression tests before refactoring evaluation/training (Objective B.1/B.2).
3. **Sampler scalability heuristics** — Define VRAM thresholds and observability requirements for automatic CPU fallback, recording assumptions in `docs/performance_notes.md` (Objective C).
4. **Post-release operations** — Execute the Week 1 checklist in `docs/post_release_runbook.md` (CI telemetry review, backlog grooming) and log outcomes here.

## Completed Phases
### Phase 3 – Cleanup, Hardening & Documentation
- [x] Merge docs/README.md restructure once cross-checked with development plan and developer guide. (2025-09-25)
- [x] Complete legacy surface audit: confirm remaining `selex_rbm.legacy` shims emit deprecation guidance and identify removal date in docs. (2025-09-25)
- [x] Refresh public docs after each major CLI change (ensure release notes draft stays current). (2025-09-25)
  - _Status (2025-09-25)_: README/Developer Guide now document `main.recycle_gpu_sampling_caches`; release notes link back to the guidance.

### Phase 4 – Performance & Behaviour Parity
- [x] Implement persistent buffer shard recycling (successor to "Phase 4 follow-up" backlog).
- [x] Evaluate switching SimulatedSolver default device to GPU-first auto mode.
- [x] Stream Levenshtein nearest-neighbour annotation to avoid dense distance matrices and document tunables.
- [x] Capture modern vs legacy QUBO parity evidence.
- [x] Provide GPU CI smoke runner for cache recycling parity.

### Phase 5 – Release Preparation
- [x] Draft v0.3.0 release checklist (artifacts, configs, documentation sign-off, regression evidence).
- [x] Prepare migration guide appendix summarising legacy → modular CLI mapping.
- [x] Plan smoke + regression suite cadence for post-release maintenance.
- [x] Rehearse packaging smoke in clean `.venv_release` (2025-09-26).
- [x] Publish commented config catalog and reorganise templates/tests.
- [x] Finalise release notes & changelog for v0.3.0.
- [x] Prepare stakeholder sign-off tracking template.
- [x] Document tagging & artefact publication workflow.

## v0.4.0 Objectives (Target: 2025-10-20 design freeze)

### Objective A – Training Pipeline Modularisation
- [ ] Produce an architectural RFC covering service boundaries and dependency graph.
- [ ] Introduce `selex_rbm/training/services/` skeleton modules and route the CLI through a feature-flagged orchestrator.
- [ ] Add unit coverage per service and an integration regression for the new orchestration path.
- [ ] Update developer guide §2 with service interaction notes and timeline for retiring direct `Trainer` mutations.

### Objective B – Data & Evaluation Integration Hardening
- [ ] Extract shared helpers for split handling and top-N selection into `selex_rbm/data/shared.py`.
- [ ] Add characterization tests guaranteeing legacy split determinism and evaluation parity.
- [ ] Update `docs/rapt3_production_validation.md` with the new workflow.

### Objective C – Sampler Scalability & Adaptive VRAM Fallback
- [ ] Define VRAM thresholds/telemetry schema for automatic CPU fallback in `prepare_sampling_resources`.
- [ ] Implement chunked `build_data_counts_map_gpu` fallback with low-memory regression tests.
- [ ] Extend `docs/performance_notes.md` with before/after metrics and operational guidance.

### Objective D – Single-Round SingleBeta Workflow
- [ ] Finalise requirements and config schema for a SingleBeta-only pipeline.
- [ ] Implement the SingleBeta training path and ensure evaluation/sampling/QUBO consumers accept generated artefacts.
- [ ] Add integration tests on `toy_data_10` and document usage in README / developer guide.

### Continuous – Post-Release Operations
- Follow `docs/post_release_runbook.md` (telemetry review, backlog grooming, communication) and log notable findings in the Progress Log.

## v0.3.0 Retrospective Archive
- Refer to `docs/archive/v0.3.0/` for the frozen development plan, release notes, sign-off template, and tagging runbook as of the v0.3.0 tag (2025-09-26).

## Recently Completed
- **2025-09-25:** Completed legacy surface audit; warning messaging updated with v0.3.0 (2025-10-05) removal date guidance.
- **2025-09-25:** Synced `docs/README.md` with development/developer guides, cleaned numbering, and reinforced cross-links.
- **2025-09-25:** Reorganised this development plan for clarity (phase summary, active objectives, concise backlog).
- **2025-09-24:** Added GPU sampling cache recycling with lazy reuse, updated performance notes, and confirmed repo sync.
- **2025-09-23:** Restored vectorised pseudo-likelihood kernels, profiled RAPT3/CDga7 throughput (0.091 s/epoch steady), and updated RAPT3 validation notes.

## Risks & Follow-ups
- Monitor `.github/workflows/gpu-smoke.yml` artefacts for ≥10% drift; trigger rollback if consecutive runs exceed thresholds.
- Modularisation increases surface area for regressions—block merges until Objective A unit tests cover new services.
- Sampler fallback heuristics may impact throughput; capture performance baselines before enabling automatic CPU/VRAM logic.

## Progress Log
| Date | Work | Validation / Notes |
|------|------|--------------------|
| 2025-09-26 | Tagged and published v0.3.0 (wheel rebuild, release upload, version bump to 0.4.0-dev). | `python -m build`; `.venv_release` smoke; `git tag v0.3.0`; `gh release create`; `git push origin v0.3.0`; `pyproject.toml` → 0.4.0-dev. |
| 2025-09-26 | GPU smoke probe (`python -m scripts.ci.run_gpu_smoke --allow-no-gpu`) を実行し、`artifacts/gpu_smoke/20250926T122952Z` に VRAM / wall 証跡を保存。 | GPU 20-epoch run on local CUDA: reserved=1816.0 MiB, wall=270.40 s (thresholds OK). |
| 2025-09-26 | Rebuilt dist/ artefacts, ran wheel smoke in `.venv_release`, and tagged `v0.3.0` (see GitHub release). | `python -m build`; `sha256sum dist/*`; `.venv_release`: install torch+cu124, install wheel, `PYTHONPATH=. pytest -q`, `PYTHONPATH=. python tests/run_smoke_suite.py`; `git tag -a v0.3.0`; `gh release create`. |
| 2025-09-26 | Reworked root README と `docs/README.md` を統合整理し、Markdown 一式を監査 (buffer shard plan 更新・work_notebook をアーカイブ)。 | Docs only; manualリンクチェック済み。 |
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
