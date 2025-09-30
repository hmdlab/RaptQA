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
| **4. Performance & Behaviour Parity** | Match legacy throughput / outputs on GPU + CPU. | ✅ Done (2025-09-26) | Monitor scheduled GPU smoke artefacts for regressions. |
| **5. Release Preparation** | Final onboarding docs, release checklist, packaging. | ✅ Done (2025-09-26) | Follow post-release runbook for telemetry & comms. |
| **6. Operational Stabilisation (v0.3.0 Post-Release)** | Ensure telemetry, docs, and artefacts remain healthy after the tag. | 🟡 In progress | Week‑1 telemetry review completed 2025-09-29; follow up on nightly artefact automation before 2025-10-02. |
| **7. v0.4.0 Execution** | Deliver modular training services, data/eval harmonisation, sampler scalability, SingleBeta flow. | ⚪ Planned | Design freeze once prerequisites complete. |

## Current Focus (2025-09-29)
1. **Training services RFC sign-off** — ✅ 2025-09-29 feedback recorded; decision log + API inventory captured, awaiting WG approvers' sign-off meeting (2025-10-02).
2. **Feature-flagUX & parity tooling** — Initial toy/RAPT3 baselines recorded via `scripts/performance/trainer_parity.py`; next step is to iterate as sampler parity improves and wire outputs into dashboards.
3. **Sampler fallback validation** — SamplerService now mirrors legacy CD/PCD; next run annealing/Gibbs comparisons on processed-count checkpoints, tune VRAM policy thresholds if required, and capture results in `docs/performance_notes.md`.
4. **Post-release telemetry cadence** — Maintain nightly CPU, Tue/Fri GPU, weekly SingleBeta, and monthly RAPT3 probes per runbook; log all findings in the Progress Log.

### Execution Plan (2025-09-29)

1. Close RFC sign-off actions (decision log, API inventory, open question statuses) and update reviewer notebooks.
2. Wire trainer-services CLI toggle & runtime overrides with regression coverage; refresh docs to surface the flag.
3. Build feature-flag parity tooling, capture toy baseline artefacts under `artifacts/parity/`, and script reproducible comparisons.
4. Implement SamplerService `step` with characterization tests covering GPU and CPU fallback paths.
5. Run targeted tests + parity comparisons, update `docs/performance_notes.md`, and append results to the Progress Log.

#### Session Plan (2025-09-29T14:15Z) — Trainer Parity Dashboard Integration

- Rebaseline toy / RAPT3 trainer parity artefacts now that `SamplerService.step` performs real CD updates.
- Extend `scripts/performance/trainer_parity.py` to emit dashboard-friendly aggregates (JSON summary + Markdown table) and enrich unit coverage.
- Surface refreshed parity metrics in `docs/performance_notes.md` and prepare a lightweight dashboard data file under `artifacts/parity/`.
- Capture test commands (`pytest` modules + parity script invocations) and record outcomes in the Progress Log.
- Known gap: service main loop still emits placeholder `loss_estimate`; dashboard deltas should remain large until the full trainer loop lands.

#### Session Plan (2025-09-29T20:30Z) — Trainer Services Loss Parity

- Replace the placeholder loss estimates in `MainLoopService` with real CD/PCD metrics sourced from the model and sampler outputs.
- Mirror legacy trainer logging by recording per-epoch train/test losses and recon metrics, wiring them through `DiagnosticsService` summaries.
- Regenerate toy + RAPT3 parity artefacts to validate |Δloss| ≲ 1e-3 and refresh `artifacts/parity/dashboard.*` along with performance notes.
- Add targeted unit/integration coverage to freeze the new loss computation behaviour and update docs/progress log accordingly.
- Known gap: service main loop still emits placeholder `loss_estimate`; dashboard deltas will remain large until the full trainer loop lands.

#### Session Plan (2025-09-30T01:00Z) — Trainer Core Extraction (Phase 1)

- Introduce a `TrainingRunIO` interface that abstracts `ArtifactManager`, `ExperimentLogger`, and telemetry sinks for reuse across legacy and services paths.
- Factor dataset + sampler preparation from `Trainer._run_legacy` into `training/services` primitives callable without the legacy bridge.
- Sketch the modular main-loop API (step runner + evaluation hooks) and land scaffolding without behaviour changes.
- Update documentation/progress log as milestones complete.
- Known gap: service main loop still emits placeholder `loss_estimate`; dashboard deltas will remain large until the full trainer loop lands.
- **Feasibility note (2025-09-29T21:40Z):** Implementing a native services training loop requires extracting `Trainer._run_legacy` (≈1800 LOC) into reusable components (dataset prep, pretrain, CD loop, artefact fan-out). This depends on exposing legacy artefact helpers (`ArtifactManager`, `ExperimentLogger`, Sampler logging) via interfaces so services can emit identical outputs without duplicating code. Preparation work scheduled for the next session.
- **Execution focus (2025-09-30T07:00Z):**
  - Extract pretrain and main-loop helpers into `training/services/loops/` so services own CD updates directly.
  - Feed DiagnosticsService from the live loop rather than summaries.
  - Add regression tests covering helper seams and update docs/performance artefacts if behaviour shifts.
  - (2025-09-29T22:30Z update) Sequence work by landing the main-loop helper first, then follow with pretrain extraction once diagnostics streaming is validated.

#### Session Plan (2025-09-30T13:00Z) — Loop Helper Implementation

- Move pretrain/main training phases from `Trainer._run_legacy` into dedicated helpers (`training/services/loops/pretrain.py`, `main_loop.py`).
- Ensure new helpers expose deterministic interfaces (inputs: config/context/artifacts; outputs: epoch summaries + checkpoints).
- Update services orchestrator/tests to consume helpers; keep loss parity evidence.
- Capture progress and testing commands in the Progress Log.
- **Execution focus for this block:**
  - Extract pretrain + main training loop into reusable helpers consumed by both legacy and services paths (no behaviour change).
  - Thread `DiagnosticsService` hooks so services can stream metrics without parsing legacy artefacts.
- Ensure parity artefacts stay byte-identical; rerun toy/RAPT3 comparisons.
- **2025-09-29T12:20Z update:** Extracted legacy main loop and pretrain flows into `training/services/loops/main_loop.py` and `training/services/loops/pretrain.py`; orchestrator + tests now consume the new seams.
- **2025-09-30T16:45Z update:** DiagnosticsService now streams JSONL telemetry and run metadata during service runs, `MainLoopService` delegates via `ensure_training_run_io`/`execute_training_run`, `SamplerService.step` performs CD/PCD updates, and the CLI exposes `--trainer-services` overrides. Verified via `PYTHONPATH=. pytest tests/training_services -q` and `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`. Next focus: feed these telemetry artefacts into the parity dashboard before flipping the default service path.
- **2025-09-30T18:20Z update:** `scripts/performance/trainer_parity.py` now auto-detects telemetry directories (`telemetry/summary.json`), folds DiagnosticsService metadata/VRAM telemetry into dashboard outputs, and refreshes unit coverage. Dashboard markdown gains train-size/GPU-sampling/VRAM columns. **2025-09-30T18:55Z follow-up:** Reran toy/RAPT3 parity comparisons to populate the enriched dashboard and synced performance notes with telemetry fields. **2025-09-30T23:10Z plan:** Sweep annealing parameters (temperatures, burn-in/steps) for toy & RAPT3 sampling comparisons to improve overlap without regressing VRAM usage; capture results ahead of the 2025-10-02 WG review. **2025-10-01T00:30Z plan:** Prototype tempered annealing (adaptive steps-per-temp, staged burn-in) on RAPT3, logging overlap vs count inflation, and draft recommendations for WG sign-off. **2025-10-01T03:00Z plan:** Evaluate dynamic step schedules (fewer steps at hotter temps, more at cooler) and prepare WG-ready summary (recommended default + trade-offs) with artefact pointers.

#### Session Plan (2025-09-30T21:00Z) — Test Consolidation & Suite Run

- Rebaseline the post-fix repository state by executing the full `pytest` suite (CPU mode) with telemetry capture.
- Address any timeouts by sharding large groups (e.g., `tests/training`, `tests/eval`) while keeping coverage equivalent to the canonical run.
- Record commands, runtimes, and outcomes in the Progress Log alongside any flakes or follow-up actions.
- Confirm no stray artefacts remain after the run and prepare a changelog note only if new fixes are required.

#### Session Plan (2025-10-01T05:30Z) — Matplotlib Deprecation Cleanup

- Replace deprecated `matplotlib.cm.get_cmap` usage in plotting utilities with the Matplotlib ≥3.7 colormap API while preserving existing behaviour.
- Add regression coverage to ensure plots still render with the expected palette (unit-level verification without heavy rendering).
- Run targeted plotting tests and linting to confirm compatibility.
- Document the change and test evidence in the Progress Log.


### Active Task (2025-09-28): SingleBeta Smoke Reliability & Hidden Factor Fallback
- **Goals:** Stabilise CI SingleBeta smoke by honouring configured output roots and ensure hidden-factor inference recovers E/G units from legacy checkpoints.
- **Scope:** `scripts/ci/run_single_beta_smoke.py`, `tests/integration/test_single_beta_smoke_script.py`, `selex_rbm/training/services/orchestrator.py`, new tests/fixtures as needed. No behavioural changes outside SingleBeta smoke tooling and orchestrator inference.
- **Acceptance Criteria:**
  - SingleBeta smoke script locates summaries when configs point to alternate output directories; regression test captures the fallback.
  - Hidden factor inference succeeds against representative pretrain checkpoints without manual overrides.
  - Existing smoke/integration suites remain green.
- **Verification:** Targeted pytest modules (`tests/integration/test_single_beta_smoke_script.py`, new unit tests), optional dry-run of `run_single_beta_smoke.py` on RAPT3 config.
- **Task Breakdown:**
  1. Characterise summary path generation (toy + RAPT3 artefacts) and capture fixtures/tests for fallback behaviour.
  2. Update summary resolution in CI script, ensuring post-run discovery honours config output dir and fallback, and add regression coverage.
  3. Analyse legacy checkpoints to document tensor shapes, extend `_infer_hidden_factors` to infer from tensors safely, and cover with unit tests.
  4. Run focused test suites; document results in Progress Log and note any follow-up work.

- **Status (2025-09-28):** Tasks 1–4 completed; SingleBeta smoke script honours configured or fallback outputs and hidden-factor inference now covers transposed/state-dict checkpoints.

### Week‑1 Telemetry Findings (2025-09-29)
- **GPU smoke drift:** Compared `20250928T011049Z` against baseline `20250926T122952Z`; VRAM remained unchanged (+0.00%), wall time improved −27.45%, well within the +10% drift guard.
- **Nightly CI artefacts:** Restored automation via `scripts/ci/run_nightly_cpu_regression.py` and scheduled `nightly-cpu` workflow (UTC 02:00). First regenerated artefacts under `artifacts/nightly/20250929/`.
- **Backlog updates:** Release notes terminology sync and checkpoint fallback resolution completed 2025-09-29; backlog items closed.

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

## v0.4.0 Objectives (Design freeze once prerequisites complete)

- [x] **Service scaffolding:** create `selex_rbm/training/services/{dataset.py,sampler.py,pretrain.py,main_loop.py,diagnostics.py}` with concrete APIs; add feature flag to `Trainer` orchestrator to call new services (default off). _Status (2025-09-27)_: Main loop + diagnostics extracted with VRAM guard orchestration; trainer services flag now routes through `run_trainer_with_services` and SingleBeta adapter.
- [x] **Shared RBM core & naming cleanup:** extract common base between `SingleTemperatureRBM` and `MultiTemperatureRBM`, rename classes to `SingleTemperatureRBM` / `MultiTemperatureRBM`, align `BetaSchedule` naming across configs, and update import paths + docs. _Owners_: Training (core refactor), Docs (terminology sweep). _Exit_: shared base module merged with regression tests passing. _Status (2025-09-28)_: `_BaseRBM` introduced、`TemperatureSchedule` へリネーム済み、関連ドキュメント (README / developer guide / hotspots) と API サーフェスを更新済み。残る follow-up は release notes への反映のみ。
- [x] **Test coverage:** unit tests per service (mock dependencies) plus integration regression (`python -m selex_rbm.cli.train` with flag on/off) stored under `tests/training_services/`. _Status (2025-09-27)_: Added targeted suites for VRAM guard, annealing sampler, dataset/main loop orchestration, CLI overrides, and SingleBeta adapter.
- [x] **Docs & migration:** update developer guide §2 and `docs/README.md` architecture section with service map and deprecation timeline for direct `Trainer` access; add migration checklist entry. _Status (2025-09-28)_: README のサービス表・ロードマップおよび developer guide の移行チェックリストを追加済み。Release notes 追従をフォローアップに設定。

### Objective B – Data & Evaluation Integration Hardening
- [x] **Evaluation engine decomposition:** plan how `eval/engine.py` (≈790 LOC) and `eval/metrics.py` (≈550 LOC) split across shared helpers vs evaluation services so Objective B mirrors the training modularisation effort. _Status (2025-09-28)_: Correlation reporting/output writers now live in `selex_rbm.eval.services`, EvaluationEngine delegates to the new seam, and unit coverage pins behaviour; correlation visuals remain owned by `selex_rbm.eval.visuals`.
- [x] **Shared data helpers:** design + implement `selex_rbm/data/shared.py` (split persistence, top-N selection, metadata validation) with explicit type hints. _Status (2025-09-27)_: Helper module landed with validation reports and `TopNEntry` abstraction consumed by training/eval paths.
- [x] **Regression tests:** add characterization tests ensuring legacy split reproducibility and evaluation metrics parity; include fixtures for RAPT3 and toy datasets. _Status (2025-09-27)_: Added `tests/data/test_shared_*`, `tests/eval/test_topn_integration.py`, and `tests/training/test_reporting_shared.py`.
- [x] **Doc sync:** refresh `docs/rapt3_production_validation.md` and developer guide §3 with new helper usage; mention in README workflow. _Status (2025-09-27)_: Runbook now references `load_or_prepare_split` parity checks、developer guide §4 に shared helper 指針を追加し、`docs/README.md` へワークフロー概要を追記。

### Objective C – Sampler Scalability, Adaptive VRAM Fallback & Simulated Annealing
- [x] **Threshold policy:** define VRAM thresholds, sampling cache size heuristics, and logging schema; document in RFC + `docs/performance_notes.md`. _Status (2025-09-28)_: Centralised policy in `selex_rbm/training/heuristics.py` (256 MiB headroom, ≥10% slack, 128 MiB floor) with structured logging and unit coverage; docs updated with immediate-action guidance.
- [x] **Implementation:** add automatic CPU fallback with structured log messages when thresholds hit; implement chunked `build_data_counts_map_gpu` fallback; ensure configuration knobs exposed in TOML. _Status (2025-09-28)_: Runtime config now accepts `[runtime.sampler_memory]` and `chunk_candidates`; trainer and services share the policy via `selex_rbm/training/heuristics.py`, with counts map chunking delegated to `VRAMResourceGuard` and `ChunkedCountsBuilder`.
- [x] **Simulated annealing sampler:** add temperature-scheduled sampler leveraging fallback path, expose CLI/config controls, and validate convergence against baseline RBM sampler on toy + RAPT3 datasets. _Status (2025-09-28)_: GPU benchmarks completed on `toy_data_10`, RAPT3 `checkpoint_epoch_150`, and RAPT3 `checkpoint_epoch_199999`; `scripts.performance.batch_compare_sampling` and `compare_sampling_modes` outputs under `artifacts/sampling_compare/20250928T095000Z/` show cooler schedules lifting coverage (e.g. top-200 overlap 0.805, coverage 0.420 vs Gibbs 0.403). Docs updated with tables + guidance, and `config/tests/rapt3_sampling_compare.toml` now points to the processed counts path with `epoch = 199999`.
- [x] **Validation:** create low-memory regression tests (monkeypatch `torch.cuda.mem_get_info`) and benchmark runs (toy + RAPT3 profile) to compare throughput/VRAM before vs after; capture results in `docs/performance_notes.md`.
  - _Status (2025-09-28)_: Low-memory regression tests remain green; added cuda:0 timing + peak VRAM measurements (50k samples: Gibbs 11.69 s / 374 MiB reserved, annealing 11.43 s / 358 MiB) via direct `SamplingEngine` runs; metrics logged in `docs/performance_notes.md` and archived in `artifacts/sampling_compare/20250928T095000Z/rapt3_*_metrics`.
  - _Status (2025-09-28)_: Local 200-epoch checkpoint retained for parity runs; 200k-era coverage comparisons now use processed-count checkpoints so long-horizon analyses no longer block on missing raw artefacts.

### Objective D – Single-Round SingleBeta Workflow
- [x] **Requirements & schema:** specify supported inputs, config keys, CLI entry point (`selex_rbm.cli.train --single-beta`), and acceptance metrics; capture in design note ASAP. _Status (2025-09-28)_: Draft RFC recorded at `docs/rfcs/single_beta_workflow_requirements.md` with scope, artefact layout, acceptance metrics, and implementation checklist for Objective D.
- [x] **Implementation:** add SingleBeta trainer path, reuse evaluation/sampling/QUBO modules with minimal branching; ensure artefacts are compatible with existing analysis scripts. _Status (2025-09-28)_: Orchestrator now wires SingleBeta workflow through evaluation, sampling, and QUBO services, producing artefacts under `Result_*/single_beta/` with checkpoint discovery, inherit/skipped handling, and stage telemetry.
- [x] **Testing & docs:** add integration tests on `toy_data_10` subset, update README / docs/README / developer guide with usage instructions and caveats; provide migration guidance for legacy single-round scripts. _Status (2025-09-28)_: Added toy SingleBeta config + integration/unit tests (`tests/integration/test_single_beta_workflow.py`, `tests/training_services/test_orchestrator_service.py`) and recorded pytest command; documentation updates will follow implementation delivery.

### Continuous – Post-Release Operations
- Follow `docs/post_release_runbook.md` (telemetry review, backlog grooming, communication) and log notable findings in the Progress Log.
- When touching GPU execution paths (trainer, sampler, evaluation), run a short RAPT3-configured smoke (≤50 epochs) to confirm throughput, VRAM headroom, and metric parity; record findings in `docs/performance_notes.md` and link from the Progress Log.

## Operational Stabilisation (v0.3.0 ➜ v0.4.0)
- **Telemetry cadence:** confirm `.github/workflows/gpu-smoke.yml` artefacts twice weekly, nightly CPU regression daily, monthly RAPT3 heavy probe (Performance WG).
- **Artefact hygiene:** keep `artifacts/release/0.3.0/` immutable; note deviations in Progress Log and archive for future releases.
- **Communication:** share weekly status summarising Objectives A–D progress and telemetry highlights; escalate blockers to roadmap review.
- **Bug triage:** classify incoming issues against Objectives A–D; update backlog tables below and in issue tracker.

### v0.4.0 Backlog (2025-09-29 Refresh)
- [x] Restore nightly CPU regression artefact export (`artifacts/nightly/YYYYMMDD/`) and confirm retention by 2025-10-02. _Owner_: Ops/CI; automated via `scripts/ci/run_nightly_cpu_regression.py` + `nightly-cpu` workflow (2025-09-29).
- [x] Update release notes with `TemperatureSchedule` rename and SingleBeta workflow references by 2025-09-30. _Owner_: Docs; highlights updated 2025-09-29, aligns with docs/README & developer guide terminology.
- [x] Recover or regenerate `RAPT3/.../checkpoint_epoch_200000.pth` so annealing comparisons no longer block. _Owner_: Training; sampling engine now resolves fallback checkpoints under `data/RAPT3/processed/counts` with regression coverage (2025-09-29).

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
| 2025-10-01 | Removed Matplotlib 3.7 colormap API deprecations across plotting modules, audited repository for legacy colormap calls, and verified diversity/plotting suites remain stable. | `PYTHONPATH=. pytest tests/test_plots.py tests/test_qubo_metrics.py -q`; `PYTHONPATH=. pytest tests/test_diversity.py -q` |
| 2025-09-30 | Rebaselined repository after VRAM guard fix by executing the full CPU pytest suite; suite passed without regressions and baseline warnings unchanged. | `PYTHONPATH=. pytest -q` (181 passed, 11 warnings, ~3m30s) |
| 2025-09-30 | Regenerated toy & RAPT3 parity artefacts (legacy + services), refreshed dashboard aggregates, and synced performance notes with telemetry fields + sampler overlap analysis (toy overlap 1/50, RAPT3 118/200, annealing under-indexing high-count sequences). | `python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --no-trainer-services`; `python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --trainer-services`; `python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --no-trainer-services`; `python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --trainer-services`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/toy/legacy --service artifacts/parity/toy/service --output-json artifacts/parity/toy/summary.json --output-markdown artifacts/parity/toy/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case toy`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/rapt3/legacy --service artifacts/parity/rapt3/service --output-json artifacts/parity/rapt3/summary.json --output-markdown artifacts/parity/rapt3/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case rapt3`; `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/toy_sampling.toml --top-x 50 --output-root artifacts/sampling_compare/20250930T190000Z/toy`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3` |
| 2025-09-30 | Swept annealing parameters (temps/burn-in) for toy & RAPT3 sampling comparisons; overlap remained 0/50 for toy, improved to 140/200 for RAPT3 but with inflated annealing counts (Δmean ~−17). Documented findings for WG review. | `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/toy_sampling.toml --top-x 50 --annealing-temperatures 2,1.6,1.2,0.9,0.7,0.5 --annealing-steps-per-temp 25 --annealing-burn-in 150 --output-root artifacts/sampling_compare/20250930T190000Z/toy_anneal_tuned`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.5,2.0,1.5,1.2,1.0,0.8,0.6 --annealing-steps-per-temp 25 --annealing-burn-in 400 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_anneal_tuned`; docs refreshed (`docs/performance_notes.md`, execution focus update) |
| 2025-10-01 | Prototyped tempered annealing schedules for RAPT3 (steps-per-temp 10/20) to balance overlap vs count inflation; identified 10-step schedule as best trade-off (overlap 63.5%, counts parity with Gibbs). | `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.4,2.0,1.6,1.3,1.1,0.9,0.7,0.5 --annealing-steps-per-temp 10 --annealing-burn-in 250 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_tempered_s10`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.6,2.1,1.7,1.3,1.0,0.8,0.65,0.5 --annealing-steps-per-temp 20 --annealing-burn-in 350 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_tempered_s20`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.5,2.0,1.5,1.3,1.1,0.9,0.7,0.5 --annealing-steps-per-temp 15 --annealing-burn-in 300 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_tempered`; docs updated (`docs/performance_notes.md`) |
| 2025-10-01 | Evaluated dynamic step schedules (steps=8 & 12) to test count-stable annealing; s8 under-counts (62% overlap, total 2 272) while s12 modestly under-counts (63% overlap, total 2 722). | `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.4,2.05,1.65,1.3,1.05,0.85,0.7,0.55 --annealing-steps-per-temp 8 --annealing-burn-in 220 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_tempered_s8`; `PYTHONPATH=. python scripts/performance/compare_sampling_modes.py --config config/tests/rapt3_sampling_compare.toml --top-x 200 --annealing-temperatures 2.45,2.1,1.75,1.4,1.1,0.9,0.75,0.6 --annealing-steps-per-temp 12 --annealing-burn-in 260 --output-root artifacts/sampling_compare/20250930T190000Z/rapt3_tempered_s12`; docs refreshed (`docs/performance_notes.md`) |
| 2025-10-01 | Drafted annealing WG briefing summarising schedule trade-offs and recommended s10 ladder default. | Documentation only (`docs/annealing_wg_brief.md`); references `docs/annealing_sampler_summary.md` |
| 2025-09-30 | Updated parity tooling to consume `telemetry/` outputs (JSON/JSONL), extended dashboard aggregates with dataset + VRAM diagnostics, and added regression coverage for legacy/new layouts. | `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`; `PYTHONPATH=. pytest tests/training_services -q` |
| 2025-09-30 | Integrated DiagnosticsService telemetry streaming (JSONL outputs + run metadata), expanded SamplerService step to perform CD/PCD updates, and added trainer-services CLI/runtime overrides with corresponding docs/tests. | `PYTHONPATH=. pytest tests/training_services -q`; `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q` |
| 2025-09-29 | Extracted legacy main/pretrain loops into `training/services/loops/main_loop.py` and `training/services/loops/pretrain.py`; aligned orchestrator and helper tests with the new seams. | `PYTHONPATH=. pytest tests/training/test_trainer_legacy_characterization.py tests/training_services/test_run_io.py tests/training_services/test_loop_helpers.py -q`; `PYTHONPATH=. pytest tests/training_services -q`; `PYTHONPATH=. pytest tests/training -q` |
| 2025-09-29 | Added characterization tests for main-loop diagnostics fallback and execute_training_run delegation ahead of loop helper extraction; narrowed scope to main-loop-first for upcoming refactor. | `PYTHONPATH=. pytest tests/training_services/test_main_loop_service.py tests/training_services/test_loop_helpers.py -q`; plan tweak captured below. |
| 2025-09-29 | Unblocked single-beta smoke pipeline by normalising loader batches in `Trainer._run_legacy`; verified CLI run succeeds end-to-end. | `PYTHONPATH=. pytest tests/training_services/test_main_loop_service.py tests/training_services/test_loop_helpers.py -q`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/toy_single_beta.toml --single-beta R6 --device cpu`. |
| 2025-09-30 | Began Phase 1 core extraction: planning shared pretrain/main-loop helpers and diagnostics streaming hooks. | Docs update (`docs/development_plan.md` execution focus 2025-09-30T07:00Z); implementation pending. |
| 2025-09-30 | Scheduled loop helper implementation session (Phase 1 continuation) covering pretrain/main loop extraction. | Docs update (Session Plan 2025-09-30T13:00Z). |
| 2025-09-30 | Kicked off Trainer core extraction work (Phase 1); targeting shared pretrain/main loop helpers and diagnostics integration. | Docs update (`docs/development_plan.md` Session Plan 2025-09-30T01:00Z focus); implementation in progress. |
| 2025-09-29 | Scoped Trainer core extraction session (Phase 1) and outlined required interfaces for artefact/logging reuse. | Docs plan update (Session Plan 2025-09-30T01:00Z); implementation pending. |
| 2025-09-29 | Extracted training run IO helpers, parameterised `Trainer._run_legacy`, and taught `MainLoopService` to call the trainer directly (no legacy bridge). | `PYTHONPATH=. pytest tests/training_services/test_main_loop_service.py -q`; `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`; `python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --trainer-services`; `python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --trainer-services`. |
| 2025-09-29 | Implemented trainer services loss parity bridge (MainLoopService now hydrates real metrics from legacy runs) and extended diagnostics output. | `PYTHONPATH=. pytest tests/training_services/test_main_loop_service.py -q`; `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`; code updates `selex_rbm/training/services/main_loop.py`, `tests/training_services/test_main_loop_service.py`. |
| 2025-09-29 | Regenerated toy/RAPT3 trainer runs (legacy + services) and refreshed parity dashboard (Δloss ≈ 0). | `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --no-trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --no-trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --trainer-services`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/toy/legacy --service artifacts/parity/toy/service --output-json artifacts/parity/toy/summary.json --output-markdown artifacts/parity/toy/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case toy`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/rapt3/legacy --service artifacts/parity/rapt3/service --output-json artifacts/parity/rapt3/summary.json --output-markdown artifacts/parity/rapt3/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case rapt3`. |
| 2025-09-29 | Started trainer services loss parity session; scoped tasks and success criteria. | Docs update (`docs/development_plan.md` Session Plan 2025-09-29T20:30Z); implementation in progress. |
| 2025-09-29 | Kicked off trainer parity dashboard integration session; outlined tasks and audit plan. | Docs update (`docs/development_plan.md` Session Plan 2025-09-29T14:15Z); implementation to follow in this block. |
| 2025-09-29 | Regenerated toy/RAPT3 trainer parity artefacts and populated aggregated dashboard snapshot. | `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --no-trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --device cpu --trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --no-trainer-services`; `PYTHONPATH=. python -m selex_rbm.cli.train --config config/tests/rapt3_tiny_smoke.toml --device cpu --trainer-services`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/toy/legacy --service artifacts/parity/toy/service --output-json artifacts/parity/toy/summary.json --output-markdown artifacts/parity/toy/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case toy`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/rapt3/legacy --service artifacts/parity/rapt3/service --output-json artifacts/parity/rapt3/summary.json --output-markdown artifacts/parity/rapt3/summary.md --dashboard-json artifacts/parity/dashboard.json --dashboard-markdown artifacts/parity/dashboard.md --case rapt3`. |
| 2025-09-29 | Extended parity tooling with dashboard aggregations and added regression coverage. | `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py -q`; docs refreshed (`artifacts/parity/README.md`, `docs/performance_notes.md`). |
| 2025-09-29 | Ran full training services test suite after sampler overhaul and archived parity reports in `artifacts/parity/`. | `PYTHONPATH=. pytest tests/training_services -q`; docs refreshed (`docs/performance_notes.md`, `artifacts/parity/README.md`) |
| 2025-09-29 | Implemented real `SamplerService.step` (CPU/CD + persistent buffers) with characterization tests. | `PYTHONPATH=. pytest tests/training_services/test_sampler_service_step.py tests/training_services/test_diagnostics_outputs.py -q`; seeds aligned with legacy reference logic |
| 2025-09-29 | Built trainer parity comparison tooling and captured toy + RAPT3 service-vs-legacy baselines. | `python scripts/performance/trainer_parity.py --legacy artifacts/parity/toy/legacy --service artifacts/parity/toy/service --output-json artifacts/parity/toy/summary.json`; `python scripts/performance/trainer_parity.py --legacy artifacts/parity/rapt3/legacy --service artifacts/parity/rapt3/service --output-json artifacts/parity/rapt3/summary.json`; `PYTHONPATH=. pytest tests/performance/test_trainer_parity.py tests/training_services/test_diagnostics_outputs.py -q` |
| 2025-09-29 | Added `--trainer-services` / `--no-trainer-services` CLI overrides and runtime plumbing with regression coverage. | `PYTHONPATH=. pytest tests/training_services/test_cli_trainer_services_flag.py tests/training_services/test_feature_flag.py -q`; docs refreshed (`docs/README.md`, `docs/developer_guide.md`) |
| 2025-09-29 | Recorded reviewer decision log, API inventory, and fallback flow diagram in training services RFC to unblock sign-off. | Docs update `docs/rfcs/training_services_rfc.md`; plan refreshed with Execution Plan (2025-09-29) |
| 2025-09-29 | Finalised training services RFC (sequence flow, API inventory, reviewer checklist) and marked status In Review. | Docs update `docs/rfcs/training_services_rfc.md`; `docs/development_plan.md` current focus refreshed |
| 2025-09-29 | Strengthened trainer service skeleton (PretrainService stub, ServiceRegistry telemetry, docs) ahead of Objective A rollout. | `PYTHONPATH=. pytest tests/training_services -q`; updates `selex_rbm/training/services/{pretrain.py,registry.py,orchestrator.py}`; docs refresh `docs/developer_guide.md` |
| 2025-09-29 | Extended DatasetService/MainLoop to materialise counts maps + VRAM decisions for service path. | `PYTHONPATH=. pytest tests/training_services/test_dataset_service.py tests/training_services/test_orchestrator_service.py -q`; updates `selex_rbm/training/services/{dataset.py,main_loop.py,orchestrator.py}` |
| 2025-09-29 | Implemented SamplerService.step placeholder with telemetry + regression coverage. | `PYTHONPATH=. pytest tests/training_services/test_sampler_service_step.py -q`; updates `selex_rbm/training/services/sampler.py` |
| 2025-09-29 | Ran sampler fallback validation (toy + RAPT3 processed counts) and captured metrics/artefacts. | `python -m scripts.performance.compare_sampling_modes --config config/tests/toy_sampling.toml --top-x 50 --output-root artifacts/sampling_compare/20250929T120000Z/toy`; `python -m scripts.performance.compare_sampling_modes --config config/tests/rapt3_sampling_compare_local.toml --top-x 200 --output-root artifacts/sampling_compare/20250929T120000Z/rapt3_local`; docs update `docs/performance_notes.md` |
| 2025-09-29 | Restored nightly CPU regression pipeline (script + GitHub Actions) and captured artefacts for 2025-09-29 run. | `python scripts/ci/run_nightly_cpu_regression.py --date 20250929`; GitHub Actions `.github/workflows/nightly-cpu.yml` added; `PYTHONPATH=. pytest tests/ci/test_run_nightly_cpu_regression.py -q` |
| 2025-09-29 | Hardened sampling checkpoint resolution (fallback to processed counts) + release notes terminology sync. | `PYTHONPATH=. pytest tests/sampling/test_checkpoint_resolution.py -q`; `PYTHONPATH=. pytest tests/sampling -q`; docs update `selex_rbm/sampling/engine.py`, `docs/release_notes_draft.md` |
| 2025-09-29 | Week-1 telemetry review: compared latest GPU smoke against baseline, noted missing nightly CPU artefacts, and queued backlog follow-up. | `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250926T122952Z --target 20250928T011049Z --allow-improvement`; `find artifacts -maxdepth 2 -type d -name 'nightly*'`; `PYTHONPATH=. pytest tests/performance/test_check_gpu_smoke_drift.py -q` |
| 2025-09-28 | Re-ran targeted SingleBeta smoke + hidden-factor suites post-fix to confirm regression coverage. | `PYTHONPATH=. pytest tests/integration/test_single_beta_smoke_script.py tests/training_services/test_hidden_factor_inference.py -q` |
| 2025-09-28 | Strengthened SingleBeta hidden-factor inference to handle state-dict variations (model/state_dict) and transposed tensors; added unit coverage. | `PYTHONPATH=. pytest tests/training_services/test_hidden_factor_inference.py -q` |
| 2025-09-28 | Added regression coverage for SingleBeta smoke summary discovery and updated CI script to search configured + fallback directories. | `PYTHONPATH=. pytest tests/integration/test_single_beta_smoke_script.py -q` |
| 2025-09-28 | Reproduced SingleBeta smoke summary-path failure when `outputs.output_dir` deviates from config parent (toy config variant) to inform regression tests. | `PYTHONPATH=. python scripts/ci/run_single_beta_smoke.py --config config/tests/toy_single_beta_custom_output.toml --round-id R6 --device cpu` (expected FileNotFoundError) |
| 2025-09-28 | Added SingleBeta smoke automation (run_single_beta_smoke.py + GitHub workflow) with summary validation thresholds. | Documentation & workflow update |
| 2025-09-28 | Ran RAPT3 SingleBeta smoke (`config/reference/rapt3_single_beta.toml`) producing full eval/sample/qubo artefacts; results logged in performance notes. | `python -m selex_rbm.cli.train --config config/reference/rapt3_single_beta.toml --single-beta 6R --device cuda:0` |
| 2025-09-28 | Ran toy SingleBeta smoke (`config/tests/toy_single_beta.toml`) with completed eval/sample/qubo outputs; logged results in performance notes. | `python -m selex_rbm.cli.train --config config/tests/toy_single_beta.toml --single-beta R6 --device cpu` |
| 2025-09-28 | Documented SingleBeta workflow usage (README/developer guide) and noted validation commands. | Docs update; see README §5.1 and developer guide §2.2 |
| 2025-09-28 | Implemented SingleBeta orchestrator pipeline (evaluation/sampling/QUBO integration) and added toy SingleBeta config/tests. | `PYTHONPATH=. pytest tests/training_services/test_orchestrator_service.py tests/integration/test_single_beta_workflow.py tests/training_services/test_single_beta_adapter.py -q` |
| 2025-09-28 | Authored SingleBeta workflow requirements RFC (schema, artefacts, acceptance metrics) under `docs/rfcs/single_beta_workflow_requirements.md`. | Docs update (requirements only); see RFC for implementation checklist. |
| 2025-09-28 | Updated `config/tests/rapt3_sampling_compare.toml` to processed-count checkpoint (epoch 199999) and ran GPU annealing comparisons (toy, RAPT3 epoch 150, epoch 199999), storing artefacts under `artifacts/sampling_compare/20250928T095000Z/`. | `python -m scripts.performance.batch_compare_sampling --config config/tests/toy_sampling.toml --output-root artifacts/sampling_compare/20250928T095000Z/toy_batch --top-x 50 200 --schedule warm=2.0,1.5,1.0,0.8,0.6@5@100 --schedule cool=1.8,1.2,0.9,0.7,0.5@6@300`; `python -m scripts.performance.batch_compare_sampling --config config/tests/rapt3_sampling_compare_local.toml --output-root artifacts/sampling_compare/20250928T095000Z/rapt3_local_batch --top-x 200 1000 --schedule warm=2.5,2.0,1.5,1.0,0.8,0.6@8@500 --schedule cool=1.8,1.2,0.9,0.7,0.5@6@300`; `python -m scripts.performance.batch_compare_sampling --config config/tests/rapt3_sampling_compare.toml --output-root artifacts/sampling_compare/20250928T095000Z/rapt3_200k_batch --top-x 200 1000 --schedule warm=2.5,2.0,1.5,1.0,0.8,0.6@8@500 --schedule cool=1.8,1.2,0.9,0.7,0.5@6@300` |
| 2025-09-28 | Measured cuda:0 runtime/VRAM for Gibbs vs annealing (50k samples) and refreshed `docs/performance_notes.md` + Objective C status with the collected data. | `CUDA_VISIBLE_DEVICES=0 python - <<'PY' ...` (SamplingEngine metrics collector writing to `artifacts/sampling_compare/20250928T095000Z/rapt3_*_metrics`); docs update |
| 2025-09-28 | Ran toy + RAPT3 tiny training benchmarks with new VRAM policy configs; captured timings and guard behaviour. | Python script invoking `Trainer(...)` for `toy_lowmem_policy` and `rapt3_tiny_smoke` |
| 2025-09-28 | Added RBM characterization tests to pin Single/Multi-temperature model semantics ahead of shared base refactor. | `PYTHONPATH=. pytest tests/models/test_rbm_characterization.py -q` |
| 2025-09-28 | Refactored RBM models onto `_BaseRBM`, introduced `TemperatureSchedule` aliasing legacy `BetaSchedule`, and updated training service stubs. | `PYTHONPATH=. pytest -q` |
| 2025-09-28 | Updated docs/README & developer guide with trainer service migration guidance and TemperatureSchedule terminology; Objective A docs checkbox completed. | `PYTHONPATH=. pytest -q` |
| 2025-09-28 | Added low-memory regression tests exercising sampler fallback and VRAM guard chunk decisions. | `PYTHONPATH=. pytest tests/test_sampling_resources.py tests/training_services/test_heuristics.py -q` |
| 2025-09-28 | Implemented simulated annealing sampler (sampling engine + CLI/config + tests); awaiting GPU convergence validation. | `PYTHONPATH=. pytest tests/sampling -q` |
| 2025-09-28 | Added Gibbs vs annealing comparison tooling (`scripts/performance/compare_sampling_modes.py`) and reference config; initial toy run showed zero top-50/top-200 overlap (annealing explores additional sequences). | `PYTHONPATH=. pytest tests/sampling -q`; `python -m scripts.performance.compare_sampling_modes --config config/tests/toy_sampling.toml --top-x {50,200}` |
| 2025-09-28 | Generated 200-epoch RAPT3 checkpoint (seed 31415926) and compared Gibbs vs annealing (Top-1000 overlap 16.4%, Top-200 overlap 49%, annealing counts >> Gibbs). | `python -m selex_rbm.cli.train --config config/tests/rapt3_sampling_train.toml --device cuda:0`; `python -m scripts.performance.compare_sampling_modes --config config/tests/rapt3_sampling_compare_local.toml --top-x {1000,200}` |
| 2025-09-28 | Extended comparison tooling with reference coverage + KL metrics; documented output interpretation. | `PYTHONPATH=. pytest tests/sampling -q`; `python -m scripts.performance.compare_sampling_modes --config config/tests/toy_sampling.toml --top-x 50` |
| 2025-09-28 | Ran batch comparison sweep (toy + RAPT3 schedules) to quantify overlap/coverage trade-offs. | `python -m scripts.performance.batch_compare_sampling --config config/tests/rapt3_sampling_compare_local.toml --schedule warm=2.5,2.0,1.5,1.0,0.8,0.6@8@500 --schedule cool=1.8,1.2,0.9,0.7,0.5@6@300 --top-x {200,1000}` |
| 2025-09-28 | Attempted RAPT3 Gibbs vs annealing comparison; blocked because `checkpoint_epoch_200000.pth` missing from `RAPT3/Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse`. | Blocked |
| 2025-09-28 | Wired sampler policy config + VRAM guard chunking into trainer/services; updated docs and config parsing. | `PYTHONPATH=. pytest tests/training_services/test_heuristics.py tests/test_sampling_resources.py tests/training/test_config_parsing.py tests/training_services/test_resource_guard_logic.py -q` |
| 2025-09-28 | Implemented sampler VRAM policy helper with structured logging and tests; documented thresholds in RFC + performance notes. | `PYTHONPATH=. pytest tests/training_services/test_heuristics.py tests/test_sampling_resources.py -q` |
| 2025-09-28 | Removed hard execution dates from current plan so pending work proceeds immediately as instructed. | Docs update only |
| 2025-09-28 | Extracted correlation reporting into `selex_rbm.eval.services` and refactored EvaluationEngine to use it; added correlation table unit coverage. | `PYTHONPATH=. pytest tests/eval -q` |
| 2025-09-27 | Ran GPU smoke probe (`cuda:0`) and restored missing MultiTemperature pretrain artefact via symlink; confirmed VRAM/wall thresholds remain within limits. | `python -m scripts.ci.run_gpu_smoke --device cuda:0` |
| 2025-09-28 | Ran GPU smoke again (`cuda:0`), compared against both 20250926 and 20250927 baselines, and confirmed sustained improvements (wall -27% vs 20250926). | `python -m scripts.ci.run_gpu_smoke --device cuda:0`; `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250926T122952Z --target 20250928T011049Z`; `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250927T155640Z --target 20250928T011049Z` |
| 2025-09-28 | Updated drift checker to allow asymmetric thresholds, permitting speed improvements while still flagging regressions. | `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --baseline 20250927T155640Z --target 20250928T011049Z --allow-improvement`; `PYTHONPATH=. pytest tests/performance/test_check_gpu_smoke_drift.py -q` |
| 2025-09-28 | Wired drift checker into CI GPU smoke workflow so Tue/Fri runs fail on >+10% regressions while allowing improvements. | `.github/workflows/gpu-smoke.yml`; `python -m scripts.performance.check_gpu_smoke_drift --artifact-root artifacts/gpu_smoke --allow-improvement` |
| 2025-09-28 | Added evaluation engine characterization tests (top-N ordering, tensor batching, config resolution) to freeze behaviour ahead of Objective B refactor. | `PYTHONPATH=. pytest tests/eval/test_engine_characterization.py -q` |
| 2025-09-28 | Extracted evaluation dataset/tensor helpers into `selex_rbm.eval.services` and updated tests to use the new seam. | `PYTHONPATH=. pytest tests/eval/test_service_tensors.py tests/eval/test_topn_integration.py tests/eval/test_engine_characterization.py -q`; `PYTHONPATH=. pytest tests/data/test_shared_topn_and_weights.py -q` |
| 2025-09-28 | Moved aggregated metric reductions into `selex_rbm.eval.services.metrics`, keeping EvaluationEngine slim and adding unit coverage for weighted/unweighted cases. | `PYTHONPATH=. pytest tests/eval/test_service_metrics.py tests/eval/test_engine_characterization.py -q`; `PYTHONPATH=. pytest -q` |
| 2025-09-28 | Extracted statistical/reporting tables into `selex_rbm.eval.services.reporting` and added unit coverage for metric tables + Shapiro/t-test summaries. | `PYTHONPATH=. pytest tests/eval/test_service_reporting.py tests/eval/test_service_metrics.py tests/eval/test_engine_characterization.py -q`; `PYTHONPATH=. pytest -q` |
| 2025-09-28 | Ran `selex_rbm.cli.eval` smoke on toy + RAPT3 configs to validate modularised services and confirm summaries match legacy expectations. | `python -m selex_rbm.cli.eval --config config/reference/eval_toy.toml`; `python -m selex_rbm.cli.eval --config config/reference/eval_rapt3.toml` |
| 2025-09-28 | Automated evaluation smokes in CI (`.github/workflows/eval-smoke.yml`) using lightweight configs for toy/RAPT3; artefacts uploaded for inspection. | GitHub Actions `eval-smoke`; configs `config/tests/eval_toy_ci.toml`, `config/tests/eval_rapt3_ci.toml` |
| 2025-09-28 | Manual dry-run of `eval-smoke` configs (toy + RAPT3) to capture baseline runtime/output prior to first scheduled CI execution; artefacts archived under `artifacts/eval_smoke/`. | `python -m selex_rbm.cli.eval --config config/tests/eval_toy_ci.toml`; `python -m selex_rbm.cli.eval --config config/tests/eval_rapt3_ci.toml` |
| 2025-09-27 | Hardened trainer services VRAM heuristics, chunked counts builder accumulation, and expanded CLI/SingleBeta test coverage. | `PYTHONPATH=. pytest tests/training_services -q`; `PYTHONPATH=. pytest -q` |
| 2025-09-27 | Documented shared helper workflows in RAPT3 runbook + developer guide and reran shared Top-N/split tests. | `PYTHONPATH=. pytest tests/data/test_shared_topn_and_weights.py tests/eval/test_topn_integration.py` |
| 2025-09-27 | Reviewed shared data helper implementation, corrected Top-N test assertions, and verified integration wiring for training/eval services. | `PYTHONPATH=. pytest tests/data tests/eval tests/training/test_reporting_shared.py tests/training_services/test_dataset_service.py`; `PYTHONPATH=. pytest` |
| 2025-09-27 | Documented shared data utility plan (`docs/shared_data_utility_plan.md`) and outlined characterization tests/checklist for Objective B. | `PYTHONPATH=. pytest -q` |
| 2025-09-26 | Extracted dataset prep into `DatasetService.build` and moved sampling caches to `SamplerService.prepare`, keeping Trainer flag defaulting to legacy path. | `PYTHONPATH=. pytest -q` |
| 2025-09-26 | Added trainer services scaffolding + feature flag guard (`selex_rbm/training/services`), including tests for flag behaviour. | `PYTHONPATH=. pytest -q` |
| 2025-09-26 | Drafted Training Services RFC (service boundaries, migration plan) at `docs/rfcs/training_services_rfc.md`. | `PYTHONPATH=. pytest -q` |
| 2025-09-26 | Extracted shared random one-hot sampler helper (`selex_rbm.utils.random_one_hot_sequences`) to deduplicate training/eval/synthetic initialisation. | `PYTHONPATH=. pytest -q` |
| 2025-09-26 | Recorded training/evaluation hotspot inventory for Objective A (`docs/training_eval_hotspots.md`). | Docs analysis only; pytest unchanged |
| 2025-09-26 | Tagged and published v0.3.0 (wheel rebuild, release upload, version bump to 0.4.0-dev). | `python -m build`; `.venv_release` smoke; `git tag v0.3.0`; `gh release create`; `git push origin v0.3.0`; `pyproject.toml` → 0.4.0-dev. |
| 2025-09-26 | GPU smoke probe archived (`artifacts/gpu_smoke/20250926T122952Z`), confirming thresholds reserve=1.816 GiB / wall=270.40 s. | `python -m scripts.ci.run_gpu_smoke --allow-no-gpu` |
| 2025-09-26 | Consolidated onboarding docs (root README + docs/README) and archived v0.3.0 materials. | Manual link audit; see `docs/archive/v0.3.0/` snapshot |
| 2025-09-26 | Introduced post-release runbook and v0.4.0 roadmap (Objectives A–D). | Docs only; pytest sanity check |
