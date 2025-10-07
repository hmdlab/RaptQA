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
| **6. Operational Stabilisation (v0.3.0 Post-Release)** | Ensure telemetry, docs, and artefacts remain healthy after the tag. | 🟡 In progress | Week‑1 check: telemetry + backlog review (as soon as practical). |
| **7. Structural Feature Expansion** | AptamerRunner → headless clustering → RBM visible-layer integration (Phase A–F). | 🟡 In progress (2025-10-05) | Phase E: documentation + tooling alignment; Phase F: dot-bracket evaluation. |
| **8. v0.4.0 Execution** | Deliver modular training services, data/eval harmonisation, sampler scalability, SingleBeta flow. | ⚪ Planned | Design freeze once prerequisites complete. |

## Current Focus (2025-09-26)
1. **Structural Feature Expansion – Phase E** — Align documentation (`docs/development_plan.md`, `docs/structural_toolchain_installation.md`) and shared artefacts (`clustering_summary.json`, analysis scripts) with the AptamerRunner → Louvain → RBM pipeline established in Phases A–D. Capture new CLI/testing workflows and update progress logs.
2. **Structural Feature Expansion – Phase F preparation** — Finalise dot-bracket tokenisation design notes, define evaluation metrics (RBM learning curves, sample diversity, structural logos), and schedule required manifests/tooling.
3. **Trainer/SingleBeta regression guardrails** — Keep newly added service-mode characterisation tests green (TemperatureDependent + SingleBeta) as structural features evolve; extend coverage when new manifests land.
4. **Post-release telemetry** — Continue Week‑1/Week‑2 follow-ups from `docs/post_release_runbook.md` (GPU smoke artefact review, nightly CI audit, backlog grooming) while incorporating structural-feature signals into the dashboards.

### Plan Adjustment (2025-09-29)
- Modular trainer now shares the legacy `Result_*` naming/artefact layout via a common helper and ArtifactManager wiring. This keeps downstream scripts and reviewers aligned regardless of the trainer path and enables struct-feature summaries to flow into `reports/summary.json` consistently.
- Structural feature pipeline now exposes a command-runner abstraction and parallel execution toggles (CLI/config) so future external tool integrations can be mocked and tuned without code changes. Builders receive a shared context with the configured runner.
- 2025-10-03: RAPT3 MSA パスを MAFFT (--globalpair) ベースの manifest (`artifacts/struct_cache/rapt3/mafft_ginsi_full_manifest.json`) に統一。10/50/全クラスタのランタイムを `docs/performance_notes.md` に記録し、reference/test 設定・運用プロンプトをすべて MAFFT 版に更新済み。LocARNA + STAR 信頼度比較はフォローアップで評価する。
- **Current execution plan (2025-09-29 19:15 UTC)**
  1. Finalise toy benchmark artefacts (ON vs OFF) — ✅ recorded in `artifacts/struct_cache/benchmarks/` and summarised in `docs/performance_notes.md`; no further action required until real-tool integration.
  2. Prepare the RAPT3 structural-feature benchmark run:
     - Config: `config/reference/rapt3_main_200.toml` with `runtime.struct_features.enabled=["sequence","per-base","msa"]` and cache root pointing to `artifacts/struct_cache/rapt3` (create dedicated subdir `benchmarks/20250929`).
     - Environment prerequisites: confirm `$PATH` includes `$HOME/local/{rnaclust,locarna,viennarna,capr}/bin`, set `SELEX_RBM_STRUCT_FEATURE_STRICT=1` for the measurement pass, and capture tool versions to `artifacts/struct_cache/rapt3/tool_versions.json` before the run.
    - Execution guardrails: run with `/usr/bin/time -v python -m selex_rbm.cli.train --config config/reference/rapt3_main_200.toml --struct-cache-root artifacts/struct_cache/rapt3/cache --struct-features sequence,per-base,msa --struct-parallel-backend thread --struct-parallel-workers 8 --struct-msa-consensus`, targeting a GPU node with ≥32 GiB VRAM; expect ~4–6 hours wall clock based on prior RAPT3 main runs sans structural features.
     - Capture outputs: persist stdout/stderr under `artifacts/struct_cache/rapt3_timings/20250929/train_struct_on.log` and the timing summary JSON; duplicate the command with `--struct-features ""` for the OFF baseline. Update `.sdd/specs/structural-feature-expansion/tasks.md` once both measurements succeed.
  3. Transition service-mode smokes to real pipeline coverage: once the external binaries are validated on toy inputs, replace the stub pipeline in `tests/smoke/test_struct_feature_smoke.py` with actual builders guarded by `pytest.importorskip` for tool availability; promote the job into `tests/run_smoke_suite.py` with ON/OFF toggles.
  4. Wire the persisted benchmark payloads into CLI regression assertions (train/eval/sample) so ON vs OFF comparisons are continuously enforced in CI.

  _Structural CLI quick reference:_
  `--struct-features <blocks>`, `--struct-cache-root <path>`, `--strict-struct-features`,
  `--struct-msa-consensus`, `--struct-parallel-backend [none|thread|process]`,
  `--struct-parallel-workers`, `--struct-drop-base` / `--struct-include-base`,
  `--struct-dot-bracket-fasta <file>`, `--struct-dot-bracket-source {aptamer_runner,rnafold,external}`。

### Plan Adjustment (2025-10-06 15:32 UTC) – Short-Run Metrics Snapshot
- Ran the dot/MSA short pipelines via the new auto-mode (`scripts/pipeline/run_rapt3_short_pipeline.py`) and summarised outputs with `scripts/analysis/summarize_rapt3_short.py`.
  - dot short run (10 epochs, TemperatureDependent) — final_loss 1.0, visible_dim 320, fallback_sequences 0.
  - MSA short run (2 epochs) — final_loss 1.0, visible_dim 426, fallback_sequences 0.
  - symmetric KL (dot↔msa) ≈ 18.42, top-500 overlap 0 (see `artifacts/struct_feature_experiments/rapt3_short/metrics_summary_20251006.json`).
- Action: extend dot training horizon / sampling budgets, then re-run the summariser to confirm overlap >0 before scaling to long RAPT3 evaluations; capture the improved metrics back in both this plan and `docs/performance_notes.md`.
- The end-to-end helper `scripts/pipeline/run_rapt3_short_end_to_end.py` is now the preferred entry point for regenerating training → sampling → manifest → comparison artefacts.

### Plan Adjustment (2025-09-29 23:40 UTC) – LocARNA/MSA Integration Push
- **Goal:** replace the RNAclust placeholder with a first-class LocARNA distance matrix + `mlocarna` alignment flow so `struct_features.enabled` including `msa` produces real tokens, STAR confidence masks, and optional consensus metadata end to end.
- **Scope:**
  - Builder: implement a `LocarnaMsaBuilder` that consumes raw sequences, shells out to `locarna` for pairwise distances, clusters via Python single-linkage (fall back to scikit-learn agglomerative if available), and invokes `mlocarna` + `RNAalifold` to emit alignments and consensus. Support configurable work dirs + tool overrides via `StructFeatureConfig` and reuse the command runner for all invocations.
  - Pipeline integration: register the builder within `StructFeaturePipeline`/`DatasetService` defaults, ensure cache manifests encode the new tool versions, and surface consensus payload through `StructFeatureLogger`.
  - Verification: extend `tests/preprocess/test_msa_features.py` with characterization around the new builder (faking command runner outputs), add a service-level test toggling `msa` ON to verify layout dims > 0, and create a lightweight sanity script under `scripts/performance/` to time the real tools on toy inputs.
- **Acceptance criteria:**
  1. Running `python -m selex_rbm.cli.train ... --struct-features sequence,per-base,msa` on the toy dataset emits `struct_features/struct_features.json` with `msa_tokens > 0` and records the LocARNA/MLocarna tool versions.
  2. Pipeline cache hits reuse previously generated alignments; rerunning the command without changes avoids external tool invocations (asserted in tests via command runner spy).
  3. Documentation (`README.md`, `docs/developer_guide.md`, `docs/performance_notes.md`) explains installation sources (official downloads, not conda) and updated benchmarking guidance.
  4. `.sdd/specs/structural-feature-expansion/tasks.md` reflects the completed work and adds any new risks identified during validation.
- **Verification plan:** unit tests with mocked runners, integration CLI test on toy dataset (service path), and manual `/usr/bin/time -v` measurement recorded under `artifacts/struct_cache/locarna_toy/` to estimate runtime + RSS. Capture steps in the Progress Log upon completion.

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
- [ ] **Shared RBM core & naming cleanup:** extract common base between `SingleTemperatureRBM` and `MultiTemperatureRBM`, rename classes to `SingleTemperatureRBM` / `MultiTemperatureRBM`, align `BetaSchedule` naming across configs, and update import paths + docs. _Owners_: Training (core refactor), Docs (terminology sweep). _Exit_: shared base module merged with regression tests passing.
- [x] **Test coverage:** unit tests per service (mock dependencies) plus integration regression (`python -m selex_rbm.cli.train` with flag on/off) stored under `tests/training_services/`. _Status (2025-09-27)_: Added targeted suites for VRAM guard, annealing sampler, dataset/main loop orchestration, CLI overrides, and SingleBeta adapter.
- [ ] **Docs & migration:** update developer guide §2 and `docs/README.md` architecture section with service map and deprecation timeline for direct `Trainer` access; add migration checklist entry.

### Objective B – Data & Evaluation Integration Hardening
- [x] **Evaluation engine decomposition:** plan how `eval/engine.py` (≈790 LOC) and `eval/metrics.py` (≈550 LOC) split across shared helpers vs evaluation services so Objective B mirrors the training modularisation effort. _Status (2025-09-28)_: Correlation reporting/output writers now live in `selex_rbm.eval.services`, EvaluationEngine delegates to the new seam, and unit coverage pins behaviour; correlation visuals remain owned by `selex_rbm.eval.visuals`.
- [x] **Shared data helpers:** design + implement `selex_rbm/data/shared.py` (split persistence, top-N selection, metadata validation) with explicit type hints. _Status (2025-09-27)_: Helper module landed with validation reports and `TopNEntry` abstraction consumed by training/eval paths.
- [x] **Regression tests:** add characterization tests ensuring legacy split reproducibility and evaluation metrics parity; include fixtures for RAPT3 and toy datasets. _Status (2025-09-27)_: Added `tests/data/test_shared_*`, `tests/eval/test_topn_integration.py`, and `tests/training/test_reporting_shared.py`.
- [x] **Doc sync:** refresh `docs/rapt3_production_validation.md` and developer guide §3 with new helper usage; mention in README workflow. _Status (2025-09-27)_: Runbook now references `load_or_prepare_split` parity checks、developer guide §4 に shared helper 指針を追加し、`docs/README.md` へワークフロー概要を追記。

### Objective C – Sampler Scalability, Adaptive VRAM Fallback & Simulated Annealing
- [x] **Threshold policy:** define VRAM thresholds, sampling cache size heuristics, and logging schema; document in RFC + `docs/performance_notes.md`. _Status (2025-09-28)_: Centralised policy in `selex_rbm/training/heuristics.py` (256 MiB headroom, ≥10% slack, 128 MiB floor) with structured logging and unit coverage; docs updated with immediate-action guidance.
- [x] **Implementation:** add automatic CPU fallback with structured log messages when thresholds hit; implement chunked `build_data_counts_map_gpu` fallback; ensure configuration knobs exposed in TOML. _Status (2025-09-28)_: Runtime config now accepts `[runtime.sampler_memory]` and `chunk_candidates`; trainer and services share the policy via `selex_rbm/training/heuristics.py`, with counts map chunking delegated to `VRAMResourceGuard` and `ChunkedCountsBuilder`.
- [ ] **Simulated annealing sampler:** add temperature-scheduled sampler leveraging fallback path, expose CLI/config controls, and validate convergence against baseline RBM sampler on toy + RAPT3 datasets. _Status (2025-09-28)_: Annealing sampler implemented in sampling engine with TOML/CLI controls and regression coverage; pending GPU convergence benchmarks and documentation of comparative metrics before marking complete.
- [ ] **Validation:** create low-memory regression tests (monkeypatch `torch.cuda.mem_get_info`) and benchmark runs (toy + RAPT3 profile) to compare throughput/VRAM before vs after; capture results in `docs/performance_notes.md`.
  - _Status (2025-09-28)_: Low-memory regression tests added (`tests/test_sampling_resources.py`) to monkeypatch `torch.cuda.mem_get_info` and assert sampler fallback/VRAM guard chunks; benchmark configs captured in `config/tests/*.toml`. Pending GPU profiling runs for throughput comparison.
  - _Status (2025-09-28)_: Local 200-epoch checkpoint generated via `config/tests/rapt3_sampling_train.toml`; comparison in progress (see progress log). Full 200k-era checkpoint still absent—restore if long-horizon metrics are required.

### Objective D – Single-Round SingleBeta Workflow
- [ ] **Requirements & schema:** specify supported inputs, config keys, CLI entry point (`selex_rbm.cli.train --single-beta`), and acceptance metrics; capture in design note ASAP.
- [ ] **Implementation:** add SingleBeta trainer path, reuse evaluation/sampling/QUBO modules with minimal branching; ensure artefacts are compatible with existing analysis scripts.
- [ ] **Testing & docs:** add integration tests on `toy_data_10` subset, update README / docs/README / developer guide with usage instructions and caveats; provide migration guidance for legacy single-round scripts.

### Continuous – Post-Release Operations
- Follow `docs/post_release_runbook.md` (telemetry review, backlog grooming, communication) and log notable findings in the Progress Log.
- When touching GPU execution paths (trainer, sampler, evaluation), run a short RAPT3-configured smoke (≤50 epochs) to confirm throughput, VRAM headroom, and metric parity; record findings in `docs/performance_notes.md` and link from the Progress Log.

## Operational Stabilisation (v0.3.0 ➜ v0.4.0)
- **Telemetry cadence:** confirm `.github/workflows/gpu-smoke.yml` artefacts twice weekly, nightly CPU regression daily, monthly RAPT3 heavy probe (Performance WG).
- **Artefact hygiene:** keep `artifacts/release/0.3.0/` immutable; note deviations in Progress Log and archive for future releases.
- **Communication:** share weekly status summarising Objectives A–D progress and telemetry highlights; escalate blockers to roadmap review.
- **Bug triage:** classify incoming issues against Objectives A–D; update backlog tables below and in issue tracker.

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
- RAPT3 struct-feature pipeline remains blocked on a clean LocARNA/RNAclust/ViennaRNA/CapR reinstall following official manuals; track progress in `.sdd/specs/structural-feature-expansion/tasks.md` (2025-09-30 update).

## Progress Log
| Date | Work | Validation / Notes |
|------|------|--------------------|
| 2025-09-30 | Hardened `LocarnaMsaBuilder` to tolerate non-zero `mlocarna` exits, added manifest-backed ingestion path, and introduced `scripts/preprocess/generate_msa_manifest.py` with unit coverage. | `PYTHONPATH=. pytest tests/preprocess/test_locarna_msa_builder.py tests/preprocess/test_struct_feature_pipeline.py tests/scripts/test_generate_msa_manifest.py -q` |
| 2025-09-30 | Captured existing behaviour for gap columns: added characterization test confirming LocARNA-derived alignments skip gap tokens and rely on STAR masks for confidence gating; codified gap-channel expectations before tackling RAPT3 manifest regeneration. | `PYTHONPATH=. pytest tests/preprocess/test_locarna_msa_builder.py -k gap_columns_are_skipped` |
| 2025-09-29 | Implemented `LocarnaMsaBuilder` plus characterization tests covering alignment parsing, reliability masking, and consensus metadata; integrated default builder wiring for `msa` block. | `PYTHONPATH=. pytest tests/preprocess/test_locarna_msa_builder.py tests/preprocess/test_msa_features.py tests/training_services/test_dataset_augmented.py -q` |
| 2025-09-29 | Investigated LocARNA/MLocARNA toolchain: standalone `mlocarna` and RNAclust pipelines crash despite installing Perl modules. Captured failure logs and identified need to rebuild LocARNA 2.0.x with modern compilers or patch bundled scripts. | `PERL5LIB=$HOME/lib/perl LOCARNA_BIN=$HOME/bin mlocarna --threads=1 /tmp/test_multi.fa` → segfault; `RNAclust --fasta /tmp/test_multi.fa --dir /tmp/rnaclust_out --malig` with custom bin/env → fails (missing `locarna_p`, segfault). |
| 2025-09-29 | Added service-mode CLI regression exercising struct feature OFF/ON permutations across train/eval/sample CLIs, stubbing dataset/pipeline outputs to verify summary + artefact emission without touching real data. | `PYTHONPATH=. pytest tests/cli -q` |
| 2025-09-29 | Added service-mode structural-feature smoke tests (run_trainer_with_services) covering OFF vs ON permutations with stub pipeline outputs, ensuring summaries/logs populate without external binaries. | `PYTHONPATH=. pytest tests/smoke/test_struct_feature_smoke.py -q` |
| 2025-09-29 | Captured RAPT3 struct-feature benchmark runs (legacy trainer, 200 epochs) with ON/OFF `/usr/bin/time -v` logs; stored summaries under `artifacts/struct_cache/rapt3/benchmarks/20250929/summary.json` and updated performance notes. | `/usr/bin/time -v env PATH=$HOME/local/capr/bin:$HOME/local/rnaclust/bin:$PATH SELEX_RBM_STRUCT_FEATURE_STRICT=1 python -m selex_rbm.cli.train --config config/reference/rapt3_main_200.toml ...` |
| 2025-09-29 | Wired service-mode defaults to call CapR + RNAfold during per-base feature generation; toy smoke now reports `per_base_states=10` and StructFeaturePipeline writes combined tensors to cache. | `SELEX_RBM_TRAINER_SERVICES=1 python -m selex_rbm.cli.train --config config/tests/toy_smoke.toml --struct-features sequence,per_base --struct-cache-root artifacts/struct_cache/test_cache --no-config-copy` |
| 2025-09-29 | Measured standalone tool runtimes on 10-sequence sample via `scripts/performance/struct_feature_tool_probe.py`; RNAfold/CapR/locarna succeeded (<10 ms), RNAclust failed due to missing `MLocarna.pm`. Logs stored under `artifacts/struct_cache/tool_checks/20250929/`. | `python scripts/performance/struct_feature_tool_probe.py --num-seqs 10 --tag 20250929` |
| 2025-09-29 | Re-baselined structural-feature backlog, captured four-step execution plan, and aligned documentation for upcoming implementation phase. | Docs update only |
| 2025-09-29 | Hooked trainer services into the legacy `Result_*` artefact layout (shared helper + ArtifactManager) and persisted struct-feature metadata to `reports/summary.json`; expanded service regression tests. | `PYTHONPATH=. pytest tests/training/test_output_paths.py tests/training_services/test_dataset_augmented.py tests/preprocess/test_struct_feature_pipeline.py tests/preprocess/test_struct_feature_pipeline_strict.py tests/data/test_struct_feature_store.py` |
| 2025-09-29 | Added `enable_msa_consensus` toggle, consensus capture in the MSA builder/pipeline, CLI/config plumbing, and summary logging; refreshed targeted tests. | `PYTHONPATH=. pytest tests/config/test_struct_feature_config.py tests/cli/test_struct_feature_flags.py tests/preprocess/test_msa_features.py tests/preprocess/test_struct_feature_pipeline.py tests/preprocess/test_struct_feature_pipeline_strict.py tests/data/test_struct_feature_store.py tests/training_services/test_dataset_augmented.py` |
| 2025-09-29 | Created structural-feature pipeline golden fixtures and regression test to lock consensus serialization outputs. | `PYTHONPATH=. pytest tests/preprocess/test_struct_feature_pipeline_golden.py` |
| 2025-09-29 | Added command-runner abstraction and parallelisation toggles for structural-feature pipeline with CLI/config overrides; updated unit suite. | `PYTHONPATH=. pytest tests/preprocess/test_struct_feature_command_runner.py tests/preprocess/test_struct_feature_pipeline.py tests/preprocess/test_struct_feature_pipeline_strict.py tests/cli/test_struct_feature_flags.py tests/config/test_struct_feature_config.py` |
| 2025-10-02 | Added toy configs covering sequence / per-base / msa / all-ON permutations, updated docs with usage guidance, and locked behaviour via pytest. | `PYTHONPATH=. pytest tests/config/test_struct_feature_sequence_only.py tests/config/test_struct_feature_per_base_only.py tests/config/test_struct_feature_msa_only.py tests/config/test_struct_feature_all_enabled.py` |
| 2025-09-30 | Documented structural toolchain installation workflow, added verification script, and linked the operator prompt to the new guidance. | docs/structural_toolchain_installation.md; scripts/setup/verify_struct_tools.sh |
| 2025-10-01 | Ran CLI smoke suite with struct features OFF to confirm baseline output remains unchanged prior to ON-mode rollout. | `PYTHONPATH=. python tests/run_smoke_suite.py` |
| 2025-09-28 | Ran toy + RAPT3 tiny training benchmarks with new VRAM policy configs; captured timings and guard behaviour. | Python script invoking `Trainer(...)` for `toy_lowmem_policy` and `rapt3_tiny_smoke` |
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
