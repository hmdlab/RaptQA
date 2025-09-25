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
| **4. Performance & Behaviour Parity** | Match legacy throughput / outputs on GPU + CPU. | 🟡 In progress | Persistent buffer shard workstream pending. |
| **5. Release Preparation** | Final onboarding docs, release checklist, packaging. | 🔴 Not started | Kick off once Phase 3/4 acceptance met. |

## Current Focus (2025-09-25)
1. Finalise documentation refresh (docs/README.md, developer guide, plan) so onboarding and legacy migration guidance are consistent with refactored CLIs. _Acceptance_: redundant sections removed, cross-links verified, and progress logged. _Status_: docs/README.md re-synced with plan/developer guide on 2025-09-25; monitor developer guide drift as CLI evolves.
2. Close out Phase 4 GPU memory parity by implementing and validating persistent buffer shard handling for recycled caches. _Acceptance_: reproducible training runs show ≤10% VRAM delta vs legacy and tests cover recycling toggles once GPU CI is available.
3. Stage Phase 5 release preparation: define release checklist scope, capture outstanding validation (integration test for `main.recycle_gpu_sampling_caches`) and document owners / dependencies.

## Remaining Work Breakdown
### Phase 3 – Cleanup, Hardening & Documentation
- [x] Merge docs/README.md restructure once cross-checked with development plan and developer guide. (2025-09-25)
- [ ] Complete legacy surface audit: confirm remaining `selex_rbm.legacy` shims emit deprecation guidance and identify removal date in docs.
- [ ] Refresh public docs after each major CLI change (ensure release notes draft stays current).

### Phase 4 – Performance & Behaviour Parity
- [ ] Implement persistent buffer shard recycling (successor to "Phase 4 follow-up" backlog). Document configuration toggles and default behaviour.
- [ ] Add integration test (GPU-enabled) that executes trainer with `main.recycle_gpu_sampling_caches=true` once GPU CI resources are available; add deterministic seed documentation.
- [ ] Monitor heavy logging cost: capture updated benchmarks post-buffer work and publish in `docs/performance_notes.md`.

### Phase 5 – Release Preparation
- [ ] Draft v0.3.0 release checklist (artifacts, configs, documentation sign-off, regression evidence).
- [ ] Prepare migration guide appendix summarising legacy → modular CLI mapping.
- [ ] Plan smoke + regression suite cadence for post-release maintenance.

## Post v0.3.0 Backlog (Scheduled)
- **Training pipeline modularisation (kick-off 2025-10-06):** Split `Trainer` into service-focused modules, add per-service unit tests, and document naming/architecture updates before wider refactors.
- **Data & evaluation helper unification (target 2025-10-09):** Extract shared split/top-N helpers, rewire training/eval consumers, and add regression coverage plus developer guide notes.
- **Sampler scalability & VRAM fallback (target 2025-10-13):** Implement automatic GPU fallback/chunking with observability and low-memory regression tests; capture guidance in performance notes.
- **Single-round SingleBeta workflow (target 2025-10-16):** Define requirements, extend CLI/config support, add toy_data_10 integration tests, and document limitations vs multi-β flow.

## Recently Completed
- **2025-09-25:** Synced `docs/README.md` with development/developer guides, cleaned numbering, and reinforced cross-links.
- **2025-09-25:** Reorganised this development plan for clarity (phase summary, active objectives, concise backlog).
- **2025-09-24:** Added GPU sampling cache recycling with lazy reuse, updated performance notes, and confirmed repo sync.
- **2025-09-23:** Restored vectorised pseudo-likelihood kernels, profiled RAPT3/CDga7 throughput (0.091 s/epoch steady), and updated RAPT3 validation notes.

## Risks & Follow-ups
- GPU integration test coverage for cache recycling remains outstanding; prioritise once CI GPU resources are confirmed.
- Ensure release documentation highlights that `main.recycle_gpu_sampling_caches` defaults to `false` to avoid surprise memory usage changes.

## Progress Log
| Date | Work | Validation / Notes |
|------|------|--------------------|
| 2025-09-25 | Restored post v0.3.0 backlog section to capture scheduled refactors. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Synced `docs/README.md` with development/developer guides; updated legacy timeline notes. | `ruff check .`, `python -m black --check --fast .`, `mypy`, `python -m unittest discover tests`, `python tests/run_smoke_suite.py`. |
| 2025-09-25 | Restructured `docs/development_plan.md` (this edit) to reflect active roadmap and backlog. | Docs only; no code/tests affected. |
| 2025-09-24 | Implemented GPU sampling cache recycling & VRAM playbook. | `python -m unittest`, `tests/run_smoke_suite.py`, lint/type suite green. |
| 2025-09-23 | Restored vectorised pseudo-likelihood, reprofiled RAPT3/CDga7 jobs, updated performance docs. | `ruff check .`, `black --check --fast`, `mypy`, `python -m unittest`, `tests/run_smoke_suite.py`. |
| 2025-09-22 | Completed Phase 2 modularisation (eval/sampling/qubo/analysis) and repo-wide typing/linting. | Same validation stack as above, smoke suite on `toy_data_10`. |
| 2025-09-21 | Finalised Phase 1 trainer extraction; introduced config/artifact/sampling services. | Smoke + unit tests on `toy_data_10`. |
| 2025-09-20 | Established unified plan and froze legacy baseline fixtures. | `tests/run_smoke_suite.py` reference run stored. |

(追加の作業が発生した場合は、必ず本ログに日付と検証内容を追記してください。)
