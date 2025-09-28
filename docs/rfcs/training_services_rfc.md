# RFC: Training Pipeline Service Modularisation

- **Status:** Draft (2025-09-26)
- **Owner:** Training WG (primary: uno)
- **Reviewers Requested:** Ops WG, Documentation WG
- **Related Objectives:** Development Plan Objective A (v0.4.0)
- **Target Merge:** 2025-10-17 (post-review, pre design freeze)

## 1. Context & Motivation

The current training stack concentrates orchestration, sampling, metric collection, diagnostics, and
I/O inside `selex_rbm/training/engine.py` (~2010 LOC). Supporting modules (sampling/metrics/plots)
share concerns across workflows and embed VRAM heuristics directly into GPU kernels. This structure:

1. Blocks testability — only the CLI entry (`selex_rbm.cli.train`) exercises the training loop.
2. Couples unrelated features (checkpointing, plotting, evaluation hooks) via side effects.
3. Multiplies maintenance cost — evaluation and legacy code must re-implement similar helpers.
4. Increases risk of GPU regressions — heuristics are hard-coded rather than encapsulated.

Objective A requires us to introduce a service-oriented layout so training orchestration can evolve
independently while retaining behaviour and performance parity with the 0.3.0 release.

## 2. Goals & Non-Goals

### Goals
- Extract composable services for dataset preparation, sampler control, pretraining, main loop
  coordination, and diagnostics, each with a narrow interface.
- Preserve CLI/user-facing behaviour (config schema, logs, artefacts, metrics) with no regression.
- Provide a clear feature-flagged migration path so we can flip between old and new pipelines.
- Reduce duplication with evaluation stack and prepare shared helpers for Objective B.
- Codify VRAM fallback and RAPT3 validation hooks to protect performance on GPU clusters.

### Non-Goals
- Rewriting learning algorithms or changing hyperparameter semantics.
- Removing legacy shims (`selex_rbm.legacy.*`) — that remains deferred to post-v0.4.0.
- Implementing simulated annealing sampler (handled under Objective C, though interfaces align).
- Refactoring CLI argument parsing (beyond toggles needed for the feature flag).

## 3. Proposed Architecture

```
+---------------------------+      +---------------------+
| Trainer Orchestrator     |----->| DatasetService      |
| (feature-flag aware)     |      | - load_config       |
|                           |      | - build_dataloaders |
|                           |      +---------------------+
|  +---------------------+  |      +---------------------+
|  | SamplerService      |<------- | MainLoopService     |
|  | - gibbs_step()      |  |      | - run_epochs()      |
|  | - manage_cache()    |  |----->| - hook_invocations  |
|  | - vram_guard()      |  |      +---------------------+
|  +---------------------+  |              |
|          |                |              v
|  +---------------------+  |      +---------------------+
|  | PretrainService     |  |      | DiagnosticsService  |
|  | - warmup_phases()   |  |      | - metrics/plots     |
|  | - checkpoint_stage()|  |      | - reporting         |
|  +---------------------+  |      +---------------------+
|                           |
+---------------------------+
```

### Modules & Interfaces

| Service | File | Responsibilities | Key Public API |
|---------|------|------------------|----------------|
| DatasetService | `training/services/dataset.py` | Config resolution, dataset caching, DataLoader construction, augmentations. | `build_context(config, device) -> DatasetContext` |
| SamplerService | `training/services/sampler.py` | CD/Gibbs stepping, persistent chains, VRAM heuristics, CPU fallback. | `step(model, batch, ctx) -> SampledBatch` |
| PretrainService | `training/services/pretrain.py` | Optional pretrain loops, checkpoint staging, hyperparameter sweeps. | `maybe_pretrain(model, ctx) -> None` |
| MainLoopService | `training/services/main_loop.py` | Epoch/phase iteration, gradient steps, calling sampler/diagnostics. | `run(model, services, ctx) -> TrainingResult` |
| DiagnosticsService | `training/services/diagnostics.py` | Metric aggregation, plot generation, summary logging. | `collect(model, ctx, step_info) -> Diagnostics` |

Each service receives a `TrainingContext` data class (shared via `training/services/context.py`) that
encapsulates static config, dataset handles, device placement, and hooks for evaluation.

## 4. Migration Strategy

1. **Phase 0 – Scaffolding (week of 2025-09-29):**
   - Introduce `training/services/` package with dataclasses and no-op implementations.
   - Wire trainer orchestrator feature flag (`TRAINER_SERVICES_V1`) reading from config/env.
   - Add unit tests verifying orchestrator selects legacy path when flag disabled.

2. **Phase 1 – Dataset & Sampler Extraction (week of 2025-10-06):**
   - Move dataset/TOML logic out of `engine.py` into DatasetService.
   - Port Gibbs CD loop into SamplerService with VRAM guard.
   - Add unit tests for service interfaces (`tests/training_services/test_dataset.py`, etc.).
   - Run RAPT3 short smoke (≤50 epochs) on GPU to confirm parity; log in performance notes.

3. **Phase 2 – Diagnostics & Main Loop (week of 2025-10-13):**
   - Split metric accumulation and reporting into DiagnosticsService.
   - Encapsulate epoch control flow inside MainLoopService.
   - Ensure pretrain remains optional; extract to dedicated service once baseline passes.

4. **Phase 3 – Default Flip & Cleanup (post-v0.4.0 design freeze):**
   - After tests and telemetry confirm parity, switch flag default to new services.
   - Deprecate legacy path for removal in v0.5.0; update developer documentation.

## 5. Compatibility & Performance Assurance

- **Config Stability:** All existing config keys remain valid. A new optional `[trainer]` flag
  (`use_services = true`) enables the modular path. CLI addition: `--trainer-services` alias.
- **Artefact Parity:** Checkpoint layouts, metrics CSVs, JSON diagnostics remain unchanged; service
  path must emit identical schema. Add regression tests comparing snapshot outputs.
- **GPU/VRAM Safeguards:** SamplerService centralises VRAM threshold logic in
  `selex_rbm/training/heuristics.py`, enforcing ≥256 MiB of headroom, ≥10% slack, and an absolute
  128 MiB guard. Decisions emit structured warnings (free/required/safety) and feed the existing
  memory debug channel (`log_cuda_memory`). VRAM fallback uses the shared
  `random_one_hot_sequences` helper to ensure reproducibility. Operators can tune these thresholds via
  `[runtime.sampler_memory]` in TOML, and `[runtime.vram_guard].chunk_candidates` now controls chunked
  `build_data_counts_map_gpu` execution when counts tensors near the guard threshold.
- **RAPT3 Validation:** For every service milestone, execute `python -m selex_rbm.cli.train --config
  config/rapt3/production.toml --epochs 50 --trainer-services` on a production-equivalent GPU (V100 or
  higher). Record throughput, VRAM peak, and metric diffs (<1e-4 tolerance) in
  `docs/performance_notes.md` and link from the development plan progress log.

## 6. Test Plan

| Layer | Tests | Notes |
|-------|-------|-------|
| Unit | `tests/training_services/test_dataset.py` (config to context), `test_sampler.py` (CD steps, VRAM guards via monkeypatch), `test_main_loop.py` (mock sampler/diagnostics). | Use property-based tests where feasible for sampler invariants. |
| Integration | `tests/training/test_trainer_services_flag.py` to run CLI with/without services on toy dataset. | Compare outputs (checksums) to baseline fixture. |
| Performance | RAPT3 smoke (≤50 epochs) and toy_data_10 quick run on GPU + CPU; record metrics. | Mandatory before enabling flag by default. |
| Regression | Snapshot tests for diagnostics artefacts (plots, summaries) ensuring identical file set. | Use pytest snapshot plugin with deterministic seeds. |

All new services inherit existing seed initialisation via `selex_rbm.utils.init_seed`.

## 7. Documentation & Communication

- Update `docs/README.md` architecture section with a service map diagram.
- Extend `docs/developer_guide.md` §2 to detail service interfaces and toggles.
- Add migration checklist to `docs/release_notes_draft.md` for teams adopting the new trainer.
- Communicate flag availability in weekly status email (Operational Stabilisation cadence).

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Service flag divergence | Behaviour drift between old/new paths | Shared regression tests that run both code paths and diff outputs. |
| VRAM fallback regression | Potential slowdown on small GPUs | Performance baseline suite + explicit logging, ability to disable fallback per config. |
| Documentation lag | Confusing onboarding | Block Objective A completion until docs merged; track in development plan. |
| Review bandwidth | RFC stalls past deadline | Request async comments by 2025-10-01, schedule live review 2025-10-02. |

## 9. Timeline

| Date | Milestone |
|------|-----------|
| 2025-09-29 | RFC feedback incorporated, status -> In Review |
| 2025-10-03 | Formal approval from Training/Ops/Docs WGs |
| 2025-10-06 | Dataset/Sampler services merged behind flag |
| 2025-10-13 | Main loop/diagnostics extraction merged |
| 2025-10-17 | Feature flag default evaluation (toggle decision) |

## 10. Reviewer Checklist

Reviewers should confirm:
- [ ] Service interfaces cover existing responsibilities without hidden coupling.
- [ ] Migration plan ensures safe fallback to legacy path.
- [ ] RAPT3 validation strategy is adequate and scheduled.
- [ ] Documentation updates are enumerated and owned.
- [ ] Testing matrix (unit/integration/performance) is complete.
- [ ] Timeline is realistic and matches resourcing.

Feedback should be recorded via PR comments or `docs/work_notebook.md` meeting notes. Once the
checkboxes are satisfied, update development plan Objective A to reflect RFC approval.
