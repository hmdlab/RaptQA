# Shared Data Utility Plan (Objective B)

- **Status:** Draft (2025-09-27)
- **Owner:** uno (Training/Data WGs)
- **Related Objectives:** Development Plan Objective B – Data & Evaluation Integration Hardening
- **Scope:** Define the shared helpers and validation strategy needed to centralise dataset split
  handling, top-N sequence selection, and metadata validation ahead of the Objective B refactor.
- **Interface updates (2025-09-27):** `selex-rbm-train` に `--vram-threshold` / `--annealing-schedule` /
  `--single-beta` を追加。runtime セクションには `[runtime.vram_guard]` / `[runtime.annealing_schedule]` /
  `[runtime.single_beta]` が加わり、SingleBeta ワークフローの artefact は `Result_*/single_beta/`、
  テレメトリは `Result_*/telemetry/{vram_decisions,temperature_history}.jsonl` に保存される。

## 1. Background & Motivation

Training and evaluation flows manipulate SELEX dataset splits, sequence rankings, and metadata in
parallel but independent modules. Examples include:

- `selex_rbm/data.py` – owns `prepare_train_test_split`, `SplitManager`, and the JSON payload
  schema for split persistence.
- `selex_rbm/eval/services/dataset.py::load_split_artifacts` – re-derives train/test index sets and
  converts them into tensors for metric computation.
- `selex_rbm/eval/services/dataset.py::dataset_top_n_sequences` and
  `selex_rbm/training/reporting.py::print_top_n_patterns` – each reimplements top-N selection
  semantics for reporting, with subtle differences in sorting and tie-breaking.

Duplicated logic increases drift risk and blocks Objective B’s goal of sharing helpers between the
training and evaluation stacks. Before refactoring, we must freeze legacy semantics with
characterization tests so behaviour remains unchanged during extraction.

## 2. Existing Behaviour Inventory (to preserve)

### 2.1 Split Persistence & Reloading

- `prepare_train_test_split` creates `split_info.json` under `data_dir`, emitting sorted train/test
  sequence lists, metadata (seed, timestamps, dataset file names, test fraction), and version fields.
- Subsequent calls must detect existing files, print informative logs, and avoid re-shuffling the
  split.
- Evaluation expects the same JSON schema when `config.split_json` is provided or defaults to
  `data_dir / "split_info.json"`.
- Metadata currently trusts file contents – no validation guards exist to ensure the split matches the
  dataset on disk.

### 2.2 Top-N Sequence Selection & Weighting

- Evaluation path sorts candidate records by read count descending while retaining original dataset
  order for ties (Python sort stability).
- Training diagnostics rely on `torch.topk` outputs for both data and model distributions, emitting
  formatted text and bar plots.
- Legacy CLI scripts (`selex_rbm/legacy/*.py`) include additional top-N comparisons that prioritise
  read counts and allow configurable thresholds.
- Weighted metrics (AIS, pseudo-likelihood) use raw read counts as weights; when read counts are in
  log scale (`frequency_already_log`), evaluation converts them back to linear space.

### 2.3 Metadata & Integrity Checks

- `SplitMetadata` captures seed, creation timestamp, dataset_dir, dataset_files, and counts. Consumers
  do not verify that these fields match the dataset currently loaded.
- Training services log metadata but do not act on discrepancies.
- Evaluation derives aggregate counts (e.g., total final-round read count) without validating split
  coverage or ensuring every dataset record is assigned to either train or test.

## 3. Proposed Shared Module: `selex_rbm/data/shared.py`

| Helper | Responsibilities | Source of Truth | Notes |
|--------|------------------|-----------------|-------|
| `load_or_prepare_split(dataset, cfg)` | Wrap `prepare_train_test_split`, return train/test indices, sequence sets, and metadata; surface an integrity warning when metadata mismatches detected. | Port from `selex_rbm/data.py` + evaluation `_load_split_indices_and_seqs`. | Provide deterministic logging hooks; allow dependency injection for custom split paths (tests). |
| `validate_split_metadata(dataset, metadata)` | Confirm dataset file names, lengths, and round coverage align with metadata payload. | New helper building on `SplitMetadata`. | Should report warnings (not hard errors) to fit legacy expectations; return a structured report. |
| `top_n_sequences(dataset, indices, n, *, weights="read_count", tie_break="stable")` | Produce ranked sequence tuples reused by training/eval. | Merge `_get_top_n_sequences_from_indices` and training reporting logic. | Support both "data" and "model" ranking via parameterisation; expose tie-break strategy (default stable). |
| `aggregate_metric_samples(samples, weights)` | Materialise weighted/unweighted metrics for reporting. | Extracted from evaluation engine aggregation block. | Keeps AIS optional; returns `AggregatedMetrics` consumed by reporting pipeline. |
| `build_metric_table(top_n, single, potts)` | Format metric summary table for reporter output. | New evaluation reporting helper. | Uses pre-aggregated metrics + SEM values. |
| `compute_statistical_summary(...)` | Produce Shapiro, recommended tests, and (weighted) paired statistics. | New evaluation reporting helper. | Reuses legacy weighted t-test/Wilcoxon logic and ties into reporter tables. |
| `counts_tensor(dataset, indices, device)` | Thin wrapper over `build_data_counts_map_gpu` returning both tensor and aux maps. | Existing helper in `selex_rbm/data.py`. | Keep GPU caching semantics; centralise index iteration so evaluation/training share it. |
| `sequence_weight_vector(dataset, indices, *, log_space=False)` | Return weights as `torch.Tensor` or `np.ndarray` for metric weighting. | Derived from evaluation weighting logic. | Allow toggling log-space conversion; ensures consistent weighting across pipelines. |

All helpers should accept a `LoggerProtocol` or callable for logging to maintain current INFO/WARN
emission patterns.

## 4. Characterization Test Plan

Tests precede any refactor; they will live under `tests/data/` and `tests/eval/`.

1. **`tests/data/test_split_roundtrip.py`**
   - Use `data/toy_data_10/processed/counts`.
   - Remove existing `split_info.json` if created by the test; call `prepare_train_test_split` with
     fixed seed/test fraction.
   - Assert the JSON payload matches an expected snapshot (train/test counts, metadata fields).
   - Re-run and verify no new file is written (timestamp unchanged) and sequence sets remain stable.

2. **`tests/data/test_split_metadata_validation.py`**
   - Manually mutate metadata (e.g., tweak `dataset_files`, `num_train`).
   - Ensure `validate_split_metadata` reports mismatches without raising, capturing the exact fields
     flagged.
   - Confirm clean metadata produces a “pass” report.

3. **`tests/data/test_top_n_sequences.py`**
   - Derive a subset of indices with tied read counts to check stable ordering.
      - Compare helper output against shared evaluation helper (`dataset_top_n_sequences`) and
     training (`print_top_n_patterns`) reference values.
   - Verify optional weighting modes (data vs model frequencies) maintain existing formatting.

4. **`tests/eval/test_sequence_weight_vector.py`**
   - Validate that weights match evaluation’s current behaviour for log vs linear read counts.
   - Confirm shape/dtype compatibility with downstream metrics.

5. **Integration smoke (`tests/integration/test_eval_split_parity.py`)**
   - Run `EvaluationEngine` with toy config after wiring helpers to ensure summarised metrics and top-N
     outputs are identical to legacy snapshots (use text diff tolerance for floating point rounding).

All tests should clean up artefacts they create (split files, temp dirs) to avoid cross-test
contamination.

## 5. Migration Strategy (post-tests)

1. **Freeze Behaviour:** Merge the characterization tests while keeping existing modules untouched.
2. **Introduce Shared Module:** Add `selex_rbm/data/shared.py` with helper implementations that wrap
   existing functions. Re-export gradually via `selex_rbm/data.py` to avoid breaking imports.
3. **Adopt in Evaluation:** Switch `EvaluationEngine` to consume shared helpers behind a feature flag
   (or hidden config key) so we can compare outputs via tests.
4. **Adopt in Training:** Update `DatasetService` and reporting utilities to use shared helpers; keep
   logs identical to legacy output (case-sensitive comparisons in tests).
5. **Clean Up:** Remove duplicated private functions (e.g., `_get_top_n_sequences_from_indices`),
   ensuring docstrings and API surface are updated. Record the change in release notes once parity is
   proven.

## 6. Objective B Checklist (to be copied into development plan once executed)

- [ ] Characterization tests for split persistence, metadata validation, and top-N selection merged.
- [ ] Shared helper module (`selex_rbm/data/shared.py`) implemented with logging hooks.
- [ ] Evaluation engine updated to consume helpers; parity report stored under
      `artifacts/eval_parity/`.
- [ ] Training services and reporting migrated to helpers; trainer flag regression tests cover both
      legacy and shared paths.
- [ ] Documentation updated: `docs/rapt3_production_validation.md` (split workflow) and developer
      guide §3 (data helpers).
- [ ] Performance validation recorded in `docs/performance_notes.md` (toy + RAPT3).

## 7. Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Tie-breaking differences between `torch.topk` and Python sorting | Divergent top-N outputs in reports | Enforce explicit tie-break rules in helper and cover with tests using synthetic ties. |
| Split metadata drift (dataset files renamed) | Evaluation runs on stale splits | `validate_split_metadata` emits WARN and fallback to rebuilding split when configured. |
| Performance regression from additional helper abstractions | Longer data prep time | Cache expensive computations (e.g., counts tensor) and benchmark pre/post using toy + RAPT3 datasets. |

## 8. Open Questions

1. Should shared helpers accept a generic sequence weighting callable to support future objectives
   (e.g., simulated annealing metrics)?
2. Do we need backwards compatibility for legacy scripts that expect the old JSON schema without the
   validation summary field? (Proposed answer: keep schema identical; add validation report alongside
   metadata under a new key, gated by version number.)
3. Where should we surface validation warnings (stdout vs structured logger) so CI can gate on them?

## 9. Next Steps

1. Review this plan with Data/Eval WGs by 2025-09-29; capture feedback in `docs/work_notebook.md`.
2. Implement characterization tests (`tests/data/*`) and land them behind a dedicated PR.
3. Once tests are green, begin mechanical extraction into `selex_rbm/data/shared.py`, following the
   migration steps above.
4. Update `docs/development_plan.md` Objective B section with this checklist and progress entries.

---

### Implementation Notes (2025-09-27)

- ✅ `tests/data/test_shared_data_models.py`, `tests/data/test_shared_split_facade.py`,
  `tests/data/test_shared_topn_and_weights.py`, `tests/data/test_shared_errors.py` を追加し、shared
  helper の挙動 (split ラウンドトリップ、Top-N 安定性、例外ラップ) を固定。
- ✅ `tests/training_services/test_dataset_service.py` と `tests/eval/test_topn_integration.py` で既存
  モジュールが shared API を経由することを検証。`pytest` 実行例:
  `PYTHONPATH=. pytest tests/data/test_shared_* tests/training_services/test_dataset_service.py`
- ✅ `tests/training/test_reporting_shared.py` により `print_top_n_patterns*` が `TopNEntry`
  ベースで整形されることを確認し、出力フォーマットを更新した。
- ✅ `docs` 本ファイルを更新し、受入基準の検証コマンドを記録。
