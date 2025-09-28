# RFC: SingleBeta Workflow Requirements & Schema

- **Status:** Draft (2025-09-28)
- **Objective Link:** Development Plan Objective D – Single-Round SingleBeta Workflow
- **Owner:** Training WG (primary: uno)
- **Reviewers Requested:** Evaluation WG, QUBO WG, Documentation WG
- **Target Sign-off:** 2025-10-05 (prior to Objective D implementation start)

## 1. Context & Motivation

The v0.3.x training pipeline optimises for multi-temperature (BetaPotts) RBMs and assumes full
multi-round datasets. Downstream teams still require a lightweight *SingleBeta* workflow that trains a
single-temperature RBM on a specified SELEX round, then reuses the existing evaluation, sampling, and
QUBO modules. Legacy scripts provided this capability, but the modular training services do not yet
cover it. Objective D formalises the SingleBeta flow so it is:

- **Configurable** via TOML/CLI without bespoke scripts.
- **Observable** with harmonised artefacts (metrics, samples, QUBO prep) stored under
  `Result_*/single_beta/`.
- **Compatible** with evaluation notebooks and enrichment analysis built for the modular stack.

This document captures the requirements, schema, acceptance metrics, and open questions for the
SingleBeta workflow before implementation work begins.

## 2. Scope

### In Scope

- Runtime/config schema for selecting a single SELEX round and the associated counts file.
- CLI affordances (`--single-beta`) and TOML overrides (`[runtime.single_beta]`).
- Definition of the orchestrated stages (train → eval → sample → qubo) and their required inputs.
- Output artefact structure and naming (JSON/Markdown summaries, metrics tables, sample CSVs).
- Validation criteria and automated tests required for Objective D sign-off.

### Out of Scope

- Changes to learning algorithms beyond restricting to a single temperature (`SingleTemperatureRBM`).
- New evaluation metrics or plotting tooling (reuse existing modules).
- End-to-end pipeline automation (e.g., scheduling, notifications) outside of artefact generation.

## 3. User Stories & Requirements

1. **CLI invocation** – As an operator, I can run
   `python -m selex_rbm.cli.train --config <cfg> --single-beta R6` to train a single-round model.
   - Must accept `--single-beta` independent of other overrides (resume, annealing, etc.).
   - When present, the runtime config gains a `single_beta` stanza with sane defaults.
2. **Config-only invocation** – As a notebook / CI job, I can set the following keys in TOML:
   ```toml
   [runtime.single_beta]
   round_id = "R6"
   input_counts_path = "./data/RAPT3/processed/counts"
   output_suffix = "R6"
   inherit_eval = true
   ```
   and achieve the same behaviour without CLI flags.
3. **Artefact layout** – Running the SingleBeta pipeline produces:
   - `Result_<suffix>/single_beta/single_beta_summary.json`
   - `Result_<suffix>/single_beta/single_beta_summary.md`
   - Stage-specific outputs (metrics, sample CSVs, QUBO drafts) co-located under predictable
     subdirectories, each tagged with the supplied `round_id`.
4. **Evaluation compatibility** – The evaluation step reuses `selex_rbm.cli.eval` internals and writes
   metrics identical in schema to the multi-β flow. Consumers should be able to diff against baseline
   multi-round runs.
5. **Sampling + QUBO compatibility** – Generated samples feed existing enrichment tooling; QUBO export
   matches the schema produced by `python -m selex_rbm.cli.qubo` when pointed at the same checkpoint.
6. **Observability** – Summary files include:
   - `run_id` (propagated from training context when present).
   - Metrics per stage (epochs completed, evaluation scores, sample counts, QUBO stats).
   - Timestamp and notes capturing whether stages were inherited (see §4.3).
7. **Error handling** – Missing `round_id` or non-existent `input_counts_path` surfaces clear errors
   before training begins. If downstream stages inherit existing outputs (`inherit_eval = true`) but
   the required artefacts are absent, the workflow must fail fast with actionable messaging.

## 4. Detailed Design

### 4.1 Configuration Schema

`SingleBetaRuntimeConfig` already exists with the following fields:

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `round_id` | `str?` | `None` | Required to enable the workflow. CLI `--single-beta` populates this. |
| `input_counts_path` | `str?` | `None` | Directory containing round counts (`*_Result_Counts.csv`). Defaults to `data.data_dir` when omitted; validated for existence. |
| `output_suffix` | `str?` | `None` | Suffix appended to `Result_*/` directory. Defaults to `round_id` if unset. |
| `inherit_eval` | `bool` | `True` | When true, evaluation stage can reuse existing metrics/summaries if available; otherwise force fresh runs. |

**Required additions:**

- Documentation in this RFC and developer guide describing how defaults are resolved.
- Optional overrides for evaluation/sampling config references if future requirements emerge (defer
  implementation unless stakeholders request).

### 4.2 CLI & Service Integration

- `selex_rbm.cli.train` continues to parse `--single-beta` and fills
  `RuntimeConfig.single_beta.round_id` (already implemented).
- `training/services/orchestrator.py` will:
  1. Resolve `input_counts_path` (default to `data.data_dir`).
  2. Use `SingleBetaWorkflowAdapter` with four callables:
     - `train_callable` → returns epochs summary and ensures the SingleTemperatureRBM checkpoint is
       available under `Result_<suffix>/checkpoints/`.
     - `eval_callable` → invokes `selex_rbm.cli.eval` internals with SingleBeta context (inherits full
       eval when `inherit_eval` true, otherwise forces recalculation).
     - `sample_callable` → executes `selex_rbm.cli.sample` with a dedicated config derived from the
       training output.
     - `qubo_callable` → runs `selex_rbm.cli.qubo` (or equivalent shared helper) to produce the QUBO
       artefacts.
  3. Collect metrics from each stage and write summary artefacts via
     `write_single_beta_summary` (already in place but currently fed with placeholder data).

### 4.3 Stage Behaviour

| Stage | Input | Output | Notes |
|-------|-------|--------|-------|
| `train` | `TrainingConfig`, `round_id` | `SingleTemperatureRBM` checkpoint, epochs summary | Training must disable BetaPotts-specific branches (no multi-β schedule, `use_E=False`, etc.). |
| `eval` | Checkpoint path, counts CSV | Metric tables (`metrics_summary.csv`, JSON) | Should reuse evaluation services; `inherit_eval` allows skipping heavy recomputation if artefacts already exist. |
| `sample` | Checkpoint, counts | Sample CSVs under `single_beta/samples/` | Uses annealing/Gibbs samplers with default budgets (configurable). |
| `qubo` | Checkpoint, counts | QUBO JSON/CSV under `single_beta/qubo/` | Must ensure SingleTemperatureRBM parameters satisfy QUBO builder assumptions. |

### 4.4 Artefact Structure

```
Result_<output_suffix>/
├── checkpoints/
│   └── single_beta_epoch_<N>.pth
├── single_beta/
│   ├── single_beta_summary.json
│   ├── single_beta_summary.md
│   ├── eval/
│   │   └── metrics_topN.csv
│   ├── samples/
│   │   └── top_sequences_round_<round_id>.csv
│   ├── qubo/
│   │   └── qubo_results_round_<round_id>.json
│   └── logs/
│       └── single_beta_pipeline.log
└── training/
    └── ... (shared diagnostics)
```

*Log directory optional but recommended for troubleshooting.*

### 4.5 Acceptance Metrics & Exit Criteria

Objective D is considered complete when the following hold:

1. **Integration tests** – New tests cover:
   - `tests/integration/test_single_beta_cli.py` driving the CLI on `config/tests/toy_single_beta.toml`.
   - `tests/training_services/test_single_beta_pipeline.py` mocking downstream callables and verifying
     artefacts + metrics.
2. **Reference run** – `python -m selex_rbm.cli.train --config config/tests/toy_single_beta.toml --single-beta R6`
   produces a summary where:
   - Train stage reports requested vs completed epochs.
   - Eval stage metrics match the existing top-N fixtures (tolerance 1e-4 on enrichment scores).
   - Sample stage emits Top-200 CSV consistent with Gibbs baseline (document acceptance gap).
   - QUBO stage emits JSON including energy histogram and penalty coefficients.
3. **Documentation** – `docs/README.md`, `docs/developer_guide.md`, and `docs/performance_notes.md`
   describe how to use and validate the SingleBeta workflow, including limitations vs multi-β runs.
4. **Telemetry** – Development plan progress log references the reference run with command lines and
   artefact locations.
5. **CI coverage** – Add a lightweight CI job (nightly) running the toy SingleBeta config to ensure
   regressions surface quickly. Optional for MVP but recommended before GA.

### 4.6 Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Training shortcuts break parity | Medium | Ensure SingleBeta toggles reuse existing services with explicit tests comparing key metrics to multi-β baselines. |
| Counts directory missing/partial | High | Validate inputs up front and abort with actionable error messages. Provide helper script to generate required counts. |
| Artefact naming diverges from legacy expectations | Low | Document structure here and align integration tests to enforce schema. |
| Runtime blow-up on CPUs | Medium | Allow sampler/eval stages to reuse `inherit_eval` + lower budgets; document recommended configs. |

## 5. Implementation Checklist

- [ ] Add config template `config/tests/toy_single_beta.toml` (and production-ready example).
- [ ] Extend orchestrator to wire real evaluation/sampling/qubo callables into
      `SingleBetaWorkflowAdapter`.
- [ ] Update `write_single_beta_summary` usage to include stage status + durations.
- [ ] Implement artefact writers for sample/QUBO outputs under `single_beta/`.
- [ ] Add integration/unit tests described in §4.5.
- [ ] Update documentation set once implementation lands.

## 6. Open Questions

1. Do we need a separate sampler budget for SingleBeta (e.g., default 10k samples instead of 50k)?
2. Should evaluation reuse existing reference metrics when `inherit_eval = true`, or always recompute
   to capture drift? Proposal: default true (reuse) with CLI flag `--single-beta-fresh-eval` to force rerun.
3. Are additional downstream consumers (e.g., motif clustering) expecting artefacts beyond eval/sample/
   QUBO? If so, capture requirements before implementation.

---
Please leave comments inline or via PR review. Once approved, update the development plan status box
and begin Objective D implementation according to the checklist.
