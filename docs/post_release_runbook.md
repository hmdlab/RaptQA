# Post-Release Operations Runbook (v0.3.0 ➜ v0.4.0 Cycle)

_Last updated: 2025-09-26_

This runbook defines the operational steps to execute immediately after cutting a
release tag. Adapt the timelines if the release cadence changes.

## A. Immediately (Release Day)
1. **Verify published artefacts**
   - Download wheels/tarballs from the release page and check against
     `artifacts/release/0.3.0/sha256.txt`.
   - Install the wheel in a clean environment and run
     `PYTHONPATH=. pytest -q` + `PYTHONPATH=. python tests/run_smoke_suite.py`.
2. **CI health check**
   - Confirm the latest `.github/workflows/gpu-smoke.yml` run succeeded and store
     the probe path in `docs/development_plan.md` (Progress Log).
   - Ensure nightly CPU regression (`pytest` + smoke) completed after the tag.
3. **Communications**
   - Share release link and highlights with the team (Slack/email template).
   - Update external changelog/knowledge base if applicable.

## B. Week 1 After Release
1. **Telemetry review**
 - Collect GPU smoke artefacts from the scheduled jobs, diff against
    `docs/memory_probes/2025-09-26_recycle_on_probe.json`.
  - Check `artifacts/nightly/YYYYMMDD/` for failures and triage open issues. If the directory is missing, run `python scripts/ci/run_nightly_cpu_regression.py` locally or trigger the `nightly-cpu` workflow to regenerate and investigate why automation failed.
  - Audit retention by running `python scripts/ci/nightly_retention.py --retention-days 14 --json` (use `--apply` when pruning old artefacts).
2. **Backlog grooming**
   - Move unstarted v0.3.0 items into the v0.4.0 backlog.
   - Prioritise Phase 4 follow-ups (training modularisation, sampler scaling).
3. **Documentation sync**
   - Archive the release docs (done for v0.3.0 under `docs/archive/v0.3.0/`).
   - Update `pyproject.toml` and any `__version__` strings to the new
     development version (completed: 0.4.0-dev).

## C. Ongoing (v0.4.0 Cycle)
1. **Cadence**
   - Continue nightly CPU tests and Tue/Fri GPU smoke; log significant deltas in
     `docs/development_plan.md`.
   - Run monthly performance validation on RAPT3 (heavy config) per
     `docs/developer_guide.md` §3.1.
2. **Issue triage**
   - Track customer/partner feedback from the release in an issue tracker; add
     action items to the development plan.
3. **Metrics**
   - Record throughput/VRAM changes after major refactors in
     `docs/performance_notes.md` with dates and configs.

## D. Pre-Planning for v0.4.0 Scope (Target Kick-off: 2025-10-03)
1. Conduct a design review for the training modularisation workstream:
   prepare sequence diagrams, identify service boundaries, and collect feedback.
2. Outline acceptance criteria for the SingleBeta pipeline (input assumptions,
   output compatibility, regression tests) and circulate for sign-off.
3. Define success metrics for sampler scalability (e.g., acceptable CPU fallback
   throughput, VRAM thresholds) and encode them as tests or probes.

### D.1 SingleBeta Operational Checks
- **Weekly (Mon)** — Run `python -m selex_rbm.cli.train --config config/tests/toy_single_beta.toml --single-beta R6 --device cpu` on a CI host. This lightweight probe validates stage wiring and produces artefacts under `artifacts/single_beta/<timestamp>/`.
  - Automation: GitHub Actions workflow `singlebeta-smoke.yml` calls `python scripts/ci/run_single_beta_smoke.py --config config/tests/toy_single_beta.toml --round-id R6 --device cpu` and uploads `config/tests/Result_R6/single_beta/`.
- **Monthly (first business day)** — Execute a production-adjacent SingleBeta run using the latest RAPT3 counts. Record summary metrics, sample overlap, and QUBO outputs in `docs/performance_notes.md` and archive artefacts under `artifacts/single_beta/prod/<YYYYMM>/`.
- **Telemetry capture** — After each run, append the command, artefact path, and observed statuses (`completed`/`inherited`) to `docs/development_plan.md` Progress Log. Investigate any `failed`/`skipped` stages and document remediation.
  - Use `python scripts/ci/run_single_beta_smoke.py --config ... --round-id ... --device ...` when running manually to enforce summary validation.
- **Acceptance thresholds** — Flag the run for investigation when any of the following holds:
  1. Weighted top-50 reconstruction error increases by >10% vs. the latest multi-β baseline (captured in performance notes).
  2. Unique sample ratio falls below 0.95 for the single-β sampler.
  3. QUBO stage returns <150 solutions or fails to annotate neighbours.
  4. Any stage reports `failed`/`skipped` in `single_beta_summary.json`.

- **Reporting template** — Update `docs/performance_notes.md` with:
  - Command executed and timestamp.
  - Summary of metrics vs. thresholds (e.g., recon error delta, unique sample ratio).
  - Artefact root path.
  - Follow-up actions when thresholds are exceeded.

Maintain this runbook alongside `docs/development_plan.md`. Update sections when
processes change or new tooling becomes available.
