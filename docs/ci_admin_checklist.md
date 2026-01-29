# CI Admin Checklist

_Last updated: 2026-01-29_

This checklist captures the admin-only steps needed to fully enable CI
quality gates and GPU smoke coverage. Use it when coordinating with
repository administrators or infra owners.

## 1. GPU Runner Registration (self-hosted)
Goal: enable `gpu-smoke` to execute on real hardware instead of queueing.

Checklist:
1. Provision a GPU host with CUDA 12.x and compatible drivers.
2. Install a Python 3.11 runtime and create a dedicated runner user.
3. Install the GitHub Actions runner as a service.
4. Register the runner with labels: `self-hosted`, `gpu` (optional: `cuda`).
5. Validate runner presence:
   - `gh api /repos/hmdlab/RaptQA/actions/runners` (admin permission required)
6. Manually trigger the workflow after registration:
   - `gh workflow run gpu-smoke --ref main`
7. Confirm the job ran on the GPU runner and the probe produced artifacts:
   - `artifacts/gpu_smoke/<timestamp>/probe_summary.json`

## 2. Branch Protection / Required Checks
Goal: enforce consistent quality gates on `main`.

Checklist:
1. Enable branch protection for `main`.
2. Require status checks before merging:
   - `ci`
   - `eval-smoke`
   - `singlebeta-smoke`
   - `nightly-cpu`
   - `gpu-smoke` (only after GPU runner is active)
3. Require branches to be up to date before merge.
4. Confirm Actions allowlist / SHA pinning policies match repo policy.
5. Validate configuration (admin):
   - `gh api /repos/hmdlab/RaptQA/branches/main/protection`
     (requires GitHub Pro or public repo)

## 3. MSA (mlocarna) Policy Decision
Goal: stabilize expectations for the MSA pass in smoke tests.

Options:
- **Enable**: install mlocarna on CI runners and dev environments.
  - Ensure `tests/run_smoke_suite.py` MSA pass completes successfully.
- **Formal skip**: document skip condition and treat it as expected.
  - Record skip in `docs/release_report.md` and in CI notes.

## 4. Evidence Capture
Goal: keep the audit trail minimal and useful.

Checklist:
1. Record the first successful GPU smoke run in `docs/release_report.md`.
2. Store the drift baseline timestamp and justification.
3. Log only meaningful CI changes in `docs/development_plan.md`.

## 5. Escalation / Blocker Tracking
If any item is blocked:
1. Record the blocker in `docs/development_plan.md` progress history.
2. Identify the responsible owner (infra/admin) and expected resolution.

## Appendix: Admin Request Template

Use the following template when requesting admin or infra support.

```
Subject: CI admin help requested for GPU smoke + branch protection

Repo: hmdlab/RaptQA
Branch: main

1) Self-hosted GPU runner registration
   - Labels: self-hosted, gpu (optional: cuda)
   - Verify: gh api /repos/hmdlab/RaptQA/actions/runners

2) Branch protection / Required Checks
   - Required checks: ci, eval-smoke, singlebeta-smoke, nightly-cpu
   - Add gpu-smoke after GPU runner is active
   - Verify: gh api /repos/hmdlab/RaptQA/branches/main/protection

Notes:
- Branch protection API currently returns 403 (plan/admin restriction).
- GPU smoke is blocked because runner count is 0.

Thank you.
```

## Appendix: Admin Request Template

Use the following template when requesting admin or infra support.

```
Subject: CI admin help requested for GPU smoke + branch protection

Repo: hmdlab/RaptQA
Branch: main

1) Self-hosted GPU runner registration
   - Labels: self-hosted, gpu (optional: cuda)
   - Verify: gh api /repos/hmdlab/RaptQA/actions/runners

2) Branch protection / Required Checks
   - Required checks: ci, eval-smoke, singlebeta-smoke, nightly-cpu
   - Add gpu-smoke after GPU runner is active
   - Verify: gh api /repos/hmdlab/RaptQA/branches/main/protection

Notes:
- Branch protection API currently returns 403 (plan/admin restriction).
- GPU smoke is blocked because runner count is 0.

Thank you.
```
