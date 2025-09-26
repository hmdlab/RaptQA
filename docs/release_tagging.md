# v0.3.0 Tag & Publish Runbook

_Last updated: 2025-09-26_

This runbook captures the exact sequence for cutting the `v0.3.0` tag, pushing
artefacts, and validating the release. Adapt environment paths as needed.

## 1. Prerequisites
1. **Clean working tree** — `git status -sb` must show no pending changes.
2. **Stakeholder approvals** — `docs/release_signoff.md` fully populated with
   names, dates, and evidence links.
3. **Fresh validations** (≤24 h before tagging):
   - `ruff check .`
   - `python -m black --check --fast .`
   - `mypy`
   - `PYTHONPATH=. pytest -q`
   - `PYTHONPATH=. python tests/run_smoke_suite.py`
   - `.github/workflows/gpu-smoke.yml` latest run succeeded with ≤10% VRAM delta.
4. **Packaging artefacts** — `dist/selex_rbm-0.3.0*` present and checksums
   recorded in `artifacts/release/0.3.0/sha256.txt`.

## 2. Tagging Procedure
```bash
# 1. Freeze version metadata (already at 0.3.0) and confirm credits
python -m pip install --upgrade build twine  # if not already installed

# 2. Rebuild artefacts to eliminate stale wheels
rm -rf dist build
python -m build
sha256sum dist/* > artifacts/release/0.3.0/sha256.txt

# 3. Smoke-test the rebuilt artefacts in a clean venv
python -m venv .venv_release
source .venv_release/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0
pip install dist/selex_rbm-0.3.0-*.whl
PYTHONPATH=. pytest -q
PYTHONPATH=. python tests/run_smoke_suite.py
deactivate

# 4. Tag and push
export TAG=v0.3.0
export TAG_MESSAGE="v0.3.0: modular CLI release"
git status -sb
# Ensure clean tree before tagging
GIT_TRACE=1 git tag -a "$TAG" -m "$TAG_MESSAGE"
git push origin "$TAG"
git push origin main

# 5. Publish artefacts (example: GitHub release)
gh release create "$TAG" dist/selex_rbm-0.3.0-* \
  --notes-file docs/release_notes_draft.md \
  --title "SELEX RBM $TAG"
```

> **Note:** If GitHub CLI (`gh`) is unavailable, upload artefacts manually via
> the Releases UI and paste the final `docs/release_notes_draft.md` content.

## 3. Verification After Tagging
1. Confirm the tag is visible: `git fetch --tags` on a fresh clone.
2. Download the wheel from the release page and verify checksum matches
   `artifacts/release/0.3.0/sha256.txt`.
3. Trigger the nightly CPU regression (`pytest` + smoke) and the GPU smoke
   workflow to ensure post-tag baselines remain green.
4. Update any downstream automation pointers (pip install targets, workflow
   refs) to use `v0.3.0`.

## 4. Rollback Plan
- If validation fails after tagging and before public announcement:
  1. Delete release assets but keep the tag private.
  2. `git tag -d v0.3.0` locally and `git push --delete origin v0.3.0`.
  3. Investigate the failure, document in `docs/development_plan.md`, and repeat
     this runbook once resolved.
- If issues arise after artefacts are public, publish a hotfix plan in
  `docs/development_plan.md` and prepare a `v0.3.1` release.

## 5. Post-Release Tasks
1. Archive `docs/development_plan.md`, `docs/release_notes_draft.md`,
   `docs/release_signoff.md`, and `docs/release_tagging.md` under
   `docs/archive/v0.3.0/`.
2. Create the v0.3.0 entry in any external changelog or knowledge base.
3. Switch the development branch version to `0.4.0-dev` in `pyproject.toml` and
   `selex_rbm/__init__.py` (if applicable).
4. Kick off the post-release backlog items outlined in the development plan.

---
For future releases, duplicate this file and adjust the version, commands, and
validation set accordingly.
