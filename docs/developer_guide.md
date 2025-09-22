# Developer Guide

This document captures day-to-day guidance for extending the SELEX RBM code base.

## 1. Core Principles

1. **Modular boundaries first.** New functionality should slot into the existing package
   structure (`selex_rbm/training`, `selex_rbm/eval`, `selex_rbm/analysis`, …). Avoid
   reintroducing monolith-style modules.
2. **Strict configuration flow.** Use the dataclasses in `selex_rbm/training.config`
   (and analogous modules for other workflows) to validate inputs. CLIs should only
   mutate configuration via the provided helper functions.
3. **Artifact determinism.** Write files exclusively through `ArtifactManager` (training)
   or future equivalents in other workflows so downstream tooling can rely on a stable
   directory layout.
4. **Testing before commits.** Run `python -m unittest discover tests` and
   `python tests/run_smoke_suite.py` prior to staging changes. The smoke suite verifies
   that training, evaluation, QUBO generation, and analytics still compose correctly on the
   toy dataset.
5. **Small, frequent commits.** Follow the cadence noted in
   `docs/refactoring_plan.md`: commit and push as soon as you finish a cohesive subtask with
   green tests.

## 2. Adding Features

1. Sketch the change against the roadmap in `docs/refactoring_plan.md`. If scope shifts,
   update the document before coding so future sessions stay aligned.
2. Implement the feature inside the appropriate package. Export new public APIs through
   `__init__.py` files when they are intended for external use.
3. Write or update unit tests under `tests/`. Prefer small deterministic fixtures
   (`tempfile`, synthetic tensors) over the real datasets whenever possible.
4. Run the smoke suite to confirm end-to-end compatibility.
5. Update documentation (`docs/README.md`, this guide, or dedicated module docs) to reflect
   the new behaviour.
6. Stage only the files relevant to the subtask and commit with a descriptive message
   (e.g. `feat: add eval engine config validation`). Push immediately after successful tests.

## 3. Testing Reference

| Command | Purpose |
|---------|---------|
| `python -m unittest discover tests` | Runs unit tests (metrics, artifacts, plots). |
| `python tests/run_smoke_suite.py` | Executes training → evaluation → QUBO → analytics on `toy_data_10`. |

Optional heavy checks (to be introduced later): solver simulations, AIS spot checks, and
plot comparison harnesses.

## 4. Coding Style Notes

- Python 3.11, type annotations encouraged. Keep modules formatted with `black` defaults and
  lint with `ruff` once the tooling is enabled (planned for Phase 3).
- Prefer explicit imports from sibling modules (e.g. `from selex_rbm.training.samples import …`).
- When adding external dependencies, update `pyproject.toml` and document usage in
  `docs/README.md`.
- Maintain ASCII-only source unless the existing file already uses Unicode (e.g. formulas in
  documentation).

## 5. Useful Paths

- Legacy scripts: `/home/uno/Work/AIST-RNA-annealer/250605_SELEX_RBM`
- Historical documentation: `/home/uno/Work/AIST-RNA-annealer/250717_doc`
- Smoke dataset: `data/toy_data_10`

## 6. Contact & Ownership

The refactoring plan identifies high-level milestones. If a phase needs to be reprioritised or
scope adjusted, record the rationale in `docs/refactoring_plan.md` so the next session can pick
up seamlessly.
