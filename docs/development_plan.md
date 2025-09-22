# Development Plan & Progress

## Current Focus (2025-09-22)
- Bring `selex_rbm.sampling` CLI surface (config/engine/wrappers) under mypy enforcement.
- Extend typing coverage to preprocessing utilities (`selex_rbm.preprocess.*`) to eliminate remaining allowlist gaps.
- Maintain behavioural parity verified via unit and toy-data smoke tests.

## Work Breakdown
1. Audit existing mypy configuration and add sampling/preprocess modules to the enforced list.
2. Fix typing issues exposed by the stricter checks (annotations, helper refactors, cast cleanups).
3. Run linters (`ruff`, `black --check`), `mypy`, unit tests, and `tests/run_smoke_suite.py` on `toy_data_10`.
4. Commit once validation is green and attempt to push.

## Progress Log
- **2025-09-22:** Initial plan drafted; targeting sampling/preprocess typing coverage.
- **2025-09-22:** Added sampling/preprocess modules to the mypy allowlist, refactored `sampling.engine` and preprocessing filters for stricter typing, and validated with `ruff`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
