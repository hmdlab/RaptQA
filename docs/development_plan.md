# Development Plan & Progress

## Current Focus (2025-09-22)
- Surface deprecation guidance via docs and CLI messaging so legacy users see consistent warnings.
- Plan the Phase 3.5 documentation refresh (API/CLI guide, release notes).
- Continue validating behavioural parity with unit tests and toy-data smoke runs.

## Work Breakdown
1. Capture the new deprecation warnings in docs/README.md and outline the migration timeline.
2. Draft Phase 3.5 documentation updates (developer guide, release checklist).
3. Run validation (`ruff`, `black --check`, `mypy`, unit tests, `tests/run_smoke_suite.py`).
4. Commit/push after successful validation.

## Progress Log
- **2025-09-22:** Initial plan drafted; targeting sampling/preprocess typing coverage.
- **2025-09-22:** Added sampling/preprocess modules to the mypy allowlist, refactored `sampling.engine` and preprocessing filters for stricter typing, and validated with `ruff`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Collapsed the mypy allowlist to the full `selex_rbm` package (excluding legacy), tightened plotting/reporting helpers, and revalidated with `ruff check selex_rbm`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Instrumented legacy modules/CLIs with import-time warnings (`selex_rbm.legacy._compat`, CLI filters, `selex_rbm_core.py`) and refreshed smoke/unit/ruff/mypy validation.
