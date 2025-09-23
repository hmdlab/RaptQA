# Development Plan & Progress

## Current Focus (2025-09-22)
- Stand up the Phase 3.5 release readiness assets (production-config + documentation refresh scaffolding).
- Capture a production-like RAPT3 training config/runbook to unblock large-scale regression validation.
- Continue validating behavioural parity with unit tests and toy-data smoke runs.

## Work Breakdown
1. Update planning docs with the Phase 3.5 goals and document today’s milestones.
2. Author a `config/rapt3_prod.toml` (and supporting notes) that mirrors the legacy hyper-parameters for production-scale validation.
3. Outline the near-production validation procedure (dry-run guidance, runtime overrides) and integrate it into the documentation refresh scope.
4. Run validation (`ruff`, `black --check`, `mypy`, unit tests, `tests/run_smoke_suite.py`).
5. Commit/push after successful validation.

## Progress Log
- **2025-09-22:** Updated the development plan for Phase 3.5, outlining the production-config deliverables and validation steps.
- **2025-09-22:** Added the RAPT3 production config and drafted the validation runbook covering dry-run guidance and full-scale execution notes.
- **2025-09-22:** Re-ran `ruff check`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10) after adding the RAPT3 assets; all passed.
- **2025-09-22:** Initial plan drafted; targeting sampling/preprocess typing coverage.
- **2025-09-22:** Added sampling/preprocess modules to the mypy allowlist, refactored `sampling.engine` and preprocessing filters for stricter typing, and validated with `ruff`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Collapsed the mypy allowlist to the full `selex_rbm` package (excluding legacy), tightened plotting/reporting helpers, and revalidated with `ruff check selex_rbm`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Instrumented legacy modules/CLIs with import-time warnings (`selex_rbm.legacy._compat`, CLI filters, `selex_rbm_core.py`) and refreshed smoke/unit/ruff/mypy validation.
