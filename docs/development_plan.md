# Development Plan & Progress

## Current Focus (2025-09-22)
- Audit remaining CLI shims / adapters and collapse the mypy allowlist to cover the entire `selex_rbm` package (excluding legacy).
- Ensure CLI entry points (`selex_rbm.cli.*`) and helper initialisers type-check cleanly.
- Preserve behavioural parity, validated via unit + toy-data smoke suites.

## Work Breakdown
1. Update mypy `files` configuration to target the full `selex_rbm` package (keeping `selex_rbm/legacy` excluded) and run `mypy` to capture outstanding gaps.
2. Refine CLI modules and any other uncovered helpers with precise types (argparse namespaces, config wiring, optional paths, etc.).
3. Re-run `ruff`, `black --check`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (`toy_data_10`).
4. Commit once validation is green and attempt to push.

## Progress Log
- **2025-09-22:** Initial plan drafted; targeting sampling/preprocess typing coverage.
- **2025-09-22:** Added sampling/preprocess modules to the mypy allowlist, refactored `sampling.engine` and preprocessing filters for stricter typing, and validated with `ruff`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
- **2025-09-22:** Collapsed the mypy allowlist to the full `selex_rbm` package (excluding legacy), tightened plotting/reporting helpers, and revalidated with `ruff check selex_rbm`, `python -m black --check --fast`, `mypy`, unit tests, and `tests/run_smoke_suite.py` (toy_data_10).
