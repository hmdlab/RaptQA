# Developer Guide

This guide is for contributors working on the public source tree.

## Principles

1. Keep behavior stable. Add or update characterization tests before refactoring
   legacy behavior.
2. Prefer existing package boundaries over new abstractions.
3. Keep generated results, local logs, credentials, and machine-specific paths
   out of committed files.
4. Use TOML configuration and typed config loaders for user-facing options.
5. Keep toy-data workflows fast enough for a first-time contributor to run.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .[ci]
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.4.0
```

## Test Commands

Run the lightweight checks while editing:

```bash
ruff check .
python -m black --check --fast .
PYTHONPATH=. pytest -q
```

Run the end-to-end toy smoke before release work:

```bash
PYTHONPATH=. python tests/run_smoke_suite.py
```

Optional GPU checks:

```bash
python -m scripts.ci.run_gpu_smoke
```

## Release Hygiene

Before publishing source:

```bash
bash scripts/release/audit_public_source.sh
```

The audit must pass with no hard-coded credentials, no local absolute paths, no
internal organization strings, no generated cache files, and valid
`paper_results` checksums.

Do not publish this repository with private development history unless the
history has been scrubbed. A fresh import or filtered history is safer for a
public release.

## Data and Artifacts

- `data/toy_data_10` is the default contributor dataset.
- `paper_results` and `selex_data` are manuscript reproduction inputs.
- Large generated outputs belong in ignored `Result_*` or `artifacts/`
  subdirectories.
- Raw FASTQ redistribution requires a documented data source or permission.

## Commit Style

Use Conventional Commits style:

```text
type(scope?): imperative summary
```

Examples:

```text
fix(qubo): read amplify token from environment
docs(release): document public source audit
test(sampling): skip cuda-only path on cpu builds
```
