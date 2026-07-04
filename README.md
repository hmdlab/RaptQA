# RaptQA: SELEX RBM Toolkit

RaptQA is a research source release for reproducible RNA aptamer design with
HT-SELEX data, multi-temperature RBM models, PyTorch-based analysis, and
QUBO/annealing workflows.

This repository is intended to be publishable as a research source release:
no solver tokens are stored in the tree, toy data are available for immediate
checks, and paper reproduction artifacts are separated from generated logs.

## Quick Start

Requirements:

- Python 3.11 or newer.
- `pip`, `venv`, and `git`.
- CUDA is optional. The toy workflow and unit tests run on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .[ci]

# Choose one PyTorch wheel for your machine.
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple torch==2.4.0
```

Run a minimal check:

```bash
PYTHONPATH=. pytest tests/test_diversity.py -q
PYTHONPATH=. python tests/run_smoke_suite.py
```

The smoke suite uses `data/toy_data_10` and writes generated results under
ignored `Result_*` directories.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `selex_rbm/` | Python package for preprocessing, training, evaluation, sampling, and QUBO export. |
| `scripts/` | Batch helpers and analysis scripts that are not primary CLI commands. |
| `config/` | TOML templates for reference runs, tests, and user-created runs. |
| `data/toy_data_10/` | Small bundled dataset for smoke tests and examples. |
| `data/RAPT1/`, `data/RAPT3/`, `data/RAPT4/`, `data/CDga7/`, `data/TBc10/` | Research datasets and processed counts used by the project. |
| `paper_results/` | Compact model/output bundle used by the manuscript figure pipeline. |
| `selex_data/` | Processed count tables used by manuscript scripts. |
| `docs/` | Public technical reference and contribution guidance. |

Generated directories such as `Result_*`, `dist/`, `build/`, caches, and large
run logs are ignored and should not be committed.

## Main Commands

Preprocess FASTQ:

```bash
python -m selex_rbm.cli.preprocess fastq-to-csv \
  data/RAPT3/raw/fastq <PREFIX_SEQUENCE> <SUFFIX_SEQUENCE> \
  --output-dir data/RAPT3/raw/csv

python -m selex_rbm.cli.preprocess log-transform \
  data/RAPT3/raw/csv data/RAPT3/processed/counts
```

Train:

```bash
python -m selex_rbm.cli.train \
  --config config/reference/rapt3_main_1000_fast.toml \
  --device cuda:0
```

Evaluate, sample, and export QUBO:

```bash
python -m selex_rbm.cli.eval --config config/reference/eval_rapt3.toml
python -m selex_rbm.cli.sample --config config/reference/rapt3_sampling.toml
python -m selex_rbm.cli.qubo --config config/reference/qubo_rapt3.toml
```

For SQBM/Amplify-backed runs, provide credentials via the environment:

```bash
export AMPLIFY_TOKEN_SQBM='<token>'
```

The simulated QUBO backend does not require a token.

## Paper Reproduction

The manuscript figure pipeline expects the compact artifacts restored under
`paper_results/` and `selex_data/`. Verify them before running figure scripts:

```bash
cd paper_results
sha256sum -c SHA256SUMS.txt
```

Additional RAPT1 model artifacts are stored in the companion `model-data`
bundle at the repository root in the development workspace. See
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the end-to-end reproduction
checklist and expected artifact layout.

## Quality Gates

Run these before publishing or opening a pull request:

```bash
ruff check .
python -m black --check --fast .
PYTHONPATH=. pytest -q
bash scripts/release/audit_public_source.sh
bash scripts/release/audit_git_history.sh
```

The public-source audit scans the working tree for hard-coded credentials,
local machine paths, internal organization strings, generated caches,
non-toy raw read files, and checksum drift in `paper_results/`. The history
audit is required before publishing an existing git repository with its
current history.

For web publication, follow [`PUBLICATION.md`](PUBLICATION.md). If you need a
history-free source archive, run:

```bash
bash scripts/release/export_public_source.sh ../raptqa-source-public.tar.gz
```

Use `--data-light` when raw read redistribution has not been cleared.

## License

Unless a file states otherwise, the original code, documentation,
configuration, bundled toy data, processed manuscript tables, and curated
paper artifacts in this repository are released under
[CC BY-NC 4.0](LICENSE). Commercial use is not granted by this license.

Third-party dependencies, optional external tools, solver services, container
images, and upstream raw datasets retain their own terms and are not relicensed
here. See [NOTICE](NOTICE), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md),
and [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).
