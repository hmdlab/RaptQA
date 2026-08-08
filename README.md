# RaptQA

**Annealing-guided RNA aptamer design with a multi-temperature Restricted
Boltzmann Machine trained on HT-SELEX data.**

RaptQA learns enrichment-associated sequence landscapes from
High-Throughput SELEX (HT-SELEX) time series and formulates candidate design as
a Quadratic Unconstrained Binary Optimization (QUBO) problem. The released
workflow covers three RNA aptamer targets: Integrin αVβ3, hFGF9, and
human transglutaminase 2 (TG2).

The pipeline has four stages:

1. Extract random regions from FASTQ files and build round-wise read-count
   tables.
2. Train a multi-temperature RBM (multi-beta RBM) across selection rounds.
3. Export or solve the resulting QUBO with an Ising-machine or classical
   backend.
4. Evaluate model fit and analyze the proposed sequences.

## Installation

```bash
git clone https://github.com/hmdlab/RaptQA.git
cd RaptQA
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
```

Install PyTorch for the intended platform, followed by RaptQA. The paper
environment used Python 3.11.3 and PyTorch 2.7.1 with CUDA 12.6; RaptQA supports
PyTorch 2.4 or later.

```bash
# GPU environment used for the paper
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1

# Alternatively, for CPU-only use
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1

pip install -e .
```

Install the optional Amplify SDK integration for remote QUBO backends, or the
development dependencies for testing and linting:

```bash
pip install -e ".[qubo]"
pip install -e ".[ci]"
```

## Quick start

The bundled toy dataset exercises training, evaluation, and local simulated
QUBO solving on a CPU:

```bash
raptqa-train --config config/tests/toy_smoke.toml
raptqa-eval --config config/reference/eval_toy.toml
raptqa-qubo --config config/reference/qubo_toy.toml
```

Training writes a `Result_*/` directory below
`selex_data/toy_data_10/`. The complete smoke suite runs the same workflow with
additional checks:

```bash
PYTHONPATH=. python tests/run_smoke_suite.py
```

## Paper data and reproduction

Processed count tables are included for all three targets:

| Dataset | Target | Random region | Rounds | DRA accession |
| --- | --- | ---: | --- | --- |
| RAPT3 | Integrin αVβ3 | 40 nt | R3-R6 | [DRA009384](https://ddbj.nig.ac.jp/resource/sra-submission/DRA009384) |
| RAPT4 | hFGF9 | 35 nt | R1-R6 | [DRA019577](https://ddbj.nig.ac.jp/resource/sra-submission/DRA019577) |
| RAPT1 | TG2 | 30 nt | R0-R8 | [DRA009383](https://ddbj.nig.ac.jp/resource/sra-submission/DRA009383) |

`RAPT1` is the historical dataset identifier for TG2. Its count tables retain
28-32 nt extracted reads; the model loader selects the read-count-weighted
modal length of 30 nt. The fixed split and checksums are documented in the
[RAPT1 data note](selex_data/RAPT1/README.md).

The complete reproduction guide is
[docs/REPRODUCTION.md](docs/REPRODUCTION.md). It is the authoritative source
for training and evaluation commands, paper-exact versus smoke configurations,
external-solver requirements, and artifact provenance.

Released artifacts are organized as follows:

```text
paper_results/
|-- models/       # Representative RBM checkpoints
|-- generated/    # Recorded solver output pools
|-- candidates/   # Candidate tables used in the study
|-- source_data/  # Figure/table values and their source map
|-- qubo_inputs/  # Solver-independent QUBO coefficients and variable maps
`-- SHA256SUMS.txt
```

Use `paper_results/source_data/figure_table_source_map.csv` to locate the data
for a manuscript item. Current solver comparisons are under
`paper_results/source_data/solver/`. Portable QUBO inputs can be inspected or
regenerated without solver credentials.

Raw FASTQ files are not duplicated in the repository. With SRA Toolkit
installed, the public DRA records can be downloaded and processed with:

```bash
bash scripts/download_raw_data.sh all
```

## Documentation

- [Reproducing paper results](docs/REPRODUCTION.md)
- [Package architecture](docs/README.md)
- [Configuration index](config/README.md)
- [Released artifact inventory](paper_results/README.md)

The main source package is `selex_rbm/`; command-line entry points are
`raptqa-train`, `raptqa-eval`, `raptqa-qubo`, `raptqa-preprocess`, and
`raptqa-sample`. Reference protocols are in `config/reference/`, small test
protocols in `config/tests/`, and analysis utilities in `scripts/analysis/`.

## Testing

```bash
pytest -q
PYTHONPATH=. python tests/run_smoke_suite.py
```

## Citation

If you use RaptQA in your research, please cite:

> Shumpei Uno, Shigetaka Nakamura, Daiki Kawahara, Yoshikazu Nakamura,
> Tatsuhiko Shirai, Dai Fujiwara, Tatsuo Adachi, Nozomu Togawa & Michiaki
> Hamada. "Learning fitness landscapes from HT-SELEX for annealing-guided RNA
> aptamer design." Manuscript (2026).

Machine-readable metadata is provided in [CITATION.cff](CITATION.cff).

## License

- Author-owned software and software documentation:
  [Mozilla Public License 2.0](LICENSE) (`MPL-2.0`)
- Author-owned derived research artifacts: [CC BY 4.0](DATA_LICENSE.md)
- Third-party data, packages, SDKs, solvers, and services:
  [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)

These grants apply only to rights held by the RaptQA contributors.
