# Reproducibility Checklist

This file records the artifacts needed to reproduce the manuscript figures from
the public source release.

## Required Layout

From the workspace root used by the manuscript scripts:

```text
RaptQA/
  source/
    paper_results/
    selex_data/
    data/RAPT1/processed/counts/
  manuscript/
  model-data/
    RAPT1/
    RAPT3/
    RAPT4/
```

`paper_results` contains compact RAPT3/RAPT4 checkpoints, QUBO outputs,
filtered candidate tables, and benchmark tables. `selex_data` contains the
processed count tables used by the figure scripts. RAPT1 checkpoints are read
from the companion `model-data` bundle.

## Integrity Checks

```bash
cd source/paper_results
sha256sum -c SHA256SUMS.txt

cd ../../model-data
sha256sum -c SHA256SUMS.txt
```

The `source/artifacts/model_data` staging copy is not the canonical bundle and
is intentionally excluded from the public source release.

## Python Environment

Use the same package environment as the source quick start:

```bash
cd source
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .[ci]
```

Install any manuscript-only plotting dependencies in the manuscript environment
if they are not part of this package.

## Figure Regeneration

From `manuscript/`, run the manuscript figure scripts after the integrity
checks pass. The source-side data needed by those scripts are:

- `source/paper_results`
- `source/selex_data`
- `source/data/RAPT1/processed/counts`
- `model-data/RAPT1`, `model-data/RAPT3`, and `model-data/RAPT4`

Generated figure PDFs and JSON summaries are written under `manuscript/figs`
and `manuscript/inputs`.

## Known External Inputs

The SPR table extraction helper requires `python-pptx`. If that dependency is
not installed, use the already extracted manuscript inputs or install the
package in the manuscript environment before running the PPTX extraction step.
