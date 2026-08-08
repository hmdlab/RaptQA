# Recorded paper-environment constraints

`paper-recorded.txt` lists the Python-package versions found in the released
paper metadata. It is a partial environment record because versions for the
other dependencies were not retained:

- Python 3.11.3 and PyTorch 2.7.1+cu126 are recorded by all three representative
  multi-beta model `run_metadata.json` files.
- NumPy 2.3.2, pandas 2.3.1, SciPy 1.15.3, and PyTorch 2.7.1+cu126 are recorded
  in `paper_results/source_data/ablation/evaluator/manifest.json` and the
  released direct coupling analysis (DCA) provenance records.

Create the environment with Python 3.11.3 before applying the pip constraints;
a constraints file selects Python packages but cannot select the interpreter.
For dependencies not listed here, the ranges in `pyproject.toml` define the
currently supported versions.

For the recorded CUDA environment, install the matching PyTorch build first,
then apply the constraints while installing RaptQA:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
python -m pip install -c constraints/paper-recorded.txt -e .
```

The wheel from the PyTorch CUDA 12.6 index satisfies the `+cu126` version in
the constraints file. For a CPU-only run, use the CPU wheel described in the
root README; numerical results can differ from those produced in the recorded
CUDA environment.
