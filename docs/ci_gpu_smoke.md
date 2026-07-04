# GPU Smoke CI Integration Guide

_Last updated: 2025-09-26_

This note explains how to run the short RAPT3 GPU memory probe inside CI so that
regressions in sampling-cache recycling are caught before release.

## 1. Overview
- Entry point: `python -m scripts.ci.run_gpu_smoke` (thin wrapper around
  `scripts/run_gpu_ci_smoke.py`).
- Default config: `config/tests/rapt3_gpu_ci.toml` (20 heavy epochs with
  `recycle_gpu_sampling_caches=true` and buffer shard reuse).
- Acceptance thresholds: peak reserved ≤ **2300 MiB**, wall-clock ≤ **300 s**.
  When either limit is exceeded the job fails.
- Artefacts: JSON summaries saved under `artifacts/gpu_smoke/<timestamp>/`.

## 2. Prerequisites
1. **GPU-enabled runner**
   - CUDA 12.0+ with drivers compatible with PyTorch 2.4.x.
   - At least 12 GiB free VRAM (20-epoch probe peaks at ≈1.8 GiB).
2. **Dataset availability**
   - The job expects the toy `data/toy_data_10` and reference configs that ship
     with the repo; no additional corpus download is required.
3. **Python environment**
   - Use Python 3.11 (matches the dev baseline).
   - Install a CUDA-enabled PyTorch wheel (`python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0`) before installing the project so `cuda:0` is available.
   - Install the repository with `python -m pip install -e .`; reuse the builder
     virtualenv created during packaging smoke if it already contains the
     dependencies.
4. **Job identity**
   - Reserve a label such as `self-hosted`, `gpu`, `cuda` so CI routes the job to
     the GPU runner.

## 3. Environment Variables
The wrapper consumes optional environment variables to avoid long command lines:

| Variable | Purpose | Default | Example |
| --- | --- | --- | --- |
| `GPU_SMOKE_ARTIFACT_ROOT` | Base directory for JSON outputs. | `artifacts/gpu_smoke` | `/workspace/artifacts/gpu_smoke` |
| `GPU_SMOKE_DEVICE` | CUDA device string passed to PyTorch. | `cuda:0` | `cuda:1` |
| `GPU_SMOKE_ALLOW_NO_GPU` | When set to `1/true`, exits success if no GPU is detected (records a skip). | unset | `true` |
| `GPU_SMOKE_EXTRA_ARGS` | Additional CLI flags forwarded verbatim. | unset | `--max-wall-seconds 360` |

When the job finishes, upload the content of `${GPU_SMOKE_ARTIFACT_ROOT}` as a
CI artifact and compare the reserved memory and wall time against the current
release baseline.

## 4. Manual Dry Run
Before wiring CI, validate locally on the GPU runner:

```bash
python -m venv .venv_ci
source .venv_ci/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0
python -m pip install -e .
python -m scripts.ci.run_gpu_smoke --allow-no-gpu
```

The last command prints a summary similar to:

```
GPU smoke summary: reserved=1786.5 MiB, allocated=1379.0 MiB, wall=205.42s (details: artifacts/gpu_smoke/<timestamp>/probe_details.json)
```

Use `python scripts/probe_memory.py --json-out …` if you need to regenerate
baselines for comparison.

## 5. GitHub Actions Example
The following workflow runs every Tuesday and Friday at 06:00 UTC on a
self-hosted GPU runner. Adapt the labels to match your infrastructure.

```yaml
name: gpu-smoke

on:
  schedule:
    - cron: '0 6 * * 2,5'
  workflow_dispatch:

jobs:
  smoke:
    runs-on: [self-hosted, gpu]

    env:
      GPU_SMOKE_ARTIFACT_ROOT: ${{ github.workspace }}/artifacts/gpu_smoke
      GPU_SMOKE_ALLOW_NO_GPU: "false"

    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          python -m pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple torch==2.4.0
          python -m pip install -e .
      - name: Run GPU smoke probe
        run: |
          python -m scripts.ci.run_gpu_smoke
      - name: Upload artefacts
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: gpu-smoke-${{ github.run_id }}
          path: artifacts/gpu_smoke/
```

### Notes
- Set `GPU_SMOKE_ALLOW_NO_GPU` to `true` only if the runner farm sometimes lacks
  GPUs; the job will then report a skip instead of failing.
- To tighten thresholds, add extra flags via `GPU_SMOKE_EXTRA_ARGS`, for example
  `--max-reserved-mib 1900 --max-wall-seconds 240`.
- If your runner stores artefacts elsewhere, override
  `GPU_SMOKE_ARTIFACT_ROOT` and update the upload path accordingly.

## 6. Result Triage
1. Inspect `probe_summary.json` for the reserved/wall values and compare them
   against the baseline documented in the release notes or CI dashboard.
2. When failures occur, rerun locally with `python scripts/run_gpu_ci_smoke.py`
   to capture additional debug data (full probe payload lists per-epoch timing,
   cache actions, and torch memory summaries).
3. If the job skips because CUDA is unavailable, investigate the runner pool and
   reschedule once hardware recovers.

The repository provides this workflow at `.github/workflows/gpu-smoke.yml`; adjust
the `runs-on` labels to match your GPU infrastructure.

## 7. Next Steps
- Ensure the scheduled workflow succeeds once the GPU runner is provisioned and
  record the first CI run in the release checklist (Phase 5).
- Extend the job to push artefacts to long-term storage (e.g., S3) if you need
  historical comparisons beyond the GitHub Actions retention window.
