from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_run_single_beta_smoke_script() -> None:
    config = REPO_ROOT / "config/tests/toy_single_beta.toml"
    cmd = [
        sys.executable,
        "scripts/ci/run_single_beta_smoke.py",
        "--config",
        str(config),
        "--round-id",
        "R6",
        "--device",
        "cpu",
    ]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def test_run_single_beta_smoke_script_with_custom_output_dir() -> None:
    config = REPO_ROOT / "config/tests/toy_single_beta_custom_output.toml"
    configured_root = REPO_ROOT / "artifacts/tests_single_beta/output"
    fallback_root = REPO_ROOT / "config/tests/Result_R6"
    if configured_root.exists():
        shutil.rmtree(configured_root)
    if fallback_root.exists():
        shutil.rmtree(fallback_root)

    cmd = [
        sys.executable,
        "scripts/ci/run_single_beta_smoke.py",
        "--config",
        str(config),
        "--round-id",
        "R6",
        "--device",
        "cpu",
    ]
    try:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        summary = fallback_root / "single_beta" / "single_beta_summary.json"
        assert summary.exists()
    finally:
        if configured_root.exists():
            shutil.rmtree(configured_root)
        if fallback_root.exists():
            shutil.rmtree(fallback_root)
