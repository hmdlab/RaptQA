from __future__ import annotations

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
