"""CI-friendly wrapper around ``selex-rbm-gpu-smoke``.

This script builds argument lists from environment variables so hosted GPU CI
jobs can run the smoke probe without hand-written shell glue. All flags map
directly to ``scripts.run_gpu_ci_smoke``.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path
from typing import List, Optional

from scripts import run_gpu_ci_smoke

DEFAULT_ARTIFACT_ROOT = Path("artifacts/gpu_smoke")


def _truthy(value: Optional[str]) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _build_args_from_env() -> List[str]:
    args: List[str] = []

    artifact_root = os.environ.get("GPU_SMOKE_ARTIFACT_ROOT")
    if artifact_root:
        args.extend(["--artifact-dir", artifact_root])
    else:
        args.extend(["--artifact-dir", str(DEFAULT_ARTIFACT_ROOT)])

    device = os.environ.get("GPU_SMOKE_DEVICE")
    if device:
        args.extend(["--device", device])

    if _truthy(os.environ.get("GPU_SMOKE_ALLOW_NO_GPU")):
        args.append("--allow-no-gpu")

    extra = os.environ.get("GPU_SMOKE_EXTRA_ARGS")
    if extra:
        args.extend(shlex.split(extra))

    return args


def main(argv: Optional[List[str]] = None) -> int:
    env_args = _build_args_from_env()
    cli_args = sys.argv[1:] if argv is None else argv
    final_args = [*env_args, *cli_args]
    return run_gpu_ci_smoke.main(final_args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
