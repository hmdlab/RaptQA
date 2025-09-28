"""Run a SingleBeta smoke test and validate summary status."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Iterable, Set


def _load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _determine_summary_path(config_path: Path, payload: dict) -> Path:
    runtime = payload.get("runtime", {})
    single_beta = runtime.get("single_beta", {})
    suffix = single_beta.get("output_suffix") or single_beta.get("round_id") or "single_beta"

    outputs = payload.get("outputs", {})
    output_dir = outputs.get("output_dir")
    if output_dir:
        base = Path(output_dir)
    else:
        base = config_path.resolve().parent

    result_root = base / f"Result_{suffix}"
    return result_root / "single_beta" / "single_beta_summary.json"


def _check_statuses(summary_path: Path, allowed: Set[str]) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    missing = {key for key in ("train", "eval", "sample", "qubo") if key not in metrics}
    if missing:
        raise RuntimeError(f"Summary missing stages: {sorted(missing)}")
    bad = {stage: info.get("status") for stage, info in metrics.items() if info.get("status") not in allowed}
    if bad:
        pairs = ", ".join(f"{stage}={status}" for stage, status in bad.items())
        raise RuntimeError(f"Unexpected stage status: {pairs} (allowed: {sorted(allowed)})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SingleBeta smoke test via CLI and ensure all stages succeed.",
    )
    parser.add_argument("--config", required=True, type=Path, help="Training TOML configuration path.")
    parser.add_argument("--round-id", required=False, help="Round identifier (defaults to config runtime.single_beta.round_id).")
    parser.add_argument("--device", default="cpu", help="Device passed to selex_rbm.cli.train (e.g. cpu, cuda:0).")
    parser.add_argument("--python", default=sys.executable, help="Python executable to invoke.")
    parser.add_argument(
        "--allow-status",
        action="append",
        default=["completed"],
        help="Additional stage statuses to accept (default: completed).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip executing the training command; only resolve summary path (for debugging).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config_path = args.config.resolve()
    payload = _load_config(config_path)
    round_id = args.round_id or payload.get("runtime", {}).get("single_beta", {}).get("round_id")
    if not round_id:
        raise RuntimeError("SingleBeta round id is required (set in config or via --round-id).")

    summary_path = _determine_summary_path(config_path, payload)

    if not args.dry_run:
        cmd = [args.python, "-m", "selex_rbm.cli.train", "--config", str(config_path), "--single-beta", str(round_id), "--device", args.device]
        subprocess.run(cmd, check=True)

    if not summary_path.exists():
        raise FileNotFoundError(f"SingleBeta summary not found at {summary_path}")

    allowed = set(args.allow_status)
    _check_statuses(summary_path, allowed)

    print(f"SingleBeta smoke passed: summary={summary_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
