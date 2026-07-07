#!/usr/bin/env python3
"""Run nightly CPU regression (pytest + smoke) and capture artefacts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

DEFAULT_ARTIFACT_ROOT = Path("artifacts/nightly")
PYTEST_JUNIT = "pytest_junit.xml"
SMOKE_LOG = "smoke.log"
PYTEST_LOG = "pytest.log"
SUMMARY_NAME = "run_summary.json"


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _date_stamp(value: str | None) -> str:
    if value:
        try:
            datetime.strptime(value, "%Y%m%d")
        except ValueError as exc:  # pragma: no cover - argparse validates
            raise argparse.ArgumentTypeError("Expected YYYYMMDD for --date") from exc
        return value
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def _ensure_directory(root: Path, date_stamp: str) -> Path:
    day_dir = root / date_stamp
    day_dir.mkdir(parents=True, exist_ok=True)

    run_stamp = datetime.now(timezone.utc).strftime("%H%M%S")
    suffix = 0
    while True:
        run_name = run_stamp if suffix == 0 else f"{run_stamp}-{suffix:02d}"
        run_dir = day_dir / run_name
        try:
            run_dir.mkdir(parents=False, exist_ok=False)
        except FileExistsError:
            suffix += 1
            continue
        break
    latest_link = day_dir / "latest"
    if latest_link.exists() or latest_link.is_symlink():
        try:
            latest_link.unlink()
        except OSError:
            pass
    try:
        latest_link.symlink_to(run_dir.name)
    except OSError:
        # Symlink may fail on Windows/limited FS; ignore but record in summary.
        pass
    return run_dir


def _run_command(cmd: Sequence[str], log_path: Path, env: Dict[str, str]) -> Dict[str, object]:
    start = time.perf_counter()
    started_at = _iso_utc_now()
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        assert process.stdout is not None
        for line in process.stdout:
            log_file.write(line)
            log_file.flush()
            sys.stdout.write(line)
    return_code = process.wait()
    duration = time.perf_counter() - start
    finished_at = _iso_utc_now()
    return {
        "command": cmd,
        "log_path": str(log_path),
        "return_code": return_code,
        "duration_seconds": duration,
        "started_at": started_at,
        "finished_at": finished_at,
    }


def _git_metadata(root: Path) -> Dict[str, str]:
    metadata: Dict[str, str] = {}
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=root,
        )
        metadata["commit"] = result.stdout.strip()
    except subprocess.CalledProcessError:
        metadata["commit"] = "unknown"
    try:
        result = subprocess.run(
            ["git", "status", "-sb"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=root,
        )
        metadata["git_status"] = result.stdout.strip()
    except subprocess.CalledProcessError:
        metadata["git_status"] = "unavailable"
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run nightly CPU regression checks.")
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Base directory for nightly artefacts (default: artifacts/nightly).",
    )
    parser.add_argument(
        "--date",
        type=str,
        help="Override date stamp (YYYYMMDD). Defaults to current UTC date.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python interpreter to use for child processes.",
    )
    parser.add_argument(
        "--pytest-args",
        nargs=argparse.REMAINDER,
        help="Additional arguments passed to pytest after '--'.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parents[2]
    artifact_root = args.artifact_root

    date_stamp = _date_stamp(args.date)
    run_dir = _ensure_directory(artifact_root, date_stamp)

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(project_root))

    pytest_dir = run_dir / "pytest"
    smoke_dir = run_dir / "smoke"

    commands: List[Dict[str, object]] = []

    pytest_cmd: List[str] = [
        args.python,
        "-m",
        "pytest",
        "-q",
        f"--junitxml={pytest_dir / PYTEST_JUNIT}",
    ]
    if args.pytest_args:
        pytest_cmd.extend(args.pytest_args)
    pytest_result = _run_command(pytest_cmd, pytest_dir / PYTEST_LOG, env)
    commands.append(pytest_result)

    smoke_cmd = [args.python, "tests/run_smoke_suite.py"]
    smoke_result = _run_command(smoke_cmd, smoke_dir / SMOKE_LOG, env)
    commands.append(smoke_result)

    summary = {
        "date": date_stamp,
        "run_dir": str(run_dir.resolve()),
        "created_at": _iso_utc_now(),
        "python": args.python,
        "project_root": str(project_root),
        "commands": commands,
        "git": _git_metadata(project_root),
    }

    summary_path = run_dir / SUMMARY_NAME
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Nightly summary written to {summary_path}")

    return 0 if all(cmd["return_code"] == 0 for cmd in commands) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
