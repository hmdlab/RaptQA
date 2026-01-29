"""GPU smoke runner for CI to guard sampling cache regressions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

# Reuse the existing probe helpers so results mirror manual runs.
from scripts.probe_memory import run_probe

DEFAULT_CONFIG = Path("config/tests/rapt3_gpu_ci.toml")
DEFAULT_ARTIFACT_ROOT = Path("artifacts/gpu_smoke")


def _format_mib(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return round(value / (1024**2), 2)


def _write_json(target: Path, payload: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the short RAPT3 GPU smoke and enforce memory thresholds.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="TOML config to execute (defaults to config/tests/rapt3_gpu_ci.toml).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="GPU device identifier to target (default: cuda:0).",
    )
    parser.add_argument(
        "--max-reserved-mib",
        type=float,
        default=2300.0,
        help="Fail if peak reserved memory exceeds this MiB threshold (default: 2300).",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        default=300.0,
        help="Fail if wall-clock runtime exceeds this many seconds (default: 300).",
    )
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
        help="Directory to store probe JSON outputs (default: artifacts/gpu_smoke).",
    )
    parser.add_argument(
        "--allow-no-gpu",
        action="store_true",
        help="Exit success with a skip message when CUDA devices are unavailable.",
    )

    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        message = "SKIP: CUDA device not available; GPU smoke not executed."
        if args.allow_no_gpu:
            print(message)
            return 0
        raise SystemExit(message)

    # Ensure the requested device is visible; torch will raise otherwise.
    try:
        device_index = torch.cuda.device_count()
    except RuntimeError as exc:  # pragma: no cover - defensive guard
        raise SystemExit(f"Failed to enumerate CUDA devices: {exc}") from exc

    if device_index <= 0:
        raise SystemExit("CUDA reported zero devices after initial availability check")

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    artifact_dir = args.artifact_dir / timestamp

    probe = run_probe(
        config_path=args.config,
        device=args.device,
        top_k=None,
        load_E_from=None,
        main_epochs=None,
        skip_pretrain=False,
        entrypoint="refactored",
    )

    reserved_mib = _format_mib(probe["max_memory_reserved_bytes"])
    allocated_mib = _format_mib(probe["max_memory_allocated_bytes"])
    wall_seconds = probe.get("wall_time_seconds")

    summary = {
        "timestamp": timestamp,
        "config_path": str(args.config),
        "device": probe.get("device_canonical"),
        "requested_device": args.device,
        "max_reserved_mib": reserved_mib,
        "max_allocated_mib": allocated_mib,
        "wall_time_seconds": wall_seconds,
        "max_reserved_mib_threshold": args.max_reserved_mib,
        "max_wall_seconds_threshold": args.max_wall_seconds,
        "output_dir": probe.get("output_dir"),
        "metrics_path": probe.get("metrics_path"),
    }

    _write_json(artifact_dir / "probe_summary.json", summary)
    detailed_path = artifact_dir / "probe_details.json"
    _write_json(detailed_path, probe)

    failures: list[str] = []
    if reserved_mib is None:
        failures.append("Probe did not record CUDA reserved memory; ensure CUDA is initialised.")
    elif reserved_mib > args.max_reserved_mib:
        failures.append(
            f"Peak reserved memory {reserved_mib} MiB exceeded threshold {args.max_reserved_mib} MiB"
        )

    if wall_seconds is None:
        failures.append("Probe did not record wall-clock time; missing metrics.")
    elif wall_seconds > args.max_wall_seconds:
        failures.append(
            f"Wall-clock {wall_seconds:.2f}s exceeded threshold {args.max_wall_seconds:.2f}s"
        )

    status_line = (
        f"GPU smoke summary: reserved={reserved_mib} MiB, allocated={allocated_mib} MiB, "
        f"wall={wall_seconds:.2f}s (details: {detailed_path})"
    )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        print(status_line)
        return 1

    print(status_line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
