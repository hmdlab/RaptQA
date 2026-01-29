"""Compare GPU smoke probe telemetry against a baseline to detect drift."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Any

DEFAULT_ROOT = Path("artifacts/gpu_smoke")
DEFAULT_FIELDS = ("max_reserved_mib", "wall_time_seconds")
THRESHOLD_FIELD = "max_reserved_mib_threshold"
CONFIG_FIELD = "config_path"


@dataclass
class ProbeSnapshot:
    """Represents a single GPU smoke summary."""

    timestamp: str
    values: Dict[str, float]

    @classmethod
    def from_summary(cls, path: Path, fields: Iterable[str]) -> "ProbeSnapshot":
        data = json.loads(path.read_text(encoding="utf-8"))
        timestamp = data.get("timestamp")
        if not timestamp:
            raise ValueError(f"Summary {path} missing 'timestamp'")
        values: Dict[str, float] = {}
        for field in fields:
            if field not in data:
                raise ValueError(f"Summary {path} missing field '{field}'")
            raw = data[field]
            if raw is None:
                raise ValueError(f"Summary {path} field '{field}' is null")
            values[field] = float(raw)
        return cls(timestamp=timestamp, values=values)


def _read_summary(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _list_probe_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_dir()])


def _select_probe(root: Path, timestamp: Optional[str], *, pick: str) -> Path:
    """Select a probe directory by timestamp or chronological order."""

    probes = _list_probe_dirs(root)
    if not probes:
        raise ValueError(f"No probe directories found under {root}")

    if timestamp:
        candidate = root / timestamp
        if not candidate.exists():
            raise ValueError(f"Requested {pick} probe '{timestamp}' not found under {root}")
        return candidate

    if pick == "baseline":
        return probes[0]
    if pick == "target":
        return probes[-1]
    raise ValueError(f"Unknown pick mode '{pick}'")


def _select_baseline_for_target(
    root: Path,
    *,
    target_dir: Path,
    target_summary: Dict[str, Any],
    allow_single_run: bool,
) -> Optional[Path]:
    probes = _list_probe_dirs(root)
    if not probes:
        raise ValueError(f"No probe directories found under {root}")
    if len(probes) == 1:
        if allow_single_run:
            print("Only one probe summary found; skipping drift check for this run.")
            return None
        raise ValueError(
            "Baseline and target summaries resolve to the same file; need distinct runs"
        )

    target_threshold = _coerce_float(target_summary.get(THRESHOLD_FIELD))
    target_config = target_summary.get(CONFIG_FIELD)

    def matches(summary: Dict[str, Any]) -> bool:
        if target_threshold is not None:
            baseline_threshold = _coerce_float(summary.get(THRESHOLD_FIELD))
            if baseline_threshold is None or baseline_threshold != target_threshold:
                return False
        if target_config:
            if summary.get(CONFIG_FIELD) != target_config:
                return False
        return True

    for probe in probes:
        if probe == target_dir:
            continue
        summary_path = probe / "probe_summary.json"
        if not summary_path.exists():
            continue
        try:
            summary = _read_summary(summary_path)
        except (OSError, json.JSONDecodeError):
            continue
        if matches(summary):
            return probe

    if allow_single_run:
        print(
            "No baseline with matching threshold/config found; skipping drift check for this run."
        )
        return None
    raise ValueError(
        "No baseline with matching threshold/config found; run GPU smoke at least twice "
        "or specify --baseline."
    )


def _compute_percentage_delta(new: float, old: float) -> float:
    if old == 0:
        return float("inf")
    return ((new - old) / old) * 100.0


def check_drift(
    *,
    root: Path,
    baseline_ts: Optional[str],
    target_ts: Optional[str],
    fields: Iterable[str],
    max_drift: float,
    allow_improvement: bool,
    allow_single_run: bool,
) -> int:
    target_dir = _select_probe(root, target_ts, pick="target")
    target_summary_path = target_dir / "probe_summary.json"
    target_summary_data = _read_summary(target_summary_path)

    if baseline_ts:
        baseline_dir = _select_probe(root, baseline_ts, pick="baseline")
    else:
        baseline_dir = _select_baseline_for_target(
            root,
            target_dir=target_dir,
            target_summary=target_summary_data,
            allow_single_run=allow_single_run,
        )
        if baseline_dir is None:
            return 0

    baseline_summary = baseline_dir / "probe_summary.json"
    if baseline_summary == target_summary_path:
        if allow_single_run:
            print("Only one probe summary found; skipping drift check for this run.")
            return 0
        raise ValueError(
            "Baseline and target summaries resolve to the same file; need distinct runs"
        )

    baseline = ProbeSnapshot.from_summary(baseline_summary, fields)
    target = ProbeSnapshot.from_summary(target_summary_path, fields)

    print(f"Baseline: {baseline.timestamp} ({baseline_summary})")
    print(f"Target:   {target.timestamp} ({target_summary_path})")

    failures = 0
    for field in fields:
        base_val = baseline.values[field]
        target_val = target.values[field]
        delta = _compute_percentage_delta(target_val, base_val)
        status = "OK"
        if delta < 0 and allow_improvement:
            status = "IMPROVED"
        elif abs(delta) > max_drift:
            status = "DRIFT"
            failures += 1
        print(
            f" - {field}: baseline={base_val:.3f}, target={target_val:.3f}, "
            f"delta={delta:+.2f}% [{status}]"
        )

    if failures:
        print(f"Exceeded drift threshold {max_drift}% on {failures} field(s)")
        return 1

    if allow_improvement:
        print(f"All fields within +{max_drift}% drift threshold (improvements allowed)")
    else:
        print(f"All fields within ±{max_drift}% drift threshold")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare GPU smoke telemetry against a baseline run.",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Directory containing GPU smoke probe subdirectories (default: artifacts/gpu_smoke)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        help="Baseline probe timestamp (default: earliest found)",
    )
    parser.add_argument(
        "--target",
        type=str,
        help="Target probe timestamp to compare (default: latest found)",
    )
    parser.add_argument(
        "--fields",
        type=str,
        nargs="*",
        default=list(DEFAULT_FIELDS),
        help="Fields to compare (default: max_reserved_mib wall_time_seconds)",
    )
    parser.add_argument(
        "--max-drift",
        type=float,
        default=10.0,
        help="Maximum allowed percentage drift before failing (default: 10.0)",
    )
    parser.add_argument(
        "--allow-improvement",
        action="store_true",
        help="Treat negative deltas as improvements and exclude them from drift accounting.",
    )
    parser.add_argument(
        "--allow-single-run",
        action="store_true",
        help="Exit success when only one probe summary is available.",
    )

    args = parser.parse_args(argv)

    try:
        return check_drift(
            root=args.artifact_root,
            baseline_ts=args.baseline,
            target_ts=args.target,
            fields=args.fields,
            max_drift=args.max_drift,
            allow_improvement=args.allow_improvement,
            allow_single_run=args.allow_single_run,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # pragma: no cover - argparse error exits beforehand


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
