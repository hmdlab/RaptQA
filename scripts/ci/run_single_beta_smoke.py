"""Run a SingleBeta smoke test and validate summary status."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Iterable, Optional, Sequence, Set


def _load_config(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _candidate_summary_paths(config_path: Path, payload: dict) -> list[Path]:
    runtime = payload.get("runtime", {})
    single_beta = runtime.get("single_beta", {})
    suffix = single_beta.get("output_suffix") or single_beta.get("round_id") or "single_beta"
    expected_suffix = f"Result_{suffix}"

    config_dir = config_path.resolve().parent
    outputs = payload.get("outputs", {})
    output_dir = outputs.get("output_dir")

    base_candidates: list[Path] = []
    if output_dir:
        raw = Path(output_dir).expanduser()
        if raw.is_absolute():
            base_candidates.append(raw)
        else:
            base_candidates.append((config_dir / raw).resolve())
            base_candidates.append((Path.cwd() / raw).resolve())
    base_candidates.append(config_dir)

    seen: set[Path] = set()
    result_roots: list[Path] = []
    for base in base_candidates:
        base = base.resolve()
        root = base if base.name == expected_suffix else base / expected_suffix
        root = root.resolve()
        if root not in seen:
            seen.add(root)
            result_roots.append(root)

    candidates: list[Path] = []
    for root in result_roots:
        candidates.append(root / "single_beta" / "single_beta_summary.json")
    return candidates


def _select_summary_path(candidates: Sequence[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _check_statuses(summary_path: Path, allowed: Set[str]) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    missing = {key for key in ("train", "eval", "sample", "qubo") if key not in metrics}
    if missing:
        raise RuntimeError(f"Summary missing stages: {sorted(missing)}")
    bad = {
        stage: info.get("status")
        for stage, info in metrics.items()
        if info.get("status") not in allowed
    }
    if bad:
        pairs = ", ".join(f"{stage}={status}" for stage, status in bad.items())
        raise RuntimeError(f"Unexpected stage status: {pairs} (allowed: {sorted(allowed)})")


def _parse_eval_metrics(summary_path: Path) -> tuple[float, float]:
    single_weighted: Optional[float] = None
    multi_weighted: Optional[float] = None
    with summary_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("Single-"):
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 3:
                    try:
                        single_weighted = float(parts[2])
                    except ValueError:
                        pass
            elif line.startswith("Multi-"):
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 3:
                    try:
                        multi_weighted = float(parts[2])
                    except ValueError:
                        pass
    if single_weighted is None or multi_weighted is None:
        raise RuntimeError("Unable to parse weighted reconstruction errors from evaluation summary")
    return single_weighted, multi_weighted


def _latest_file(directory: Path, pattern: str) -> Path:
    candidates = list(directory.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"No files matching '{pattern}' in {directory}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _compute_unique_ratio(sample_dir: Path, threshold: float) -> float:
    metadata_path = _latest_file(sample_dir, "*.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    csv_name = metadata.get("csv")
    top_x = int(metadata.get("top_x", 0) or 0)
    csv_path = sample_dir / csv_name if csv_name else _latest_file(sample_dir, "*.csv")

    sequences: set[str] = set()
    total_rows = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            sequence_key = None
            for key in row.keys():
                if key and key.strip().lower() == "sequence":
                    sequence_key = key
                    break
            seq = ""
            if sequence_key is not None:
                seq = (row.get(sequence_key) or "").strip()
            if seq:
                sequences.add(seq)
            total_rows += 1

    if total_rows == 0:
        raise RuntimeError("Sampling CSV is empty")
    denom = top_x if top_x > 0 else total_rows
    denom = min(denom, total_rows)
    unique_ratio = len(sequences) / max(denom, 1)
    if unique_ratio < threshold:
        raise RuntimeError(
            f"Unique sequence ratio {unique_ratio:.3f} below threshold {threshold:.3f} (unique={len(sequences)}, total={total_rows}, top_x={top_x})"
        )
    return unique_ratio


def _check_qubo_solutions(qubo_dir: Path, min_solutions: int) -> int:
    metadata_path = _latest_file(qubo_dir, "*metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    num_solutions = int(metadata.get("num_solutions", 0))
    if num_solutions < min_solutions:
        raise RuntimeError(f"QUBO solutions {num_solutions} below threshold {min_solutions}")
    return num_solutions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SingleBeta smoke test via CLI and ensure all stages succeed.",
    )
    parser.add_argument(
        "--config", required=True, type=Path, help="Training TOML configuration path."
    )
    parser.add_argument(
        "--round-id",
        required=False,
        help="Round identifier (defaults to config runtime.single_beta.round_id).",
    )
    parser.add_argument(
        "--device", default="cpu", help="Device passed to selex_rbm.cli.train (e.g. cpu, cuda:0)."
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable to invoke.")
    parser.add_argument(
        "--allow-status",
        action="append",
        default=["completed"],
        help="Additional stage statuses to accept (default: completed).",
    )
    parser.add_argument(
        "--max-weighted-recon-delta",
        type=float,
        default=0.10,
        help="Maximum allowed relative increase (Single vs multi) for weighted recon error.",
    )
    parser.add_argument(
        "--min-unique-ratio",
        type=float,
        default=0.95,
        help="Minimum ratio of unique sequences in sampling CSV (unique/top_x).",
    )
    parser.add_argument(
        "--min-qubo-solutions",
        type=int,
        default=150,
        help="Minimum number of QUBO solutions expected.",
    )
    parser.add_argument(
        "--eval-summary-name",
        default="evaluation_summary.txt",
        help="Filename of the evaluation summary text (default: evaluation_summary.txt).",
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

    summary_candidates = _candidate_summary_paths(config_path, payload)
    summary_path = _select_summary_path(summary_candidates)

    if not args.dry_run:
        cmd = [
            args.python,
            "-m",
            "selex_rbm.cli.train",
            "--config",
            str(config_path),
            "--single-beta",
            str(round_id),
            "--device",
            args.device,
        ]
        subprocess.run(cmd, check=True)

        summary_path = _select_summary_path(summary_candidates)

    if not summary_path.exists():
        raise FileNotFoundError(f"SingleBeta summary not found at {summary_path}")

    allowed = set(args.allow_status)
    _check_statuses(summary_path, allowed)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary.get("metrics", {})

    eval_dir = Path(metrics.get("eval", {}).get("output_dir", summary_path.parent))
    eval_summary = eval_dir / args.eval_summary_name
    single_wr, multi_wr = _parse_eval_metrics(eval_summary)
    if multi_wr != 0:
        delta = (single_wr - multi_wr) / multi_wr
        if delta > args.max_weighted_recon_delta:
            raise RuntimeError(
                f"Weighted recon error delta {delta:.3%} exceeds threshold {args.max_weighted_recon_delta:.3%} (single={single_wr:.4f}, multi={multi_wr:.4f})"
            )
        print(
            f"Weighted recon error delta {delta:.3%} within threshold (single={single_wr:.4f}, multi={multi_wr:.4f})"
        )
    else:
        print("Skipping recon error delta check (multi-beta value is zero)")

    sample_dir = Path(metrics.get("sample", {}).get("output_dir", summary_path.parent))
    unique_ratio = _compute_unique_ratio(sample_dir, args.min_unique_ratio)
    print(f"Unique sequence ratio {unique_ratio:.3f} >= {args.min_unique_ratio:.3f}")

    qubo_dir = Path(metrics.get("qubo", {}).get("output_dir", summary_path.parent))
    num_solutions = _check_qubo_solutions(qubo_dir, args.min_qubo_solutions)
    print(f"QUBO solutions {num_solutions} >= {args.min_qubo_solutions}")

    print(f"SingleBeta smoke passed: summary={summary_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
