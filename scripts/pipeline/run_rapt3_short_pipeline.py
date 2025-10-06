#!/usr/bin/env python3
"""Automate comparison + annealer runs for the RAPT3 short structural pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional, Tuple

from scripts.analysis import compare_struct_modes  # type: ignore[import]


def _load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_samples(path: Path) -> dict[str, int]:
    return compare_struct_modes.load_sample_counts(path)  # type: ignore[arg-type]


def _resolve_auto_paths(root: Path) -> Tuple[Path, Optional[Path]]:
    summary_path = root / "reports" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary not found under {root}: {summary_path}")
    sample_dir = root / "samples"
    csv_candidates = sorted(sample_dir.rglob("*.csv")) if sample_dir.exists() else []
    latest_csv = csv_candidates[-1] if csv_candidates else None
    return summary_path, latest_csv


def _run_compare(
    *,
    dot_summary: Path,
    msa_summary: Path,
    dot_samples: Optional[Path],
    msa_samples: Optional[Path],
    output_path: Path,
    sample_top_n: int,
    sample_smoothing: float,
    dry_run: bool,
) -> None:
    cmd_description = (
        f"compare_struct_modes -> {output_path} (dot_summary={dot_summary}, "
        f"msa_summary={msa_summary}, dot_samples={dot_samples}, msa_samples={msa_samples}, "
        f"top_n={sample_top_n}, smoothing={sample_smoothing})"
    )
    print(cmd_description)
    if dry_run:
        return

    dot_summary_payload = _load_summary(dot_summary)
    msa_summary_payload = _load_summary(msa_summary)

    if (dot_samples is None) != (msa_samples is None):
        raise ValueError("dot_samples and msa_samples must be provided together")

    dot_counts = _load_samples(dot_samples) if dot_samples else None
    msa_counts = _load_samples(msa_samples) if msa_samples else None

    result = compare_struct_modes.compare_struct_modes(
        dot_summary_payload,
        msa_summary_payload,
        dot_sample_counts=dot_counts,
        msa_sample_counts=msa_counts,
        sample_top_n=sample_top_n,
        sample_smoothing=sample_smoothing,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _run_annealer(
    *,
    config: Path,
    solver_modes: str,
    output_root: Path,
    top_k: Optional[int],
    num_solves: Optional[int],
    timeout_ms: Optional[int],
    ignore_failures: bool,
    dry_run: bool,
) -> None:
    cmd: list[str] = [
        sys.executable,
        "scripts/annealer/run_annealer_sampling.py",
        "--config",
        str(config),
        "--solver-modes",
        solver_modes,
        "--output-root",
        str(output_root),
    ]
    if top_k is not None:
        cmd.extend(["--top-k", str(top_k)])
    if num_solves is not None:
        cmd.extend(["--num-solves", str(num_solves)])
    if timeout_ms is not None:
        cmd.extend(["--timeout-ms", str(timeout_ms)])
    if ignore_failures:
        cmd.append("--ignore-failures")

    print("Executing:", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auto-dot-root", type=Path)
    parser.add_argument("--auto-msa-root", type=Path)
    parser.add_argument(
        "--auto-output-dir",
        type=Path,
        help="Directory to store compare output when using auto roots (default: <dot_root>/..)",
    )
    parser.add_argument(
        "--auto-output-name",
        type=str,
        default="dot_vs_msa_summary.json",
        help="Filename for compare output when using auto roots.",
    )
    parser.add_argument("--dot-summary", type=Path)
    parser.add_argument("--msa-summary", type=Path)
    parser.add_argument("--dot-samples", type=Path)
    parser.add_argument("--msa-samples", type=Path)
    parser.add_argument("--compare-output", type=Path)
    parser.add_argument("--sample-top-n", type=int, default=500)
    parser.add_argument("--sample-smoothing", type=float, default=1e-8)

    parser.add_argument("--annealer-config", type=Path)
    parser.add_argument("--annealer-solver-modes", type=str, default="sqbm,fujitsu-da4")
    parser.add_argument("--annealer-output-root", type=Path)
    parser.add_argument("--annealer-top-k", type=int)
    parser.add_argument("--annealer-num-solves", type=int)
    parser.add_argument("--annealer-timeout-ms", type=int)
    parser.add_argument("--annealer-ignore-failures", action="store_true")

    parser.add_argument("--dry-run", action="store_true", help="Print actions without executing")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(list(argv) if argv is not None else None)

    dot_summary = args.dot_summary
    msa_summary = args.msa_summary
    dot_samples = args.dot_samples
    msa_samples = args.msa_samples
    compare_output = args.compare_output

    if args.auto_dot_root or args.auto_msa_root:
        if not (args.auto_dot_root and args.auto_msa_root):
            raise SystemExit("Both --auto-dot-root and --auto-msa-root must be provided together")
        dot_summary, dot_samples = _resolve_auto_paths(args.auto_dot_root)
        msa_summary, msa_samples = _resolve_auto_paths(args.auto_msa_root)
        output_dir = args.auto_output_dir or args.auto_dot_root.parent
        compare_output = output_dir / args.auto_output_name
        print(
            "[auto] dot_summary=", dot_summary,
            "dot_samples=", dot_samples,
            "msa_summary=", msa_summary,
            "msa_samples=", msa_samples,
            "compare_output=", compare_output,
        )
    if dot_summary is None or msa_summary is None or compare_output is None:
        raise SystemExit("dot/msa summary paths and compare output must be specified")

    _run_compare(
        dot_summary=dot_summary,
        msa_summary=msa_summary,
        dot_samples=dot_samples,
        msa_samples=msa_samples,
        output_path=compare_output,
        sample_top_n=args.sample_top_n,
        sample_smoothing=args.sample_smoothing,
        dry_run=args.dry_run,
    )

    if args.annealer_config:
        output_root = (
            args.annealer_output_root
            if args.annealer_output_root is not None
            else args.compare_output.parent / "annealer_runs"
        )
        _run_annealer(
            config=args.annealer_config,
            solver_modes=args.annealer_solver_modes,
            output_root=output_root,
            top_k=args.annealer_top_k,
            num_solves=args.annealer_num_solves,
            timeout_ms=args.annealer_timeout_ms,
            ignore_failures=args.annealer_ignore_failures,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
