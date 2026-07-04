#!/usr/bin/env python3
"""Orchestrate the RAPT3 short dot/MSA runs, manifest update, and comparison."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence


def _run_cmd(desc: str, cmd: Sequence[str], *, dry_run: bool) -> None:
    print(desc)
    print("  ", " ".join(str(part) for part in cmd))
    if dry_run:
        return
    subprocess.run(list(cmd), check=True)


def _train(label: str, config: Path, *, dry_run: bool, extra_args: Sequence[str]) -> None:
    cmd = [
        sys.executable,
        "-m",
        "selex_rbm.cli.train",
        "--config",
        str(config),
        "--no-config-copy",
    ]
    cmd.extend(extra_args)
    _run_cmd(f"[train:{label}]", cmd, dry_run=dry_run)


def _sample(
    label: str, config: Path, output_dir: Path, *, dry_run: bool, extra_args: Sequence[str]
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "selex_rbm.cli.sample",
        "--config",
        str(config),
        "--output-dir",
        str(output_dir),
        "--no-config-copy",
    ]
    cmd.extend(extra_args)
    _run_cmd(f"[sample:{label}]", cmd, dry_run=dry_run)


def _generate_manifest(
    alignment_root: Path, output_path: Path, *, dry_run: bool, sequence_length: int | None
) -> None:
    cmd = [
        sys.executable,
        "scripts/preprocess/generate_msa_manifest.py",
        str(alignment_root),
        "--output",
        str(output_path),
    ]
    if sequence_length:
        cmd.extend(["--sequence-length", str(sequence_length)])
    _run_cmd("[manifest]", cmd, dry_run=dry_run)


def _compare(auto_dot_root: Path, auto_msa_root: Path, auto_output: Path, *, dry_run: bool) -> None:
    cmd = [
        sys.executable,
        "scripts/pipeline/run_rapt3_short_pipeline.py",
        "--auto-dot-root",
        str(auto_dot_root),
        "--auto-msa-root",
        str(auto_msa_root),
        "--auto-output-dir",
        str(auto_output.parent),
        "--auto-output-name",
        auto_output.name,
    ]
    _run_cmd("[compare]", cmd, dry_run=dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dot-train-config",
        type=Path,
        default=Path("config/reference/rapt3_struct_experiment_short_sample.toml"),
    )
    parser.add_argument(
        "--msa-train-config",
        type=Path,
        default=Path("config/reference/rapt3_struct_experiment_short_msa_sample.toml"),
    )
    parser.add_argument(
        "--dot-sample-config",
        type=Path,
        default=Path("config/reference/rapt3_struct_sampling_base.toml"),
    )
    parser.add_argument(
        "--msa-sample-config",
        type=Path,
        default=Path("config/reference/rapt3_struct_sampling_base.toml"),
    )
    parser.add_argument(
        "--dot-sample-output",
        type=Path,
        default=Path("artifacts/struct_feature_experiments/rapt3_short/dot/samples"),
    )
    parser.add_argument(
        "--msa-sample-output",
        type=Path,
        default=Path("artifacts/struct_feature_experiments/rapt3_short/msa/samples"),
    )
    parser.add_argument(
        "--alignment-root", type=Path, default=Path("artifacts/struct_cache/rapt3/mafft_ginsi_full")
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("artifacts/struct_cache/rapt3/fixed_context_manifest.json"),
    )
    parser.add_argument("--manifest-sequence-length", type=int, default=40)
    parser.add_argument(
        "--auto-dot-root",
        type=Path,
        default=Path("artifacts/struct_feature_experiments/rapt3_short/dot"),
    )
    parser.add_argument(
        "--auto-msa-root",
        type=Path,
        default=Path("artifacts/struct_feature_experiments/rapt3_short/msa"),
    )
    parser.add_argument(
        "--auto-output",
        type=Path,
        default=Path(
            "artifacts/struct_feature_experiments/rapt3_short/dot_vs_msa_summary_latest.json"
        ),
    )
    parser.add_argument("--train-extra-arg", action="append", default=[])
    parser.add_argument("--sample-extra-arg", action="append", default=[])
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-sample", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    train_extra = args.train_extra_arg
    sample_extra = args.sample_extra_arg

    if not args.skip_train:
        _train("dot", args.dot_train_config, dry_run=args.dry_run, extra_args=train_extra)
        _train("msa", args.msa_train_config, dry_run=args.dry_run, extra_args=train_extra)

    if not args.skip_sample:
        _sample(
            "dot",
            args.dot_sample_config,
            args.dot_sample_output,
            dry_run=args.dry_run,
            extra_args=sample_extra,
        )
        _sample(
            "msa",
            args.msa_sample_config,
            args.msa_sample_output,
            dry_run=args.dry_run,
            extra_args=sample_extra,
        )

    if not args.skip_manifest:
        _generate_manifest(
            args.alignment_root,
            args.manifest_output,
            dry_run=args.dry_run,
            sequence_length=args.manifest_sequence_length,
        )

    if not args.skip_compare:
        _compare(
            args.auto_dot_root,
            args.auto_msa_root,
            args.auto_output,
            dry_run=args.dry_run,
        )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
