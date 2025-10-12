#!/usr/bin/env python3
"""Run struct feature training experiments for specified modes."""

from __future__ import annotations

import argparse
from pathlib import Path

from selex_rbm.training.experiments import (
    StructExperimentMode,
    run_struct_feature_experiment,
)


def _parse_modes(raw: str) -> tuple[StructExperimentMode, ...]:
    modes: list[StructExperimentMode] = []
    for chunk in raw.split(","):
        text = chunk.strip()
        if not text:
            continue
        if "=" not in text:
            raise argparse.ArgumentTypeError("mode specification must be name=features")
        name, features = text.split("=", 1)
        feature_list = [item.strip() for item in features.split("+") if item.strip()]
        if not feature_list:
            raise argparse.ArgumentTypeError("mode features cannot be empty")
        modes.append(StructExperimentMode(name=name.strip(), features=feature_list))
    if not modes:
        raise argparse.ArgumentTypeError("at least one mode must be specified")
    return tuple(modes)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare structural feature configurations.")
    parser.add_argument("--config", required=True, help="Path to base training config (TOML)")
    parser.add_argument(
        "--modes",
        default="dot_bracket=dot_bracket,msa=msa",
        help="Comma-separated list of name=feature+feature specifications (default dot_bracket vs msa)",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("artifacts/struct_feature_experiments"),
        help="Directory to store experiment outputs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    modes = _parse_modes(args.modes)
    run_struct_feature_experiment(
        config_path=str(args.config),
        output_root=args.output_root,
        modes=modes,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
