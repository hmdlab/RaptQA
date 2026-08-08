"""CLI entry point for RBM sampling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from selex_rbm.cli._struct_feature_args import (
    add_struct_feature_args,
    apply_struct_overrides_to_config,
    struct_feature_overrides_from_args,
)
from selex_rbm.sampling import SampleRunConfig, load_sample_config, run_from_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raptqa-sample",
        description="Generate sequences from an RBM checkpoint using Gibbs sampling.",
    )
    parser.add_argument("--config", type=Path, help="Path to a sampling TOML configuration.")

    parser.add_argument("--data-dir", type=Path, help="Directory containing round CSV files.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Directory containing RBM checkpoints.")
    parser.add_argument("--epoch", type=int, help="Checkpoint epoch to sample from.")

    parser.add_argument(
        "--beta-index",
        type=int,
        help=(
            "Analysed-round index used to condition sampling; -1 selects the final "
            "analysed round."
        ),
    )
    parser.add_argument(
        "--num-samples", type=int, help="Number of Gibbs samples to draw (default 1e6)."
    )
    parser.add_argument("--top-x", type=int, help="Number of top sequences to keep (default 1000).")
    parser.add_argument(
        "--top-y", type=int, help="Nearest neighbours per top sequence (default 10)."
    )
    parser.add_argument(
        "--burn-in", type=int, help="Burn-in iterations before collecting samples (default 50)."
    )
    parser.add_argument(
        "--csv-encoding",
        type=str,
        help="Encoding used when writing the CSV output (default utf-8-sig).",
    )
    parser.add_argument("--output-dir", type=Path, help="Output directory override.")

    parser.add_argument(
        "--ignore-g",
        action="store_true",
        help=(
            "For a multi-temperature RBM, sample from the enrichment-associated E "
            "component without the background G component."
        ),
    )
    parser.add_argument(
        "--no-config-copy",
        action="store_true",
        help="Do not copy the input config into the output directory.",
    )
    parser.add_argument(
        "--sampler-mode",
        type=str,
        choices=["gibbs", "annealing"],
        help="Sampler mode: 'gibbs' (default) or 'annealing'.",
    )
    parser.add_argument(
        "--annealing-temperatures",
        type=str,
        help="Comma-separated list of annealing temperatures (e.g. '2.0,1.5,1.0').",
    )
    parser.add_argument(
        "--annealing-steps-per-temp",
        type=int,
        help="Number of Gibbs steps per annealing temperature level.",
    )
    parser.add_argument(
        "--annealing-burn-in",
        type=int,
        help="Burn-in iterations before annealing (overrides --burn-in for annealing mode).",
    )
    add_struct_feature_args(parser)
    return parser


def _apply_overrides(cfg: SampleRunConfig, args: argparse.Namespace) -> SampleRunConfig:
    updates = {}
    if args.data_dir:
        updates["data_dir"] = args.data_dir
    if args.checkpoint_dir:
        updates["checkpoint_dir"] = args.checkpoint_dir
    if args.epoch is not None:
        updates["epoch"] = args.epoch
    if args.beta_index is not None:
        updates["beta_index"] = args.beta_index
    if args.num_samples is not None:
        updates["num_samples"] = args.num_samples
    if args.top_x is not None:
        updates["top_x"] = args.top_x
    if args.top_y is not None:
        updates["top_y"] = args.top_y
    if args.burn_in is not None:
        updates["burn_in"] = args.burn_in
    if args.csv_encoding:
        updates["csv_encoding"] = args.csv_encoding
    if args.output_dir:
        updates["output_dir"] = args.output_dir
    if args.ignore_g:
        updates["ignore_g"] = True
    if args.no_config_copy:
        updates["save_config_copy"] = False
    if args.sampler_mode:
        updates["sampler_mode"] = args.sampler_mode
    if args.annealing_temperatures:
        temps = [float(part) for part in args.annealing_temperatures.split(",") if part.strip()]
        updates["annealing_temperatures"] = temps
    if args.annealing_steps_per_temp is not None:
        updates["annealing_steps_per_temp"] = args.annealing_steps_per_temp
    if args.annealing_burn_in is not None:
        updates["annealing_burn_in"] = args.annealing_burn_in
    if updates:
        cfg = cfg.with_updates(**updates)
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load_sample_config(args.config)
    cfg = _apply_overrides(cfg, args)

    overrides = struct_feature_overrides_from_args(args)
    if overrides:
        apply_struct_overrides_to_config(cfg.struct_features, overrides)

    output_dir = run_from_config(cfg)
    print(output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
