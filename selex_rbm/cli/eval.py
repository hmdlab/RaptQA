"""CLI entry point for RBM evaluation."""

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
from selex_rbm.eval import EvalRunConfig, load_eval_config, run_from_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raptqa-eval",
        description="Evaluate SELEX RBM checkpoints using a TOML configuration file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to an evaluation TOML file (required unless overrides specify all fields).",
    )

    # Common overrides
    parser.add_argument("--data-dir", type=Path, help="Directory containing SELEX round CSVs.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Directory containing RBM checkpoints.")
    parser.add_argument("--epoch", type=int, help="Checkpoint epoch to evaluate.")
    parser.add_argument(
        "--single-checkpoint",
        type=Path,
        help="Path to the single-beta checkpoint (.pth). Defaults to searching under checkpoint dir.",
    )
    parser.add_argument("--split-json", type=Path, help="Path to split_info.json.")
    parser.add_argument("--output-dir", type=Path, help="Output directory override.")
    parser.add_argument(
        "--summary-path", type=Path, help="Output path for evaluation summary text."
    )

    parser.add_argument(
        "--top-n",
        type=int,
        help=(
            "Use an auxiliary final-round Top-N evaluation cohort (default 50); "
            "overrides a configured read-count threshold."
        ),
    )
    parser.add_argument(
        "--read-count-threshold",
        type=float,
        help=(
            "Evaluate all fixed-test, final-round sequences at or above this raw "
            "read count (for example, 5 for the paper negative log-likelihood "
            "(NLL) cohort)."
        ),
    )
    parser.add_argument(
        "--overlap-max-n",
        type=int,
        help="Maximum N for overlap@N analysis against held-out sequences (default 100).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Number of samples to draw from the models (default 1000).",
    )
    parser.add_argument(
        "--burn-in", type=int, help="Gibbs sampling burn-in iterations (default 50)."
    )
    parser.add_argument("--seed", type=int, help="Random seed controlling evaluation sampling.")

    parser.add_argument(
        "--fac-hidden-e",
        type=int,
        help=(
            "Hidden-unit scaling factor for the enrichment-associated E component "
            "(defaults to checkpoint naming)."
        ),
    )
    parser.add_argument(
        "--fac-hidden-g",
        type=int,
        help=(
            "Hidden-unit scaling factor for the background G component "
            "(defaults to checkpoint naming)."
        ),
    )

    parser.add_argument(
        "--ignore-g",
        action="store_true",
        help=(
            "Deprecated compatibility option; appends '_Eonly' to automatically "
            "generated output names but does not change the evaluation calculation."
        ),
    )
    parser.add_argument(
        "--no-weighted",
        action="store_true",
        help="Do not report read-count-weighted statistics.",
    )
    parser.add_argument(
        "--no-unweighted",
        action="store_true",
        help="Do not report unweighted statistics.",
    )

    parser.add_argument(
        "--disable-ais",
        action="store_true",
        help=(
            "Skip annealed importance sampling (AIS) and normalized negative "
            "log-likelihood estimation."
        ),
    )
    parser.add_argument(
        "--ais-chains",
        type=int,
        help="Number of AIS chains (default 50).",
    )
    parser.add_argument(
        "--ais-intermediates",
        type=int,
        help="Number of intermediate distributions for AIS (default 1000).",
    )
    parser.add_argument(
        "--ais-gibbs-steps",
        type=int,
        help="Number of Gibbs steps per AIS intermediate (default 2).",
    )
    parser.add_argument(
        "--ais-alpha",
        type=float,
        help="Exponent shaping AIS beta schedule (default 4.0).",
    )

    parser.add_argument(
        "--frequency-already-log",
        choices=("true", "false"),
        help="Override automatic detection of whether read counts are log-transformed.",
    )
    parser.add_argument(
        "--no-config-copy",
        action="store_true",
        help="Do not copy the input config into the output directory.",
    )

    add_struct_feature_args(parser)
    return parser


def _apply_overrides(cfg: EvalRunConfig, args: argparse.Namespace) -> EvalRunConfig:
    updates = {}
    if args.data_dir:
        updates["data_dir"] = args.data_dir
    if args.checkpoint_dir:
        updates["checkpoint_dir"] = args.checkpoint_dir
    if args.epoch is not None:
        updates["epoch"] = args.epoch
    if args.single_checkpoint:
        updates["single_checkpoint"] = args.single_checkpoint
    if args.split_json:
        updates["split_json"] = args.split_json
    if args.output_dir:
        updates["output_dir"] = args.output_dir
    if args.summary_path:
        updates["summary_path"] = args.summary_path
    if args.top_n is not None:
        updates["top_n"] = args.top_n
        updates["read_count_threshold"] = None
    if args.read_count_threshold is not None:
        updates["read_count_threshold"] = args.read_count_threshold
    if args.overlap_max_n is not None:
        updates["overlap_max_n"] = args.overlap_max_n
    if args.num_samples is not None:
        updates["num_samples"] = args.num_samples
    if args.burn_in is not None:
        updates["burn_in"] = args.burn_in
    if args.seed is not None:
        updates["seed"] = args.seed
    if args.fac_hidden_e is not None:
        updates["fac_hidden_unit_e"] = args.fac_hidden_e
    if args.fac_hidden_g is not None:
        updates["fac_hidden_unit_g"] = args.fac_hidden_g

    if args.ignore_g:
        updates["ignore_g"] = True
    if args.no_weighted:
        updates["weighted_stats"] = False
    if args.no_unweighted:
        updates["unweighted_stats"] = False

    if args.disable_ais:
        updates["compute_ais"] = False
    if args.ais_chains is not None:
        updates["ais_chains"] = args.ais_chains
    if args.ais_intermediates is not None:
        updates["ais_intermediates"] = args.ais_intermediates
    if args.ais_gibbs_steps is not None:
        updates["ais_gibbs_steps"] = args.ais_gibbs_steps
    if args.ais_alpha is not None:
        updates["ais_alpha"] = args.ais_alpha

    if args.frequency_already_log is not None:
        updates["frequency_already_log"] = args.frequency_already_log == "true"

    if args.no_config_copy:
        updates["save_config_copy"] = False

    if updates:
        cfg = cfg.with_updates(**updates)
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.top_n is not None and args.read_count_threshold is not None:
        parser.error("--top-n and --read-count-threshold are mutually exclusive")

    cfg = load_eval_config(args.config)
    cfg = _apply_overrides(cfg, args)

    overrides = struct_feature_overrides_from_args(args)
    if overrides:
        apply_struct_overrides_to_config(cfg.struct_features, overrides)

    output_dir = run_from_config(cfg)
    print(output_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
