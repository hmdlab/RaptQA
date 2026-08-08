"""CLI entry point for running QUBO submissions."""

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
from selex_rbm.qubo import QuboRunConfig, load_qubo_config, run_from_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raptqa-qubo",
        description=(
            "Solve QUBO problems derived from RBM checkpoints using local or remote backends."
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to a TOML configuration file describing the QUBO job.",
    )
    parser.add_argument("--data-dir", type=str, help="Directory containing SELEX CSV rounds.")
    parser.add_argument("--checkpoint-dir", type=str, help="Directory holding RBM checkpoints.")
    parser.add_argument("--epoch", type=int, help="Epoch number of the checkpoint to use.")
    parser.add_argument(
        "--token",
        type=str,
        help="External-solver access token (prefer the documented environment variables).",
    )

    parser.add_argument(
        "--weight-constraint",
        type=float,
        help="Scale factor kappa used to set one-hot and hidden-unit constraint penalties.",
    )
    parser.add_argument("--top-k", type=int, help="Number of QUBO solutions to retain.")
    parser.add_argument(
        "--near-k", type=int, help="Number of nearest neighbours to annotate per solution."
    )
    parser.add_argument("--timeout-ms", type=int, help="Amplify solver timeout in milliseconds.")
    parser.add_argument(
        "--max-hiddens",
        type=int,
        help="Upper bound on active hidden units; 0 disables this constraint.",
    )
    parser.add_argument("--num-solves", type=int, help="Number of solver iterations to perform.")
    parser.add_argument(
        "--output-dir", type=str, help="Optional override for the output directory."
    )
    parser.add_argument(
        "--solver-mode",
        type=str,
        help="Solver backend ('sqbm', 'fixstars', 'fujitsu-da4', or 'simulated').",
    )
    parser.add_argument(
        "--simulation-samples", type=int, help="Number of samples for simulated solver."
    )
    parser.add_argument(
        "--simulation-batch-size",
        type=int,
        help="Batch size for simulated solver sampling (0 disables batching).",
    )
    parser.add_argument(
        "--simulation-device",
        type=str,
        help="Device for simulated solver sampling ('cpu', 'cuda:0', 'auto').",
    )
    parser.add_argument(
        "--fixstars-solver",
        type=str,
        choices=("qubo", "pubo", "constraint"),
        help="Fixstars Amplify AE solver type (qubo, pubo, or constraint).",
    )
    parser.add_argument(
        "--fixstars-num-gpus", type=int, help="Number of GPUs to request for Fixstars Amplify."
    )
    parser.add_argument(
        "--fixstars-num-outputs",
        type=int,
        help="Number of solutions Fixstars Amplify should return (0 for all).",
    )
    parser.add_argument(
        "--fujitsu-time-limit-sec",
        type=float,
        help="Time limit in seconds for Fujitsu Digital Annealer runs.",
    )
    parser.add_argument(
        "--fujitsu-one-way-one-hot",
        dest="fujitsu_one_way_one_hot",
        action="store_true",
        help="Enable one-way one-hot group detection on Fujitsu Digital Annealer.",
    )
    parser.add_argument(
        "--fujitsu-disable-one-way-one-hot",
        dest="fujitsu_one_way_one_hot",
        action="store_false",
        help="Disable one-way one-hot group detection on Fujitsu Digital Annealer.",
    )
    parser.set_defaults(fujitsu_one_way_one_hot=None)
    parser.add_argument(
        "--beta-index",
        type=int,
        help=(
            "Analysed-round index used only for nearest-neighbour annotation; "
            "-1 selects the final round."
        ),
    )
    parser.add_argument("--seed", type=int, help="Random seed used by local sampling.")
    parser.add_argument(
        "--csv-encoding", type=str, help="Encoding for the generated CSV (default utf-8-sig)."
    )

    add_struct_feature_args(parser)
    return parser


def _build_config_from_args(args: argparse.Namespace) -> QuboRunConfig:
    data_dir = args.data_dir
    checkpoint_dir = args.checkpoint_dir
    if not (data_dir and checkpoint_dir and args.epoch is not None):
        raise SystemExit(
            "Either --config must be supplied or all of --data-dir, --checkpoint-dir, and --epoch must be provided."
        )

    cfg = QuboRunConfig(
        data_dir=Path(data_dir),
        checkpoint_dir=Path(checkpoint_dir),
        epoch=args.epoch,
    )
    if args.weight_constraint is not None:
        cfg.weight_constraint = args.weight_constraint
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.near_k is not None:
        cfg.near_k = args.near_k
    if args.timeout_ms is not None:
        cfg.timeout_ms = args.timeout_ms
    if args.max_hiddens is not None:
        cfg.max_hiddens = args.max_hiddens
    if args.num_solves is not None:
        cfg.num_solves = args.num_solves
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    if args.token:
        cfg.solver.token = args.token
    if args.solver_mode:
        cfg.solver.mode = args.solver_mode
    if args.simulation_samples is not None:
        cfg.solver.simulation_samples = args.simulation_samples
    if args.simulation_batch_size is not None:
        cfg.solver.simulation_batch_size = args.simulation_batch_size
    if args.simulation_device:
        cfg.solver.simulation_device = args.simulation_device
    if args.fixstars_num_gpus is not None:
        cfg.solver.fixstars_num_gpus = args.fixstars_num_gpus
    if args.fixstars_num_outputs is not None:
        cfg.solver.fixstars_num_outputs = args.fixstars_num_outputs
    if args.fixstars_solver:
        cfg.solver.fixstars_solver = str(args.fixstars_solver).upper()
    if args.fujitsu_time_limit_sec is not None:
        cfg.solver.fujitsu_time_limit_sec = args.fujitsu_time_limit_sec
    if args.fujitsu_one_way_one_hot is not None:
        cfg.solver.fujitsu_one_way_one_hot = args.fujitsu_one_way_one_hot
    if args.beta_index is not None:
        cfg.beta_index = args.beta_index
    if args.seed is not None:
        cfg.seed = args.seed
    if args.csv_encoding:
        cfg.csv_encoding = args.csv_encoding
    struct_overrides = struct_feature_overrides_from_args(args)
    if struct_overrides:
        apply_struct_overrides_to_config(cfg.struct_features, struct_overrides)
    return cfg


def _apply_overrides(cfg: QuboRunConfig, args: argparse.Namespace) -> QuboRunConfig:
    if args.weight_constraint is not None:
        cfg.weight_constraint = args.weight_constraint
    if args.top_k is not None:
        cfg.top_k = args.top_k
    if args.near_k is not None:
        cfg.near_k = args.near_k
    if args.timeout_ms is not None:
        cfg.timeout_ms = args.timeout_ms
    if args.max_hiddens is not None:
        cfg.max_hiddens = args.max_hiddens
    if args.num_solves is not None:
        cfg.num_solves = args.num_solves
    if args.output_dir:
        cfg.output_dir = Path(args.output_dir)
    if args.token:
        cfg.solver.token = args.token
    if args.solver_mode:
        cfg.solver.mode = args.solver_mode
    if args.simulation_samples is not None:
        cfg.solver.simulation_samples = args.simulation_samples
    if args.simulation_batch_size is not None:
        cfg.solver.simulation_batch_size = args.simulation_batch_size
    if args.simulation_device:
        cfg.solver.simulation_device = args.simulation_device
    if args.fixstars_num_gpus is not None:
        cfg.solver.fixstars_num_gpus = args.fixstars_num_gpus
    if args.fixstars_num_outputs is not None:
        cfg.solver.fixstars_num_outputs = args.fixstars_num_outputs
    if args.fixstars_solver:
        cfg.solver.fixstars_solver = str(args.fixstars_solver).upper()
    if args.fujitsu_time_limit_sec is not None:
        cfg.solver.fujitsu_time_limit_sec = args.fujitsu_time_limit_sec
    if args.fujitsu_one_way_one_hot is not None:
        cfg.solver.fujitsu_one_way_one_hot = args.fujitsu_one_way_one_hot
    if args.epoch is not None:
        cfg.epoch = args.epoch
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if args.checkpoint_dir:
        cfg.checkpoint_dir = Path(args.checkpoint_dir)
    if args.beta_index is not None:
        cfg.beta_index = args.beta_index
    if args.seed is not None:
        cfg.seed = args.seed
    if args.csv_encoding:
        cfg.csv_encoding = args.csv_encoding
    struct_overrides = struct_feature_overrides_from_args(args)
    if struct_overrides:
        apply_struct_overrides_to_config(cfg.struct_features, struct_overrides)
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_qubo_config(args.config)
        cfg = _apply_overrides(cfg, args)
    else:
        cfg = _build_config_from_args(args)

    out_dir = run_from_config(cfg)
    print(out_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
