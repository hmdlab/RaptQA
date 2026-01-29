"""Public CLI wrapper for running SELEX RBM training."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, Sequence

from selex_rbm.cli._struct_feature_args import (
    add_struct_feature_args,
    struct_feature_overrides_from_args,
)
from selex_rbm.training.config import (
    apply_runtime_overrides,
    apply_struct_feature_overrides,
    load_training_config,
)


def _parse_schedule(raw: str) -> Dict[str, Any]:
    if not raw:
        raise argparse.ArgumentTypeError("Annealing schedule cannot be empty")
    result: Dict[str, Any] = {}
    for segment in raw.split(","):
        part = segment.strip()
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                "Invalid annealing schedule component; expected key=value pairs"
            )
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise argparse.ArgumentTypeError("Annealing schedule keys must be non-empty")
        if key in {"start", "end"}:
            result[key] = float(value)
        elif key == "steps":
            result[key] = int(value)
        elif key == "values":
            if not value:
                result[key] = []
            else:
                tokens = value.replace(";", "|").split("|")
                result[key] = [float(tok) for tok in tokens if tok]
        elif key == "clamp":
            result[key] = value.lower() in {"1", "true", "yes", "on"}
        else:
            result[key] = value
    if "values" in result and "steps" not in result:
        result["steps"] = len(result["values"])
    if "steps" not in result:
        raise argparse.ArgumentTypeError(
            "Annealing schedule requires a 'steps' entry or values list"
        )
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="selex-rbm-train",
        description="Train SELEX RBM models using a TOML configuration file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to a TOML configuration file overriding default settings.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in the output directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        help="Device override, e.g. 'cpu' or 'cuda:0'.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed override applied to torch/numpy/random modules.",
    )
    parser.add_argument(
        "--no-config-copy",
        action="store_true",
        help="Skip storing the input configuration snapshot alongside outputs.",
    )
    parser.add_argument(
        "--vram-threshold",
        type=int,
        help="Override the VRAM guard threshold (MiB) when using trainer services.",
    )
    parser.add_argument(
        "--annealing-schedule",
        type=str,
        help=(
            "Temperature schedule defined as key=value pairs (e.g. "
            "'mode=linear,start=1.0,end=0.1,steps=5')."
        ),
    )
    parser.add_argument(
        "--single-beta",
        type=str,
        help="Round identifier to enable the SingleBeta workflow pipeline.",
    )
    parser.add_argument(
        "--trainer-services",
        dest="trainer_services",
        action="store_true",
        help="Enable the service-based trainer pipeline.",
    )
    parser.add_argument(
        "--no-trainer-services",
        dest="trainer_services",
        action="store_false",
        help="Disable the service-based trainer pipeline.",
    )
    parser.set_defaults(trainer_services=None)
    add_struct_feature_args(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point using the refactored :class:`selex_rbm.training.Trainer`."""

    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load_training_config(args.config)
    annealing_schedule = None
    if args.annealing_schedule:
        annealing_schedule = _parse_schedule(args.annealing_schedule)

    struct_overrides = struct_feature_overrides_from_args(args)
    if struct_overrides:
        apply_struct_feature_overrides(cfg, **struct_overrides)

    apply_runtime_overrides(
        cfg,
        resume=True if args.resume else None,
        device=args.device,
        seed=args.seed,
        save_config_copy=False if args.no_config_copy else None,
        vram_threshold_mib=args.vram_threshold,
        annealing_schedule=annealing_schedule,
        single_beta_round=args.single_beta,
        use_trainer_services=args.trainer_services,
    )

    # Lazy import keeps startup fast if the CLI is not invoked directly.
    from selex_rbm.training import Trainer

    Trainer(cfg).run()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via entry point
    sys.exit(main())
