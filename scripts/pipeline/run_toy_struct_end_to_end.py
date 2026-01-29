#!/usr/bin/env python3
"""Run the toy_data_10 structural pipeline end-to-end and benchmark sampling outputs."""

from __future__ import annotations

import argparse
import json
import os
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Mapping, MutableMapping, Optional, Sequence

from selex_rbm.config import StructFeatureConfig
from selex_rbm.qubo import QuboRunConfig, run_from_config as run_qubo
from selex_rbm.qubo.config import SolverConfig
from selex_rbm.sampling import SampleRunConfig, run_from_config as run_sampling
from selex_rbm.training import Trainer
from selex_rbm.training.config import (
    apply_runtime_overrides,
    load_training_config,
)
from selex_rbm.training.output import derive_result_directory

TRUTH_ROUND_DEFAULT = Path("data/toy_data_10/processed/counts/8R.csv")
DEFAULT_OUTPUT_ROOT = Path("artifacts/struct_feature_experiments/toy_struct_end_to_end")
KL_SMOOTHING = 1e-9


@dataclass
class ModeSpec:
    """Configuration bundle for a training/sampling mode."""

    name: str
    config_path: Path


@dataclass
class ModeOutcome:
    name: str
    result_dir: Path
    epoch: int
    sample_csv: Path
    qubo_dir: Path
    metrics: Dict[str, object]


def _find_latest_epoch(result_dir: Path) -> int:
    checkpoints = sorted(result_dir.glob("checkpoint_epoch_*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {result_dir}")
    latest = max(checkpoints, key=lambda path: int(path.stem.split("_")[-1]))
    return int(latest.stem.split("_")[-1])


def _load_truth_counts(path: Path) -> Dict[str, float]:
    import csv

    counts: Dict[str, float] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Aptamer_sequence" not in reader.fieldnames:
            raise ValueError(f"Missing Aptamer_sequence column in {path}")
        if "read_counts" not in reader.fieldnames:
            raise ValueError(f"Missing read_counts column in {path}")
        for row in reader:
            seq_raw = (row.get("Aptamer_sequence") or "").strip().upper().replace("T", "U")
            if not seq_raw:
                continue
            try:
                value = math.exp(float(row.get("read_counts", 0.0)))
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            counts[seq_raw] = counts.get(seq_raw, 0.0) + value
    if not counts:
        raise ValueError(f"No usable counts extracted from {path}")
    return counts


def _load_sample_counts(path: Path) -> Dict[str, float]:
    import csv

    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV: {path}")
        sequence_field: Optional[str] = None
        count_field: Optional[str] = None
        for field in reader.fieldnames:
            normalised = field.strip().lower().lstrip("\ufeff")
            if normalised == "sequence":
                sequence_field = field
            elif normalised == "count":
                count_field = field
        if not sequence_field or not count_field:
            raise ValueError(f"CSV {path} must include sequence/count columns")
        counts: Dict[str, float] = {}
        for row in reader:
            seq = (row.get(sequence_field) or "").strip().upper().replace("T", "U")
            if not seq:
                continue
            raw = row.get(count_field)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            counts[seq] = counts.get(seq, 0.0) + value
    if not counts:
        raise ValueError(f"Sample CSV {path} did not yield any counts")
    return counts


def _normalise(counts: Mapping[str, float], support: Iterable[str]) -> Dict[str, float]:
    total = 0.0
    result: Dict[str, float] = {}
    support_list = list(support)
    for key in support_list:
        total += counts.get(key, 0.0) + KL_SMOOTHING
    if total <= 0:
        raise ValueError("Probability normalisation denominator is zero")
    for key in support_list:
        result[key] = (counts.get(key, 0.0) + KL_SMOOTHING) / total
    return result


def _top_sequences(counts: Mapping[str, float], top_n: int) -> list[str]:
    entries = sorted(
        ((seq, val) for seq, val in counts.items()), key=lambda item: (-item[1], item[0])
    )
    return [seq for seq, _ in entries[:top_n]]


def compute_distribution_metrics(
    *,
    truth_counts: Mapping[str, float],
    sample_counts: Mapping[str, float],
    top_n: int,
) -> Dict[str, object]:
    support = sorted({*truth_counts.keys(), *sample_counts.keys()})
    truth_prob = _normalise(truth_counts, support)
    sample_prob = _normalise(sample_counts, support)

    def _kl(p: Mapping[str, float], q: Mapping[str, float]) -> float:
        total = 0.0
        for key, value in p.items():
            if value <= 0:
                continue
            total += value * (math.log(value) - math.log(q.get(key, KL_SMOOTHING)))
        return total

    kl_truth_to_sample = _kl(truth_prob, sample_prob)
    kl_sample_to_truth = _kl(sample_prob, truth_prob)

    top_truth = _top_sequences(truth_counts, top_n)
    top_sample = _top_sequences(sample_counts, top_n)
    overlap = [seq for seq in top_truth if seq in set(top_sample)]

    metrics: Dict[str, object] = {
        "support_size": len(support),
        "truth_total": float(sum(truth_counts.values())),
        "sample_total": float(sum(sample_counts.values())),
        "sample_unique": len(sample_counts),
        "kl_truth_to_sample": kl_truth_to_sample,
        "kl_sample_to_truth": kl_sample_to_truth,
        "kl_symmetric": 0.5 * (kl_truth_to_sample + kl_sample_to_truth),
        "top_n": top_n,
        "top_overlap_count": len(overlap),
        "top_overlap_ratio": len(overlap) / max(1, min(len(top_truth), len(top_sample))),
        "top_truth": top_truth,
        "top_sample": top_sample,
    }
    return metrics


def _clone_struct_config(
    cfg: StructFeatureConfig, cache_root: Optional[Path]
) -> StructFeatureConfig:
    cloned = StructFeatureConfig.from_mapping(cfg.to_mapping())
    if cache_root is not None:
        cloned.apply_overrides(cache_root=str(cache_root))
    return cloned


def run_mode(
    *,
    spec: ModeSpec,
    output_root: Path,
    truth_counts: Mapping[str, float],
    num_samples: int,
    top_n: int,
    reuse: bool,
    dry_run: bool,
    annealer_solver_modes: Sequence[str],
    allow_gpu: bool,
) -> ModeOutcome:
    mode_root = output_root / spec.name
    samples_root = mode_root / "samples"
    qubo_root = mode_root / "qubo"
    samples_root.mkdir(parents=True, exist_ok=True)
    qubo_root.mkdir(parents=True, exist_ok=True)

    cfg = load_training_config(str(spec.config_path))
    existing_cache = cfg.runtime.struct_features.cache_root
    cache_override: Optional[Path] = None
    if existing_cache:
        cache_override = Path(existing_cache)
    else:
        cache_override = mode_root / "struct_cache"
    struct_cfg = _clone_struct_config(cfg.runtime.struct_features, cache_override)
    cfg.runtime.struct_features = struct_cfg
    apply_runtime_overrides(cfg, device="cpu", save_config_copy=False)

    result_dir = derive_result_directory(cfg)
    if dry_run:
        print(f"[dry-run] Trainer(cfg={spec.config_path}) -> {result_dir}")
        epoch = 0
    else:
        if not result_dir.exists() or not reuse:
            Trainer(cfg).run()
        else:
            print(f"[reuse] Skipping training for {spec.name}, using {result_dir}")
        if not result_dir.exists():
            raise FileNotFoundError(f"Result directory not found after training: {result_dir}")
        epoch = _find_latest_epoch(result_dir)

    sample_cfg = SampleRunConfig(
        data_dir=Path(cfg.data.data_dir),
        checkpoint_dir=result_dir,
        epoch=epoch,
        num_samples=num_samples,
        top_x=max(10, top_n),
        top_y=5,
        burn_in=100,
        output_dir=samples_root,
        save_config_copy=False,
        struct_features=_clone_struct_config(struct_cfg, cache_override),
    )

    if not allow_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    if dry_run:
        print(f"[dry-run] Sampling {spec.name}: epoch={epoch}, output={samples_root}")
        sample_csv = samples_root / "dry_run.csv"
    else:
        sample_dir = run_sampling(sample_cfg)
        sample_csv_candidates = sorted(Path(sample_dir).glob("rbm_samples*.csv"))
        if sample_csv_candidates:
            sample_csv = sample_csv_candidates[-1]
        else:
            sample_csv = sample_dir / "rbm_samples.csv"
            if not sample_csv.exists():
                raise FileNotFoundError(f"No sample CSV produced under {sample_dir}")

    qubo_cfg = QuboRunConfig(
        data_dir=Path(cfg.data.data_dir),
        checkpoint_dir=result_dir,
        epoch=epoch,
        weight_constraint=0.5,
        top_k=max(20, top_n),
        near_k=5,
        timeout_ms=1_000,
        num_solves=100,
        seed=1234,
        output_dir=qubo_root,
        solver=SolverConfig(mode="simulated", simulation_samples=500, simulation_device="cpu"),
        struct_features=_clone_struct_config(struct_cfg, cache_override),
    )

    if dry_run:
        print(f"[dry-run] QUBO {spec.name}: output={qubo_root}")
        qubo_dir = qubo_root / "dry_run"
    else:
        qubo_dir = run_qubo(qubo_cfg)

    if not dry_run:
        sample_counts = _load_sample_counts(sample_csv)
    else:
        sample_counts = {next(iter(truth_counts.keys())): 1.0}

    metrics = compute_distribution_metrics(
        truth_counts=truth_counts,
        sample_counts=sample_counts,
        top_n=top_n,
    )

    metrics_path = mode_root / "metrics.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "result_dir": str(result_dir),
        "epoch": epoch,
        "sample_csv": str(sample_csv),
        "qubo_dir": str(qubo_dir),
        "metrics": metrics,
        "annealer_solver_modes": list(annealer_solver_modes),
        "dry_run": dry_run,
    }
    metrics_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return ModeOutcome(
        name=spec.name,
        result_dir=result_dir,
        epoch=epoch,
        sample_csv=sample_csv,
        qubo_dir=Path(qubo_dir),
        metrics=payload,
    )


def _parse_modes(raw_modes: Sequence[str]) -> list[ModeSpec]:
    if not raw_modes:
        return [
            ModeSpec(
                name="dot_bracket", config_path=Path("config/tests/toy_struct_dot_bracket.toml")
            ),
            ModeSpec(name="msa", config_path=Path("config/tests/toy_struct_msa.toml")),
        ]
    specs: list[ModeSpec] = []
    for item in raw_modes:
        if "=" not in item:
            raise ValueError(f"Invalid mode specification '{item}'. Expected name=path.")
        name, path_raw = item.split("=", 1)
        specs.append(ModeSpec(name=name.strip(), config_path=Path(path_raw.strip())))
    return specs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        action="append",
        help="Mode specification in the form name=CONFIG.toml. Default runs dot_bracket and msa modes.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Directory to store derived artefacts (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--truth-round",
        type=Path,
        default=TRUTH_ROUND_DEFAULT,
        help=f"CSV containing reference counts (default: {TRUTH_ROUND_DEFAULT}).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5000,
        help="Number of RBM samples to draw per mode (default: 5000).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=50,
        help="Top-N overlap to report when comparing distributions (default: 50).",
    )
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="Force retraining even if a matching Result_* directory already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without executing training/sampling/QUBO runs.",
    )
    parser.add_argument(
        "--annealer-solver-modes",
        type=str,
        default="simulated",
        help="Comma separated annealer solver modes (informational only, default: simulated).",
    )
    parser.add_argument(
        "--allow-gpu",
        action="store_true",
        help="Permit GPU execution for sampling if available (default: force CPU).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        modes = _parse_modes(args.mode or [])
    except ValueError as exc:  # pragma: no cover - argument parsing guard
        parser.error(str(exc))
        return 2

    output_root: Path = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    truth_counts = _load_truth_counts(args.truth_round)

    solver_modes = tuple(
        mode.strip() for mode in args.annealer_solver_modes.split(",") if mode.strip()
    )

    outcomes: list[ModeOutcome] = []
    for spec in modes:
        outcome = run_mode(
            spec=spec,
            output_root=output_root,
            truth_counts=truth_counts,
            num_samples=args.num_samples,
            top_n=args.top_n,
            reuse=not args.no_reuse,
            dry_run=args.dry_run,
            annealer_solver_modes=solver_modes,
            allow_gpu=args.allow_gpu,
        )
        outcomes.append(outcome)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "truth_round": str(args.truth_round),
        "num_samples": args.num_samples,
        "top_n": args.top_n,
        "dry_run": args.dry_run,
        "modes": {outcome.name: outcome.metrics for outcome in outcomes},
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    for outcome in outcomes:
        print(
            f"[{outcome.name}] epoch={outcome.epoch} sample_csv={outcome.sample_csv} "
            f"qubo_dir={outcome.qubo_dir} top_overlap={outcome.metrics['metrics']['top_overlap_count']}"
        )

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
