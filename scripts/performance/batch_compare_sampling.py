"""Batch comparison of Gibbs vs annealing sampling schedules."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from selex_rbm.sampling import (
    SamplingComparison,
    SamplingEngine,
    SampleRunConfig,
    compare_top_sequences,
    load_reference_counts,
    load_sample_config,
    load_top_sequences,
)


@dataclass(frozen=True)
class ScheduleSpec:
    label: str
    temperatures: Sequence[float]
    steps_per_temp: int
    burn_in: int


@dataclass(frozen=True)
class ComparisonResult:
    schedule: str
    sampler_mode: str
    top_x: int
    gibbs_csv: Path
    anneal_csv: Optional[Path]
    metrics: SamplingComparison


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="batch_compare_sampling",
        description="Run Gibbs and multiple annealing schedules for sampling comparison.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Sampling TOML configuration.")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Directory to store run artefacts (default: alongside config).",
    )
    parser.add_argument(
        "--top-x",
        type=int,
        nargs="+",
        default=None,
        help="Top-X values to evaluate (defaults to config top_x).",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        action="append",
        help=(
            "Annealing schedule spec: label=temps@steps@burn (temps comma-separated).\n"
            "Example: schedule=warm=2.5,2.0,1.5,1.0,0.8,0.6@8@500"
        ),
    )
    parser.add_argument(
        "--reuse-gibbs",
        action="store_true",
        help="If set, reuse existing Gibbs output under the output root when available.",
    )
    return parser.parse_args()


def _parse_schedule_spec(raw: str) -> ScheduleSpec:
    if "=" not in raw:
        raise ValueError(f"Invalid schedule spec '{raw}' (missing label)")
    label, payload = raw.split("=", 1)
    parts = payload.split("@")
    if len(parts) != 3:
        raise ValueError("Schedule spec must follow label=temps@steps@burn (see --help).")
    temps_str, steps_str, burn_str = parts
    temps = [float(part) for part in temps_str.split(",") if part.strip()]
    if not temps:
        raise ValueError(f"Schedule {label} must include at least one temperature")
    steps_per_temp = int(steps_str)
    burn_in = int(burn_str)
    if steps_per_temp <= 0 or burn_in < 0:
        raise ValueError(f"Schedule {label} has non-positive steps or negative burn-in")
    return ScheduleSpec(
        label=label.strip(), temperatures=temps, steps_per_temp=steps_per_temp, burn_in=burn_in
    )


def _build_output_root(base: SampleRunConfig, override: Optional[Path]) -> Path:
    if override:
        return override
    if base.output_dir:
        return Path(base.output_dir).parent / "sampling_compare_batch"
    return Path.cwd() / "sampling_compare_batch"


def _apply_config_updates(
    cfg: SampleRunConfig,
    *,
    sampler_mode: str,
    output_dir: Path,
    schedule: Optional[ScheduleSpec] = None,
) -> SampleRunConfig:
    updates: Dict[str, object] = {"sampler_mode": sampler_mode, "output_dir": output_dir}
    if schedule and sampler_mode == "annealing":
        updates.update(
            {
                "annealing_temperatures": list(schedule.temperatures),
                "annealing_steps_per_temp": schedule.steps_per_temp,
                "annealing_burn_in": schedule.burn_in,
            }
        )
    return cfg.with_updates(**updates)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _load_reference(cfg: SampleRunConfig, metadata_path: Path) -> Optional[Dict[str, float]]:
    try:
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    round_csv = meta.get("round_csv")
    if not round_csv:
        return None
    round_path = Path(cfg.data_dir) / round_csv
    if not round_path.exists():
        return None
    return load_reference_counts(round_path)


def _run_engine(cfg: SampleRunConfig, *, reuse: bool) -> SamplingEngine:
    engine = SamplingEngine(cfg)
    if reuse and cfg.output_dir and (Path(cfg.output_dir) / "rbm_samples_").exists():
        # Naive check; always rerun to ensure fresh metrics.
        pass
    return engine


def _compare_single(
    gibbs_cfg: SampleRunConfig,
    anneal_cfg: Optional[SampleRunConfig],
    *,
    top_values: Sequence[int],
    reuse_gibbs: bool,
    schedule_label: str,
) -> Iterable[ComparisonResult]:
    _ensure_dir(Path(gibbs_cfg.output_dir))
    gibbs_engine = _run_engine(gibbs_cfg, reuse=reuse_gibbs)
    gibbs_result = gibbs_engine.run()
    reference_counts = _load_reference(gibbs_cfg, gibbs_result.metadata_path)

    anneal_result = None
    if anneal_cfg is not None:
        _ensure_dir(Path(anneal_cfg.output_dir))
        anneal_engine = _run_engine(anneal_cfg, reuse=False)
        anneal_result = anneal_engine.run()

    outputs = []
    for top_x in top_values:
        gibbs_top = load_top_sequences(gibbs_result.csv_path, limit=top_x)
        if anneal_result is not None:
            anneal_top = load_top_sequences(anneal_result.csv_path, limit=top_x)
            metrics = compare_top_sequences(
                gibbs_top,
                anneal_top,
                top_x=top_x,
                reference_counts=reference_counts,
            )
        else:
            metrics = compare_top_sequences(
                gibbs_top,
                [],
                top_x=top_x,
                reference_counts=reference_counts,
            )
        outputs.append(
            ComparisonResult(
                schedule=schedule_label,
                sampler_mode="annealing" if anneal_result else "gibbs",
                top_x=top_x,
                gibbs_csv=gibbs_result.csv_path,
                anneal_csv=anneal_result.csv_path if anneal_result else None,
                metrics=metrics,
            )
        )
    return outputs


def _write_summary(output_root: Path, results: Iterable[ComparisonResult]) -> Path:
    summary_path = output_root / "comparison_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "schedule",
                "top_x",
                "overlap_count",
                "overlap_ratio",
                "gibbs_unique",
                "annealing_unique",
                "gibbs_total_count",
                "annealing_total_count",
                "gibbs_reference_coverage",
                "annealing_reference_coverage",
                "kl_divergence",
                "gibbs_csv",
                "anneal_csv",
            ]
        )
        for item in results:
            m = item.metrics
            writer.writerow(
                [
                    item.schedule,
                    item.top_x,
                    m.overlap_count,
                    m.overlap_ratio,
                    m.gibbs_unique,
                    m.annealing_unique,
                    m.gibbs_total_count,
                    m.annealing_total_count,
                    m.gibbs_reference_coverage,
                    m.annealing_reference_coverage,
                    m.kl_divergence,
                    item.gibbs_csv,
                    item.anneal_csv,
                ]
            )
    return summary_path


def main() -> int:
    args = _parse_args()
    base_cfg = load_sample_config(args.config)
    output_root = _build_output_root(base_cfg, args.output_root)
    _ensure_dir(output_root)

    top_values = args.top_x if args.top_x else [base_cfg.top_x]
    schedules = [ScheduleSpec(label="baseline", temperatures=[], steps_per_temp=0, burn_in=0)]
    if args.schedule:
        schedules.extend(_parse_schedule_spec(spec) for spec in args.schedule)

    results: List[ComparisonResult] = []

    for spec in schedules:
        schedule_label = spec.label
        gibbs_dir = output_root / f"{schedule_label}_gibbs"
        if spec.label == "baseline":
            gibbs_cfg = _apply_config_updates(base_cfg, sampler_mode="gibbs", output_dir=gibbs_dir)
            for result in _compare_single(
                gibbs_cfg,
                None,
                top_values=top_values,
                reuse_gibbs=False,
                schedule_label=schedule_label,
            ):
                results.append(result)
            continue

        gibbs_cfg = _apply_config_updates(base_cfg, sampler_mode="gibbs", output_dir=gibbs_dir)
        anneal_dir = output_root / f"{schedule_label}_annealing"
        anneal_cfg = _apply_config_updates(
            base_cfg,
            sampler_mode="annealing",
            output_dir=anneal_dir,
            schedule=spec,
        )
        for result in _compare_single(
            gibbs_cfg,
            anneal_cfg,
            top_values=top_values,
            reuse_gibbs=args.reuse_gibbs,
            schedule_label=schedule_label,
        ):
            results.append(result)

    summary_path = _write_summary(output_root, results)
    print(f"Comparison summary written to {summary_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
