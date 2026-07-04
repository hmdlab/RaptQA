"""Compare Gibbs and simulated annealing sampling outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

from selex_rbm.sampling import (
    SamplingComparison,
    SamplingEngine,
    SampleRunConfig,
    compare_top_sequences,
    load_reference_counts,
    load_sample_config,
    load_top_sequences,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="compare_sampling_modes",
        description="Run both Gibbs and annealing samplers and compare their top sequences.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Sampling TOML configuration.")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Optional directory to store comparison outputs (default: alongside config).",
    )
    parser.add_argument("--top-x", type=int, default=None, help="Top-X sequences to compare.")
    parser.add_argument(
        "--annealing-temperatures",
        type=str,
        help="Override annealing temperatures (comma-separated).",
    )
    parser.add_argument(
        "--annealing-steps-per-temp",
        type=int,
        help="Override annealing steps per temperature level.",
    )
    parser.add_argument(
        "--annealing-burn-in",
        type=int,
        help="Override annealing burn-in iterations.",
    )
    return parser.parse_args()


def _build_output_root(base: SampleRunConfig, override: Optional[Path]) -> Path:
    if override:
        return override
    if base.output_dir is not None:
        return Path(base.output_dir).parent / "sampling_compare"
    return Path.cwd() / "sampling_compare"


def _apply_updates(
    cfg: SampleRunConfig,
    *,
    sampler_mode: str,
    output_dir: Path,
    annealing_temperatures: Optional[str] = None,
    annealing_steps_per_temp: Optional[int] = None,
    annealing_burn_in: Optional[int] = None,
) -> SampleRunConfig:
    updates = {
        "sampler_mode": sampler_mode,
        "output_dir": output_dir,
    }
    if sampler_mode == "annealing":
        if annealing_temperatures is not None:
            temps = [float(part) for part in annealing_temperatures.split(",") if part.strip()]
            updates["annealing_temperatures"] = temps
        if annealing_steps_per_temp is not None:
            updates["annealing_steps_per_temp"] = int(annealing_steps_per_temp)
        if annealing_burn_in is not None:
            updates["annealing_burn_in"] = int(annealing_burn_in)
    return cfg.with_updates(**updates)


def _make_engine(cfg: SampleRunConfig) -> SamplingEngine:
    return SamplingEngine(cfg)


def _load_reference_counts(cfg: SampleRunConfig, metadata_path: Path) -> Optional[Dict[str, float]]:
    try:
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    round_csv = meta.get("round_csv")
    if not round_csv:
        return None
    csv_path = Path(cfg.data_dir) / round_csv
    if not csv_path.exists():
        return None
    return load_reference_counts(csv_path)


def _comparison_summary(
    gibbs_csv: Path,
    anneal_csv: Path,
    comparison: SamplingComparison,
    *,
    top_x: int,
) -> dict:
    return {
        "top_x": top_x,
        "gibbs_csv": str(gibbs_csv),
        "annealing_csv": str(anneal_csv),
        "overlap_count": comparison.overlap_count,
        "overlap_ratio": comparison.overlap_ratio,
        "gibbs_unique": comparison.gibbs_unique,
        "annealing_unique": comparison.annealing_unique,
        "mean_count_delta": comparison.mean_count_delta,
        "mean_abs_count_delta": comparison.mean_abs_count_delta,
        "gibbs_total_count": comparison.gibbs_total_count,
        "annealing_total_count": comparison.annealing_total_count,
        "intersection_details": comparison.intersection_details,
        "only_gibbs": comparison.only_gibbs,
        "only_annealing": comparison.only_annealing,
        "gibbs_reference_coverage": comparison.gibbs_reference_coverage,
        "annealing_reference_coverage": comparison.annealing_reference_coverage,
        "kl_divergence": comparison.kl_divergence,
    }


def main() -> int:
    args = _parse_args()
    base_cfg = load_sample_config(args.config)
    output_root = _build_output_root(base_cfg, args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    top_x = args.top_x or base_cfg.top_x
    gibbs_dir = output_root / "gibbs"
    anneal_dir = output_root / "annealing"

    gibbs_cfg = _apply_updates(base_cfg, sampler_mode="gibbs", output_dir=gibbs_dir)
    anneal_cfg = _apply_updates(
        base_cfg,
        sampler_mode="annealing",
        output_dir=anneal_dir,
        annealing_temperatures=args.annealing_temperatures,
        annealing_steps_per_temp=args.annealing_steps_per_temp,
        annealing_burn_in=args.annealing_burn_in,
    )

    gibbs_result = _make_engine(gibbs_cfg).run()
    anneal_result = _make_engine(anneal_cfg).run()

    gibbs_top = load_top_sequences(gibbs_result.csv_path, limit=top_x)
    anneal_top = load_top_sequences(anneal_result.csv_path, limit=top_x)

    reference_counts = _load_reference_counts(gibbs_cfg, gibbs_result.metadata_path)

    comparison = compare_top_sequences(
        gibbs_top,
        anneal_top,
        top_x=top_x,
        reference_counts=reference_counts,
    )

    summary = _comparison_summary(
        gibbs_result.csv_path,
        anneal_result.csv_path,
        comparison,
        top_x=top_x,
    )
    summary_path = output_root / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Comparison written to {summary_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
