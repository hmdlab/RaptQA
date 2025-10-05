"""Utilities for running structural feature comparison experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services


@dataclass(frozen=True)
class StructExperimentMode:
    """Describe a single structural-feature experiment variant."""

    name: str
    features: Sequence[str]
    cache_root: Path | None = None


def run_struct_feature_experiment(
    *,
    config_path: str,
    output_root: Path,
    modes: Iterable[StructExperimentMode],
) -> Dict[str, Mapping[str, object]]:
    """Run struct feature experiments for the provided modes and persist summaries."""

    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    aggregated: Dict[str, Mapping[str, object]] = {}
    summary_records = []

    for mode in modes:
        cfg = load_training_config(config_path)
        cfg.runtime.struct_features.enabled = [feature.replace("-", "_") for feature in mode.features]
        if mode.cache_root is not None:
            cfg.runtime.struct_features.cache_root = str(mode.cache_root.expanduser())

        result_dir = output_root / mode.name
        summary = run_trainer_with_services(cfg, output_dir=result_dir)
        struct_summary = summary.get("struct_features", {})

        payload = {
            "mode": mode.name,
            "enabled_blocks": struct_summary.get("enabled_blocks", list(mode.features)),
            "visible_dim": struct_summary.get("visible_dim"),
            "sequence_length": struct_summary.get("sequence_length"),
            "per_base_states": struct_summary.get("per_base_states"),
            "msa_tokens": struct_summary.get("msa_tokens"),
            "meta": struct_summary.get("dot_bracket"),
        }
        aggregated[mode.name] = payload
        summary_records.append(payload)

        mode_summary_path = result_dir / "struct_feature_summary.json"
        mode_summary_path.parent.mkdir(parents=True, exist_ok=True)
        mode_summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    aggregate_path = output_root / "struct_feature_experiments.json"
    aggregate_path.write_text(json.dumps(summary_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return aggregated


__all__ = ["StructExperimentMode", "run_struct_feature_experiment"]
