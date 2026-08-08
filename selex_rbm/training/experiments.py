"""Utilities for running structural feature comparison experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Dict, Iterable, cast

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
        cfg.runtime.struct_features.enabled = [
            feature.replace("-", "_") for feature in mode.features
        ]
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
            "dot_bracket_tokens": struct_summary.get("dot_bracket_tokens"),
            "mask_channels": struct_summary.get("mask_channels"),
            "include_base_one_hot": struct_summary.get("include_base_one_hot"),
            "meta": struct_summary.get("dot_bracket"),
        }
        aggregated[mode.name] = payload
        summary_records.append(payload)

        mode_summary_path = result_dir / "struct_feature_summary.json"
        mode_summary_path.parent.mkdir(parents=True, exist_ok=True)
        mode_summary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    aggregate_path = output_root / "struct_feature_experiments.json"
    aggregate_path.write_text(
        json.dumps(summary_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    _write_markdown_summary(output_root, summary_records)

    return aggregated


def _write_markdown_summary(output_root: Path, records: Sequence[Mapping[str, object]]) -> None:
    if not records:
        return

    headers = [
        "mode",
        "enabled blocks",
        "visible dim",
        "msa tokens",
        "dot-bracket tokens",
        "dot-bracket source",
        "include base",
    ]
    lines = [
        "# Structural Feature Experiment",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for entry in records:
        enabled_blocks = entry.get("enabled_blocks")
        if isinstance(enabled_blocks, (list, tuple)):
            enabled = ", ".join(cast(Sequence[str], enabled_blocks))
        else:
            enabled = str(enabled_blocks)
        dot_meta = entry.get("meta") if isinstance(entry.get("meta"), Mapping) else {}
        row = [
            str(entry.get("mode", "-")),
            enabled or "-",
            str(entry.get("visible_dim", "-")),
            str(entry.get("msa_tokens", "-")),
            str(entry.get("dot_bracket_tokens", "-")),
            str(dot_meta.get("source", "-") if isinstance(dot_meta, Mapping) else "-"),
            "yes" if entry.get("include_base_one_hot") else "no",
        ]
        lines.append("| " + " | ".join(row) + " |")

    if len(records) >= 2:
        a, b = records[0], records[1]
        a_name = str(a.get("mode", "mode_a"))
        b_name = str(b.get("mode", "mode_b"))
        try:
            diff = int(cast(int, a.get("visible_dim", 0))) - int(cast(int, b.get("visible_dim", 0)))
            lines.extend(["", f"Visible dimension difference ({a_name} - {b_name}): {diff}"])
        except (TypeError, ValueError):
            pass

    summary_path = output_root / "struct_feature_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


__all__ = ["StructExperimentMode", "run_struct_feature_experiment"]
