"""Configuration handling for SELEX RBM evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

import tomllib


@dataclass
class EvalRunConfig:
    """Resolved configuration for an evaluation run."""

    data_dir: Path
    checkpoint_dir: Path
    epoch: int

    # Optional path overrides
    single_checkpoint: Optional[Path] = None
    split_json: Optional[Path] = None
    output_dir: Optional[Path] = None
    summary_path: Optional[Path] = None

    # Behaviour toggles
    ignore_g: bool = False
    weighted_stats: bool = True
    unweighted_stats: bool = True

    # Sampling / evaluation parameters
    top_n: int = 50
    num_samples: int = 1000
    burn_in: int = 50
    seed: int = 1234

    # AIS parameters
    compute_ais: bool = True
    ais_chains: int = 50
    ais_intermediates: int = 1000
    ais_gibbs_steps: int = 2
    ais_alpha: float = 4.0

    # Hidden unit scaling factors (per position)
    fac_hidden_unit_e: Optional[int] = None
    fac_hidden_unit_g: Optional[int] = None

    # Whether read counts are log-transformed already (auto-detected when None)
    frequency_already_log: Optional[bool] = None

    # Runtime metadata
    config_path: Optional[Path] = None
    save_config_copy: bool = True

    def with_updates(self, **overrides: Any) -> "EvalRunConfig":
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data.update(overrides)
        return EvalRunConfig(**data)


def _ensure_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    return Path(value)


def _merge_sections(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten known subsections into a single dictionary for dataclass init."""

    merged: Dict[str, Any] = {}
    for section in ("paths", "evaluation", "ais", "runtime"):
        section_data = payload.get(section, {})
        if isinstance(section_data, dict):
            merged.update(section_data)
    for key, value in payload.items():
        if not isinstance(value, dict):
            merged[key] = value
    return merged


def load_eval_config(path: Optional[str | Path]) -> EvalRunConfig:
    """Load evaluation configuration from a TOML file.

    Parameters
    ----------
    path:
        Path to a TOML file. When ``None`` an exception is raised because the
        evaluation workflow requires explicit configuration.
    """

    if path is None:
        raise ValueError("Evaluation configuration must be supplied via --config")

    cfg_path = Path(path)
    with cfg_path.open("rb") as fh:
        payload = tomllib.load(fh)

    merged = _merge_sections(payload)

    alias_map = {
        "compute": "compute_ais",
        "chains": "ais_chains",
        "intermediates": "ais_intermediates",
        "gibbs_steps": "ais_gibbs_steps",
        "alpha": "ais_alpha",
    }
    for source, target in alias_map.items():
        if source in merged and target not in merged:
            merged[target] = merged.pop(source)

    field_names = {f.name for f in fields(EvalRunConfig)}
    init_kwargs: Dict[str, Any] = {}
    for name, value in merged.items():
        if name not in field_names:
            continue
        if name in {
            "data_dir",
            "checkpoint_dir",
            "single_checkpoint",
            "split_json",
            "output_dir",
            "summary_path",
            "config_path",
        }:
            init_kwargs[name] = _ensure_path(value)
        else:
            init_kwargs[name] = value

    missing = {"data_dir", "checkpoint_dir", "epoch"} - init_kwargs.keys()
    if missing:
        raise ValueError(
            "Missing required evaluation config keys: " + ", ".join(sorted(missing))
        )

    init_kwargs.setdefault("config_path", cfg_path)
    cfg = EvalRunConfig(**init_kwargs)
    return cfg


__all__ = ["EvalRunConfig", "load_eval_config"]
