"""Configuration handling for SELEX RBM evaluation runs."""

from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

from selex_rbm.config import StructFeatureConfig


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
    # When set, evaluate every fixed-test, final-round sequence whose raw read
    # count meets the threshold. This takes precedence over the auxiliary
    # Top-N cohort.
    read_count_threshold: Optional[float] = None
    overlap_max_n: int = 100
    num_samples: int = 1000
    burn_in: int = 50
    seed: int = 1234
    reset_rng_per_model: bool = False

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
    struct_features: StructFeatureConfig = field(default_factory=StructFeatureConfig)

    def __post_init__(self) -> None:
        if self.read_count_threshold is None:
            return
        threshold = float(self.read_count_threshold)
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("read_count_threshold must be a finite non-negative value")
        self.read_count_threshold = threshold

    def with_updates(self, **overrides: Any) -> "EvalRunConfig":
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        if "struct_features" in overrides:
            overrides = dict(overrides)
            overrides["struct_features"] = StructFeatureConfig.from_mapping(
                overrides["struct_features"]
            )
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
        elif name == "struct_features":
            init_kwargs[name] = StructFeatureConfig.from_mapping(value)
        else:
            init_kwargs[name] = value

    missing = {"data_dir", "checkpoint_dir", "epoch"} - init_kwargs.keys()
    if missing:
        raise ValueError("Missing required evaluation config keys: " + ", ".join(sorted(missing)))

    init_kwargs.setdefault("config_path", cfg_path)
    cfg = EvalRunConfig(**init_kwargs)
    return cfg


__all__ = ["EvalRunConfig", "load_eval_config"]


def discover_single_checkpoint(checkpoint_dir: Path) -> Path:
    """Locate the pretrained single-β checkpoint under ``checkpoint_dir``."""

    candidate = checkpoint_dir / "pretrainE" / "pretrained_E_in_MultiTemperatureRBM.pth"
    if candidate.is_file():
        return candidate
    matches = list(checkpoint_dir.glob("**/pretrained_E_in_MultiTemperatureRBM.pth"))
    if matches:
        return matches[0]

    def _epoch_key(path: Path) -> int:
        match = re.search(r"checkpoint_epoch_(\d+)\.pth$", path.name)
        return int(match.group(1)) if match else -1

    checkpoint_candidates = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pth"), key=_epoch_key)
    if checkpoint_candidates:
        print(
            "[WARN] Single-temperature pretrain checkpoint not found; "
            "falling back to latest training checkpoint.",
            flush=True,
        )
        return checkpoint_candidates[-1]
    raise FileNotFoundError(
        "Could not locate 'pretrained_E_in_MultiTemperatureRBM.pth' or any training checkpoints under "
        f"{checkpoint_dir}. Please specify 'single_checkpoint' explicitly."
    )


def extract_hidden_factor(checkpoint_dir: Path, pattern: str, fallback: Optional[int]) -> int:
    """Infer hidden-unit scaling factors from checkpoint naming conventions."""

    if fallback is not None:
        return fallback
    match = re.search(pattern, str(checkpoint_dir))
    if match:
        return int(match.group(1))
    raise ValueError(
        "Unable to infer hidden-unit factor from checkpoint path; "
        "please set 'fac_hidden_unit_e' and 'fac_hidden_unit_g' explicitly."
    )


def serialise_eval_config(cfg: EvalRunConfig) -> Dict[str, Dict[str, object]]:
    """Return a TOML-friendly dictionary representing ``cfg``."""

    resolved = {f.name: getattr(cfg, f.name) for f in fields(EvalRunConfig)}

    def _maybe_str(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        return value

    return {
        "paths": {
            key: _maybe_str(resolved[key])
            for key in (
                "data_dir",
                "checkpoint_dir",
                "single_checkpoint",
                "split_json",
                "output_dir",
                "summary_path",
            )
            if resolved.get(key) is not None
        },
        "evaluation": {
            key: resolved.get(key)
            for key in (
                "epoch",
                "ignore_g",
                "weighted_stats",
                "unweighted_stats",
                *(
                    ("read_count_threshold",)
                    if resolved.get("read_count_threshold") is not None
                    else ("top_n",)
                ),
                "overlap_max_n",
                "num_samples",
                "burn_in",
                "seed",
                "reset_rng_per_model",
                "fac_hidden_unit_e",
                "fac_hidden_unit_g",
                "frequency_already_log",
            )
            if resolved.get(key) is not None
        },
        "ais": {
            "compute": resolved.get("compute_ais"),
            "chains": resolved.get("ais_chains"),
            "intermediates": resolved.get("ais_intermediates"),
            "gibbs_steps": resolved.get("ais_gibbs_steps"),
            "alpha": resolved.get("ais_alpha"),
        },
        "runtime": {
            "config_path": _maybe_str(resolved.get("config_path")),
            "save_config_copy": resolved.get("save_config_copy"),
            "struct_features": (
                resolved["struct_features"].to_mapping()
                if resolved.get("struct_features") is not None
                else None
            ),
        },
    }


__all__ += [
    "discover_single_checkpoint",
    "extract_hidden_factor",
    "serialise_eval_config",
]
