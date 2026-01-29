"""Configuration handling for RBM sampling runs."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

from selex_rbm.config import StructFeatureConfig


@dataclass
class SampleRunConfig:
    data_dir: Path
    checkpoint_dir: Path
    epoch: int
    beta_index: int = -1
    num_samples: int = 1_000_000
    top_x: int = 1_000
    top_y: int = 10
    burn_in: int = 50
    ignore_g: bool = False
    csv_encoding: str = "utf-8-sig"
    output_dir: Optional[Path] = None
    config_path: Optional[Path] = None
    save_config_copy: bool = True
    sampler_mode: str = "gibbs"
    annealing_temperatures: Optional[list[float]] = None
    annealing_steps_per_temp: int = 10
    annealing_burn_in: Optional[int] = None
    struct_features: StructFeatureConfig = field(default_factory=StructFeatureConfig)

    def with_updates(self, **overrides: Any) -> "SampleRunConfig":
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        if "struct_features" in overrides:
            overrides = dict(overrides)
            overrides["struct_features"] = StructFeatureConfig.from_mapping(
                overrides["struct_features"]
            )
        payload.update(overrides)
        return SampleRunConfig(**payload)


def _ensure_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    return Path(value)


def load_sample_config(path: str | Path) -> SampleRunConfig:
    cfg_path = Path(path)
    with cfg_path.open("rb") as fh:
        payload = tomllib.load(fh)

    field_names = {f.name for f in fields(SampleRunConfig)}
    init_kwargs: Dict[str, Any] = {}
    for name, value in payload.items():
        if name not in field_names:
            continue
        if name in {"data_dir", "checkpoint_dir", "output_dir"}:
            init_kwargs[name] = _ensure_path(value)
        elif name == "annealing_temperatures" and value is not None:
            if isinstance(value, str):
                init_kwargs[name] = [float(part) for part in value.split(",") if part]
            else:
                init_kwargs[name] = [float(part) for part in value]
        elif name == "struct_features":
            init_kwargs[name] = StructFeatureConfig.from_mapping(value)
        else:
            init_kwargs[name] = value

    missing = {"data_dir", "checkpoint_dir", "epoch"} - init_kwargs.keys()
    if missing:
        raise ValueError("Missing required sampling config keys: " + ", ".join(sorted(missing)))

    init_kwargs.setdefault("config_path", cfg_path)
    return SampleRunConfig(**init_kwargs)


def serialise_sample_config(cfg: SampleRunConfig) -> Dict[str, Dict[str, object]]:
    resolved = {f.name: getattr(cfg, f.name) for f in fields(SampleRunConfig)}

    def _maybe_str(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        return value

    return {
        "paths": {
            key: _maybe_str(resolved[key])
            for key in ("data_dir", "checkpoint_dir", "output_dir")
            if resolved.get(key) is not None
        },
        "sampling": {
            key: resolved.get(key)
            for key in (
                "epoch",
                "beta_index",
                "num_samples",
                "top_x",
                "top_y",
                "burn_in",
                "ignore_g",
                "csv_encoding",
                "sampler_mode",
                "annealing_temperatures",
                "annealing_steps_per_temp",
                "annealing_burn_in",
            )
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


__all__ = ["SampleRunConfig", "load_sample_config", "serialise_sample_config"]
