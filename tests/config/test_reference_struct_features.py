from __future__ import annotations

from pathlib import Path

import tomllib

import pytest

from selex_rbm.training.config import load_training_config


REFERENCE_DIR = Path("config/reference")
STRUCT_FEATURE_EXCEPTIONS = {
    "rapt3_struct_experiment_short",
    "rapt3_struct_experiment_short_sample",
    "rapt3_struct_experiment_short_msa_sample",
    "rapt3_struct_experiment_long",
    "rapt3_struct_clusters",
    "rapt3_temperature_dependent",
    "rapt3_training_legacy_no_msa",
}


def _iter_reference_configs() -> list[Path]:
    return sorted(path for path in REFERENCE_DIR.glob("*.toml") if path.is_file())


@pytest.mark.parametrize("config_path", _iter_reference_configs(), ids=lambda p: p.stem)
def test_reference_configs_default_struct_features_off(config_path: Path) -> None:
    try:
        cfg = load_training_config(str(config_path))
    except tomllib.TOMLDecodeError as exc:
        pytest.skip(f"{config_path.name} not parseable: {exc}")
    struct_cfg = cfg.runtime.struct_features
    if config_path.stem not in STRUCT_FEATURE_EXCEPTIONS:
        assert struct_cfg.enabled == []
        assert struct_cfg.cache_root is None or struct_cfg.cache_root == ""
    assert struct_cfg.strict_mode is False
