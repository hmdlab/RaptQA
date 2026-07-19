from __future__ import annotations

from pathlib import Path

import pytest

from selex_rbm.eval import load_eval_config
from selex_rbm.preprocess import load_sequence_filter_config
from selex_rbm.qubo import load_qubo_config
from selex_rbm.sampling import load_sample_config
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


def _iter_training_reference_configs() -> list[Path]:
    return [
        path
        for path in _iter_reference_configs()
        if not path.stem.startswith(("eval_", "filter_", "qubo_")) and path.stem != "rapt3_sampling"
    ]


@pytest.mark.parametrize("config_path", _iter_reference_configs(), ids=lambda p: p.stem)
def test_reference_config_loads_with_its_command_loader(config_path: Path) -> None:
    if config_path.stem.startswith("eval_"):
        load_eval_config(config_path)
    elif config_path.stem.startswith("filter_"):
        load_sequence_filter_config(config_path)
    elif config_path.stem.startswith("qubo_"):
        load_qubo_config(config_path)
    elif config_path.stem == "rapt3_sampling":
        load_sample_config(config_path)
    else:
        load_training_config(str(config_path))


@pytest.mark.parametrize("config_path", _iter_training_reference_configs(), ids=lambda p: p.stem)
def test_training_reference_configs_default_struct_features_off(
    config_path: Path,
) -> None:
    cfg = load_training_config(str(config_path))
    struct_cfg = cfg.runtime.struct_features
    if config_path.stem not in STRUCT_FEATURE_EXCEPTIONS:
        assert struct_cfg.enabled == []
        assert struct_cfg.cache_root is None or struct_cfg.cache_root == ""
    assert struct_cfg.strict_mode is False
