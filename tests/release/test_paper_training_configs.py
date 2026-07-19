from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import tomllib

import pytest

from selex_rbm.config import DataConfig, MainTrainingConfig, PretrainConfig, RuntimeConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_CONFIGS = {
    "rapt1_prod.toml": "RAPT1",
    "rapt3_prod.toml": "RAPT3",
    "rapt4_main.toml": "RAPT4",
}
SECTION_TYPES = {
    "runtime": RuntimeConfig,
    "data": DataConfig,
    "pretrain": PretrainConfig,
    "main": MainTrainingConfig,
}


@pytest.mark.parametrize("config_name", PAPER_CONFIGS)
def test_paper_training_configs_are_explicit_and_schema_checked(config_name: str) -> None:
    config_path = REPO_ROOT / "config" / "reference" / config_name
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    for section, section_type in SECTION_TYPES.items():
        declared = set(payload[section])
        supported = {field.name for field in fields(section_type)}
        assert declared <= supported, f"ignored {section} keys: {sorted(declared - supported)}"

    main = payload["main"]
    assert main["epochs"] == 20_000
    assert main["cd_steps"] == 2
    assert main["lr_main"] == pytest.approx(1e-4)
    assert main["lr_beta"] == pytest.approx(1e-4)
    assert main["batch_size"] == 65_536
    assert main["use_pcd"] is True
    assert main["l1_square_lambda"] == pytest.approx(1e-3)
    assert main["use_non_negative"] is True
    assert main["weight_decay"] == pytest.approx(0.01)
    assert main["adam_beta1"] == pytest.approx(0.9)
    assert main["adam_beta2"] == pytest.approx(0.999)
    assert main["cycle_momentum"] is True
    assert main["base_momentum"] == pytest.approx(0.85)
    assert main["max_momentum"] == pytest.approx(0.95)
    assert main["pct_start"] == pytest.approx(0.05)
    assert main["div_factor"] == pytest.approx(8.0)
    assert main["final_div_factor"] == pytest.approx(100.0)
    assert main["three_phase"] is False


@pytest.mark.parametrize("config_name", PAPER_CONFIGS)
def test_paper_training_configs_use_portable_data_and_fixed_seed(config_name: str) -> None:
    dataset = PAPER_CONFIGS[config_name]
    config_path = REPO_ROOT / "config" / "reference" / config_name
    with config_path.open("rb") as handle:
        payload = tomllib.load(handle)

    assert payload["runtime"]["seed"] == 27_182_818
    assert payload["data"]["split_seed"] == 1234
    assert payload["data"]["data_dir"] == f"./selex_data/{dataset}/processed/counts"
    assert payload["data"]["split_file"] == f"./selex_data/{dataset}/metadata/split_info.json"
    assert payload["pretrain"]["enable_E"] is False
    assert payload["pretrain"]["enable_G"] is False
    assert payload["pretrain"]["hidden_factor_E"] == 4
    assert payload["pretrain"]["hidden_factor_G"] == 4
