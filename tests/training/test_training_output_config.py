from __future__ import annotations

from pathlib import Path

import pytest

from selex_rbm.config import TrainingConfig, load_training_config
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.output import derive_result_directory


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_explicit_output_directory_from_toml_is_honoured() -> None:
    config = load_training_config(
        str(REPO_ROOT / "config/tests/toy_single_beta_custom_output.toml")
    )

    assert config.outputs.output_dir == "artifacts/tests_single_beta/output"
    assert derive_result_directory(config) == Path("artifacts/tests_single_beta/output")


def test_derived_result_directory_remains_the_default() -> None:
    config = TrainingConfig()

    result = derive_result_directory(config)

    assert result.parent == Path(config.data.data_dir)
    assert result.name.startswith("Result_lrMain")


def test_custom_hparams_survive_config_loading() -> None:
    config = load_training_config(str(REPO_ROOT / "config/templates/default_config.toml"))

    assert config.hparams == {"notes": ""}


def test_default_training_template_resolves_without_enabling_optional_runtime_features() -> None:
    config = load_training_config(str(REPO_ROOT / "config/templates/default_config.toml"))

    resolved = resolve_training_config(config)

    assert resolved.runtime.vram_guard is None
    assert resolved.runtime.sampler_memory is None
    assert resolved.runtime.annealing_schedule is None
    assert resolved.runtime.single_beta is None
    assert resolved.runtime.struct_features.enabled == []


def test_unknown_training_option_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "typo.toml"
    config_path.write_text(
        """
[data]
data_dir = "counts"

[main]
epochs = 1
checkpoint_interval = 1000
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"unknown main option.*checkpoint_interval"):
        load_training_config(str(config_path))
