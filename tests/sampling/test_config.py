from __future__ import annotations

from pathlib import Path

from selex_rbm.sampling.config import SampleRunConfig, load_sample_config


def test_sample_config_supports_annealing_fields(tmp_path: Path) -> None:
    cfg_path = tmp_path / "sample.toml"
    cfg_path.write_text(
        """
data_dir = "./data"
checkpoint_dir = "./ckpts"
epoch = 12
sampler_mode = "annealing"
annealing_temperatures = "2.0,1.0,0.5"
annealing_steps_per_temp = 7
annealing_burn_in = 25
""",
        encoding="utf-8",
    )

    cfg = load_sample_config(cfg_path)
    assert cfg.sampler_mode == "annealing"
    assert cfg.annealing_temperatures == [2.0, 1.0, 0.5]
    assert cfg.annealing_steps_per_temp == 7
    assert cfg.annealing_burn_in == 25


def test_sample_config_with_updates_preserves_annealing() -> None:
    cfg = SampleRunConfig(
        data_dir=Path("./data"),
        checkpoint_dir=Path("./ckpts"),
        epoch=1,
        sampler_mode="annealing",
        annealing_temperatures=[2.0, 1.0],
        annealing_steps_per_temp=5,
        annealing_burn_in=30,
    )

    updated = cfg.with_updates(annealing_steps_per_temp=3)
    assert updated.annealing_steps_per_temp == 3
    assert updated.annealing_temperatures == [2.0, 1.0]
