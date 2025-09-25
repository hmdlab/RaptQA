"""Helpers for resolving and validating training configuration objects."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from selex_rbm.config import (
    DataConfig,
    MainTrainingConfig,
    PretrainConfig,
    TrainingConfig,
    load_training_config,
)

__all__ = [
    "TrainingConfig",
    "load_training_config",
    "apply_runtime_overrides",
    "resolve_training_config",
]


def apply_runtime_overrides(
    config: TrainingConfig,
    *,
    resume: Optional[bool] = None,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    save_config_copy: Optional[bool] = None,
) -> TrainingConfig:
    """Mutate runtime configuration fields according to CLI-style overrides."""

    runtime = config.runtime
    if resume is not None:
        runtime.resume = bool(resume)
    if device is not None:
        runtime.device = device
    if seed is not None:
        runtime.seed = int(seed)
    if save_config_copy is not None:
        runtime.save_config_copy = bool(save_config_copy)
    return config


def _validate_pretrain(cfg: PretrainConfig) -> None:
    if cfg.epochs_E < 0:
        raise ValueError("pretrain.epochs_E must be non-negative")
    if cfg.epochs_G < 0:
        raise ValueError("pretrain.epochs_G must be non-negative")
    if cfg.top_k <= 0:
        raise ValueError("pretrain.top_k must be positive")
    if cfg.samples <= 0:
        raise ValueError("pretrain.samples must be positive")
    if cfg.lr_E <= 0:
        raise ValueError("pretrain.lr_E must be positive")
    if cfg.lr_G <= 0:
        raise ValueError("pretrain.lr_G must be positive")
    if cfg.cd_k <= 0:
        raise ValueError("pretrain.cd_k must be positive")
    if cfg.pseudo_likelihood_chunk_size < 0:
        raise ValueError("pretrain.pseudo_likelihood_chunk_size must be non-negative")


def _validate_main(cfg: MainTrainingConfig) -> None:
    if cfg.epochs < 0:
        raise ValueError("main.epochs must be non-negative")
    if cfg.batch_size <= 0:
        raise ValueError("main.batch_size must be positive")
    if cfg.cd_steps <= 0:
        raise ValueError("main.cd_steps must be positive")
    if cfg.lr_main <= 0:
        raise ValueError("main.lr_main must be positive")
    if cfg.samples_per_round <= 0:
        raise ValueError("main.samples_per_round must be positive")
    if cfg.samples_for_distribution <= 0:
        raise ValueError("main.samples_for_distribution must be positive")
    if cfg.pct_start <= 0 or cfg.pct_start > 1:
        raise ValueError("main.pct_start must be in the interval (0, 1]")
    if cfg.div_factor <= 0:
        raise ValueError("main.div_factor must be positive")
    if cfg.final_div_factor <= 0:
        raise ValueError("main.final_div_factor must be positive")
    if cfg.pseudo_likelihood_chunk_size < 0:
        raise ValueError("main.pseudo_likelihood_chunk_size must be non-negative")


def _validate_data(cfg: DataConfig) -> None:
    if not cfg.data_dir:
        raise ValueError("data.data_dir must be set")
    if cfg.test_fraction < 0 or cfg.test_fraction >= 1:
        raise ValueError("data.test_fraction must be within [0, 1)")


def resolve_training_config(config: Optional[TrainingConfig]) -> TrainingConfig:
    """Return a validated copy of the provided configuration with derived defaults."""

    cfg = copy.deepcopy(config) if config is not None else TrainingConfig()

    # Normalise data configuration values first.
    data = cfg.data
    _validate_data(data)
    data_dir = Path(data.data_dir).expanduser()
    data.data_dir = str(data_dir)
    if data.split_file:
        data.split_file = str(Path(data.split_file).expanduser())
    else:
        data.split_file = str(data_dir / "split_info.json")

    # Fill in derived defaults for the main training loop.
    main = cfg.main
    if main.lr_beta is None:
        main.lr_beta = main.lr_main / 10.0
    _validate_main(main)

    # Validate pretraining schedule settings.
    _validate_pretrain(cfg.pretrain)
    if cfg.pretrain.load_E_from:
        cfg.pretrain.load_E_from = str(Path(cfg.pretrain.load_E_from).expanduser().resolve())
    if cfg.pretrain.load_G_from:
        cfg.pretrain.load_G_from = str(Path(cfg.pretrain.load_G_from).expanduser().resolve())

    # Ensure runtime metadata retains absolute config paths when provided.
    runtime = cfg.runtime
    if runtime.config_path:
        runtime.config_path = str(Path(runtime.config_path).expanduser().resolve())

    # Running metadata snapshots expect `asdict` to be serialisable; perform a dry run
    # to surface nested dataclass issues early.
    asdict(cfg)

    return cfg
