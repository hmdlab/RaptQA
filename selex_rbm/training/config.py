"""Helpers for resolving and validating training configuration objects."""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from selex_rbm.config import (
    AnnealingScheduleConfig,
    DataConfig,
    MainTrainingConfig,
    PretrainConfig,
    RuntimeVRAMGuardConfig,
    SingleBetaRuntimeConfig,
    StructFeatureConfig,
    TrainingConfig,
    load_training_config,
)


def _float_or_none(value: Optional[float | int | str | Any]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return float(value)


__all__ = [
    "TrainingConfig",
    "load_training_config",
    "apply_runtime_overrides",
    "apply_struct_feature_overrides",
    "resolve_training_config",
]


def apply_runtime_overrides(
    config: TrainingConfig,
    *,
    resume: Optional[bool] = None,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    save_config_copy: Optional[bool] = None,
    vram_threshold_mib: Optional[int] = None,
    annealing_schedule: Optional[Dict[str, Any]] = None,
    single_beta_round: Optional[str] = None,
    use_trainer_services: Optional[bool] = None,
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
    if vram_threshold_mib is not None:
        guard = runtime.vram_guard or RuntimeVRAMGuardConfig()
        guard.threshold_mib = int(vram_threshold_mib)
        runtime.vram_guard = guard
    if annealing_schedule is not None:
        schedule = runtime.annealing_schedule or AnnealingScheduleConfig()
        schedule.mode = str(annealing_schedule.get("mode", schedule.mode))
        schedule.start = _float_or_none(annealing_schedule.get("start", schedule.start))
        schedule.end = _float_or_none(annealing_schedule.get("end", schedule.end))
        if "steps" in annealing_schedule:
            schedule.steps = int(annealing_schedule["steps"])
        if "values" in annealing_schedule and annealing_schedule["values"] is not None:
            values_raw = annealing_schedule["values"]
            if isinstance(values_raw, str):
                values = [float(part) for part in values_raw.split(",") if part]
            else:
                values = [float(part) for part in values_raw]
            schedule.values = values
            if schedule.steps == 0:
                schedule.steps = len(values)
        if "clamp" in annealing_schedule:
            schedule.clamp = bool(annealing_schedule["clamp"])
        runtime.annealing_schedule = schedule
    if single_beta_round is not None:
        single_beta = runtime.single_beta or SingleBetaRuntimeConfig()
        single_beta.round_id = single_beta_round
        if not single_beta.output_suffix:
            single_beta.output_suffix = single_beta_round
        runtime.single_beta = single_beta
    if use_trainer_services is not None:
        runtime.use_trainer_services = bool(use_trainer_services)
    return config


def apply_struct_feature_overrides(
    config: TrainingConfig,
    *,
    enabled: Optional[Any] = None,
    cache_root: Optional[Path | str] = None,
    strict_mode: Optional[bool] = None,
    optional_metrics: Optional[Any] = None,
    msa_confidence_threshold: Optional[float] = None,
    enable_msa_consensus: Optional[bool] = None,
    include_base_one_hot: Optional[bool] = None,
    parallel_backend: Optional[str] = None,
    parallel_workers: Optional[int] = None,
    dot_bracket: Optional[Mapping[str, Any]] = None,
) -> TrainingConfig:
    """Mutate the runtime struct feature configuration based on overrides."""

    struct_cfg = getattr(config.runtime, "struct_features", None)
    if struct_cfg is None:
        struct_cfg = StructFeatureConfig()
        config.runtime.struct_features = struct_cfg
    struct_cfg.apply_overrides(
        enabled=enabled,
        cache_root=cache_root,
        strict_mode=strict_mode,
        optional_metrics=optional_metrics,
        msa_confidence_threshold=msa_confidence_threshold,
        enable_msa_consensus=enable_msa_consensus,
        include_base_one_hot=include_base_one_hot,
        parallel_backend=parallel_backend,
        parallel_workers=parallel_workers,
        dot_bracket=dot_bracket,
    )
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
    if runtime.vram_guard:
        guard = runtime.vram_guard
        if guard.threshold_mib <= 0:
            raise ValueError("runtime.vram_guard.threshold_mib must be positive")
        if guard.soft_margin_mib < 0:
            raise ValueError("runtime.vram_guard.soft_margin_mib must be non-negative")
        if guard.soft_margin_mib > guard.threshold_mib:
            raise ValueError("runtime.vram_guard.soft_margin_mib cannot exceed threshold_mib")
        if guard.fallback not in {"cpu", "skip", "error"}:
            raise ValueError("runtime.vram_guard.fallback must be one of 'cpu', 'skip', or 'error'")
        if guard.chunk_candidates is not None:
            if not guard.chunk_candidates:
                raise ValueError("runtime.vram_guard.chunk_candidates cannot be empty")
            coerced = []
            for value in guard.chunk_candidates:
                ivalue = int(value)
                if ivalue <= 0:
                    raise ValueError("runtime.vram_guard.chunk_candidates values must be positive")
                coerced.append(ivalue)
            guard.chunk_candidates = coerced
    if runtime.sampler_memory:
        sampler_mem = runtime.sampler_memory
        if sampler_mem.min_free_mib < 0:
            raise ValueError("runtime.sampler_memory.min_free_mib must be non-negative")
        if sampler_mem.absolute_safety_mib < 0:
            raise ValueError("runtime.sampler_memory.absolute_safety_mib must be non-negative")
        if sampler_mem.safety_ratio < 0:
            raise ValueError("runtime.sampler_memory.safety_ratio must be non-negative")
    if runtime.annealing_schedule:
        from selex_rbm.training.services.annealing import TemperatureScheduleSpec

        schedule = runtime.annealing_schedule
        payload = schedule.to_mapping()
        TemperatureScheduleSpec.from_config(payload)
    if runtime.single_beta:
        if runtime.single_beta.round_id and not runtime.single_beta.output_suffix:
            runtime.single_beta.output_suffix = runtime.single_beta.round_id
        if runtime.single_beta.input_counts_path:
            runtime.single_beta.input_counts_path = str(
                Path(runtime.single_beta.input_counts_path).expanduser().resolve()
            )

    # Running metadata snapshots expect `asdict` to be serialisable; perform a dry run
    # to surface nested dataclass issues early.
    asdict(cfg)

    return cfg
