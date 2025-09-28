"""Configuration utilities for SELEX RBM workflows."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class AnnealingScheduleConfig:
    mode: str = "linear"
    start: Optional[float] = None
    end: Optional[float] = None
    steps: int = 0
    values: Optional[list[float]] = None
    clamp: bool = False

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "mode": self.mode,
            "start": self.start,
            "end": self.end,
            "steps": self.steps,
            "clamp": self.clamp,
        }
        if self.values is not None:
            payload["values"] = list(self.values)
        return payload


@dataclass
class RuntimeVRAMGuardConfig:
    threshold_mib: int = 4096
    soft_margin_mib: int = 2048
    retry: int = 2
    fallback: str = "cpu"
    chunk_candidates: Optional[list[int]] = None


@dataclass
class SamplerMemoryPolicyConfig:
    min_free_mib: int = 256
    safety_ratio: float = 0.1
    absolute_safety_mib: int = 128


@dataclass
class SingleBetaRuntimeConfig:
    round_id: Optional[str] = None
    input_counts_path: Optional[str] = None
    output_suffix: Optional[str] = None
    inherit_eval: bool = True


def _filter_field_payload(cls, payload: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in payload.items() if k in allowed}


@dataclass
class RuntimeConfig:
    seed: int = 12345678
    device: Optional[str] = None
    resume: bool = False
    config_path: Optional[str] = None
    save_config_copy: bool = True
    use_trainer_services: bool = False
    vram_guard: Optional[RuntimeVRAMGuardConfig] = None
    sampler_memory: Optional[SamplerMemoryPolicyConfig] = None
    annealing_schedule: Optional[AnnealingScheduleConfig] = None
    single_beta: Optional[SingleBetaRuntimeConfig] = None


@dataclass
class DataConfig:
    data_dir: str = "./CDga7"
    split_file: Optional[str] = None
    test_fraction: float = 0.1
    split_seed: int = 1234


@dataclass
class PretrainConfig:
    enable_E: bool = True
    enable_G: bool = False
    epochs_E: int = 100000
    epochs_G: int = 10000
    lr_E: float = 1.0e-3
    lr_G: float = 1.0e-4
    cd_k: int = 2
    top_k: int = 100000000000
    samples: int = 10000
    hidden_factor_E: int = 8
    hidden_factor_G: int = 4
    light_interval: int = 1000
    heavy_interval: int = 10000
    load_E_from: Optional[str] = None
    load_G_from: Optional[str] = None
    pseudo_likelihood_chunk_size: int = 0


@dataclass
class MainTrainingConfig:
    epochs: int = 100000
    cd_steps: int = 2
    lr_main: float = 1.0e-3
    lr_beta: Optional[float] = None
    batch_size: int = 1024 * 64
    use_pcd: bool = True
    l1_square_lambda: float = 1.0e-3
    beta_reg_lambda: float = 1.0e-6
    l1_lambda: float = 0.0
    activation_sparsity_lambda: float = 0.0
    target_active_units: int = 0
    diversity_lambda: float = 0.0
    use_non_negative: bool = True
    samples_per_round: int = 10000
    samples_for_distribution: int = 10000
    light_interval: int = 1000
    heavy_interval: int = 10000
    enable_heavy_logging: bool = True
    pct_start: float = 0.1
    div_factor: float = 10.0
    final_div_factor: float = 1.0e2
    three_phase: bool = False
    use_gpu_sampling: bool = True
    pseudo_likelihood_chunk_size: int = 0
    recycle_gpu_sampling_caches: bool = False
    recycle_buffer_shards: bool = False


@dataclass
class TrainingConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    main: MainTrainingConfig = field(default_factory=MainTrainingConfig)

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "TrainingConfig":
        runtime_section_raw = dict(payload.get("runtime", {}))
        runtime_section = _filter_field_payload(RuntimeConfig, runtime_section_raw)
        guard_source = runtime_section_raw.get("vram_guard")
        if guard_source is not None:
            guard_mapping = guard_source if isinstance(guard_source, dict) else asdict(guard_source)
            guard_payload = _filter_field_payload(RuntimeVRAMGuardConfig, guard_mapping or {})
            chunk_candidates = guard_mapping.get("chunk_candidates")
            if chunk_candidates is not None:
                if isinstance(chunk_candidates, str):
                    chunk_candidates = [int(part) for part in chunk_candidates.split(",") if part]
                else:
                    chunk_candidates = [int(part) for part in chunk_candidates]
                guard_payload["chunk_candidates"] = chunk_candidates
            runtime_section["vram_guard"] = RuntimeVRAMGuardConfig(**guard_payload)

        sampler_mem_source = runtime_section_raw.get("sampler_memory")
        if sampler_mem_source is not None:
            sampler_mapping = sampler_mem_source if isinstance(sampler_mem_source, dict) else asdict(sampler_mem_source)
            mem_payload = _filter_field_payload(SamplerMemoryPolicyConfig, sampler_mapping or {})
            runtime_section["sampler_memory"] = SamplerMemoryPolicyConfig(**mem_payload)
        if "annealing_schedule" in runtime_section_raw:
            schedule_payload = runtime_section_raw["annealing_schedule"] or {}
            if isinstance(schedule_payload, AnnealingScheduleConfig):
                runtime_section["annealing_schedule"] = schedule_payload
            else:
                filtered_schedule = _filter_field_payload(AnnealingScheduleConfig, schedule_payload)
                values = schedule_payload.get("values")
                if values is not None and not isinstance(values, list):
                    if isinstance(values, str):
                        values = [float(part) for part in values.split(",") if part]
                    else:
                        values = list(values)
                if values is not None:
                    filtered_schedule["values"] = [float(v) for v in values]
                runtime_section["annealing_schedule"] = AnnealingScheduleConfig(**filtered_schedule)
        if "single_beta" in runtime_section_raw:
            sb_payload = _filter_field_payload(SingleBetaRuntimeConfig, runtime_section_raw["single_beta"] or {})
            runtime_section["single_beta"] = SingleBetaRuntimeConfig(**sb_payload)
        data_section = _filter_field_payload(DataConfig, payload.get("data", {}))
        pretrain_section = _filter_field_payload(PretrainConfig, payload.get("pretrain", {}))
        main_payload = payload.get("main", {})
        main_section = _filter_field_payload(MainTrainingConfig, main_payload)
        # Backward compatibility: accept legacy `reg_lambda` key.
        if "l1_square_lambda" not in main_section and "reg_lambda" in main_payload:
            main_section["l1_square_lambda"] = main_payload["reg_lambda"]
        return TrainingConfig(
            runtime=RuntimeConfig(**runtime_section),
            data=DataConfig(**data_section),
            pretrain=PretrainConfig(**pretrain_section),
            main=MainTrainingConfig(**main_section),
        )


def load_training_config(path: Optional[str]) -> TrainingConfig:
    if path is None:
        return TrainingConfig()
    with open(path, "rb") as fp:
        payload = tomllib.load(fp)
    cfg = TrainingConfig.from_dict(payload)
    cfg.runtime.config_path = str(Path(path).resolve())
    return cfg


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        inner = ", ".join(_format_toml_value(v) for v in value)
        return f"[{inner}]"
    if value is None:
        return "null"
    raise TypeError(f"Unsupported TOML value type: {type(value)!r}")


def _write_toml_section(fp, data: Dict[str, Any], section: str) -> None:
    scalars = []
    nested = []
    for key, value in data.items():
        if isinstance(value, dict):
            nested.append((key, value))
        elif value is None:
            continue
        else:
            scalars.append((key, value))

    fp.write(f"[{section}]\n")
    for key, value in scalars:
        fp.write(f"{key} = {_format_toml_value(value)}\n")
    if scalars and nested:
        fp.write("\n")
    for idx, (key, value) in enumerate(nested):
        if idx > 0 or scalars:
            fp.write("\n")
        _write_toml_section(fp, value, f"{section}.{key}")


def write_toml_config(data: Dict[str, Any], path: Path) -> None:
    scalars = []
    nested = []
    for key, value in data.items():
        if isinstance(value, dict):
            nested.append((key, value))
        elif value is None:
            continue
        else:
            scalars.append((key, value))

    with open(path, "w", encoding="utf-8") as fp:
        for key, value in scalars:
            fp.write(f"{key} = {_format_toml_value(value)}\n")
        if scalars and nested:
            fp.write("\n")
        for idx, (key, value) in enumerate(nested):
            if idx > 0 or scalars:
                fp.write("\n")
            _write_toml_section(fp, value, key)
