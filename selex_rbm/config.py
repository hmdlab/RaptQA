"""Configuration utilities for SELEX RBM workflows."""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence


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


def _reject_unknown_fields(
    cls: type[Any],
    payload: Mapping[str, Any],
    section: str,
    *,
    aliases: Sequence[str] = (),
) -> None:
    allowed = {f.name for f in fields(cls)} | set(aliases)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        noun = "option" if len(unknown) == 1 else "options"
        raise ValueError(f"unknown {section} {noun}: {', '.join(unknown)}")


def _normalise_string_list(values: Optional[Any]) -> list[str]:
    items: list[str] = []
    if values is None:
        return items
    if isinstance(values, str):
        candidates = values.split(",")
    else:
        candidates = list(values)
    seen = set()
    for raw in candidates:
        text = str(raw).strip()
        if not text:
            continue
        lowered = text.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        items.append(lowered)
    return items


def _normalise_dot_bracket_source(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text not in DOT_BRACKET_SOURCES:
        return None
    return text


@dataclass
class StructPerBaseToolsConfig:
    rnafold: str = "RNAfold"
    capr: str = "capr"
    linear_partition: bool = False
    capr_args: Optional[list[str]] = None

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructPerBaseToolsConfig":
        if payload is None:
            return StructPerBaseToolsConfig()
        if isinstance(payload, StructPerBaseToolsConfig):
            return payload
        args_raw = payload.get("capr_args")
        args_list: list[str] | None
        if args_raw is not None and not isinstance(args_raw, list):
            if isinstance(args_raw, str):
                args_list = [part for part in args_raw.split(" ") if part]
            else:
                args_list = [str(part) for part in args_raw]
        else:
            args_list = [str(part) for part in args_raw] if args_raw is not None else None
        return StructPerBaseToolsConfig(
            rnafold=str(payload.get("rnafold", "RNAfold")),
            capr=str(payload.get("capr", "capr")),
            linear_partition=bool(payload.get("linear_partition", False)),
            capr_args=list(args_list) if args_list is not None else None,
        )

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "rnafold": self.rnafold,
            "capr": self.capr,
            "linear_partition": bool(self.linear_partition),
        }
        if self.capr_args is not None:
            payload["capr_args"] = list(self.capr_args)
        return payload


@dataclass
class StructFeatureParallelConfig:
    backend: str = "none"  # none, thread, process
    max_workers: Optional[int] = None

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructFeatureParallelConfig":
        if payload is None:
            return StructFeatureParallelConfig()
        if isinstance(payload, StructFeatureParallelConfig):
            return payload
        backend = str(payload.get("backend", "none")).lower()
        if backend not in {"none", "thread", "process"}:
            backend = "none"
        max_workers = payload.get("max_workers")
        try:
            workers = int(max_workers) if max_workers is not None else None
        except (TypeError, ValueError):
            workers = None
        return StructFeatureParallelConfig(backend=backend, max_workers=workers)

    def apply_overrides(
        self, *, backend: Optional[str] = None, max_workers: Optional[int] = None
    ) -> None:
        if backend is not None:
            normalized = backend.lower()
            if normalized in {"none", "thread", "process"}:
                self.backend = normalized
        if max_workers is not None:
            self.max_workers = int(max_workers)

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "backend": self.backend,
        }
        if self.max_workers is not None:
            payload["max_workers"] = int(self.max_workers)
        return payload


@dataclass
class StructMsaToolsConfig:
    mlocarna: str = "mlocarna"
    rnaalifold: str = "RNAalifold"
    rnafold: str = "RNAfold"
    threads: Optional[int] = None
    mlocarna_args: Optional[list[str]] = None
    bin_dir: Optional[str] = None
    perl5lib: Optional[str] = None
    library_path: Optional[str] = None
    extra_env: Dict[str, str] = field(default_factory=dict)
    manifest: Optional[str] = None

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructMsaToolsConfig":
        if payload is None:
            return StructMsaToolsConfig()
        if isinstance(payload, StructMsaToolsConfig):
            return payload

        def _normalise_args(raw: Any) -> Optional[list[str]]:
            if raw is None:
                return None
            if isinstance(raw, list):
                return [str(item) for item in raw]
            if isinstance(raw, str):
                return [part for part in raw.split(" ") if part]
            return [str(item) for item in raw]

        def _normalise_path(value: Any) -> Optional[str]:
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        threads_raw = payload.get("threads")
        try:
            threads_val = int(threads_raw) if threads_raw is not None else None
        except (TypeError, ValueError):
            threads_val = None

        extra_env_raw = payload.get("extra_env") or {}
        extra_env = {str(key): str(value) for key, value in dict(extra_env_raw).items()}

        return StructMsaToolsConfig(
            mlocarna=str(payload.get("mlocarna", "mlocarna")),
            rnaalifold=str(payload.get("rnaalifold", "RNAalifold")),
            rnafold=str(payload.get("rnafold", "RNAfold")),
            threads=threads_val,
            mlocarna_args=_normalise_args(payload.get("mlocarna_args")),
            bin_dir=_normalise_path(payload.get("bin_dir")),
            perl5lib=_normalise_path(payload.get("perl5lib")),
            library_path=_normalise_path(payload.get("library_path")),
            extra_env=extra_env,
            manifest=_normalise_path(payload.get("manifest")),
        )

    @staticmethod
    def _prepend_path(entry: str, existing: str, *, separator: str) -> str:
        if not existing:
            return entry
        if entry in existing.split(separator):
            return existing if existing.startswith(entry) else separator.join([entry, existing])
        return separator.join([entry, existing])

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "mlocarna": self.mlocarna,
            "rnaalifold": self.rnaalifold,
            "rnafold": self.rnafold,
        }
        if self.threads is not None:
            payload["threads"] = int(self.threads)
        if self.mlocarna_args is not None:
            payload["mlocarna_args"] = list(self.mlocarna_args)
        if self.bin_dir is not None:
            payload["bin_dir"] = self.bin_dir
        if self.perl5lib is not None:
            payload["perl5lib"] = self.perl5lib
        if self.library_path is not None:
            payload["library_path"] = self.library_path
        if self.extra_env:
            payload["extra_env"] = dict(self.extra_env)
        if self.manifest is not None:
            payload["manifest"] = self.manifest
        return payload

    def build_env(self, base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        env = dict(base_env) if base_env is not None else dict(os.environ)
        path_sep = os.pathsep or ":"
        if self.bin_dir:
            current_path = env.get("PATH", os.environ.get("PATH", ""))
            env["PATH"] = self._prepend_path(str(self.bin_dir), current_path, separator=path_sep)
            env["LOCARNA_BIN"] = str(self.bin_dir)
        if self.perl5lib:
            current_perl = env.get("PERL5LIB", "")
            env["PERL5LIB"] = self._prepend_path(
                str(self.perl5lib), current_perl, separator=path_sep
            )
        if self.library_path:
            current_lib = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = self._prepend_path(
                str(self.library_path), current_lib, separator=path_sep
            )
        for key, value in self.extra_env.items():
            env[str(key)] = str(value)
        return env

    def apply_overrides(
        self,
        *,
        mlocarna: Optional[str] = None,
        rnaalifold: Optional[str] = None,
        rnafold: Optional[str] = None,
        threads: Optional[int] = None,
        mlocarna_args: Optional[Sequence[str]] = None,
        bin_dir: Optional[str] = None,
        perl5lib: Optional[str] = None,
        library_path: Optional[str] = None,
        extra_env: Optional[Mapping[str, Any]] = None,
        manifest: Optional[str] = None,
    ) -> None:
        if mlocarna is not None:
            self.mlocarna = str(mlocarna)
        if rnaalifold is not None:
            self.rnaalifold = str(rnaalifold)
        if rnafold is not None:
            self.rnafold = str(rnafold)
        if threads is not None:
            try:
                self.threads = int(threads)
            except (TypeError, ValueError):
                self.threads = self.threads
        if mlocarna_args is not None:
            self.mlocarna_args = [str(item) for item in mlocarna_args]
        if bin_dir is not None:
            self.bin_dir = str(bin_dir)
        if perl5lib is not None:
            self.perl5lib = str(perl5lib)
        if library_path is not None:
            self.library_path = str(library_path)
        if extra_env is not None:
            self.extra_env.update({str(key): str(value) for key, value in dict(extra_env).items()})
        if manifest is not None:
            self.manifest = str(manifest)


DOT_BRACKET_SOURCES = {"aptamer_runner", "rnafold", "external"}


@dataclass
class StructSequenceContextConfig:
    """Optional context around the random region used during structure analysis.

    Prefix/suffix are prepended/appended when running external structure tools
    (e.g., RNAfold/LocARNA) so that analysis includes fixed regions flanking
    the random region. Downstream visible units remain the random-region slice.
    """

    prefix: Optional[str] = None
    suffix: Optional[str] = None

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructSequenceContextConfig":
        if payload is None:
            return StructSequenceContextConfig()
        if isinstance(payload, StructSequenceContextConfig):
            return payload

        def _norm(value: Any) -> Optional[str]:
            if value is None:
                return None
            text = str(value).strip().upper().replace("T", "U")
            return text or None

        return StructSequenceContextConfig(
            prefix=_norm(payload.get("prefix")),
            suffix=_norm(payload.get("suffix")),
        )

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if self.prefix is not None:
            payload["prefix"] = self.prefix
        if self.suffix is not None:
            payload["suffix"] = self.suffix
        return payload


@dataclass
class StructDotBracketConfig:
    fasta: Optional[str] = None
    alphabet: Optional[list[str]] = None
    source: Optional[str] = None
    concat_base_one_hot: bool = False

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructDotBracketConfig":
        if payload is None:
            return StructDotBracketConfig()
        if isinstance(payload, StructDotBracketConfig):
            return payload
        fasta = payload.get("fasta")
        alphabet_raw = payload.get("alphabet")
        if alphabet_raw is None:
            alphabet = None
        elif isinstance(alphabet_raw, str):
            alphabet = list(alphabet_raw)
        else:
            alphabet = [str(ch) for ch in alphabet_raw]
        source_raw = payload.get("source")
        source_norm = _normalise_dot_bracket_source(source_raw)
        concat_raw = payload.get("concat_base_one_hot", False)
        if isinstance(concat_raw, str):
            concat_base = concat_raw.strip().lower() not in {"", "0", "false", "no", "off"}
        else:
            concat_base = bool(concat_raw)
        return StructDotBracketConfig(
            fasta=str(fasta) if fasta is not None else None,
            alphabet=alphabet,
            source=source_norm,
            concat_base_one_hot=concat_base,
        )

    def apply_overrides(
        self,
        *,
        fasta: Optional[str] = None,
        alphabet: Optional[Sequence[str]] = None,
        source: Optional[str] = None,
        concat_base_one_hot: Optional[bool] = None,
    ) -> None:
        if fasta is not None:
            self.fasta = str(Path(fasta).expanduser())
        if alphabet is not None:
            self.alphabet = [str(ch) for ch in alphabet]
        if source is not None:
            normalised = _normalise_dot_bracket_source(source)
            if normalised is not None:
                self.source = normalised
        if concat_base_one_hot is not None:
            self.concat_base_one_hot = bool(concat_base_one_hot)

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if self.fasta is not None:
            payload["fasta"] = self.fasta
        if self.alphabet is not None:
            payload["alphabet"] = list(self.alphabet)
        if self.source is not None:
            payload["source"] = self.source
        payload["concat_base_one_hot"] = bool(self.concat_base_one_hot)
        return payload


@dataclass
class StructFeatureConfig:
    enabled: list[str] = field(default_factory=list)
    optional_metrics: list[str] = field(default_factory=list)
    cache_root: Optional[str] = None
    include_base_one_hot: bool = True
    msa_confidence_threshold: float = 0.8
    strict_mode: bool = False
    enable_msa_consensus: bool = False
    command_timeout_seconds: Optional[float] = None
    per_base_tools: StructPerBaseToolsConfig = field(default_factory=StructPerBaseToolsConfig)
    parallel: StructFeatureParallelConfig = field(default_factory=StructFeatureParallelConfig)
    msa_tools: StructMsaToolsConfig = field(default_factory=StructMsaToolsConfig)
    dot_bracket: StructDotBracketConfig = field(default_factory=StructDotBracketConfig)
    sequence_context: StructSequenceContextConfig = field(
        default_factory=StructSequenceContextConfig
    )

    @staticmethod
    def from_mapping(payload: Optional[Dict[str, Any]]) -> "StructFeatureConfig":
        if payload is None:
            return StructFeatureConfig()
        if isinstance(payload, StructFeatureConfig):
            return payload
        enabled = [
            item.replace("-", "_") for item in _normalise_string_list(payload.get("enabled"))
        ]
        optional_metrics = _normalise_string_list(payload.get("optional_metrics"))
        cache_root = payload.get("cache_root")
        threshold_raw = payload.get("msa_confidence_threshold", 0.8)
        try:
            threshold = float(threshold_raw)
        except (TypeError, ValueError):
            threshold = 0.8
        include_base_raw = payload.get("include_base_one_hot", True)
        if isinstance(include_base_raw, str):
            include_base = include_base_raw.strip().lower() not in {"", "0", "false", "no", "off"}
        else:
            include_base = bool(include_base_raw)
        strict_mode = bool(payload.get("strict_mode", False))
        enable_consensus = bool(payload.get("enable_msa_consensus", False))
        per_base_tools = StructPerBaseToolsConfig.from_mapping(payload.get("per_base_tools"))
        parallel = StructFeatureParallelConfig.from_mapping(payload.get("parallel"))
        msa_tools = StructMsaToolsConfig.from_mapping(payload.get("msa_tools"))
        dot_bracket = StructDotBracketConfig.from_mapping(payload.get("dot_bracket"))
        seq_context = StructSequenceContextConfig.from_mapping(payload.get("sequence_context"))
        timeout_raw = payload.get("command_timeout_seconds")
        try:
            timeout_val = float(timeout_raw) if timeout_raw is not None else None
        except (TypeError, ValueError):
            timeout_val = None

        return StructFeatureConfig(
            enabled=enabled,
            optional_metrics=optional_metrics,
            cache_root=cache_root,
            include_base_one_hot=include_base,
            msa_confidence_threshold=threshold,
            strict_mode=strict_mode,
            enable_msa_consensus=enable_consensus,
            command_timeout_seconds=timeout_val,
            per_base_tools=per_base_tools,
            parallel=parallel,
            msa_tools=msa_tools,
            dot_bracket=dot_bracket,
            sequence_context=seq_context,
        )

    def apply_overrides(
        self,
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
        msa_tools: Optional[Mapping[str, Any]] = None,
        dot_bracket: Optional[Mapping[str, Any]] = None,
        sequence_context: Optional[Mapping[str, Any]] = None,
        command_timeout_seconds: Optional[float] = None,
    ) -> None:
        """Apply runtime overrides while preserving canonical formatting."""

        if enabled is not None:
            self.enabled = [item.replace("-", "_") for item in _normalise_string_list(enabled)]
        if optional_metrics is not None:
            self.optional_metrics = _normalise_string_list(optional_metrics)
        if cache_root is not None:
            self.cache_root = str(Path(cache_root).expanduser())
        if strict_mode is not None:
            self.strict_mode = bool(strict_mode)
        if include_base_one_hot is not None:
            self.include_base_one_hot = bool(include_base_one_hot)
        if msa_confidence_threshold is not None:
            try:
                self.msa_confidence_threshold = float(msa_confidence_threshold)
            except (TypeError, ValueError):
                pass
        if enable_msa_consensus is not None:
            self.enable_msa_consensus = bool(enable_msa_consensus)
        if command_timeout_seconds is not None:
            try:
                self.command_timeout_seconds = float(command_timeout_seconds)
            except (TypeError, ValueError):
                pass
        if parallel_backend is not None or parallel_workers is not None:
            self.parallel.apply_overrides(backend=parallel_backend, max_workers=parallel_workers)
        if msa_tools is not None:
            self.msa_tools.apply_overrides(**msa_tools)
        if dot_bracket is not None:
            self.dot_bracket.apply_overrides(
                fasta=dot_bracket.get("fasta"),
                alphabet=dot_bracket.get("alphabet"),
                source=dot_bracket.get("source"),
                concat_base_one_hot=dot_bracket.get("concat_base_one_hot"),
            )
        if sequence_context is not None:
            # Accept partial overrides; normalise via from_mapping
            merged = StructSequenceContextConfig.from_mapping(
                {
                    **self.sequence_context.to_mapping(),
                    **{k: v for k, v in dict(sequence_context).items() if v is not None},
                }
            )
            self.sequence_context = merged

    def to_mapping(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "enabled": list(self.enabled),
            "optional_metrics": list(self.optional_metrics),
            "msa_confidence_threshold": float(self.msa_confidence_threshold),
            "strict_mode": bool(self.strict_mode),
            "enable_msa_consensus": bool(self.enable_msa_consensus),
            "per_base_tools": self.per_base_tools.to_mapping(),
            "parallel": self.parallel.to_mapping(),
            "msa_tools": self.msa_tools.to_mapping(),
            "dot_bracket": self.dot_bracket.to_mapping(),
        }
        if self.cache_root is not None:
            payload["cache_root"] = self.cache_root
        if not self.include_base_one_hot:
            payload["include_base_one_hot"] = False
        if self.command_timeout_seconds is not None:
            payload["command_timeout_seconds"] = float(self.command_timeout_seconds)
        # Only emit sequence_context if set
        if self.sequence_context.prefix is not None or self.sequence_context.suffix is not None:
            payload["sequence_context"] = self.sequence_context.to_mapping()
        return payload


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
    struct_features: StructFeatureConfig = field(default_factory=StructFeatureConfig)


@dataclass
class DataConfig:
    data_dir: str = "./selex_data/toy_data_10/processed/counts"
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
    enable_heavy_logging: bool = False
    pct_start: float = 0.1
    div_factor: float = 10.0
    final_div_factor: float = 1.0e2
    three_phase: bool = False
    # Explicit optimizer and scheduler defaults used by the paper protocols.
    weight_decay: float = 1.0e-2
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    cycle_momentum: bool = True
    base_momentum: float = 0.85
    max_momentum: float = 0.95
    use_gpu_sampling: bool = True
    pseudo_likelihood_chunk_size: int = 0
    recycle_gpu_sampling_caches: bool = False
    recycle_buffer_shards: bool = False
    freeze_g: bool = False


@dataclass
class OutputConfig:
    """Output location overrides for a training run."""

    output_dir: Optional[str] = None


@dataclass
class TrainingConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    main: MainTrainingConfig = field(default_factory=MainTrainingConfig)
    outputs: OutputConfig = field(default_factory=OutputConfig)
    hparams: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "TrainingConfig":
        allowed_sections = {"runtime", "data", "pretrain", "main", "outputs", "hparams"}
        unknown_sections = sorted(set(payload) - allowed_sections)
        if unknown_sections:
            noun = "section" if len(unknown_sections) == 1 else "sections"
            raise ValueError(f"unknown training-config {noun}: {', '.join(unknown_sections)}")

        runtime_section_raw = dict(payload.get("runtime", {}))
        _reject_unknown_fields(RuntimeConfig, runtime_section_raw, "runtime")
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
            sampler_mapping = (
                sampler_mem_source
                if isinstance(sampler_mem_source, dict)
                else asdict(sampler_mem_source)
            )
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
            sb_payload = _filter_field_payload(
                SingleBetaRuntimeConfig, runtime_section_raw["single_beta"] or {}
            )
            runtime_section["single_beta"] = SingleBetaRuntimeConfig(**sb_payload)
        struct_features_source = runtime_section_raw.get("struct_features")
        if struct_features_source is not None:
            runtime_section["struct_features"] = StructFeatureConfig.from_mapping(
                struct_features_source
            )
        elif "struct_features" not in runtime_section:
            runtime_section["struct_features"] = StructFeatureConfig()

        data_payload = payload.get("data", {})
        _reject_unknown_fields(DataConfig, data_payload, "data")
        data_section = _filter_field_payload(DataConfig, data_payload)
        pretrain_payload = payload.get("pretrain", {})
        _reject_unknown_fields(PretrainConfig, pretrain_payload, "pretrain")
        pretrain_section = _filter_field_payload(PretrainConfig, pretrain_payload)
        main_payload = payload.get("main", {})
        _reject_unknown_fields(MainTrainingConfig, main_payload, "main", aliases=("reg_lambda",))
        main_section = _filter_field_payload(MainTrainingConfig, main_payload)
        outputs_payload = payload.get("outputs", {})
        _reject_unknown_fields(OutputConfig, outputs_payload, "outputs")
        outputs_section = _filter_field_payload(OutputConfig, outputs_payload)
        # Backward compatibility: accept legacy `reg_lambda` key.
        if "l1_square_lambda" not in main_section and "reg_lambda" in main_payload:
            main_section["l1_square_lambda"] = main_payload["reg_lambda"]
        return TrainingConfig(
            runtime=RuntimeConfig(**runtime_section),
            data=DataConfig(**data_section),
            pretrain=PretrainConfig(**pretrain_section),
            main=MainTrainingConfig(**main_section),
            outputs=OutputConfig(**outputs_section),
            hparams=dict(payload.get("hparams", {})),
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
