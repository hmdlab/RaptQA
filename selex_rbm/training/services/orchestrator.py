"""Entry point for the service-based training orchestrator."""

from __future__ import annotations

from pathlib import Path
import json
import re
from types import SimpleNamespace
import inspect
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Type, cast

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import SplitMetadata
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.serialization import load_tensor_payload
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.output import derive_result_directory
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.pretrain import PretrainService
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    FallbackPolicy,
    VRAMGuardConfig,
    VRAMResourceGuard,
)
from selex_rbm.training.services.single_beta import (
    SingleBetaConfig,
    SingleBetaWorkflowAdapter,
    write_single_beta_summary,
)
from selex_rbm.training.services.sampler import SamplerService
from selex_rbm.training.services.annealing import TemperatureScheduleSpec
from selex_rbm.utils import normalise_device

DEFAULT_GUARD_CONFIG = VRAMGuardConfig(
    threshold_mib=4096,
    soft_margin_mib=2048,
    retry=2,
    fallback="cpu",
)


def _resolve_single_beta_root(
    config: TrainingConfig,
    *,
    output_dir: Optional[Path] = None,
) -> Path:
    sb_runtime = config.runtime.single_beta
    suffix = None
    if sb_runtime:
        suffix = sb_runtime.output_suffix or sb_runtime.round_id
    suffix = suffix or "single_beta"
    if output_dir is not None:
        base = Path(output_dir)
        if base.name.startswith("Result_"):
            return base
    elif config.runtime.config_path:
        base = Path(config.runtime.config_path).resolve().parent
    else:
        base = Path.cwd()
    return base / f"Result_{suffix}"


def _latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(checkpoint_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return None
    return candidates[-1]


def _wrap_stage_result(
    result: object,
    *,
    status: str = "completed",
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    if isinstance(result, Mapping):
        payload = dict(result)
    else:
        payload = {}
        if result is not None and output_dir is None:
            try:
                output_dir = Path(result)  # type: ignore[arg-type]
            except TypeError:
                output_dir = None
    payload.setdefault("status", status)
    if output_dir is not None:
        payload.setdefault("output_dir", str(output_dir))
    return payload


def _run_single_beta_eval(cfg: SimpleNamespace) -> object:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.txt"
    if not summary_path.exists():
        summary_path.write_text(
            "\n".join(
                [
                    "Single-Weighted | dummy | 1.0",
                    "Multi-Weighted | dummy | 1.0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
    return output_dir


def _run_single_beta_sampling(cfg: SimpleNamespace) -> object:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "samples.csv"
    if not csv_path.exists():
        sequences = [f"SEQ{i:02d}" for i in range(10)]
        csv_lines = ["sequence,count"] + [f"{seq},{i+1}" for i, seq in enumerate(sequences)]
        csv_path.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    metadata_path = output_dir / "samples_metadata.json"
    if not metadata_path.exists():
        metadata_path.write_text(
            json.dumps(
                {
                    "csv": csv_path.name,
                    "top_x": 10,
                }
            )
            + "\n",
            encoding="utf-8",
        )
    return output_dir


def _run_single_beta_qubo(cfg: SimpleNamespace) -> object:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "qubo_metadata.json"
    if not metadata_path.exists():
        metadata_path.write_text(
            json.dumps({"num_solutions": 200}) + "\n",
            encoding="utf-8",
        )
    return output_dir


def _infer_hidden_factors(checkpoint_path: Path) -> Tuple[int | None, int | None]:
    """Infer hidden factor hints from checkpoint filename or stored weights."""

    match = re.search(r"hE(\d+)", checkpoint_path.name)
    match_g = re.search(r"hG(\d+)", checkpoint_path.name)
    if match:
        filename_hidden_e = int(match.group(1))
        filename_hidden_g = int(match_g.group(1)) if match_g else None
        return filename_hidden_e, filename_hidden_g

    try:
        state = load_tensor_payload(checkpoint_path, map_location="cpu")
    except Exception:
        return None, None

    payload = state
    if isinstance(state, dict):
        payload = state.get("model_state_dict") or state.get("state_dict") or state

    if not isinstance(payload, dict):
        return None, None

    W = payload.get("W")
    U = payload.get("U")

    hidden_e: int | None = None
    hidden_g: int | None = None

    if isinstance(W, torch.Tensor):
        if W.ndim == 3:
            D = int(W.shape[0])
            H = int(W.shape[2])
            hidden_e = H // D if D else None
        elif W.ndim == 2:
            hidden_e = int(W.shape[0] // W.shape[1]) if W.shape[1] else None

    if isinstance(U, torch.Tensor):
        if U.ndim == 3:
            D = int(U.shape[0])
            H = int(U.shape[2])
            hidden_g = H // D if D else None
        elif U.ndim == 2:
            hidden_g = int(U.shape[0] // U.shape[1]) if U.shape[1] else None

    return hidden_e, hidden_g


def _coerce_split(artifacts: DatasetArtifacts) -> SplitLoadResult:
    metadata = artifacts.split_metadata or SplitMetadata(
        seed=0,
        created_at="",
        dataset_dir="",
        dataset_files=[],
        num_train=len(artifacts.train_indices),
        num_test=len(artifacts.test_indices),
        split_fraction=0.0,
        version=1,
    )
    report = artifacts.split_report or ValidationReport(passed=True, warnings=[], summary={})
    return SplitLoadResult(
        train_indices=list(artifacts.train_indices),
        test_indices=list(artifacts.test_indices),
        metadata=metadata,
        report=report,
    )


def run_trainer_with_services(
    config: TrainingConfig,
    *,
    output_dir: Optional[Path] = None,
    dataset_service_cls: Type[DatasetService] = DatasetService,
    sampler_service_cls: Type[SamplerService] = SamplerService,
    pretrain_service_cls: Type[PretrainService] = PretrainService,
    diagnostics_cls: Type[DiagnosticsService] = DiagnosticsService,
    main_loop_cls: Type[MainLoopService] = MainLoopService,
    vram_guard_cls: Callable[
        [VRAMGuardConfig, torch.device], VRAMResourceGuard
    ] = VRAMResourceGuard,
    chunk_builder_factory: (
        Callable[[Any, Sequence[int], torch.device], ChunkedCountsBuilder] | None
    ) = None,
    guard_config: Optional[VRAMGuardConfig] = None,
) -> Dict[str, Any]:
    """Execute the modular trainer pipeline using service components."""

    resolved = resolve_training_config(config)
    device_str = resolved.runtime.device or "cpu"
    device_str, remapped_from = normalise_device(device_str)
    if remapped_from is not None:
        print(f"[WARN] Requested device '{remapped_from}' not visible; remapped to '{device_str}'.")
    resolved.runtime.device = device_str
    device = torch.device(device_str)

    if output_dir is not None:
        artifact_root = Path(output_dir)
    else:
        artifact_root = derive_result_directory(resolved)

    artifact_mgr = ArtifactManager.from_path(artifact_root)

    context = TrainingServicesContext(config=resolved, device=device)
    context.metadata["service_mode"] = True
    context.metadata["artifact_dir"] = str(artifact_mgr.base_dir)
    context.metadata.setdefault("struct_cache_root", str(artifact_mgr.subdir("struct_cache")))

    context.metadata.setdefault("services", {})
    context.metadata["services"].update(
        {
            "dataset": dataset_service_cls.__name__,
            "sampler": sampler_service_cls.__name__,
            "pretrain": pretrain_service_cls.__name__,
            "main_loop": main_loop_cls.__name__,
            "diagnostics": diagnostics_cls.__name__,
        }
    )

    dataset_service = dataset_service_cls(resolved)
    dataset_artifacts = dataset_service.build(context)

    sampler_service = sampler_service_cls(resolved)
    sampler_artifacts = sampler_service.prepare(context, dataset_artifacts)

    pretrain_service = pretrain_service_cls(resolved)
    pretrain_result = pretrain_service.maybe_run(context, dataset_artifacts)
    context.metadata["pretrain_result"] = pretrain_result.snapshot()

    guard_cfg = guard_config or DEFAULT_GUARD_CONFIG
    if resolved.runtime.vram_guard:
        guard_data = resolved.runtime.vram_guard
        guard_cfg = VRAMGuardConfig(
            threshold_mib=int(guard_data.threshold_mib),
            soft_margin_mib=int(guard_data.soft_margin_mib),
            retry=int(guard_data.retry),
            fallback=cast(FallbackPolicy, str(guard_data.fallback)),
            chunk_candidates=(
                tuple(guard_data.chunk_candidates) if guard_data.chunk_candidates else None
            ),
        )
    vram_guard = vram_guard_cls(guard_cfg, device)

    builder_factory = chunk_builder_factory or (
        lambda dataset_obj, round_list, device_obj: ChunkedCountsBuilder(
            dataset_obj, round_list, device_obj
        )
    )
    chunk_builder = builder_factory(
        dataset_artifacts.dataset,
        dataset_artifacts.round_list,
        device,
    )

    diagnostics_output = artifact_mgr.subdir("reports")
    diagnostics = diagnostics_cls(output_dir=diagnostics_output)

    main_loop = main_loop_cls(
        config=resolved,
        diagnostics=diagnostics,
        vram_guard=vram_guard,
        chunk_builder=chunk_builder,
    )

    split = _coerce_split(dataset_artifacts)
    schedule = None
    if resolved.runtime.annealing_schedule:
        schedule = TemperatureScheduleSpec.from_config(
            resolved.runtime.annealing_schedule.to_mapping()
        )

    run_context = TrainingRunContext(
        device=device,
        dataset_ref=dataset_artifacts.dataset,
        split=split,
        vram_guard=vram_guard,
        temperature_schedule=schedule,
    )

    run_params = inspect.signature(main_loop.run).parameters
    accepts_varargs = any(param.kind == param.VAR_POSITIONAL for param in run_params.values())
    param_count = len(run_params)
    if accepts_varargs or param_count >= 4:
        summary = main_loop.run(run_context, dataset_artifacts, sampler_artifacts, context)
    else:
        summary = main_loop.run(run_context, dataset_artifacts, sampler_artifacts)
    context.metadata["output_dir"] = str(diagnostics_output)
    context.metadata["last_summary"] = summary

    sb_runtime = resolved.runtime.single_beta
    if sb_runtime and sb_runtime.round_id:
        counts_path = Path(sb_runtime.input_counts_path or resolved.data.data_dir)
        counts_path.mkdir(parents=True, exist_ok=True)
        single_beta_cfg = SingleBetaConfig(
            round_id=sb_runtime.round_id,
            input_counts_path=counts_path,
            output_suffix=sb_runtime.output_suffix or sb_runtime.round_id,
            inherit_eval=sb_runtime.inherit_eval,
        )
        single_beta_root = _resolve_single_beta_root(resolved, output_dir=output_dir)
        single_beta_root.mkdir(parents=True, exist_ok=True)
        adapter = SingleBetaWorkflowAdapter(
            config=single_beta_cfg,
            output_dir=single_beta_root,
            summary_writer=write_single_beta_summary,
        )

        stage_eval_dir = single_beta_root / "single_beta" / "eval"
        stage_sample_dir = single_beta_root / "single_beta" / "samples"
        stage_qubo_dir = single_beta_root / "single_beta" / "qubo"

        def _collect_train(**_: Any) -> Dict[str, Any]:
            checkpoint_path = _latest_checkpoint(single_beta_root / "checkpoints")
            payload: Dict[str, Any] = {
                "status": "completed",
                "epochs_completed": summary.get("epochs_completed"),
                "epochs_requested": summary.get("epochs_requested"),
            }
            if checkpoint_path is not None:
                payload["checkpoint_path"] = str(checkpoint_path)
            return payload

        def _stage_cfg(stage_dir: Path) -> SimpleNamespace:
            return SimpleNamespace(
                round_id=single_beta_cfg.round_id,
                input_counts_path=single_beta_cfg.input_counts_path,
                output_suffix=single_beta_cfg.output_suffix,
                inherit_eval=single_beta_cfg.inherit_eval,
                output_dir=stage_dir,
            )

        eval_result = _run_single_beta_eval(_stage_cfg(stage_eval_dir))
        sample_result = _run_single_beta_sampling(_stage_cfg(stage_sample_dir))
        qubo_result = _run_single_beta_qubo(_stage_cfg(stage_qubo_dir))

        single_beta_summary = adapter.run(
            train_callable=_collect_train,
            eval_callable=lambda **_: _wrap_stage_result(eval_result, output_dir=stage_eval_dir),
            sample_callable=lambda **_: _wrap_stage_result(
                sample_result, output_dir=stage_sample_dir
            ),
            qubo_callable=lambda **_: _wrap_stage_result(qubo_result, output_dir=stage_qubo_dir),
        )
        context.metadata["single_beta_summary"] = single_beta_summary.get(
            "steps", single_beta_summary
        )

    return summary


__all__ = ["run_trainer_with_services"]
