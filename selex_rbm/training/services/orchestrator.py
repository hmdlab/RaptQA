"""Entry point for the service-based training orchestrator."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Type

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import SplitMetadata
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.output import derive_result_directory
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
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


def _infer_hidden_factors(checkpoint_path: Path) -> Tuple[int | None, int | None]:
    """Infer hidden factor hints from checkpoint filename or stored weights."""

    match = re.search(r"hE(\d+)", checkpoint_path.name)
    match_g = re.search(r"hG(\d+)", checkpoint_path.name)
    if match:
        hidden_e = int(match.group(1))
        hidden_g = int(match_g.group(1)) if match_g else None
        return hidden_e, hidden_g

    try:
        state = torch.load(checkpoint_path, map_location="cpu")
    except Exception:
        return None, None

    payload = state
    if isinstance(state, dict):
        payload = state.get("model_state_dict") or state.get("state_dict") or state

    if not isinstance(payload, dict):
        return None, None

    W = payload.get("W")
    U = payload.get("U")

    hidden_e = None
    hidden_g = None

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
    diagnostics_cls: Type[DiagnosticsService] = DiagnosticsService,
    main_loop_cls: Type[MainLoopService] = MainLoopService,
    vram_guard_cls: Callable[[VRAMGuardConfig, torch.device], VRAMResourceGuard] = VRAMResourceGuard,
    chunk_builder_factory: Callable[[Any, Sequence[int], torch.device], ChunkedCountsBuilder] | None = None,
    guard_config: Optional[VRAMGuardConfig] = None,
) -> Dict[str, Any]:
    """Execute the modular trainer pipeline using service components."""

    resolved = resolve_training_config(config)
    device_str = resolved.runtime.device or "cpu"
    device_str, remapped_from = normalise_device(device_str)
    if remapped_from is not None:
        print(
            f"[WARN] Requested device '{remapped_from}' not visible; remapped to '{device_str}'."
        )
    resolved.runtime.device = device_str
    device = torch.device(device_str)

    if output_dir is not None:
        artifact_root = Path(output_dir)
    else:
        artifact_root = derive_result_directory(resolved)

    # temporary bridge: if training is requested, delegate to legacy trainer to
    # ensure checkpoints/artefacts are produced until service loop is feature complete
    if resolved.main.epochs > 0:
        from selex_rbm.training.engine import Trainer

        print(
            "[INFO] run_trainer_with_services: delegating to legacy trainer while "
            "service main loop is stabilised"
        )
        legacy_trainer = Trainer(resolved)
        legacy_trainer._run_legacy()
        return {
            "epochs_requested": resolved.main.epochs,
            "epochs_completed": resolved.main.epochs,
            "output_dir": str(artifact_root),
            "delegate": "legacy",
        }

    artifact_mgr = ArtifactManager.from_path(artifact_root)

    context = TrainingServicesContext(config=resolved, device=device)
    context.metadata["service_mode"] = True
    context.metadata["artifact_dir"] = str(artifact_mgr.base_dir)
    context.metadata.setdefault(
        "struct_cache_root", str(artifact_mgr.subdir("struct_cache"))
    )

    dataset_service = dataset_service_cls(resolved)
    dataset_artifacts = dataset_service.build(context)

    sampler_service = sampler_service_cls(resolved)
    sampler_artifacts = sampler_service.prepare(context, dataset_artifacts)

    guard_cfg = guard_config or DEFAULT_GUARD_CONFIG
    if resolved.runtime.vram_guard:
        guard_data = resolved.runtime.vram_guard
        guard_cfg = VRAMGuardConfig(
            threshold_mib=int(guard_data.threshold_mib),
            soft_margin_mib=int(guard_data.soft_margin_mib),
            retry=int(guard_data.retry),
            fallback=str(guard_data.fallback),
            chunk_candidates=tuple(guard_data.chunk_candidates) if guard_data.chunk_candidates else None,
        )
    vram_guard = vram_guard_cls(guard_cfg, device)

    builder_factory = chunk_builder_factory or (
        lambda dataset_obj, round_list, device_obj: ChunkedCountsBuilder(dataset_obj, round_list, device_obj)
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
        adapter = SingleBetaWorkflowAdapter(
            config=single_beta_cfg,
            output_dir=diagnostics_output,
            summary_writer=write_single_beta_summary,
        )

        def _collect_train(**_: Any) -> Dict[str, Any]:
            return {
                "epochs_completed": summary.get("epochs_completed"),
                "epochs_requested": summary.get("epochs_requested"),
            }

        def _noop_stage(name: str) -> Callable[..., Dict[str, Any]]:
            def _inner(**_: Any) -> Dict[str, Any]:
                return {"status": "skipped", "stage": name}

            return _inner

        single_beta_summary = adapter.run(
            train_callable=_collect_train,
            eval_callable=_noop_stage("eval"),
            sample_callable=_noop_stage("sample"),
            qubo_callable=_noop_stage("qubo"),
        )
        context.metadata["single_beta_summary"] = single_beta_summary

    return summary


__all__ = ["run_trainer_with_services"]
