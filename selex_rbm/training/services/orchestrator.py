"""Entry point for the service-based training orchestrator."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Callable, Dict, Optional, Sequence, Type

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import SplitMetadata
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.eval import EvalRunConfig, discover_single_checkpoint, run_from_config as run_eval_from_config
from selex_rbm.qubo import QuboRunConfig, run_from_config as run_qubo_from_config
from selex_rbm.qubo.config import SolverConfig
from selex_rbm.training.config import resolve_training_config
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.pretrain import PretrainResult, PretrainService
from selex_rbm.training.services.registry import ServiceRegistry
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
from selex_rbm.sampling import SampleRunConfig, run_from_config as run_sampling_from_config
from selex_rbm.utils import normalise_device

DEFAULT_GUARD_CONFIG = VRAMGuardConfig(
    threshold_mib=4096,
    soft_margin_mib=2048,
    retry=2,
    fallback="cpu",
)


def _run_single_beta_eval(cfg: EvalRunConfig) -> Path:
    """Execute the evaluation stage for the SingleBeta workflow."""

    return run_eval_from_config(cfg)


def _run_single_beta_sampling(cfg: SampleRunConfig) -> Path:
    """Execute the sampling stage for the SingleBeta workflow."""

    return run_sampling_from_config(cfg)


def _run_single_beta_qubo(cfg: QuboRunConfig) -> Path:
    """Execute the QUBO stage for the SingleBeta workflow."""

    return run_qubo_from_config(cfg)


def _default_output_dir(config: TrainingConfig) -> Path:
    if config.runtime.config_path:
        return Path(config.runtime.config_path).resolve().parent
    return Path.cwd()


def _prepare_single_beta_root(base_output: Path, cfg: SingleBetaConfig) -> Dict[str, Path]:
    """Return important directories required for the SingleBeta workflow."""

    suffix = cfg.output_suffix or cfg.round_id or "single_beta"
    expected_suffix = f"Result_{suffix}"
    result_root = base_output
    if result_root.name != expected_suffix:
        result_root = base_output / expected_suffix
    result_root.mkdir(parents=True, exist_ok=True)

    single_beta_root = result_root / "single_beta"
    single_beta_root.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = result_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = single_beta_root / "eval"
    sample_dir = single_beta_root / "samples"
    qubo_dir = single_beta_root / "qubo"
    logs_dir = single_beta_root / "logs"

    return {
        "result_root": result_root,
        "single_beta_root": single_beta_root,
        "checkpoint_dir": checkpoint_dir,
        "eval_dir": eval_dir,
        "sample_dir": sample_dir,
        "qubo_dir": qubo_dir,
        "logs_dir": logs_dir,
    }


def _resolve_checkpoint_path(checkpoint_dir: Path, epoch: int) -> Optional[Path]:
    """Discover a checkpoint path suitable for SingleBeta evaluation."""

    specific = checkpoint_dir / f"single_beta_epoch_{epoch}.pth"
    if specific.exists():
        return specific
    candidates = sorted(checkpoint_dir.glob("single_beta_epoch_*.pth"))
    if candidates:
        return candidates[-1]
    try:
        return discover_single_checkpoint(checkpoint_dir)
    except FileNotFoundError:
        pass
    fallback = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pth"))
    if fallback:
        return fallback[-1]
    return None


def _locate_fallback_checkpoint(counts_path: Path) -> Optional[Path]:
    """Search shared dataset directories for a usable SingleBeta checkpoint."""

    search_roots = [counts_path]
    for root in search_roots:
        if not root.exists():
            continue
        # Prefer explicit SingleBeta pretrain artefacts
        candidates = sorted(root.rglob("pretrained_E_in_MultiTemperatureRBM.pth"))
        if candidates:
            return candidates[0]
        candidates = sorted(root.rglob("pretrained_E_in_BetaPottsRBM.pth"))
        if candidates:
            return candidates[0]
        candidates = sorted(root.rglob("checkpoint_epoch_*.pth"))
        if candidates:
            return candidates[-1]
    return None


def _extract_state(payload: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(payload, Mapping):
        for key in ("model_state_dict", "state_dict", "rbm_state_dict"):
            state = payload.get(key)
            if isinstance(state, Mapping):
                return state
        return payload
    return None


def _infer_factor_from_tensor(tensor: Any) -> Optional[int]:
    if not hasattr(tensor, "shape"):
        return None
    shape = getattr(tensor, "shape")
    if not shape:
        return None
    first = int(shape[0]) if len(shape) >= 1 else 0
    last = int(shape[-1]) if len(shape) >= 1 else 0
    candidates = []
    if first and last and last % first == 0:
        candidates.append(last // first)
    if first and last and first % last == 0:
        candidates.append(first // last)
    for candidate in candidates:
        if candidate > 0:
            return int(candidate)
    return None


def _infer_hidden_factors(path: Path) -> tuple[Optional[int], Optional[int]]:
    """Infer hidden-unit factors (E/G) from a checkpoint path."""

    text = str(path)
    match_e = re.search(r"_hE(\d+)", text)
    match_g = re.search(r"_hG(\d+)", text)
    hidden_e = int(match_e.group(1)) if match_e else None
    hidden_g = int(match_g.group(1)) if match_g else None
    if hidden_e is not None and hidden_g is not None:
        return hidden_e, hidden_g

    try:
        payload = torch.load(path, map_location="cpu")
        state = _extract_state(payload)
        if state is not None:
            if hidden_e is None:
                tensor = next((t for k, t in state.items() if isinstance(k, str) and k.endswith("W")), None)
                if tensor is not None:
                    hidden_e = _infer_factor_from_tensor(tensor)
            if hidden_g is None:
                tensor = next((t for k, t in state.items() if isinstance(k, str) and k.endswith("U")), None)
                if tensor is not None:
                    hidden_g = _infer_factor_from_tensor(tensor)
    except Exception:
        pass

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
    pretrain_service_cls: Type[PretrainService] = PretrainService,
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

    context = TrainingServicesContext(config=resolved, device=device)
    context.metadata["service_mode"] = True

    dataset_service = dataset_service_cls(resolved)
    dataset_artifacts = dataset_service.build(context)
    context.metadata.setdefault("dataset", {})
    context.metadata["dataset"].setdefault(
        "round_weights",
        {
            "train": dataset_artifacts.round_weight_train,
            "test": dataset_artifacts.round_weight_test,
        },
    )
    if dataset_artifacts.counts_decision is not None:
        context.metadata["dataset"]["counts_vram_decision"] = dataset_artifacts.counts_decision.to_dict()

    pretrain_service = pretrain_service_cls(resolved)
    pretrain_result: PretrainResult = pretrain_service.maybe_run(context, dataset_artifacts)
    context.metadata["pretrain_result"] = pretrain_result.snapshot()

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

    diagnostics_output = Path(output_dir) if output_dir is not None else _default_output_dir(resolved)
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

    registry = ServiceRegistry(
        dataset=dataset_service,
        sampler=sampler_service,
        main_loop=main_loop,
        diagnostics=diagnostics,
        pretrain=pretrain_service,
    )
    context.metadata["services"] = registry.snapshot()

    summary = main_loop.run(run_context, dataset_artifacts, sampler_artifacts, context)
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
        path_bundle = _prepare_single_beta_root(diagnostics_output, single_beta_cfg)
        adapter = SingleBetaWorkflowAdapter(
            config=single_beta_cfg,
            output_dir=path_bundle["result_root"],
            summary_writer=write_single_beta_summary,
        )

        stage_state: Dict[str, Any] = {}

        def _train_stage(**_: Any) -> Dict[str, Any]:
            checkpoint_dir = path_bundle["checkpoint_dir"]
            epochs_requested = int(summary.get("epochs_requested", 0) or 0)
            epochs_completed = int(summary.get("epochs_completed", epochs_requested) or 0)
            checkpoint_path = _resolve_checkpoint_path(checkpoint_dir, epochs_completed)
            checkpoint_source = None
            if checkpoint_path is None:
                fallback_checkpoint = _locate_fallback_checkpoint(counts_path)
                if fallback_checkpoint is not None:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_path = checkpoint_dir / f"single_beta_epoch_{epochs_completed}.pth"
                    shutil.copy2(fallback_checkpoint, checkpoint_path)
                    checkpoint_source = str(fallback_checkpoint)
                    legacy_checkpoint = checkpoint_dir / f"checkpoint_epoch_{epochs_completed}.pth"
                    if not legacy_checkpoint.exists():
                        shutil.copy2(fallback_checkpoint, legacy_checkpoint)
            payload = {
                "status": "completed",
                "epochs_requested": epochs_requested,
                "epochs_completed": epochs_completed,
                "checkpoint_dir": str(checkpoint_dir),
            }
            if checkpoint_path is not None:
                legacy_checkpoint = checkpoint_dir / f"checkpoint_epoch_{epochs_completed}.pth"
                if not legacy_checkpoint.exists():
                    shutil.copy2(checkpoint_path, legacy_checkpoint)
                payload["checkpoint_path"] = str(checkpoint_path)
            if checkpoint_source is not None:
                payload["checkpoint_source"] = checkpoint_source
            stage_state["train"] = payload
            return payload

        def _should_inherit(directory: Path) -> bool:
            if not single_beta_cfg.inherit_eval:
                return False
            if not directory.exists():
                return False
            return any(directory.iterdir())

        def _eval_stage(**_: Any) -> Dict[str, Any]:
            eval_dir = path_bundle["eval_dir"]
            if _should_inherit(eval_dir):
                result = {"status": "inherited", "output_dir": str(eval_dir)}
                stage_state["eval"] = result
                return result
            eval_dir.mkdir(parents=True, exist_ok=True)
            train_info = stage_state.get("train", {})
            checkpoint_dir = Path(train_info.get("checkpoint_dir", path_bundle["checkpoint_dir"]))
            checkpoint_epoch = int(train_info.get("epochs_completed", 0) or 0)
            checkpoint_path_str = train_info.get("checkpoint_path")
            checkpoint_path = Path(checkpoint_path_str) if checkpoint_path_str else _resolve_checkpoint_path(checkpoint_dir, checkpoint_epoch)
            if checkpoint_path is None:
                result = {
                    "status": "skipped",
                    "reason": "checkpoint_missing",
                    "checkpoint_dir": str(checkpoint_dir),
                }
                stage_state["eval"] = result
                return result
            hidden_e, hidden_g = _infer_hidden_factors(Path(train_info.get("checkpoint_source", checkpoint_path)))

            split_json = Path(resolved.data.split_file).expanduser() if resolved.data.split_file else None
            try:
                eval_cfg = EvalRunConfig(
                    data_dir=counts_path,
                    checkpoint_dir=checkpoint_dir,
                    epoch=checkpoint_epoch,
                    single_checkpoint=checkpoint_path,
                    split_json=split_json,
                    output_dir=eval_dir,
                    summary_path=eval_dir / "evaluation_summary.txt",
                    ignore_g=True,
                    weighted_stats=True,
                    unweighted_stats=True,
                    top_n=50,
                    overlap_max_n=100,
                    num_samples=200,
                    burn_in=20,
                    seed=resolved.runtime.seed or 1234,
                    compute_ais=False,
                    ais_chains=10,
                    ais_intermediates=50,
                    ais_gibbs_steps=1,
                    ais_alpha=4.0,
                    save_config_copy=False,
                    fac_hidden_unit_e=hidden_e or 2,
                    fac_hidden_unit_g=hidden_g or 2,
                )
                output_dir = _run_single_beta_eval(eval_cfg)
                result = {
                    "status": "completed",
                    "output_dir": str(output_dir),
                    "checkpoint": str(checkpoint_path),
                }
            except Exception as exc:  # pragma: no cover - defensive path
                result = {
                    "status": "failed",
                    "reason": "evaluation_error",
                    "message": str(exc),
                    "checkpoint": str(checkpoint_path),
                }
            stage_state["eval"] = result
            return result

        def _sampling_stage(**_: Any) -> Dict[str, Any]:
            sample_dir = path_bundle["sample_dir"]
            if _should_inherit(sample_dir):
                result = {"status": "inherited", "output_dir": str(sample_dir)}
                stage_state["sample"] = result
                return result
            sample_dir.mkdir(parents=True, exist_ok=True)
            train_info = stage_state.get("train", {})
            checkpoint_dir = Path(train_info.get("checkpoint_dir", path_bundle["checkpoint_dir"]))
            checkpoint_epoch = int(train_info.get("epochs_completed", 0) or 0)
            checkpoint_path_str = train_info.get("checkpoint_path")
            checkpoint_path = Path(checkpoint_path_str) if checkpoint_path_str else _resolve_checkpoint_path(checkpoint_dir, checkpoint_epoch)
            if checkpoint_path is None:
                result = {
                    "status": "skipped",
                    "reason": "checkpoint_missing",
                    "checkpoint_dir": str(checkpoint_dir),
                }
                stage_state["sample"] = result
                return result

            sample_cfg = SampleRunConfig(
                data_dir=counts_path,
                checkpoint_dir=checkpoint_dir,
                epoch=checkpoint_epoch,
                beta_index=-1,
                num_samples=5000,
                top_x=200,
                top_y=10,
                burn_in=50,
                csv_encoding="utf-8-sig",
                output_dir=sample_dir,
                save_config_copy=False,
                sampler_mode="gibbs",
                annealing_temperatures=None,
                annealing_steps_per_temp=10,
                annealing_burn_in=None,
                ignore_g=True,
            )
            try:
                output_dir = _run_single_beta_sampling(sample_cfg)
                result = {
                    "status": "completed",
                    "output_dir": str(output_dir),
                }
            except Exception as exc:  # pragma: no cover - defensive path
                result = {
                    "status": "failed",
                    "reason": "sampling_error",
                    "message": str(exc),
                }
            stage_state["sample"] = result
            return result

        def _qubo_stage(**_: Any) -> Dict[str, Any]:
            qubo_dir = path_bundle["qubo_dir"]
            if _should_inherit(qubo_dir):
                result = {"status": "inherited", "output_dir": str(qubo_dir)}
                stage_state["qubo"] = result
                return result
            qubo_dir.mkdir(parents=True, exist_ok=True)
            train_info = stage_state.get("train", {})
            checkpoint_dir = Path(train_info.get("checkpoint_dir", path_bundle["checkpoint_dir"]))
            checkpoint_epoch = int(train_info.get("epochs_completed", 0) or 0)
            checkpoint_path_str = train_info.get("checkpoint_path")
            checkpoint_path = Path(checkpoint_path_str) if checkpoint_path_str else _resolve_checkpoint_path(checkpoint_dir, checkpoint_epoch)
            if checkpoint_path is None:
                result = {
                    "status": "skipped",
                    "reason": "checkpoint_missing",
                    "checkpoint_dir": str(checkpoint_dir),
                }
                stage_state["qubo"] = result
                return result

            qubo_cfg = QuboRunConfig(
                data_dir=counts_path,
                checkpoint_dir=checkpoint_dir,
                epoch=checkpoint_epoch,
                output_dir=qubo_dir,
            )
            qubo_cfg.top_k = 200
            qubo_cfg.near_k = 10
            qubo_cfg.seed = resolved.runtime.seed or 1234
            qubo_cfg.solver = SolverConfig(
                mode="simulated",
                token=None,
                simulation_samples=500,
                simulation_device="cpu",
                fixstars_num_gpus=None,
                fixstars_num_outputs=None,
                fujitsu_time_limit_sec=None,
                fujitsu_one_way_one_hot=None,
            )
            try:
                output_dir = _run_single_beta_qubo(qubo_cfg)
                result = {
                    "status": "completed",
                    "output_dir": str(output_dir),
                }
            except Exception as exc:  # pragma: no cover - defensive path
                result = {
                    "status": "failed",
                    "reason": "qubo_error",
                    "message": str(exc),
                }
            stage_state["qubo"] = result
            return result

        ctx_payload: Dict[str, Any] = {
            "run_id": context.metadata.get("run_id"),
            "result_root": str(path_bundle["result_root"]),
        }

        single_beta_summary = adapter.run(
            train_callable=_train_stage,
            eval_callable=_eval_stage,
            sample_callable=_sampling_stage,
            qubo_callable=_qubo_stage,
            context=ctx_payload,
        )
        stage_state["summary"] = single_beta_summary
        context.metadata["single_beta_summary"] = stage_state

    return summary


__all__ = ["run_trainer_with_services"]
