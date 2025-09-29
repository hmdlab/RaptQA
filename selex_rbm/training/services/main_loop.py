"""Main loop orchestration for the modular trainer services."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from selex_rbm.config import TrainingConfig
from selex_rbm.training.run_io import TrainingRunIO, create_training_run_io
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    VRAMResourceGuard,
)
from selex_rbm.training.services.sampler import SamplerArtifacts

TrainerRunner = Callable[[
    TrainingConfig,
    TrainingServicesContext,
    DatasetArtifacts,
    SamplerArtifacts,
    TrainingRunIO,
    DiagnosticsService,
], None]
MetricsLoader = Callable[[Path], Dict[int, Dict[str, Dict[str, float]]]]


def _ensure_metadata(bundle: Any) -> Dict[str, Any]:
    if hasattr(bundle, "metadata"):
        return dict(getattr(bundle, "metadata"))
    if isinstance(bundle, dict):
        return dict(bundle.get("metadata", {}))
    return {}


class MainLoopService:
    """Coordinate the modular trainer main loop while preserving legacy outputs."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        diagnostics: DiagnosticsService,
        vram_guard: VRAMResourceGuard,
        chunk_builder: ChunkedCountsBuilder,
        max_epochs: Optional[int] = None,
        trainer_runner: Optional[TrainerRunner] = None,
        metrics_loader: Optional[MetricsLoader] = None,
    ) -> None:
        self.config = config
        self.diagnostics = diagnostics
        self.vram_guard = vram_guard
        self.chunk_builder = chunk_builder
        self.max_epochs = max_epochs if max_epochs is not None else 10
        self._trainer_runner = trainer_runner or self._default_trainer_runner
        self._metrics_loader = metrics_loader or self._load_legacy_metrics

    def _estimate_requested_mib(self, dataset_artifacts: DatasetArtifacts) -> int:
        """Estimate VRAM requested for the counts tensor construction."""

        dataset = dataset_artifacts.dataset
        num_rounds = max(len(dataset_artifacts.round_list), 1)
        num_sequences = getattr(
            dataset,
            "num_seqs",
            len(dataset_artifacts.train_sequences) + len(dataset_artifacts.test_sequences),
        )
        bytes_per_value = 4  # float32 counts tensor
        counts_bytes = num_rounds * num_sequences * bytes_per_value
        index_bytes = max(len(dataset_artifacts.train_indices), 1) * bytes_per_value
        total_bytes = counts_bytes + index_bytes
        margin_bytes = max(int(total_bytes * 0.1), 32 * 1024 * 1024)
        requested_mib = math.ceil((total_bytes + margin_bytes) / (1024 * 1024))
        return max(requested_mib, 128)

    def run(
        self,
        run_context: TrainingRunContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
        services_context: TrainingServicesContext,
    ) -> Dict[str, Any]:
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)

        if (
            dataset_artifacts.counts_bundle is not None
            and dataset_artifacts.counts_decision is not None
        ):
            decision = dataset_artifacts.counts_decision
            counts_bundle = dataset_artifacts.counts_bundle
            metadata = _ensure_metadata(counts_bundle)
        else:
            requested_mib = self._estimate_requested_mib(dataset_artifacts)
            if self.vram_guard.config.chunk_candidates:
                chunk_candidates = list(self.vram_guard.config.chunk_candidates)
            else:
                chunk_candidates = [max(1, len(dataset_artifacts.train_indices) // 2)]
            decision = self.vram_guard.evaluate(
                requested_mib=requested_mib,
                chunk_candidates=chunk_candidates,
                metadata={"stage": "main_loop_counts"},
            )
            counts_bundle = self.chunk_builder.build(dataset_artifacts.train_indices, decision)
            metadata = _ensure_metadata(counts_bundle)

        self.diagnostics.record_vram_decision(decision, metadata=metadata)

        epochs_requested = int(self.config.main.epochs)

        result_dir = self._resolve_result_directory(self.config)
        run_io = create_training_run_io(self.config, result_dir)
        self._trainer_runner(
            self.config,
            services_context,
            dataset_artifacts,
            sampler_artifacts,
            run_io,
            self.diagnostics,
        )

        epoch_buckets = self._metrics_loader(run_io.output_dir)
        epoch_history = self._build_epoch_history(epoch_buckets)
        for payload in epoch_history:
            self.diagnostics.log_epoch(payload["epoch_index"], payload)

        final_epoch = epoch_history[-1]["epoch_index"] if epoch_history else None
        final_train = epoch_buckets.get(final_epoch, {}).get("train") if final_epoch is not None else None
        final_test = epoch_buckets.get(final_epoch, {}).get("test") if final_epoch is not None else None
        final_epoch_metrics = {
            "epoch_index": final_epoch,
            "loss_estimate": (final_train or {}).get("loss"),
            "train_loss": (final_train or {}).get("loss"),
            "train_recon": (final_train or {}).get("recon"),
            "train_pseudo_likelihood": (final_train or {}).get("pseudo_likelihood"),
            "test_loss": (final_test or {}).get("loss"),
            "test_recon": (final_test or {}).get("recon"),
            "test_pseudo_likelihood": (final_test or {}).get("pseudo_likelihood"),
        }

        summary = {
            "epochs_requested": epochs_requested,
            "epochs_completed": len(epoch_history),
            "vram_status": decision.status,
            "counts_metadata": metadata,
            "epoch_metrics": epoch_history,
            "final_epoch_metrics": final_epoch_metrics,
            "result_dir": str(run_io.output_dir),
        }
        self.diagnostics.finish_run(summary)
        return summary

    def _default_trainer_runner(
        self,
        config: TrainingConfig,
        services_context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
        run_io: TrainingRunIO,
        diagnostics: DiagnosticsService,
    ) -> None:
        cfg = copy.deepcopy(config)
        from selex_rbm.training.engine import Trainer  # local import to avoid circular deps

        trainer = Trainer(cfg)
        trainer.run_with_services(
            services_context=services_context,
            dataset_artifacts=dataset_artifacts,
            sampler_artifacts=sampler_artifacts,
            run_io=run_io,
            diagnostics=diagnostics,
        )

    def _resolve_result_directory(self, config: TrainingConfig) -> Path:
        data_dir = Path(config.data.data_dir)
        main_cfg = config.main
        pre_cfg = config.pretrain

        param_str = (
            f"lrMain{main_cfg.lr_main}_lrBeta{main_cfg.lr_beta}"
            f"_l1sq{main_cfg.l1_square_lambda}_betaReg{main_cfg.beta_reg_lambda}"
        )
        if pre_cfg.enable_E or pre_cfg.enable_G:
            param_str += (
                f"_lrE{pre_cfg.lr_E}_lrG{pre_cfg.lr_G}"
                f"_useE{pre_cfg.enable_E}_useG{pre_cfg.enable_G}_Npre{pre_cfg.top_k}"
                f"_epE{pre_cfg.epochs_E}_epG_{pre_cfg.epochs_G}_cdPre{pre_cfg.cd_k}"
            )

        param_str += (
            f"_epMain{main_cfg.epochs}_usePCD{main_cfg.use_pcd}"
            f"_hE{pre_cfg.hidden_factor_E}_hG{pre_cfg.hidden_factor_G}_batch{main_cfg.batch_size}"
        )
        param_str += (
            f"_pctStart{main_cfg.pct_start}_divFactor{main_cfg.div_factor}"
            f"_finalDiv{main_cfg.final_div_factor}_threePhase{main_cfg.three_phase}"
        )
        return data_dir / f"Result_{param_str}"

    def _load_legacy_metrics(self, result_dir: Path) -> Dict[int, Dict[str, Dict[str, float]]]:
        metrics_path = result_dir / "metrics.jsonl"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Legacy metrics not found: {metrics_path}")

        buckets: Dict[int, Dict[str, Dict[str, float]]] = {}
        with metrics_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("phase") != "main":
                    continue
                epoch = int(record.get("epoch", 0))
                split = str(record.get("split", "train"))
                metrics = record.get("metrics", {})
                split_metrics = {
                    key: float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
                bucket = buckets.setdefault(epoch, {})
                bucket[split] = split_metrics
        return buckets

    def _build_epoch_history(
        self, buckets: Dict[int, Dict[str, Dict[str, float]]]
    ) -> List[Dict[str, Any]]:
        history: List[Dict[str, Any]] = []
        for epoch in sorted(buckets.keys()):
            train_metrics = buckets[epoch].get("train", {})
            test_metrics = buckets[epoch].get("test")
            payload: Dict[str, Any] = {
                "epoch_index": epoch,
                "loss_estimate": train_metrics.get("loss"),
                "train_loss": train_metrics.get("loss"),
                "train_recon": train_metrics.get("recon"),
                "train_pseudo_likelihood": train_metrics.get("pseudo_likelihood"),
            }
            if test_metrics:
                payload.update(
                    {
                        "test_loss": test_metrics.get("loss"),
                        "test_recon": test_metrics.get("recon"),
                        "test_pseudo_likelihood": test_metrics.get("pseudo_likelihood"),
                    }
                )
            history.append(payload)
        return history


__all__ = ["MainLoopService"]
