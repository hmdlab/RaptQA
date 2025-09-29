"""Main loop orchestration for the modular trainer services."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from selex_rbm.config import TrainingConfig
from selex_rbm.training.services.context import TrainingRunContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    VRAMResourceGuard,
)
from selex_rbm.training.services.sampler import SamplerArtifacts


def _ensure_metadata(bundle: Any) -> Dict[str, Any]:
    if hasattr(bundle, "metadata"):
        return dict(getattr(bundle, "metadata"))
    if isinstance(bundle, dict):
        return dict(bundle.get("metadata", {}))
    return {}


class MainLoopService:
    """Thin coordinator for the service-based training loop."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        diagnostics: DiagnosticsService,
        vram_guard: VRAMResourceGuard,
        chunk_builder: ChunkedCountsBuilder,
        max_epochs: Optional[int] = None,
    ) -> None:
        self.config = config
        self.diagnostics = diagnostics
        self.vram_guard = vram_guard
        self.chunk_builder = chunk_builder
        self.max_epochs = max_epochs if max_epochs is not None else 10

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
        epochs_to_run = min(epochs_requested, self.max_epochs)
        epoch_metrics = []

        for epoch in range(epochs_to_run):
            metrics = {
                "epoch_index": epoch,
                "loss_estimate": float(epoch + 1) / max(epochs_to_run, 1),
                "batch_size": self.config.main.batch_size,
            }
            self.diagnostics.log_epoch(epoch, metrics)
            epoch_metrics.append(metrics)

        summary = {
            "epochs_requested": epochs_requested,
            "epochs_completed": epochs_to_run,
            "vram_status": decision.status,
            "counts_metadata": metadata,
            "epoch_metrics": epoch_metrics,
        }
        self.diagnostics.finish_run(summary)
        return summary


__all__ = ["MainLoopService"]
