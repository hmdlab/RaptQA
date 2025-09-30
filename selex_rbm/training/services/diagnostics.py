"""Diagnostics utilities for the service-based training pipeline."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from selex_rbm.training.services.context import TrainingRunContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.training.services.resource_guard import (
    VRAMDecision,
    append_vram_decision_record,
)
from selex_rbm.training.services.sampler import SamplerArtifacts


class DiagnosticsService:
    """Collect telemetry and artefact metadata during trainer service runs."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        *,
        vram_logger=append_vram_decision_record,
    ) -> None:
        self.output_dir = Path(output_dir) if output_dir else None
        self._vram_logger = vram_logger
        self.run_metadata: Dict[str, Any] = {}
        self.epoch_history: list[Dict[str, Any]] = []
        self.vram_history: list[VRAMDecision] = []
        self.temperature_history: list[Dict[str, Any]] = []
        self.last_summary: Optional[Dict[str, Any]] = None

    def start_run(
        self,
        run_context: TrainingRunContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
    ) -> None:
        sampler_meta = {
            "use_gpu_sampling": bool(getattr(sampler_artifacts, "use_gpu_sampling", False)),
            "subset_recycling": bool(getattr(sampler_artifacts, "subset_recycling", False)),
            "fallback_reason": getattr(
                getattr(sampler_artifacts, "sampling_resources", None),
                "fallback_reason",
                None,
            ),
        }

        self.run_metadata = {
            "context": run_context.snapshot(),
            "train_size": len(dataset_artifacts.train_indices),
            "test_size": len(dataset_artifacts.test_indices),
            "num_rounds": len(dataset_artifacts.round_list),
            "sampler": sampler_meta,
        }
        self.epoch_history.clear()
        self.vram_history.clear()
        self.temperature_history.clear()
        self.last_summary = None

        if self.output_dir:
            telemetry_dir = self.output_dir / "telemetry"
            telemetry_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("epoch_history.jsonl", "temperature_history.jsonl", "vram_decisions.jsonl"):
                target = telemetry_dir / filename
                if target.exists():
                    target.unlink()
            metadata_path = telemetry_dir / "run_metadata.json"
            with metadata_path.open("w", encoding="utf-8") as fp:
                json.dump(self.run_metadata, fp, ensure_ascii=False, indent=2)

    def record_vram_decision(
        self,
        decision: VRAMDecision,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.vram_history.append(decision)
        if self.output_dir:
            self._vram_logger(self.output_dir, decision)
        if metadata:
            decision.telemetry.update({f"diag_{k}": v for k, v in metadata.items()})

    def log_epoch(self, epoch_index: int, metrics: Dict[str, Any]) -> None:
        payload = {"epoch": int(epoch_index), "metrics": dict(metrics)}
        self.epoch_history.append(payload)
        if self.output_dir:
            telemetry_dir = self.output_dir / "telemetry"
            telemetry_dir.mkdir(parents=True, exist_ok=True)
            path = telemetry_dir / "epoch_history.jsonl"
            with path.open("a", encoding="utf-8") as fp:
                json.dump(payload, fp, ensure_ascii=False)
                fp.write("\n")

    def finish_run(self, summary: Dict[str, Any]) -> None:
        summary_payload = dict(summary)
        if self.vram_history:
            status_counter = Counter(dec.status for dec in self.vram_history)
            last_decision = self.vram_history[-1]
            summary_payload.setdefault("vram", {})
            summary_payload["vram"].update(
                {
                    "total": len(self.vram_history),
                    "status_counts": dict(status_counter),
                    "last": {
                        "status": last_decision.status,
                        "chunk_size": last_decision.chunk_size,
                        "reason": last_decision.reason,
                    },
                }
            )
        summary_payload.setdefault("sampler", self.run_metadata.get("sampler"))
        self.last_summary = summary_payload
        if self.output_dir:
            telemetry_dir = self.output_dir / "telemetry"
            telemetry_dir.mkdir(parents=True, exist_ok=True)
            path = telemetry_dir / "summary.json"
            with path.open("w", encoding="utf-8") as fp:
                json.dump(self.last_summary, fp, ensure_ascii=False, indent=2)

    def iter_epoch_metrics(self) -> Iterable[Dict[str, Any]]:
        return iter(self.epoch_history)

    def log_temperature(self, *, step: int, temperature: float) -> None:
        payload = {"step": int(step), "temperature": float(temperature)}
        self.temperature_history.append(payload)
        if not self.output_dir:
            return
        telemetry_dir = self.output_dir / "telemetry"
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        path = telemetry_dir / "temperature_history.jsonl"
        with path.open("a", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False)
            fp.write("\n")


__all__ = ["DiagnosticsService"]
