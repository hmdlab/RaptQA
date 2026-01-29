from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import SplitMetadata
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.services import DatasetArtifacts
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.resource_guard import VRAMDecision, VRAMGuardConfig
from selex_rbm.training.services.sampler import SamplerArtifacts
from selex_rbm.training.sampling import SamplingResources


class _StubDataset:
    def __init__(self) -> None:
        self.identifier = "stub"
        self.num_seqs = 4

    def get_full_record(
        self, index: int
    ) -> tuple[int, int, float, int]:  # pragma: no cover - helper for builder
        return 0, index % 2, float(index + 1), index

    def id_to_sequence(self, seq_id: int) -> str:
        return f"SEQ{seq_id}"


def _make_dataset_artifacts() -> DatasetArtifacts:
    dataset = _StubDataset()
    return DatasetArtifacts(
        dataset=dataset,
        train_indices=[0, 1, 2],
        test_indices=[3],
        train_sequences={"SEQ0", "SEQ1"},
        test_sequences={"SEQ3"},
        D=4,
        Q=4,
        num_betas=2,
        round_list=[0, 1],
        split_metadata=None,
        split_report=None,
    )


def _make_sampler_artifacts() -> SamplerArtifacts:
    sampling = SamplingResources(
        train_subset=None,
        test_subset=None,
        train_weights=torch.ones(3),
        test_weights=torch.ones(1),
    )
    return SamplerArtifacts(
        sampling_resources=sampling,
        use_gpu_sampling=False,
        train_loader=None,
        test_loader=None,
        train_eval_loader=object(),
        test_eval_loader=object(),
        train_weights=torch.ones(3),
        test_weights=torch.ones(1),
        gpu_sampling=None,
        all_onehot=None,
        all_bidx=None,
        train_idx_tensor=None,
        test_idx_tensor=None,
        subset_recycling=False,
    )


class _StubGuard:
    def __init__(self) -> None:
        self.calls: List[int] = []
        self.config = VRAMGuardConfig(
            threshold_mib=1024,
            soft_margin_mib=256,
            retry=1,
            fallback="cpu",
            chunk_candidates=(512, 256),
        )

    def evaluate(
        self,
        *,
        requested_mib: int,
        chunk_candidates: Optional[List[int]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> VRAMDecision:
        self.calls.append(requested_mib)
        chunk = chunk_candidates[0] if chunk_candidates else None
        return VRAMDecision(
            status="chunked" if chunk else "ok",
            chunk_size=chunk,
            reason="stub-eval",
            telemetry={"free_mib": 512, "required_mib": requested_mib},
        )


class _StubChunkBuilder:
    def __init__(self) -> None:
        self.calls: List[Any] = []

    def build(self, indices: List[int], decision: VRAMDecision) -> Dict[str, Any]:
        self.calls.append((tuple(indices), decision.status))
        return {
            "metadata": {"stage": "counts", "status": decision.status},
            "decision": decision.status,
        }


def _write_stub_metrics(result_dir: Path, epochs: int) -> None:
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = result_dir / "metrics.jsonl"
    lines = []
    for epoch in range(epochs):
        for split, loss in (("train", -(epoch + 1) * 0.1), ("test", -(epoch + 1) * 0.2)):
            lines.append(
                {
                    "phase": "main",
                    "epoch": epoch,
                    "split": split,
                    "metrics": {
                        "loss": loss,
                        "recon": float(epoch),
                        "pseudo_likelihood": float(epoch) * 0.5,
                    },
                }
            )
    with metrics_path.open("w", encoding="utf-8") as fp:
        for record in lines:
            json.dump(record, fp)
            fp.write("\n")


def test_main_loop_service_records_epochs(tmp_path: Path, monkeypatch) -> None:
    cfg = TrainingConfig()
    cfg.main.epochs = 3
    cfg.main.batch_size = 2
    cfg.data.data_dir = str(tmp_path / "data")

    dataset_artifacts = _make_dataset_artifacts()
    sampler_artifacts = _make_sampler_artifacts()

    guard = _StubGuard()
    builder = _StubChunkBuilder()
    diagnostics = DiagnosticsService(output_dir=tmp_path)

    calls: List[Tuple[str, Path]] = []

    def _runner(
        config: TrainingConfig,
        services_context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
        run_io,
        diagnostics_service,
    ) -> Dict[str, Any]:
        _ = services_context, dataset_artifacts, sampler_artifacts, diagnostics_service
        calls.append((config.data.data_dir, Path(run_io.output_dir)))
        _write_stub_metrics(Path(run_io.output_dir), config.main.epochs)
        epoch_metrics = [
            {
                "epoch_index": idx,
                "loss_estimate": -(idx + 1) * 0.1,
                "train_loss": -(idx + 1) * 0.1,
                "test_loss": -(idx + 1) * 0.2,
            }
            for idx in range(config.main.epochs)
        ]
        for payload in epoch_metrics:
            diagnostics_service.log_epoch(payload["epoch_index"], payload)
        summary_payload = {
            "epochs_requested": config.main.epochs,
            "epochs_completed": config.main.epochs,
            "epoch_metrics": epoch_metrics,
            "final_epoch_metrics": epoch_metrics[-1],
            "result_dir": str(run_io.output_dir),
        }
        diagnostics_service.finish_run(summary_payload)
        return summary_payload

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.execute_training_run",
        _runner,
    )

    split = SplitLoadResult(
        train_indices=list(dataset_artifacts.train_indices),
        test_indices=list(dataset_artifacts.test_indices),
        metadata=SplitMetadata(
            seed=123,
            created_at="2025-09-01T00:00:00Z",
            dataset_dir="/tmp",
            dataset_files=["train.csv"],
            num_train=len(dataset_artifacts.train_indices),
            num_test=len(dataset_artifacts.test_indices),
            split_fraction=0.2,
            version=1,
        ),
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )

    context = TrainingRunContext(
        device=torch.device("cpu"),
        dataset_ref=dataset_artifacts.dataset,
        split=split,
        vram_guard=guard,
        temperature_schedule=None,
    )

    service = MainLoopService(
        config=cfg,
        diagnostics=diagnostics,
        vram_guard=guard,
        chunk_builder=builder,
    )

    services_context = TrainingServicesContext(config=cfg, device=context.device)

    summary = service.run(context, dataset_artifacts, sampler_artifacts, services_context)

    assert summary["epochs_completed"] == 3
    assert guard.calls  # Guard should have been invoked
    assert builder.calls  # Chunk builder should have been used
    assert diagnostics.epoch_history  # Diagnostics should have logged epochs
    assert diagnostics.vram_history  # VRAM decisions recorded
    assert calls  # trainer runner invoked
    final_metrics = summary["final_epoch_metrics"]
    assert final_metrics["loss_estimate"] == -0.30000000000000004


def test_main_loop_service_uses_diagnostics_fallback(tmp_path: Path, monkeypatch) -> None:
    cfg = TrainingConfig()
    cfg.main.epochs = 2
    cfg.main.batch_size = 2
    cfg.data.data_dir = str(tmp_path / "data")

    dataset_artifacts = _make_dataset_artifacts()
    sampler_artifacts = _make_sampler_artifacts()

    guard = _StubGuard()
    builder = _StubChunkBuilder()
    diagnostics = DiagnosticsService(output_dir=tmp_path)

    captured_run_dirs: List[Path] = []

    def _runner(
        config: TrainingConfig,
        services_context: TrainingServicesContext,
        dataset_artifacts: DatasetArtifacts,
        sampler_artifacts: SamplerArtifacts,
        run_io,
        diagnostics_service,
    ) -> Dict[str, Any]:
        _ = config, services_context, dataset_artifacts, sampler_artifacts
        captured_run_dirs.append(Path(run_io.output_dir))

        for epoch in range(cfg.main.epochs):
            diagnostics_service.log_epoch(
                epoch,
                {
                    "loss_estimate": -(epoch + 1) * 0.5,
                    "train_loss": -(epoch + 1) * 0.5,
                    "test_loss": -(epoch + 1) * 0.6,
                },
            )

        diagnostics_service.finish_run({"epochs_requested": cfg.main.epochs})
        # Intentionally omit epoch metrics so MainLoopService must fall back to diagnostics.
        return {"epochs_requested": cfg.main.epochs}

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.execute_training_run",
        _runner,
    )

    split = SplitLoadResult(
        train_indices=list(dataset_artifacts.train_indices),
        test_indices=list(dataset_artifacts.test_indices),
        metadata=SplitMetadata(
            seed=123,
            created_at="2025-09-01T00:00:00Z",
            dataset_dir="/tmp",
            dataset_files=["train.csv"],
            num_train=len(dataset_artifacts.train_indices),
            num_test=len(dataset_artifacts.test_indices),
            split_fraction=0.2,
            version=1,
        ),
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )

    context = TrainingRunContext(
        device=torch.device("cpu"),
        dataset_ref=dataset_artifacts.dataset,
        split=split,
        vram_guard=guard,
        temperature_schedule=None,
    )

    service = MainLoopService(
        config=cfg,
        diagnostics=diagnostics,
        vram_guard=guard,
        chunk_builder=builder,
    )

    services_context = TrainingServicesContext(config=cfg, device=context.device)

    summary = service.run(context, dataset_artifacts, sampler_artifacts, services_context)

    epoch_history = list(diagnostics.iter_epoch_metrics())
    assert summary["epoch_metrics"] == epoch_history
    assert summary["final_epoch_metrics"] == epoch_history[-1]
    assert summary["epochs_completed"] == len(epoch_history)
    assert summary["epochs_requested"] == cfg.main.epochs
    assert guard.calls
    assert builder.calls
    assert captured_run_dirs
    assert summary["result_dir"] == str(captured_run_dirs[-1])
