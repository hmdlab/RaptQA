from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch

from selex_rbm.config import SingleBetaRuntimeConfig, TrainingConfig
from selex_rbm.training.services import (
    DatasetArtifacts,
    DatasetService,
    TrainingServicesContext,
    run_trainer_with_services,
)
from selex_rbm.training.services.context import TrainingRunContext
from selex_rbm.training.services.resource_guard import VRAMDecision, VRAMGuardConfig
from selex_rbm.training.services.sampler import SamplerArtifacts
from selex_rbm.training.services.pretrain import PretrainResult, PretrainService
from selex_rbm.training.sampling import SamplingResources


class _StubDataset:
    def __init__(self, num_seqs: int = 4) -> None:
        self.num_seqs = num_seqs
        self.identifier = "stub-dataset"

    def get_full_record(
        self, index: int
    ) -> tuple[int, int, float, int]:  # pragma: no cover - not used directly
        return 0, 0, 0.0, index

    def id_to_sequence(self, seq_id: int) -> str:  # pragma: no cover
        return f"SEQ{seq_id}"

    def get_rounds_sorted(self) -> List[int]:  # pragma: no cover
        return [0]


@dataclass
class _StubSamplerArtifacts:
    sampling_resources: SamplingResources
    use_gpu_sampling: bool
    train_loader: Optional[Any]
    test_loader: Optional[Any]
    train_eval_loader: Any
    test_eval_loader: Any
    train_weights: torch.Tensor
    test_weights: torch.Tensor
    gpu_sampling: Optional[Any]
    all_onehot: Optional[torch.Tensor]
    all_bidx: Optional[torch.Tensor]
    train_idx_tensor: Optional[torch.Tensor]
    test_idx_tensor: Optional[torch.Tensor]
    subset_recycling: bool


def _make_sampler_artifacts() -> SamplerArtifacts:
    sampling = SamplingResources(
        train_subset=None,
        test_subset=None,
        train_weights=torch.ones(1),
        test_weights=torch.ones(1),
    )
    return SamplerArtifacts(
        sampling_resources=sampling,
        use_gpu_sampling=False,
        train_loader=None,
        test_loader=None,
        train_eval_loader=object(),
        test_eval_loader=object(),
        train_weights=torch.ones(1),
        test_weights=torch.ones(1),
        gpu_sampling=None,
        all_onehot=None,
        all_bidx=None,
        train_idx_tensor=None,
        test_idx_tensor=None,
        subset_recycling=False,
    )


def test_run_trainer_with_services_invokes_main_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import selex_rbm.training.services.orchestrator as orchestrator

    result_root = tmp_path / "Result_round1"
    checkpoint_dir = result_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    fake_checkpoint = checkpoint_dir / "single_beta_epoch_0.pth"
    fake_checkpoint.write_text("stub")

    def _stub_eval(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "eval")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics_summary.csv").write_text("metric,value\n")
        return out_dir

    def _stub_sampling(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "samples")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "samples.csv").write_text("seq,count\n")
        return out_dir

    def _stub_qubo(cfg):
        out_dir = cfg.output_dir or (result_root / "single_beta" / "qubo")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "qubo_results.json").write_text("{}\n")
        return out_dir

    monkeypatch.setattr(orchestrator, "_run_single_beta_eval", _stub_eval)
    monkeypatch.setattr(orchestrator, "_run_single_beta_sampling", _stub_sampling)
    monkeypatch.setattr(orchestrator, "_run_single_beta_qubo", _stub_qubo)

    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.use_trainer_services = True
    cfg.main.epochs = 2
    counts_dir = tmp_path / "counts"
    counts_dir.mkdir()
    cfg.runtime.single_beta = SingleBetaRuntimeConfig(
        round_id="round1",
        input_counts_path=str(counts_dir),
        output_suffix="round1",
        inherit_eval=True,
    )

    dataset = _StubDataset()
    dataset_artifacts = DatasetArtifacts(
        dataset=dataset,
        train_indices=[0, 1],
        test_indices=[2, 3],
        train_sequences={"A", "B"},
        test_sequences={"C"},
        D=8,
        Q=4,
        num_betas=2,
        round_list=[0, 1],
        split_metadata=None,
        split_report=None,
    )
    sampler_artifacts = _make_sampler_artifacts()

    class FakeDatasetService(DatasetService):
        last_context: Optional[TrainingServicesContext] = None

        def __init__(self, config: TrainingConfig) -> None:
            super().__init__(config)
            self.called_with: Optional[TrainingServicesContext] = None

        def build(self, context: TrainingServicesContext) -> DatasetArtifacts:
            self.called_with = context
            FakeDatasetService.last_context = context
            return dataset_artifacts

    class FakeSamplerService:
        def __init__(self, config: TrainingConfig) -> None:
            self.config = config
            self.calls: List[Any] = []

        def prepare(
            self, context: TrainingServicesContext, artifacts: DatasetArtifacts
        ) -> SamplerArtifacts:
            self.calls.append((context, artifacts))
            return sampler_artifacts

    class FakePretrainService(PretrainService):
        def __init__(self, config: TrainingConfig) -> None:
            super().__init__(config)
            self.invocations: List[TrainingServicesContext] = []

        def maybe_run(
            self,
            context: TrainingServicesContext,
            dataset_artifacts: DatasetArtifacts,
        ) -> PretrainResult:
            self.invocations.append(context)
            context.metadata.setdefault("pretrain_stub", True)
            return PretrainResult(executed=True, epochs=1, metadata={"stub": True})

    class FakeDiagnosticsService:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.events: List[str] = []

        def start_run(
            self,
            run_context: TrainingRunContext,
            dataset_artifacts: DatasetArtifacts,
            sampler_artifacts: SamplerArtifacts,
        ) -> None:
            self.events.append("start")

        def record_vram_decision(
            self, decision: VRAMDecision, *, metadata: Optional[Dict[str, Any]] = None
        ) -> None:
            self.events.append("vram")

        def finish_run(self, summary: Dict[str, Any]) -> None:
            self.events.append("finish")

    class FakeGuard:
        def __init__(self, config: VRAMGuardConfig, device: torch.device) -> None:
            self.config = config
            self.device = device
            self.calls: List[int] = []

        def evaluate(
            self,
            *,
            requested_mib: int,
            chunk_candidates: Optional[List[int]] = None,
            metadata: Optional[Dict[str, Any]] = None,
        ) -> VRAMDecision:
            self.calls.append(requested_mib)
            return VRAMDecision(
                status="ok",
                chunk_size=None,
                reason="enough",
                telemetry={"free_mib": 4096, "required_mib": requested_mib},
            )

    class FakeChunkBuilder:
        def __init__(
            self, dataset_obj: _StubDataset, round_list: List[int], device: torch.device
        ) -> None:
            self.dataset = dataset_obj
            self.rounds = round_list
            self.device = device
            self.calls: List[Any] = []

        def build(self, indices: List[int], decision: VRAMDecision) -> Dict[str, Any]:
            self.calls.append((indices, decision.status))
            return {
                "indices": indices,
                "decision": decision.status,
                "metadata": {"stage": "counts", "status": decision.status},
            }

    main_loop_calls: Dict[str, Any] = {}

    class FakeMainLoopService:
        def __init__(
            self,
            config: TrainingConfig,
            diagnostics: FakeDiagnosticsService,
            vram_guard: FakeGuard,
            chunk_builder: FakeChunkBuilder,
        ) -> None:
            self.config = config
            self.diagnostics = diagnostics
            self.vram_guard = vram_guard
            self.chunk_builder = chunk_builder

        def run(
            self,
            run_context: TrainingRunContext,
            dataset_artifacts_arg: DatasetArtifacts,
            sampler_artifacts_arg: SamplerArtifacts,
            services_context_arg: TrainingServicesContext,
        ) -> Dict[str, Any]:
            main_loop_calls["context"] = run_context
            main_loop_calls["dataset"] = dataset_artifacts_arg
            main_loop_calls["sampler"] = sampler_artifacts_arg
            main_loop_calls["services_context"] = services_context_arg
            return {"epochs_completed": 0}

    run_trainer_with_services(
        cfg,
        output_dir=tmp_path,
        dataset_service_cls=FakeDatasetService,
        sampler_service_cls=FakeSamplerService,
        pretrain_service_cls=FakePretrainService,
        diagnostics_cls=FakeDiagnosticsService,
        main_loop_cls=FakeMainLoopService,
        vram_guard_cls=lambda config, device: FakeGuard(config, device),
        chunk_builder_factory=lambda dataset_obj, round_list, device: FakeChunkBuilder(
            dataset_obj, round_list, device
        ),
    )

    assert isinstance(main_loop_calls.get("context"), TrainingRunContext)
    assert main_loop_calls["dataset"] is dataset_artifacts
    assert main_loop_calls["sampler"] is sampler_artifacts
    assert isinstance(main_loop_calls.get("services_context"), TrainingServicesContext)
    summary_dir = result_root / "single_beta"
    assert summary_dir.exists()
    assert (summary_dir / "single_beta_summary.json").exists()
    dataset_service_called_context = FakeDatasetService.last_context
    assert dataset_service_called_context is not None
    services_meta = dataset_service_called_context.metadata.get("services")
    assert services_meta is not None
    assert services_meta["pretrain"] == "FakePretrainService"
    pretrain_meta = dataset_service_called_context.metadata.get("pretrain_result")
    assert pretrain_meta is not None
    assert pretrain_meta["executed"] is True
    sb_meta = dataset_service_called_context.metadata.get("single_beta_summary")
    assert sb_meta is not None
    assert sb_meta["train"]["status"] == "completed"
    assert sb_meta["eval"]["status"] == "completed"
    assert sb_meta["sample"]["status"] == "completed"
    assert sb_meta["qubo"]["status"] == "completed"
    assert "checkpoint_path" in sb_meta["train"]
