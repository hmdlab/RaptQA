from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.training.run_io import TrainingRunIO, create_training_run_io
from selex_rbm.training.artifacts import ArtifactManager
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.sampling import SamplingResources
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.loops import (
    ensure_dataset_artifacts,
    ensure_sampler_artifacts,
    ensure_services_context,
    ensure_training_run_io,
    execute_training_run,
    run_pretrain_phases,
)
from selex_rbm.training.services.sampler import SamplerArtifacts


class _StubDataset:
    identifier = "stub"


def _make_dataset_artifacts() -> DatasetArtifacts:
    dataset = _StubDataset()
    return DatasetArtifacts(
        dataset=dataset,
        train_indices=[0],
        test_indices=[1],
        train_sequences={"SEQ0"},
        test_sequences={"SEQ1"},
        D=2,
        Q=2,
        num_betas=1,
        round_list=[0],
    )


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


def test_ensure_services_context_reuses_existing() -> None:
    cfg = TrainingConfig()
    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))

    result = ensure_services_context(cfg, torch.device("cpu"), existing=context)

    assert result is context


def test_ensure_services_context_creates_new() -> None:
    cfg = TrainingConfig()
    device = torch.device("cpu")

    result = ensure_services_context(cfg, device)

    assert isinstance(result, TrainingServicesContext)
    assert result.config is cfg
    assert result.device == device


def test_ensure_dataset_artifacts_reuses_existing() -> None:
    cfg = TrainingConfig()
    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    artifacts = _make_dataset_artifacts()

    result = ensure_dataset_artifacts(cfg, context, existing=artifacts)

    assert result is artifacts


def test_ensure_dataset_artifacts_invokes_service(monkeypatch) -> None:
    cfg = TrainingConfig()
    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    calls = {}

    class _RecordingDatasetService:
        def __init__(self, config):
            calls["config"] = config

        def build(self, ctx):
            calls["context"] = ctx
            return _make_dataset_artifacts()

    result = ensure_dataset_artifacts(
        cfg,
        context,
        dataset_service_cls=_RecordingDatasetService,
    )

    assert calls["config"] is cfg
    assert calls["context"] is context
    assert isinstance(result, DatasetArtifacts)


def test_ensure_sampler_artifacts_reuses_existing() -> None:
    cfg = TrainingConfig()
    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    dataset_artifacts = _make_dataset_artifacts()
    sampler_artifacts = _make_sampler_artifacts()

    result = ensure_sampler_artifacts(
        cfg,
        context,
        dataset_artifacts,
        existing=sampler_artifacts,
    )

    assert result is sampler_artifacts


def test_ensure_sampler_artifacts_invokes_service(monkeypatch) -> None:
    cfg = TrainingConfig()
    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    dataset_artifacts = _make_dataset_artifacts()
    calls = {}

    class _RecordingSamplerService:
        def __init__(self, config):
            calls["config"] = config

        def prepare(self, ctx, dataset):
            calls["context"] = ctx
            calls["dataset"] = dataset
            return _make_sampler_artifacts()

    result = ensure_sampler_artifacts(
        cfg,
        context,
        dataset_artifacts,
        sampler_service_cls=_RecordingSamplerService,
    )

    assert calls["config"] is cfg
    assert calls["context"] is context
    assert calls["dataset"] is dataset_artifacts
    assert isinstance(result, SamplerArtifacts)


def test_ensure_training_run_io_reuses_existing(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    existing = create_training_run_io(cfg, tmp_path)

    result = ensure_training_run_io(cfg, tmp_path, existing=existing)

    assert result is existing


def test_ensure_training_run_io_creates_new(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"
    output_dir = tmp_path / "Result"

    result = ensure_training_run_io(cfg, output_dir)

    assert isinstance(result, TrainingRunIO)
    assert result.output_dir == output_dir
    assert output_dir.exists()


def test_execute_training_run_delegates_to_trainer(tmp_path: Path, monkeypatch) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"

    services_context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    dataset_artifacts = _make_dataset_artifacts()
    sampler_artifacts = _make_sampler_artifacts()
    diagnostics = DiagnosticsService(output_dir=tmp_path)
    run_io = SimpleNamespace(output_dir=tmp_path / "result")

    captured = {}

    class _StubTrainer:
        def __init__(self, config: TrainingConfig) -> None:
            captured["config"] = config

        def run_with_services(
            self,
            *,
            services_context: TrainingServicesContext,
            dataset_artifacts: DatasetArtifacts,
            sampler_artifacts: SamplerArtifacts,
            run_io,
            diagnostics: DiagnosticsService,
        ) -> dict:
            captured["args"] = {
                "services_context": services_context,
                "dataset_artifacts": dataset_artifacts,
                "sampler_artifacts": sampler_artifacts,
                "run_io": run_io,
                "diagnostics": diagnostics,
            }
            return {
                "epochs_requested": 4,
                "epochs_completed": 3,
                "epoch_metrics": [{"epoch": 0, "loss_estimate": -0.1}],
                "final_epoch_metrics": {"epoch": 2, "loss_estimate": -0.3},
                "result_dir": str(run_io.output_dir),
            }

    monkeypatch.setattr(
        "selex_rbm.training.engine.Trainer",
        _StubTrainer,
    )

    summary = execute_training_run(
        cfg,
        services_context,
        dataset_artifacts,
        sampler_artifacts,
        run_io,
        diagnostics,
    )

    assert captured["config"] is cfg
    assert captured["args"]["services_context"] is services_context
    assert captured["args"]["dataset_artifacts"] is dataset_artifacts
    assert captured["args"]["sampler_artifacts"] is sampler_artifacts
    assert captured["args"]["run_io"] is run_io
    assert captured["args"]["diagnostics"] is diagnostics
    assert summary["epochs_requested"] == 4
    assert summary["epochs_completed"] == 3
    assert summary["final_epoch_metrics"]["epoch"] == 2
    assert summary["result_dir"] == str(run_io.output_dir)


def test_execute_training_run_returns_empty_dict_on_none(tmp_path: Path, monkeypatch) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"

    services_context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    dataset_artifacts = _make_dataset_artifacts()
    sampler_artifacts = _make_sampler_artifacts()
    diagnostics = DiagnosticsService(output_dir=tmp_path)
    run_io = SimpleNamespace(output_dir=tmp_path / "result")

    class _NullTrainer:
        def __init__(self, config: TrainingConfig) -> None:
            self.config = config

        def run_with_services(self, **_: object) -> None:
            return None

    monkeypatch.setattr(
        "selex_rbm.training.engine.Trainer",
        _NullTrainer,
    )

    summary = execute_training_run(
        cfg,
        services_context,
        dataset_artifacts,
        sampler_artifacts,
        run_io,
        diagnostics,
    )

    assert summary == {}


class _MinimalDataset:
    def __init__(self) -> None:
        self.num_seqs = 2
        self.id_to_seq = ["AAA", "CCC"]
        self.round_to_idx = {1: 0, 2: 1}
        self._records = [
            (0, 0, 1.0),
            (1, 1, 1.0),
        ]

    def __len__(self) -> int:
        return len(self._records)

    def get_full_record(self, index: int) -> tuple[torch.Tensor, int, float, int]:
        seq_id, beta_idx, rc = self._records[index]
        one_hot = torch.zeros(8)  # minimal placeholder
        return one_hot, beta_idx, rc, seq_id

    def to_gpu_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        onehot = torch.zeros(len(self._records), 8, device=device)
        bidx = torch.tensor([rec[1] for rec in self._records], device=device, dtype=torch.long)
        seq_id = torch.tensor([rec[0] for rec in self._records], device=device, dtype=torch.long)
        return onehot, bidx, seq_id


def test_run_pretrain_phases_skips_when_disabled(tmp_path: Path) -> None:
    cfg = TrainingConfig()
    cfg.runtime.device = "cpu"

    dataset = _MinimalDataset()
    artifact_mgr = ArtifactManager.from_path(tmp_path / "artifacts")
    experiment_logger = ExperimentLogger(tmp_path / "logs")
    device = torch.device("cpu")

    single_rbm_G, pretrainG_path, pretrain_model_E, pretrainE_path = run_pretrain_phases(
        device=device,
        dataset=dataset,
        D=2,
        Q=4,
        round_list=[1, 2],
        train_indices=[0],
        test_indices=[1],
        train_seqs=["AAA"],
        test_seqs=["CCC"],
        hidden_units_factor_G=0.5,
        hidden_units_factor_E=1.0,
        l1_square_lambda=0.0,
        l1_lambda=0.0,
        diversity_lambda=0.0,
        use_non_negative=True,
        pretrain_G=False,
        pretrain_E=False,
        should_train_preG=False,
        should_train_preE=False,
        epochs_pre_G=0,
        epochs_pre_E=0,
        lr_preG=0.001,
        lr_preE=0.001,
        cd_k_pre=1,
        samples_for_pretrain=0,
        light_interval_preG=1,
        heavy_interval_preG=10,
        light_interval_preE=1,
        heavy_interval_preE=10,
        load_pretrain_G_from=None,
        load_pretrain_E_from=None,
        artifact_mgr=artifact_mgr,
        experiment_logger=experiment_logger,
        data_counts_map_all=torch.zeros(2, dataset.num_seqs),
        train_data_counts_map=torch.zeros(2, dataset.num_seqs),
        test_data_counts_map=torch.zeros(2, dataset.num_seqs),
        ds_train=None,
        ds_test=None,
        idx_final=1,
        r_first=1,
        r_final=2,
        first_top_indices_train=[],
        loader_first_top_train_G=None,
        loader_first_top_test_G=None,
        loader_final_top_train_E=None,
        loader_final_top_test_E=None,
        pre_cfg=SimpleNamespace(pseudo_likelihood_chunk_size=0),
        num_betas=2,
        batch_size=4,
        enable_heavy_logging=False,
    )

    experiment_logger.close()

    assert single_rbm_G is None
    assert pretrain_model_E is None
    assert pretrainG_path is None
    assert pretrainE_path is None
