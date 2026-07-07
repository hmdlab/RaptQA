from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.services import run_trainer_with_services

from tests.fixtures.struct_feature_stubs import (
    MockDataset,
    StubPipeline,
    canonical_enabled,
    expected_visible_dim,
)


@pytest.fixture
def _stub_split() -> SplitLoadResult:
    return SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )


@pytest.fixture(autouse=True)
def _reset_stub_pipeline():
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


def _prepare_config(tmp_path: Path, enabled: list[str]) -> TrainingConfig:
    cfg = TrainingConfig()
    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False
    cfg.runtime.struct_features.enabled = list(enabled)
    cfg.runtime.struct_features.strict_mode = False
    cfg.runtime.struct_features.cache_root = None
    cfg.data.data_dir = str(tmp_path / "counts")
    cfg.data.split_file = str(tmp_path / "split.json")
    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0
    cfg.main.epochs = 1
    cfg.main.batch_size = 2
    cfg.main.use_gpu_sampling = False
    return cfg


def _run_service_pipeline(
    cfg: TrainingConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split: SplitLoadResult,
):
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.DatasetService._load_dataset",
        lambda self, data_dir: MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *args, **kwargs: split,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.sampler.SamplerService.prepare",
        lambda self, context, artifacts: SimpleNamespace(use_gpu_sampling=False),
    )

    def _run_main_loop(self, run_context, dataset_artifacts, sampler_artifacts):
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)
        summary = {
            "epochs_requested": int(self.config.main.epochs),
            "epochs_completed": 0,
        }
        if dataset_artifacts.struct_feature_summary:
            summary["struct_features"] = dict(dataset_artifacts.struct_feature_summary)
        self.diagnostics.finish_run(summary)
        return summary

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.MainLoopService.run",
        _run_main_loop,
    )

    result_dir = tmp_path / "Result_struct_smoke"
    summary = run_trainer_with_services(cfg, output_dir=result_dir)
    return summary, result_dir


@pytest.mark.parametrize(
    "enabled", [[], ["sequence", "per-base", "msa"]], ids=["struct_off", "struct_on"]
)
def test_struct_feature_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    enabled: list[str],
    _stub_split: SplitLoadResult,
) -> None:
    cfg = _prepare_config(tmp_path, enabled)

    summary, result_dir = _run_service_pipeline(cfg, monkeypatch, tmp_path, _stub_split)

    summary_path = result_dir / "reports" / "summary.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    if enabled:
        assert "struct_features" in summary
        assert summary["struct_features"]["visible_dim"] == expected_visible_dim(enabled)
        canonical = [
            block
            for block in ["sequence", "per_base", "msa"]
            if block in canonical_enabled(enabled)
        ]
        assert summary["struct_features"]["enabled_blocks"] == canonical
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim(enabled)
    else:
        assert "struct_features" not in summary
        assert "struct_features" not in payload
