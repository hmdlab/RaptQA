from __future__ import annotations

import json
from pathlib import Path

import pytest

from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services
from selex_rbm.data.shared import SplitLoadResult, ValidationReport

from tests.fixtures.struct_feature_stubs import MockDataset, StubPipeline, expected_visible_dim


@pytest.fixture(autouse=True)
def reset_stub_pipeline():
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


def test_struct_feature_dot_bracket_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = load_training_config("config/tests/toy_struct_dot_bracket.toml")

    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False

    cfg.runtime.struct_features.enabled = ["dot_bracket"]
    cfg.runtime.struct_features.cache_root = str(tmp_path / "cache")
    cfg.runtime.struct_features.strict_mode = False

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    split_path = data_dir / "split.json"
    split_path.write_text("{}", encoding="utf-8")

    cfg.data.data_dir = str(data_dir)
    cfg.data.split_file = str(split_path)
    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0
    cfg.main.epochs = 0
    cfg.main.batch_size = 2
    cfg.main.use_gpu_sampling = False

    split = SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )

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
        "selex_rbm.training.services.dataset.DatasetService._default_struct_feature_builders",
        lambda self, dataset, struct_cfg, cache_root: {},
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.sampler.SamplerService.prepare",
        lambda self, context, artifacts: None,
    )

    def _run_main_loop(self, run_context, dataset_artifacts, sampler_artifacts):
        summary = {
            "epochs_completed": 0,
        }
        if dataset_artifacts.struct_feature_summary:
            summary["struct_features"] = dict(dataset_artifacts.struct_feature_summary)
        return summary

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.MainLoopService.run",
        _run_main_loop,
    )

    output_dir = tmp_path / "result"
    summary = run_trainer_with_services(cfg, output_dir=output_dir)

    assert "struct_features" in summary
    struct_summary = summary["struct_features"]
    assert struct_summary["enabled_blocks"] == ["dot_bracket"]
    assert struct_summary["visible_dim"] == expected_visible_dim(["dot_bracket"])
    assert struct_summary["dot_bracket_tokens"] == 3
    assert struct_summary["mask_channels"] == 1
    assert struct_summary["dot_bracket"]["source"] == "stub"
    assert "fasta_path" in struct_summary["dot_bracket"]
    consistency = struct_summary["dot_bracket_consistency"]
    assert consistency["total"] == 2
    assert consistency["annotated"] == 2
    assert consistency["unannotated"] == 0
    assert consistency["match_ratio"] == 1.0
    assert consistency["coverage_samples"] == 2

    summary_path = output_dir / "reports" / "summary.json"
    if summary_path.exists():
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        assert payload["struct_features"]["dot_bracket"]["source"] == "stub"
        assert payload["struct_features"]["enabled_blocks"] == ["dot_bracket"]
