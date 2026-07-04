from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services

from tests.fixtures.struct_feature_stubs import MockDataset, StubPipeline, expected_visible_dim


@pytest.fixture(autouse=True)
def _clear_stub_instances():
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


def test_rapt3_reference_config_struct_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_training_config("config/reference/rapt3_main_200.toml")

    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False

    struct_cfg: StructFeatureConfig = cfg.runtime.struct_features
    struct_cfg.enabled = ["sequence", "per-base", "msa"]
    struct_cfg.cache_root = str(tmp_path / "cache")
    struct_cfg.strict_mode = False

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
    cfg.main.epochs = 1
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

    output_dir = tmp_path / "result"
    summary = run_trainer_with_services(cfg, output_dir=output_dir)

    assert "struct_features" in summary
    expected_dim = expected_visible_dim(struct_cfg.enabled)
    assert summary["struct_features"]["visible_dim"] == expected_dim

    summary_path = output_dir / "reports" / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["struct_features"]["visible_dim"] == expected_dim
    assert payload["struct_features"]["enabled_blocks"] == ["sequence", "per_base", "msa"]


def test_rapt3_temperature_dependent_manifest_path() -> None:
    cfg = load_training_config("config/reference/rapt3_temperature_dependent.toml")
    manifest = cfg.runtime.struct_features.msa_tools.manifest
    assert manifest is not None
    assert manifest.endswith("mafft_clusters_manifest.json")


def test_rapt3_struct_clusters_config_flags() -> None:
    cfg = load_training_config("config/reference/rapt3_struct_clusters.toml")
    struct_cfg = cfg.runtime.struct_features
    assert struct_cfg.include_base_one_hot is False
    assert struct_cfg.cache_root == "./artifacts/struct_cache/rapt3/struct_clusters/cache"
    assert struct_cfg.msa_tools.manifest.endswith("rapt3_struct_clusters_manifest.json")


def test_rapt3_struct_clusters_training_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_training_config("config/reference/rapt3_struct_clusters.toml")
    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False

    struct_cfg: StructFeatureConfig = cfg.runtime.struct_features
    struct_cfg.cache_root = str(tmp_path / "cache")
    struct_cfg.msa_tools.manifest = str(tmp_path / "manifest" / "clusters_manifest.json")

    manifest_payload = {
        "sequence_length": 2,
        "include_base_one_hot": False,
        "clusters": [{"cluster_id": "0001", "seq_ids": [0, 1], "alignment_path": "alignment.aln"}],
    }
    manifest_path = Path(struct_cfg.msa_tools.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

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
    cfg.main.epochs = 1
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
    StubPipeline.instances.clear()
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

    output_dir = tmp_path / "result"
    summary = run_trainer_with_services(cfg, output_dir=output_dir)

    struct_summary = summary["struct_features"]
    assert struct_summary["include_base_one_hot"] is False
    assert struct_summary["visible_dim"] == expected_visible_dim(
        struct_cfg.enabled, include_base=False
    )
