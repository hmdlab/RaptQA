from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.config import SingleBetaRuntimeConfig
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services

from tests.fixtures.struct_feature_stubs import MockDataset, StubPipeline, expected_visible_dim


@pytest.fixture(autouse=True)
def _reset_stub_pipeline() -> None:
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


@pytest.fixture
def _stub_split() -> SplitLoadResult:
    return SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )


def test_singlebeta_struct_cluster_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _stub_split: SplitLoadResult) -> None:
    cfg = load_training_config("config/reference/rapt3_struct_clusters.toml")

    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False

    struct_cfg = cfg.runtime.struct_features
    struct_cfg.cache_root = str(tmp_path / "cache")
    struct_cfg.include_base_one_hot = False
    struct_cfg.msa_tools.manifest = str(tmp_path / "manifests" / "clusters_manifest.json")

    manifest_path = Path(struct_cfg.msa_tools.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "sequence_length": 2,
        "include_base_one_hot": False,
        "clusters": [
            {"cluster_id": "0001", "seq_ids": [0, 1], "alignment_path": "alignment.aln"}
        ],
    }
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

    single_beta_counts = tmp_path / "single_beta_counts"
    single_beta_counts.mkdir(parents=True, exist_ok=True)
    cfg.runtime.single_beta = SingleBetaRuntimeConfig(
        round_id="round_01",
        input_counts_path=str(single_beta_counts),
        output_suffix="round_01_smoke",
        inherit_eval=False,
    )

    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.DatasetService._load_dataset",
        lambda self, data_path: MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *_, **__: _stub_split,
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

    result_dir = tmp_path / "Result_singlebeta_struct"
    summary = run_trainer_with_services(cfg, output_dir=result_dir)

    assert len(StubPipeline.instances) == 1
    assert "struct_features" in summary
    struct_summary = summary["struct_features"]
    assert struct_summary["include_base_one_hot"] is False
    assert struct_summary["enabled_blocks"] == ["sequence", "per_base", "msa"]
    expected_dim = expected_visible_dim(struct_cfg.enabled, include_base=False)
    assert struct_summary["visible_dim"] == expected_dim

    struct_log = result_dir / "struct_features" / "struct_features.json"
    assert struct_log.exists()
    log_payload = json.loads(struct_log.read_text(encoding="utf-8"))
    assert log_payload["include_base_one_hot"] is False

    summary_dir = result_dir / "reports" / "single_beta"
    json_summary = summary_dir / "single_beta_summary.json"
    md_summary = summary_dir / "single_beta_summary.md"
    assert json_summary.exists()
    assert md_summary.exists()
    payload = json.loads(json_summary.read_text(encoding="utf-8"))
    assert payload["metrics"]["train"]["epochs_requested"] == 1
    assert payload["metrics"]["sample"]["status"] == "skipped"
