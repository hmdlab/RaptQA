from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.training.config import load_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService

from tests.fixtures.struct_feature_stubs import MockDataset, StubPipeline, expected_visible_dim


def test_dot_bracket_only_struct_features(monkeypatch, tmp_path: Path) -> None:
    config_path = Path("config/tests/toy_struct_dot_bracket.toml")
    cfg = load_training_config(str(config_path))
    assert cfg.runtime.struct_features.enabled == ["dot_bracket"]
    assert cfg.runtime.struct_features.dot_bracket.source == "aptamer_runner"

    service = DatasetService(cfg)
    monkeypatch.setattr(DatasetService, "_load_dataset", lambda self, data_dir: MockDataset())
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        DatasetService,
        "_default_struct_feature_builders",
        lambda self, dataset, struct_cfg, cache_root: {},
    )

    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    context.metadata["artifact_dir"] = str(tmp_path / "artifacts")
    context.metadata["struct_feature_tool_versions"] = {"dot_bracket": "stub"}

    artifacts: DatasetArtifacts = service.build(context)

    layout = artifacts.feature_layout
    assert layout is not None
    assert layout.sequence_attr_dim == 0
    assert layout.per_base_states == 0
    assert layout.msa_tokens == 0
    assert layout.dot_bracket_tokens == 3
    assert layout.total_dim == expected_visible_dim(["dot_bracket"], include_base=True)
    assert artifacts.struct_feature_summary["enabled_blocks"] == ["dot_bracket"]
    assert artifacts.struct_feature_summary["visible_dim"] == layout.total_dim
    assert context.metadata["struct_feature_cache_hit"] is False
    tool_versions = context.metadata["struct_feature_tool_versions"]
    assert tool_versions.get("dot_bracket_source") == "aptamer_runner"
    manifest_meta = context.metadata["struct_feature_metadata"].get("dot_bracket", {})
    assert manifest_meta.get("source") == "aptamer_runner"
    expected_path = str(Path(cfg.runtime.struct_features.dot_bracket.fasta).expanduser())
    assert manifest_meta.get("fasta_path") == expected_path
    summary_dot_meta = artifacts.struct_feature_summary.get("dot_bracket")
    assert summary_dot_meta is not None
    assert summary_dot_meta["source"] == "aptamer_runner"
    assert summary_dot_meta["fasta_path"] == expected_path
