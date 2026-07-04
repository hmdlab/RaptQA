from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from selex_rbm.training.config import load_training_config
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.data.struct_features import CacheManifest, FeatureRecord
from selex_rbm.preprocess.struct_features.pipeline import StructPipelineResult


class _DatasetStub:
    def __init__(self) -> None:
        self.num_seqs = 2
        self._sequences = {0: "AC", 1: "GU"}
        self.data_dir = "stub"

    def get_full_record(self, idx: int) -> tuple[torch.Tensor, int, float, int]:
        v = torch.zeros(8, dtype=torch.float32)
        v[idx] = 1.0
        return v, 0, 1.0, idx

    def get_mode_length(self) -> int:
        return 2

    def get_num_betas(self) -> int:
        return 1

    def get_rounds_sorted(self) -> list[int]:
        return [0]

    def id_to_sequence(self, seq_id: int) -> str:
        return self._sequences[int(seq_id)]

    def to_gpu_tensors(self, device: torch.device):
        one_hot = torch.eye(8, dtype=torch.float32)
        return one_hot, torch.zeros(8, dtype=torch.long), torch.arange(8, dtype=torch.long)

    def get_source_files(self) -> list[str]:
        return ["counts.csv"]

    def __len__(self) -> int:
        return 2


class _PipelineStub:
    def __init__(self, *, config, builders, cache, result_factory):
        self.cache = cache
        self.config = config

    def run(
        self,
        seq_ids: Iterable[int],
        *,
        base_dim: int,
        sequence_length: int,
        tool_versions: Mapping[str, str],
        input_files=None,
    ) -> StructPipelineResult:
        cache_root = self.cache.cache_root
        cache_root.mkdir(parents=True, exist_ok=True)
        manifest = CacheManifest.build(
            toggles=list(self.config.enabled),
            tool_versions=dict(tool_versions),
            input_files=list(input_files) if input_files is not None else [],
            include_base_one_hot=self.config.include_base_one_hot,
        )
        manifest_path = cache_root / "manifest.json"
        artifact_path = cache_root / "features.pt"
        records = {
            int(seq_id): FeatureRecord(sequence_attrs=torch.tensor([0.1, 0.2], dtype=torch.float32))
            for seq_id in seq_ids
        }
        payload = {
            "layout": {
                "base_dim": base_dim,
                "sequence_length": sequence_length,
                "sequence_attr_dim": 2,
                "per_base_states": 0,
                "msa_tokens": 0,
                "mask_channels": 0,
                "enabled_blocks": ["sequence"],
            },
            "records": records,
            "tool_versions": dict(tool_versions),
            "sequence_length": sequence_length,
            "base_dim": base_dim,
            "include_base_one_hot": self.config.include_base_one_hot,
        }
        torch.save(payload, artifact_path)
        manifest.write(manifest_path)
        return StructPipelineResult(
            manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=False
        )


def test_sequence_only_struct_features(monkeypatch, tmp_path: Path) -> None:
    config_path = Path("config/tests/toy_struct_sequence.toml")
    cfg = load_training_config(str(config_path))
    assert cfg.runtime.struct_features.enabled == ["sequence"]
    cfg.runtime.struct_features.include_base_one_hot = False

    service = DatasetService(cfg)
    monkeypatch.setattr(DatasetService, "_load_dataset", lambda self, data_dir: _DatasetStub())
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        _PipelineStub,
    )

    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    context.metadata["artifact_dir"] = str(tmp_path / "artifacts")
    context.metadata["struct_feature_tool_versions"] = {"sequence": "stub"}

    artifacts: DatasetArtifacts = service.build(context)

    assert artifacts.feature_layout.sequence_attr_dim == 2
    assert artifacts.feature_layout.per_base_states == 0
    assert artifacts.feature_layout.msa_tokens == 0
    assert artifacts.visible_dim == artifacts.feature_layout.total_dim
    assert artifacts.struct_feature_summary["enabled_blocks"] == ["sequence"]
    assert artifacts.struct_feature_summary["include_base_one_hot"] is False
    assert "struct_feature_manifest" in context.metadata
    assert context.metadata["struct_feature_cache_hit"] is False
    assert context.metadata["struct_feature_metadata"]["include_base_one_hot"] is False
