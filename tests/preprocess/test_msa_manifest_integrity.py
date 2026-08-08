from __future__ import annotations

import json
from pathlib import Path

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data.struct_features import load_feature_payload
from selex_rbm.preprocess.struct_features.builders import LocarnaMsaBuilder
from selex_rbm.preprocess.struct_features.command_runner import StructFeatureCommandRunner
from selex_rbm.preprocess.struct_features.pipeline import FeatureCache, StructFeaturePipeline


class _DatasetStub:
    def __init__(self, sequences: dict[int, str]) -> None:
        self._seqs = {int(key): value for key, value in sequences.items()}
        self.seq_to_id = {seq: idx for idx, seq in self._seqs.items()}
        self.num_seqs = len(self._seqs)
        self.sequence_length = len(next(iter(self._seqs.values())))
        self.data_dir = "dataset"

    def id_to_sequence(self, seq_id: int) -> str:
        return self._seqs[int(seq_id)]


def _write_alignment(tmp_path: Path) -> tuple[Path, Path]:
    alignment_path = tmp_path / "cluster.aln"
    alignment_path.write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n" "seq_0    ACGU\n" "seq_1    A-GU\n\n",
        encoding="utf-8",
    )

    reliability_path = tmp_path / "cluster.bmreliability"
    reliability_path.write_text(
        "1 0.95\n" "2 0.40\n" "3 0.92\n" "4 0.88\n",
        encoding="utf-8",
    )
    return alignment_path, reliability_path


def test_locarna_manifest_pipeline_respects_include_base_and_masks(tmp_path: Path) -> None:
    alignment_path, reliability_path = _write_alignment(tmp_path)
    manifest_payload = {
        "sequence_length": 4,
        "clusters": [
            {
                "cluster_id": 0,
                "alignment_path": str(alignment_path),
                "reliability_path": str(reliability_path),
                "seq_ids": [0, 1],
                "seq_sequences": ["ACGU", "AUGU"],
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    dataset = _DatasetStub({0: "ACGU", 1: "AUGU"})

    builder = LocarnaMsaBuilder(
        dataset,
        cache_root=tmp_path,
        manifest_path=manifest_path,
    )
    config = StructFeatureConfig(
        enabled=["msa"],
        cache_root=str(tmp_path / "cache"),
        include_base_one_hot=False,
        msa_confidence_threshold=0.8,
    )

    cache = FeatureCache(Path(config.cache_root))
    pipeline = StructFeaturePipeline(
        config=config,
        builders={"msa": builder},
        cache=cache,
        command_runner=StructFeatureCommandRunner(),
    )

    result = pipeline.run(
        [0, 1],
        base_dim=0,
        sequence_length=dataset.sequence_length,
        tool_versions={"mafft": "7.526"},
    )

    payload = load_feature_payload(result.artifact_path)
    assert payload["include_base_one_hot"] is False

    layout = payload["layout"]
    assert layout["base_dim"] == 0
    assert layout["msa_tokens"] == 5

    records = payload["records"]
    record0 = records[0]
    assert record0.msa.shape == (4, 5)
    # Column 2 has low reliability (0.40) -> mask should be 1.0 at index 1
    assert torch.isclose(record0.msa_mask[1], torch.tensor(1.0))
    # Other columns remain below threshold -> mask 0
    expected_mask = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert torch.allclose(record0.msa_mask, expected_mask)
