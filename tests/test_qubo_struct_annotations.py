import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.qubo.postprocess import write_solutions_csv
from selex_rbm.qubo.struct_annotations import StructuralAnnotationProvider
from selex_rbm.qubo.solvers import QuboSolution


def _write_csv(path: Path, rows: list[tuple[str, int]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("Aptamer_sequence,read_counts\n")
        for seq, count in rows:
            handle.write(f"{seq},{count}\n")


def _build_feature_payload(
    *,
    layout_kwargs: dict,
    records: dict[int, FeatureRecord],
    enabled_blocks: list[str],
    consensus: dict[int, dict[str, object]] | None = None,
    metadata: dict | None = None,
) -> dict:
    payload = {
        "layout": layout_kwargs,
        "records": records,
        "tool_versions": {},
        "enabled_blocks": enabled_blocks,
        "sequence_length": layout_kwargs["sequence_length"],
        "base_dim": layout_kwargs["base_dim"],
        "input_files": [],
    }
    if consensus:
        payload["consensus"] = consensus
    if metadata:
        payload["metadata"] = metadata
    return payload


def test_struct_annotation_provider_decodes_structural_metadata(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    _write_csv(data_dir / "toy_1R_counts.csv", [("AA", 10), ("AC", 5)])
    dataset = RnaSeqBetaDataset(str(data_dir))

    seq_id_aa = dataset.seq_to_id["AA"]
    seq_id_ac = dataset.seq_to_id["AC"]

    cache_root = tmp_path / "struct_cache"
    msa_dir = cache_root / "struct-test-msa"
    dot_dir = cache_root / "struct-test-dot"
    msa_dir.mkdir(parents=True, exist_ok=True)
    dot_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = tmp_path / "struct_manifest.json"
    alignment_path = tmp_path / "cluster.aln"
    alignment_path.write_text(
        "CLUSTAL W\n\n"
        f"seq_{seq_id_aa}      AA\n"
        f"seq_{seq_id_ac}      A-\n",
        encoding="utf-8",
    )
    manifest_payload = {
        "clusters": [
            {
                "cluster_id": "C001",
                "alignment_path": str(alignment_path),
                "seq_ids": [seq_id_aa, seq_id_ac],
                "seq_labels": [f"seq_{seq_id_aa}", f"seq_{seq_id_ac}"],
                "consensus": {"structure": "()", "delta_g": -1.25, "sci": 0.75},
            }
        ]
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    msa_manifest = {
        "cache_key": "struct-test-msa",
        "toggles": ["sequence", "msa"],
        "tool_versions": {},
        "input_files": [],
    }
    (msa_dir / "manifest.json").write_text(json.dumps(msa_manifest), encoding="utf-8")

    msa_records = {
        seq_id_aa: FeatureRecord(
            msa=torch.tensor([[1, 0, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.float32),
            msa_mask=torch.tensor([0.0, 0.0], dtype=torch.float32),
        ),
        seq_id_ac: FeatureRecord(
            msa=torch.tensor([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=torch.float32),
            msa_mask=torch.tensor([0.0, 1.0], dtype=torch.float32),
        ),
    }
    msa_payload = _build_feature_payload(
        layout_kwargs={
            "base_dim": dataset.get_mode_length() * 4,
            "sequence_length": dataset.get_mode_length(),
            "sequence_attr_dim": 0,
            "per_base_states": 0,
            "msa_tokens": 5,
            "dot_bracket_tokens": 0,
            "mask_channels": 1,
        },
        records=msa_records,
        enabled_blocks=["sequence", "msa"],
        consensus={
            seq_id_aa: {"structure": "()", "delta_g": -1.0, "sci": 0.8},
            seq_id_ac: {"structure": "(.)", "delta_g": -0.5},
        },
    )
    torch.save(msa_payload, msa_dir / "features.pt")

    dot_manifest = {
        "cache_key": "struct-test-dot",
        "toggles": ["dot_bracket"],
        "tool_versions": {},
        "input_files": [],
    }
    (dot_dir / "manifest.json").write_text(json.dumps(dot_manifest), encoding="utf-8")
    dot_alphabet = [".", "("]
    dot_records = {
        seq_id_aa: FeatureRecord(
            dot_bracket=torch.tensor([[1, 0], [0, 1]], dtype=torch.float32),
            dot_bracket_mask=torch.zeros(2, dtype=torch.float32),
        ),
        seq_id_ac: FeatureRecord(
            dot_bracket=torch.tensor([[0, 1], [1, 0]], dtype=torch.float32),
            dot_bracket_mask=torch.zeros(2, dtype=torch.float32),
        ),
    }
    dot_payload = _build_feature_payload(
        layout_kwargs={
            "base_dim": 0,
            "sequence_length": dataset.get_mode_length(),
            "sequence_attr_dim": 0,
            "per_base_states": 0,
            "msa_tokens": 0,
            "dot_bracket_tokens": len(dot_alphabet),
            "mask_channels": 1,
        },
        records=dot_records,
        enabled_blocks=["dot_bracket"],
        metadata={"dot_bracket": {"alphabet": dot_alphabet, "source": "test"}},
    )
    torch.save(dot_payload, dot_dir / "features.pt")

    struct_cfg = StructFeatureConfig.from_mapping(
        {
            "enabled": ["sequence", "msa", "dot_bracket"],
            "cache_root": str(cache_root),
            "enable_msa_consensus": True,
            "msa_tools": {"manifest": str(manifest_path)},
        }
    )

    def fake_rnafold(seq: str) -> str:
        return "(" * len(seq)

    provider = StructuralAnnotationProvider(
        dataset=dataset,
        struct_cfg=struct_cfg,
        cache_root=cache_root,
        rnafold_runner=fake_rnafold,
    )

    annotations = provider.annotate("AA")
    assert annotations["cluster_id"] == "C001"
    assert annotations["msa_alignment"] == "AA"
    assert annotations["msa_recovered_sequence"] == "AA"
    assert annotations["msa_low_conf_mask"] == "00"
    assert annotations["dot_bracket"] == ".("
    assert annotations["consensus_structure"] in {"()", "(.)"}

    fallback = provider.annotate("GG")
    assert fallback["cluster_id"] == "unassigned"
    assert fallback["dot_bracket"] == "(("
    assert fallback["msa_alignment"] is None
    assert fallback["consensus_structure"] is None

    summary = provider.summary()
    assert summary["annotated_sequences"] >= 2
    assert summary["fallback_sequences"] == 1

    solution = QuboSolution(
        sequence="AA",
        objective=-1.23,
        h_bits=np.array([1, 0], dtype=int),
        contributions=np.array([0.1, 0.2], dtype=float),
    )

    fallback_solution = QuboSolution(
        sequence="GG",
        objective=-0.75,
        h_bits=np.array([0, 1], dtype=int),
        contributions=np.array([0.2, 0.3], dtype=float),
    )

    csv_path = write_solutions_csv(
        tmp_path,
        [solution, fallback_solution],
        near_k=0,
        encoding="utf-8",
        struct_provider=provider,
    )
    frame = pd.read_csv(csv_path, index_col=0)
    assert "cluster_id" in frame.index
    assert frame.loc["cluster_id", "1"] == "C001"
    assert frame.loc["cluster_id", "2"] == "unassigned"
    assert frame.loc["dot_bracket", "1"] == ".("
    assert frame.loc["dot_bracket", "2"] == "(("

    monkeypatch.setattr(
        StructuralAnnotationProvider,
        "_detect_rnafold_available",
        lambda self: False,
    )
    provider_missing_tool = StructuralAnnotationProvider(
        dataset=dataset,
        struct_cfg=struct_cfg,
        cache_root=cache_root,
    )
    with pytest.raises(RuntimeError, match="RNAfold executable not found"):
        provider_missing_tool.annotate("GG")
