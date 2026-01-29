from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.preprocess.struct_features import (
    FeatureCache,
    LocarnaMsaBuilder,
    StructFeaturePipeline,
)

from scripts.preprocess import build_msa_from_dataset as build_module
from scripts.preprocess.generate_msa_manifest import main as generate_manifest_main


@pytest.fixture
def small_dataset(tmp_path: Path) -> RnaSeqBetaDataset:
    data_dir = tmp_path / "counts"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "1R.csv").write_text(
        "Aptamer_sequence,read_counts\n" "ACGU,10\n" "AGCU,8\n",
        encoding="utf-8",
    )
    return RnaSeqBetaDataset(str(data_dir))


def _run_build(argv: list[str]) -> None:
    with mock.patch.object(sys, "argv", ["build_msa_from_dataset", *argv]):
        build_module.main()


def _run_manifest(argv: list[str]) -> None:
    with mock.patch.object(sys, "argv", ["generate_msa_manifest", *argv]):
        generate_manifest_main()


def test_mafft_cluster_pipeline_roundtrip(
    small_dataset: RnaSeqBetaDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "clusters"
    log_root = tmp_path / "logs"

    def _fake_mafft(fasta, results_dir, *, threads, mafft, mafft_mode):  # pragma: no cover
        results_dir.mkdir(parents=True, exist_ok=True)
        aln = results_dir / "result.aln"
        aln.write_text(
            "CLUSTAL W (1.83) multiple sequence alignment\n\n"
            "seq_0    ACGU\n"
            "seq_1    AGCU\n\n",
            encoding="utf-8",
        )
        rel = results_dir / "result.bmreliability"
        rel.write_text("1 0.95\n2 0.95\n3 0.95\n4 0.95\n", encoding="utf-8")

    monkeypatch.setattr(
        "scripts.preprocess.build_msa_from_dataset._run_mafft",
        _fake_mafft,
    )

    _run_build(
        [
            "--data-dir",
            str(Path(small_dataset.data_dir)),
            "--output-root",
            str(output_root),
            "--clusters",
            "1",
            "--threads",
            "1",
            "--mafft",
            str(Path("/usr/bin/mafft")),
            "--mafft-mode=--xinsi",
            "--log-root",
            str(log_root),
            "--cluster-timeout",
            "60",
            "--max-clusters",
            "1",
        ]
    )

    manifest_path = tmp_path / "mafft_manifest.json"
    _run_manifest(
        [
            str(output_root),
            "--output",
            str(manifest_path),
            "--sequence-length",
            str(small_dataset.get_mode_length()),
        ]
    )

    cfg = StructFeatureConfig(enabled=["msa"], cache_root=str(tmp_path / "cache"))
    cache = FeatureCache(Path(cfg.cache_root))
    builder = LocarnaMsaBuilder(
        small_dataset,
        cache_root=tmp_path / "work",
        manifest_path=manifest_path,
    )

    pipeline = StructFeaturePipeline(
        config=cfg,
        builders={"msa": builder},
        cache=cache,
    )

    seq_ids = list(range(small_dataset.num_seqs))
    result = pipeline.run(
        seq_ids,
        base_dim=small_dataset.get_mode_length() * 4,
        sequence_length=small_dataset.get_mode_length(),
        tool_versions={"mafft": "fake"},
    )

    payload = torch.load(result.artifact_path, weights_only=False)
    layout = payload["layout"]
    assert layout["msa_tokens"] == 5
    records = payload["records"]
    for seq_id in seq_ids:
        record = records[seq_id]
        assert record.msa.shape == (small_dataset.get_mode_length(), 5)
        assert record.msa_mask.shape[0] == small_dataset.get_mode_length()

    metrics_dirs = sorted(log_root.iterdir())
    assert metrics_dirs
    metrics = json.loads((metrics_dirs[-1] / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["use_mafft"] is True
    entry = metrics["entries"][0]
    assert entry["tool"] == "mafft"
    assert entry["status"] == "ok"
