from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_generate_msa_manifest(tmp_path: Path) -> None:
    cluster_root = tmp_path / "cluster_0001" / "results"
    cluster_root.mkdir(parents=True)
    alignment_path = cluster_root / "result.aln"
    alignment_path.write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n"
        "seq_0    ACGU\n"
        "seq_1    ACG-\n\n",
        encoding="utf-8",
    )
    (cluster_root / "result.bmreliability").write_text(
        "1 0.95\n2 0.50\n3 0.95\n4 0.50\n",
        encoding="utf-8",
    )
    (cluster_root / "consensus.json").write_text(
        json.dumps({"structure": "(())", "delta_g": -2.1}),
        encoding="utf-8",
    )
    output_path = tmp_path / "manifest.json"
    cluster_fasta_dir = tmp_path / "cluster_fastas"
    metadata_csv = tmp_path / "cluster_metadata.csv"
    cmd = [
        sys.executable,
        "scripts/preprocess/generate_msa_manifest.py",
        str(tmp_path),
        "--output",
        str(output_path),
        "--sequence-length",
        "4",
        "--cluster-fasta-dir",
        str(cluster_fasta_dir),
        "--metadata-csv",
        str(metadata_csv),
    ]
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, check=True, cwd=repo_root)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["sequence_length"] == 4
    assert payload["include_base_one_hot"] is True
    clusters = payload["clusters"]
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["cluster_id"] == "0001"
    assert cluster["seq_ids"] == [0, 1]
    assert "reliability_path" in cluster
    assert "consensus_path" in cluster

    fasta_path = cluster_fasta_dir / "cluster_0001.fasta"
    expect_fasta = ">seq_0\nACGU\n>seq_1\nACG\n"
    assert fasta_path.read_text(encoding="utf-8") == expect_fasta

    rows = metadata_csv.read_text(encoding="utf-8").strip().splitlines()
    assert rows[0] == "cluster_id,alignment_path,reliability_path,consensus_path,num_sequences"
    assert rows[1].startswith("0001,")
    assert rows[1].endswith(",2")


def test_generate_msa_manifest_merges_raptranker_metadata(tmp_path: Path) -> None:
    alignment_root = tmp_path / "cluster_0005" / "results"
    alignment_root.mkdir(parents=True)
    (alignment_root / "result.aln").write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n"
        "seq_2    ACGU\n"
        "seq_7    AC-U\n\n",
        encoding="utf-8",
    )
    (alignment_root / "result.bmreliability").write_text(
        "1 0.95\n2 0.75\n3 0.90\n4 0.80\n",
        encoding="utf-8",
    )

    raptranker_manifest = tmp_path / "raptranker_cluster_manifest.json"
    raptranker_manifest.write_text(
        json.dumps(
            {
                "stage": "stage_5000",
                "clusters": [
                    {
                        "cluster_id": 5,
                        "size": 2,
                        "sum_value": 12.0,
                        "seq_ids": [2, 7],
                        "headers": ["seq_2 total_rc=10", "seq_7 total_rc=5"],
                        "sequences": ["ACGU", "ACUU"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "manifest_with_meta.json"
    cmd = [
        sys.executable,
        "scripts/preprocess/generate_msa_manifest.py",
        str(tmp_path),
        "--output",
        str(output_path),
        "--raptranker-manifest",
        str(raptranker_manifest),
    ]
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, check=True, cwd=repo_root)
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["raptranker_stage"] == "stage_5000"
    assert payload["raptranker_manifest"] == str(raptranker_manifest.resolve())
    assert payload["include_base_one_hot"] is True

    clusters = payload["clusters"]
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["cluster_id"] == "0005"
    assert sorted(cluster["seq_ids"]) == [2, 7]
    raptranker_meta = cluster.get("raptranker")
    assert raptranker_meta and raptranker_meta["size"] == 2
    assert raptranker_meta["sum_value"] == 12.0
    assert raptranker_meta["cluster_id"] == 5
