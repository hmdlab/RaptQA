import json
import subprocess
import sys
from pathlib import Path


def _prepare_alignment(tmp_path: Path, cluster_id: str) -> None:
    cluster_dir = tmp_path / cluster_id / "results"
    cluster_dir.mkdir(parents=True)
    (cluster_dir / "result.aln").write_text(
        "CLUSTAL W (1.83) multiple sequence alignment\n\n"
        "seq_0    ACGU\n"
        "seq_1    A-GU\n\n",
        encoding="utf-8",
    )
    (cluster_dir / "result.bmreliability").write_text(
        "1 0.95\n2 0.50\n3 0.95\n4 0.50\n",
        encoding="utf-8",
    )
    (cluster_dir / "consensus.json").write_text(
        json.dumps({"structure": "(())", "delta_g": -2.1}),
        encoding="utf-8",
    )


def test_generate_cluster_manifest_with_relation(tmp_path: Path) -> None:
    msa_root = tmp_path / "msa"
    _prepare_alignment(msa_root, "cluster_0001")

    relation = {
        "0001": {
            "representative_id": "cluster_0001_size_2",
            "cluster_size": 2,
            "members": [
                {"header": "seq_0", "sequence": "ACGU"},
                {"header": "seq_1", "sequence": "AGGU"},
            ],
        }
    }
    relation_path = tmp_path / "relation.json"
    relation_path.write_text(json.dumps(relation), encoding="utf-8")

    output_manifest = tmp_path / "manifest.json"
    cluster_fasta_dir = tmp_path / "cluster_fastas"
    metadata_csv = tmp_path / "cluster_metadata.csv"

    cmd = [
        sys.executable,
        "scripts/preprocess/generate_cluster_manifest.py",
        str(msa_root),
        "--relation-json",
        str(relation_path),
        "--output",
        str(output_manifest),
        "--sequence-length",
        "4",
        "--cluster-fasta-dir",
        str(cluster_fasta_dir),
        "--metadata-csv",
        str(metadata_csv),
        "--no-include-base-one-hot",
    ]
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, check=True, cwd=repo_root)

    payload = json.loads(output_manifest.read_text(encoding="utf-8"))
    assert payload["include_base_one_hot"] is False
    assert payload["relation_json"] == str(relation_path.resolve())
    clusters = payload["clusters"]
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["cluster_id"] == "0001"
    assert cluster["relation"]["cluster_size"] == 2
    assert cluster["alignment_path"].endswith("result.aln")

    fasta_path = cluster_fasta_dir / "cluster_0001.fasta"
    assert fasta_path.exists()
    metadata_rows = metadata_csv.read_text(encoding="utf-8").strip().splitlines()
    assert metadata_rows[0].startswith("cluster_id")


def test_generate_cluster_manifest_defaults(tmp_path: Path) -> None:
    msa_root = tmp_path / "msa"
    _prepare_alignment(msa_root, "cluster_10")
    output_manifest = tmp_path / "manifest.json"

    cmd = [
        sys.executable,
        "scripts/preprocess/generate_cluster_manifest.py",
        str(msa_root),
        "--output",
        str(output_manifest),
    ]
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, check=True, cwd=repo_root)

    payload = json.loads(output_manifest.read_text(encoding="utf-8"))
    assert payload["include_base_one_hot"] is True
    assert payload["clusters"][0]["cluster_id"] == "0010"
