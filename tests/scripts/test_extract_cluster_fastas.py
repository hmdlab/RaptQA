import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture()
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_extract_cluster_fastas(tmp_path: Path, repo_root: Path) -> None:
    fasta = tmp_path / "toy.fasta"
    fasta.write_text(
        ">seq_0\nACGU\n>seq_1\nUGCA\n>seq_2\nGGGG\n>seq_3\nAAAA\n",
        encoding="utf-8",
    )

    assignment = tmp_path / "clusters.tsv"
    assignment.write_text(
        "node_id\tlabel\tcluster_id\n"
        "seq_0\tseq_0\t0\n"
        "seq_1\tseq_1\t0\n"
        "seq_2\tseq_2\t1\n"
        "seq_3\tseq_3\t1\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "out"
    metadata_dir = tmp_path / "meta"

    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "preprocess" / "extract_cluster_fastas.py"),
        "--assignment",
        f"runA={assignment}",
        "--fasta",
        str(fasta),
        "--output-dir",
        str(output_dir),
        "--metadata-dir",
        str(metadata_dir),
        "--min-size",
        "2",
    ]
    subprocess.run(cmd, check=True)

    cluster_a = output_dir / "runA" / "cluster_0.fasta"
    cluster_b = output_dir / "runA" / "cluster_1.fasta"

    assert cluster_a.exists()
    assert cluster_b.exists()

    assert ">seq_0" in cluster_a.read_text(encoding="utf-8")
    assert ">seq_2" in cluster_b.read_text(encoding="utf-8")

    metadata_path = metadata_dir / "runA_metadata.json"
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert data["assignment"] == "runA"
    sizes = {cluster["cluster_id"]: cluster["size"] for cluster in data["clusters"]}
    assert sizes == {"0": 2, "1": 2}

