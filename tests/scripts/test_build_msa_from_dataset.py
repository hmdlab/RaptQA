from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "counts"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "1R.csv"
    csv_path.write_text(
        "Aptamer_sequence,read_counts\n"
        "ACGU,10\n"
        "AUGU,8\n",
        encoding="utf-8",
    )
    return data_dir


def test_build_msa_from_dataset_identity_mode(tiny_dataset: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "aln"
    cmd = [
        "python",
        "-m",
        "scripts.preprocess.build_msa_from_dataset",
        "--data-dir",
        str(tiny_dataset),
        "--output-root",
        str(output_root),
        "--clusters",
        "2",
        "--max-per-cluster",
        "2",
        "--max-clusters",
        "1",
        "--identity",
        "--threads",
        "1",
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)

    assert output_root.exists()
    printed = result.stdout.strip().splitlines()[-1]
    assert printed == str(output_root)

    cluster_dirs = list(output_root.rglob("result.aln"))
    assert cluster_dirs, "Expected at least one alignment file"

    for aln_path in cluster_dirs:
        content = aln_path.read_text(encoding="utf-8")
        assert "CLUSTAL" in content
        assert "seq_" in content
        reliability_path = aln_path.parent / "result.bmreliability"
        assert reliability_path.exists()
        rows = reliability_path.read_text(encoding="utf-8").strip().splitlines()
        assert rows, "Reliability file should not be empty"
        first_value = rows[0].split()[1]
        assert float(first_value) == pytest.approx(0.95)

    # optional: ensure intermediate fasta exists for completeness
    fasta_files = list(output_root.rglob("cluster.fa"))
    assert fasta_files

    log_root = output_root.parent / "msa_runs"
    run_dirs = sorted(log_root.iterdir())
    assert run_dirs, "Expected metrics directory"
    metrics_path = run_dirs[-1] / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["identity"] is True
    assert metrics["entries"], "metrics should include per-cluster entries"
    entry = metrics["entries"][0]
    assert entry["status"] == "ok"
    assert entry["tool"] == "identity"
    assert entry["runtime_seconds"] >= 0.0

