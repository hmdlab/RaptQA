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
    cmd = [
        sys.executable,
        "scripts/preprocess/generate_msa_manifest.py",
        str(tmp_path),
        "--output",
        str(output_path),
        "--sequence-length",
        "4",
    ]
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run(cmd, check=True, cwd=repo_root)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["sequence_length"] == 4
    clusters = payload["clusters"]
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["cluster_id"] == "0001"
    assert cluster["seq_ids"] == [0, 1]
    assert "reliability_path" in cluster
    assert "consensus_path" in cluster
