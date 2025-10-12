from __future__ import annotations

import json
from pathlib import Path

from scripts.preprocess.prepare_raptranker_inputs import prepare_raptranker_inputs, _parse_stages
from scripts.preprocess.run_raptranker import run_raptranker


def test_run_raptranker_toy_dataset(tmp_path: Path) -> None:
    data_dir = Path("data/toy_data_10/processed/counts")
    input_dir = tmp_path / "inputs"
    prepare_raptranker_inputs(
        data_dir=data_dir,
        output_dir=input_dir,
        stages=_parse_stages(""),
        max_sequences=50,
    )

    output_dir = tmp_path / "raptranker_run"
    metrics = run_raptranker(
        input_fasta=input_dir / "raptranker.fasta",
        output_dir=output_dir,
        stage_name="toy_stage",
        raptranker_bin=Path("external/RaptRanker/bin/RaptRanker"),
        threads=1,
        max_sequences=20,
    )

    metrics_path = output_dir / "metrics.json"
    assert metrics_path.is_file()

    assert metrics["num_input_sequences"] == 20
    assert metrics["num_clusters"] >= 1
    assert metrics["runtime_seconds"] > 0.0
    assert metrics["cluster_counts_per_round"], "should record per-round cluster stats"

    manifest_path = output_dir / "cluster_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stage"] == "toy_stage"
    assert manifest["num_sequences"] == 20
    cluster_total = sum(cluster["size"] for cluster in manifest["clusters"])
    unassigned = len(manifest.get("unassigned_seq_ids", []))
    assert cluster_total + unassigned == 20
