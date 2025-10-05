from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis import compare_cluster_sampling as ccs


def _write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")


@pytest.fixture
def sample_inputs(tmp_path: Path) -> dict[str, Path]:
    cluster_meta = tmp_path / "cluster_metadata.csv"
    _write_csv(
        cluster_meta,
        "cluster_id,num_sequences",
        [
            "0001,10",
            "0002,20",
            "0003,5",
        ],
    )

    seq_map = tmp_path / "sequence_cluster_map.csv"
    _write_csv(
        seq_map,
        "sequence,cluster_id",
        [
            "AAA,0001",
            "CCC,0002",
            "GGG,0003",
        ],
    )

    sample_csv = tmp_path / "samples.csv"
    _write_csv(
        sample_csv,
        "sequence,count",
        [
            "AAA,4",
            "CCC,3",
            "UUU,2",
        ],
    )

    return {
        "cluster_metadata": cluster_meta,
        "sequence_map": seq_map,
        "sample_csv": sample_csv,
    }


def test_compute_metrics_handles_unmapped_sequences(sample_inputs: dict[str, Path]) -> None:
    metrics = ccs.compare_cluster_sampling(
        sample_csv=sample_inputs["sample_csv"],
        cluster_metadata_csv=sample_inputs["cluster_metadata"],
        sequence_cluster_map_csv=sample_inputs["sequence_map"],
        top_n=2,
    )

    assert metrics.sample_total == 9
    assert metrics.matched_sample_total == 7
    assert metrics.unmapped_sample_total == 2
    assert metrics.matched_clusters == 2
    assert metrics.reference_clusters == 3
    assert metrics.coverage_ratio == pytest.approx(2 / 3)
    assert metrics.top_overlap_ratio <= 1.0
    assert metrics.cluster_sample_counts[ccs.UNMAPPED_KEY] == 2
    assert metrics.cluster_reference_counts["0002"] == 20


def test_cli_outputs_json_and_markdown(tmp_path: Path, sample_inputs: dict[str, Path]) -> None:
    json_path = tmp_path / "metrics.json"
    md_path = tmp_path / "metrics.md"

    exit_code = ccs.main(
        [
            "--sample-csv",
            str(sample_inputs["sample_csv"]),
            "--cluster-metadata",
            str(sample_inputs["cluster_metadata"]),
            "--sequence-cluster-map",
            str(sample_inputs["sequence_map"]),
            "--top-n",
            "2",
            "--output-json",
            str(json_path),
            "--output-markdown",
            str(md_path),
        ]
    )
    assert exit_code == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["sample_total"] == 9
    assert "Cluster Sampling Comparison" in md_path.read_text(encoding="utf-8")
