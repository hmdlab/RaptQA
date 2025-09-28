from __future__ import annotations

from pathlib import Path

from selex_rbm.sampling.compare import (
    SamplingComparison,
    compare_top_sequences,
    load_reference_counts,
    load_top_sequences,
)


def test_compare_top_sequences_metrics():
    gibbs = [("AAA", 10), ("GGG", 8), ("CCC", 5)]
    annealing = [("AAA", 9), ("TTT", 7), ("CCC", 5)]

    reference = {"AAA": 50.0, "CCC": 20.0, "GGG": 10.0, "TTT": 30.0}
    result = compare_top_sequences(gibbs, annealing, top_x=3, reference_counts=reference)

    assert result.overlap_count == 2
    assert result.overlap_ratio == 2 / 3
    assert result.gibbs_unique == 1
    assert result.annealing_unique == 1
    assert result.intersection_details["AAA"]["delta"] == 1
    assert result.only_annealing == {"TTT": 7}
    assert result.gibbs_reference_coverage == (50.0 + 10.0 + 20.0) / sum(reference.values())
    assert result.annealing_reference_coverage == (50.0 + 30.0 + 20.0) / sum(reference.values())
    assert result.kl_divergence is not None


def test_load_top_sequences_reads_limit(tmp_path: Path):
    csv_path = tmp_path / "samples.csv"
    csv_path.write_text(
        "sequence,count\nAAA,5\nCCC,4\nGGG,3\n",
        encoding="utf-8",
    )
    rows = load_top_sequences(csv_path, limit=2)
    assert rows == [("AAA", 5), ("CCC", 4)]


def test_load_reference_counts(tmp_path: Path) -> None:
    csv_path = tmp_path / "round.csv"
    csv_path.write_text(
        "Aptamer_sequence,read_counts\nAAA,10\nAAA,5\nCCC,2\n",
        encoding="utf-8",
    )
    counts = load_reference_counts(csv_path)
    assert counts["AAA"] == 15.0
    assert counts["CCC"] == 2.0
