from __future__ import annotations

from pathlib import Path

from selex_rbm.preprocess.htselex import (
    HtSelexExtractorConfig,
    extract_htselex_dataset,
)


def test_extract_htselex_dataset(tmp_path, monkeypatch):
    # Ensure headless backend for matplotlib
    monkeypatch.setenv("MPLBACKEND", "Agg")

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()

    fastq_path = data_dir / "1R.fastq"
    random_region = "ACGUAC"  # length 6
    sequence = f"AAA{random_region}TTT"

    with fastq_path.open("w", encoding="utf-8") as fh:
        fh.write("@seq1\n")
        fh.write(sequence + "\n")
        fh.write("+\n")
        fh.write("!" * len(sequence) + "\n")

    config = HtSelexExtractorConfig(
        data_dir=data_dir,
        forward_primer="AAA",
        reverse_primer="TTT",
        min_length=6,
        max_length=6,
        top_n=5,
        dpi=100,
        save_pdf=False,
    )

    outputs = extract_htselex_dataset(config)
    assert outputs, "Expected at least one artefact to be generated"
    round_stats = data_dir / "round_stats.csv"
    assert round_stats.exists()
