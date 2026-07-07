from __future__ import annotations

import csv
from pathlib import Path

from selex_rbm.preprocess.fastq import batch_fastq_to_csv, parse_fastq


def _write_fastq(path: Path, sequence: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("@seq1\n")
        handle.write(sequence + "\n")
        handle.write("+\n")
        handle.write("!" * len(sequence) + "\n")


def test_parse_fastq_normalises_primers(tmp_path):
    fastq_path = tmp_path / "sample.fastq"
    random_region = "ACGT"
    sequence = "TGA" + random_region + "TTC"
    _write_fastq(fastq_path, sequence)

    counts = parse_fastq(fastq_path, prefix="tga", suffix="ttc")

    assert counts == {"ACGU": 1}


def test_batch_fastq_to_csv_uses_normalised_markers(tmp_path):
    src = tmp_path / "input"
    out = tmp_path / "csv"
    src.mkdir()
    out.mkdir()

    random_region = "ACGT"
    _write_fastq(src / "1R.fastq", "TGA" + random_region + "TTC")

    outputs = batch_fastq_to_csv(src, prefix="TGA", suffix="TTC", output_dir=out)
    assert len(outputs) == 1
    csv_path = outputs[0]
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["Aptamer_sequence"] == "ACGU"
    assert abs(float(rows[0]["Freq"]) - 1.0) < 1e-9
