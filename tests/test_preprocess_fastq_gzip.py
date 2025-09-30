from __future__ import annotations

import csv
import gzip
from pathlib import Path

from selex_rbm.preprocess.fastq import batch_fastq_to_csv, parse_fastq


def _write_fastq(path: Path, sequence: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("@seq1\n")
        handle.write(sequence + "\n")
        handle.write("+\n")
        handle.write("!" * len(sequence) + "\n")


def _write_fastq_gz(path: Path, sequence: str) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write("@seq1\n")
        handle.write(sequence + "\n")
        handle.write("+\n")
        handle.write("!" * len(sequence) + "\n")


def test_parse_fastq_handles_gzip(tmp_path):
    gz_path = tmp_path / "sample.fastq.gz"
    _write_fastq_gz(gz_path, "AAAACGTAAA")

    counts = parse_fastq(gz_path, prefix="AAAA", suffix="AAA")

    assert counts == {"CGU": 1}


def test_batch_fastq_to_csv_with_gzip(tmp_path):
    src = tmp_path / "input"
    out = tmp_path / "csv"
    src.mkdir()
    out.mkdir()

    _write_fastq(src / "1R.fastq", "AAAACGTAAA")
    _write_fastq_gz(src / "2R.fastq.gz", "AAAACGAUAAA")
    _write_fastq(src / "3R.fq", "AAAACGGAAA")
    _write_fastq_gz(src / "4R.fq.gz", "AAAACGC AAA".replace(" ", ""))

    outputs = batch_fastq_to_csv(src, prefix="AAAA", suffix="AAA", output_dir=out)
    assert len(outputs) == 4
    csv_paths = {path.name for path in outputs}
    assert csv_paths == {"1R.csv", "2R.csv", "3R.csv", "4R.csv"}

    for csv_path in outputs:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            assert len(rows) == 1
            assert rows[0]["Aptamer_sequence"].startswith("CG")
            assert abs(float(rows[0]["Freq"]) - 1.0) < 1e-9
