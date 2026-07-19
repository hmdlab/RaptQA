from __future__ import annotations

import csv
from pathlib import Path

import pytest

from selex_rbm.preprocess.fastq import batch_fastq_to_csv, fastq_to_csv, parse_fastq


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


def test_parse_fastq_uses_repeated_primer_as_template_boundary(tmp_path):
    fastq_path = tmp_path / "concatemer.fastq"
    _write_fastq(fastq_path, "CCCCATGTCCCCTCAAGGGG")

    counts = parse_fastq(fastq_path, prefix="CCCC", suffix="GGGG")

    assert counts == {"AUGU": 1}


def test_parse_fastq_rejects_concatemer_without_terminal_suffix(tmp_path):
    fastq_path = tmp_path / "incomplete_concatemer.fastq"
    _write_fastq(fastq_path, "CCCCATGTCCCCTCAATTTT")

    counts = parse_fastq(fastq_path, prefix="CCCC", suffix="GGGG")

    assert counts == {}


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


def test_batch_fastq_to_csv_can_filter_extracted_lengths(tmp_path):
    src = tmp_path / "input"
    out = tmp_path / "csv"
    src.mkdir()
    out.mkdir()

    _write_fastq(src / "1R.fastq", "CCCCACGTCCCCAACGTGGGG")

    outputs = batch_fastq_to_csv(
        src,
        prefix="CCCC",
        suffix="GGGG",
        output_dir=out,
        min_length=4,
        max_length=4,
    )

    with outputs[0].open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Aptamer_sequence"] for row in rows] == ["ACGU"]


@pytest.mark.parametrize(
    ("min_length", "max_length"),
    [(0, None), (None, 0), (5, 4)],
)
def test_fastq_to_csv_rejects_invalid_length_bounds(
    tmp_path: Path, min_length: int | None, max_length: int | None
) -> None:
    fastq_path = tmp_path / "sample.fastq"
    _write_fastq(fastq_path, "CCCCACGUGGGG")

    with pytest.raises(ValueError, match="length"):
        fastq_to_csv(
            fastq_path,
            prefix="CCCC",
            suffix="GGGG",
            min_length=min_length,
            max_length=max_length,
        )
