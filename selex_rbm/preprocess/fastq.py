"""FASTQ related preprocessing helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List, Optional

import pandas as pd


def extract_random_region(sequence: str, prefix: str, suffix: str) -> Optional[str]:
    """Return the substring sandwiched between ``prefix`` and ``suffix``.

    ``None`` is returned if either marker is absent in ``sequence``.
    """

    try:
        start = sequence.index(prefix) + len(prefix)
        end = sequence.index(suffix, start)
    except ValueError:
        return None
    return sequence[start:end]


def _normalise_marker(marker: str) -> str:
    return marker.upper().replace("T", "U")


def _open_fastq(path: Path):
    if str(path).endswith((".gz", ".gzip")):
        import gzip

        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _csv_filename(path: Path) -> str:
    name = path.name
    if name.endswith(".fastq.gz"):
        return name[: -len(".fastq.gz")] + ".csv"
    if name.endswith(".fq.gz"):
        return name[: -len(".fq.gz")] + ".csv"
    if name.endswith(".fastq"):
        return name[: -len(".fastq")] + ".csv"
    if name.endswith(".fq"):
        return name[: -len(".fq")] + ".csv"
    return path.stem + ".csv"


def parse_fastq(path: Path, prefix: str, suffix: str) -> Counter[str]:
    """Aggregate random-region counts from a FASTQ file."""

    counter: Counter[str] = Counter()
    prefix_norm = _normalise_marker(prefix)
    suffix_norm = _normalise_marker(suffix)
    with _open_fastq(path) as handle:
        while True:
            header = handle.readline()
            if not header:
                break
            seq = handle.readline().strip().upper()
            handle.readline()  # '+'
            handle.readline()  # quality

            seq = seq.replace("T", "U")
            random = extract_random_region(seq, prefix_norm, suffix_norm)
            if random:
                counter[random] += 1
    return counter


def fastq_to_csv(
    fastq_path: Path,
    *,
    prefix: str,
    suffix: str,
    output_path: Path | None = None,
) -> Path:
    """Convert a single FASTQ file to the legacy CSV format used in training."""

    output_path = output_path or fastq_path.with_suffix(".csv")
    counts = parse_fastq(fastq_path, prefix, suffix)
    if not counts:
        raise ValueError(f"No sequences matched the provided prefix/suffix in {fastq_path}")

    rows = [
        {
            "SeqID": f"{fastq_path.stem}-{idx:03d}-{count}",
            "Aptamer_sequence": seq,
            "read_counts": count,
            "Freq": count / sum(counts.values()),
        }
        for idx, (seq, count) in enumerate(
            sorted(counts.items(), key=lambda x: x[1], reverse=True), start=1
        )
    ]
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return output_path


def batch_fastq_to_csv(
    input_dir: str | Path,
    *,
    prefix: str,
    suffix: str,
    output_dir: str | Path | None = None,
) -> List[Path]:
    """Run :func:`fastq_to_csv` for every FASTQ file inside ``input_dir``."""

    src = Path(input_dir)
    if not src.is_dir():  # pragma: no cover - defensive
        raise FileNotFoundError(f"Input directory does not exist: {src}")

    output_root = Path(output_dir) if output_dir else src
    output_root.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    fastq_files = (
        sorted(src.glob("*.fastq"))
        + sorted(src.glob("*.fastq.gz"))
        + sorted(src.glob("*.fq"))
        + sorted(src.glob("*.fq.gz"))
    )
    for fastq_path in fastq_files:
        out_path = output_root / _csv_filename(fastq_path)
        written.append(fastq_to_csv(fastq_path, prefix=prefix, suffix=suffix, output_path=out_path))
    return written
