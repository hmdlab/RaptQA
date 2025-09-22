"""Helpers for applying log transforms to read-count CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd


def log_transform_read_counts(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    column: str = "read_counts",
    overwrite: bool = True,
) -> List[Path]:
    """Apply ``log1p`` to the specified column in every CSV under ``input_dir``.

    Parameters
    ----------
    input_dir:
        Directory containing CSV files to transform.
    output_dir:
        Destination directory for the transformed CSV files.
    column:
        Name of the column that stores raw read counts.
    overwrite:
        When ``True`` existing files in ``output_dir`` will be replaced.

    Returns
    -------
    list of :class:`pathlib.Path`
        Paths to the transformed CSV files.
    """

    src = Path(input_dir)
    dst = Path(output_dir)
    if not src.is_dir():  # pragma: no cover - defensive check
        raise FileNotFoundError(f"Input directory does not exist: {src}")

    dst.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    for csv_path in sorted(src.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if column not in df.columns:
            # Mirror legacy behaviour: skip files without the requested column.
            continue

        df[column] = np.log1p(df[column])
        out_path = dst / csv_path.name
        if not overwrite and out_path.exists():  # pragma: no cover - optional
            continue
        df.to_csv(out_path, index=False)
        written.append(out_path)

    return written
