"""Utilities for filtering sampled RNA sequences based on edit distance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
from rapidfuzz.distance import Levenshtein


@dataclass
class SequenceFilterConfig:
    """Configuration payload for sequence diversity filtering."""

    input_csv: Path
    exclude_dist_zero: bool = True
    target_row_name: str = "sequence"
    additional_info_rows: Sequence[str] = field(
        default_factory=lambda: ("objective", "nearest1_seq", "dist1", "orig_rank1")
    )
    initial_sequence_index: int = 1
    distance_threshold: int = 4
    output_filename: str = "filtered_sequences_with_details.csv"
    output_dir: Path | None = None


def load_sequence_filter_config(path: str | Path) -> SequenceFilterConfig:
    """Load :class:`SequenceFilterConfig` from a TOML file."""

    import tomllib

    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    extras: Sequence[str] = tuple(payload.get("additional_info_rows", [])) or (
        "objective",
        "nearest1_seq",
        "dist1",
        "orig_rank1",
    )

    return SequenceFilterConfig(
        input_csv=Path(payload["input_csv"]),
        exclude_dist_zero=bool(payload.get("exclude_dist_zero", True)),
        target_row_name=str(payload.get("target_row_name", "sequence")),
        additional_info_rows=extras,
        initial_sequence_index=int(payload.get("initial_sequence_index", 1)),
        distance_threshold=int(payload.get("distance_threshold", 4)),
        output_filename=str(payload.get("output_filename", "filtered_sequences_with_details.csv")),
        output_dir=(Path(payload["output_dir"]) if payload.get("output_dir") else None),
    )


def _rename_columns(frame: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "original_col_name": "Solution_ID",
        "sequence": "Sequence",
        "objective": "Objective (Energy)",
        "nearest1_seq": "Nearest_Original_Sequence",
        "dist1": "Distance_to_Nearest_Original",
        "orig_rank1": "Original_Count_Rank",
    }
    return frame.rename(columns=mapping)


def filter_sequences(config: SequenceFilterConfig) -> Path:
    """Apply edit-distance filtering to sequences from ``config.input_csv``.

    Returns the path to the generated CSV file.
    """

    df = pd.read_csv(config.input_csv, index_col=0)
    sequences = df.loc[config.target_row_name].dropna().astype(str)

    if config.exclude_dist_zero and "dist1" in df.index:
        dist1 = pd.to_numeric(df.loc["dist1"], errors="coerce")
        zero_cols = dist1[dist1 == 0].index
        if len(zero_cols) > 0:
            sequences = sequences.drop(index=zero_cols, errors="ignore")

    if sequences.empty:
        raise ValueError("No sequences available after applying initial filters.")

    if not 1 <= config.initial_sequence_index <= len(sequences):
        raise ValueError(
            "initial_sequence_index is out of range after filtering: "
            f"{config.initial_sequence_index} not in [1, {len(sequences)}]"
        )

    selected_cols: List[str] = []
    selected_sequences: List[str] = []
    idx0 = config.initial_sequence_index - 1
    init_col = sequences.index[idx0]
    init_seq = sequences.iloc[idx0]
    selected_cols.append(init_col)
    selected_sequences.append(init_seq)

    for col_name, seq_value in sequences.items():
        if col_name == init_col:
            continue
        is_far = all(
            Levenshtein.distance(seq_value, existing) >= config.distance_threshold
            for existing in selected_sequences
        )
        if is_far:
            selected_cols.append(col_name)
            selected_sequences.append(seq_value)

    if not selected_cols:
        raise ValueError("No sequences satisfied the distance criteria.")

    def _collect(col_name: str, seq_value: str) -> Dict[str, object]:
        info: Dict[str, object] = {
            "original_col_name": col_name,
            "sequence": seq_value,
        }
        for row in config.additional_info_rows:
            info[row] = df.loc[row, col_name] if row in df.index else None
        return info

    records = [_collect(col, seq) for col, seq in zip(selected_cols, selected_sequences)]

    frame = pd.DataFrame(records)
    frame = _rename_columns(frame)

    output_dir = config.output_dir or config.input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / config.output_filename
    frame.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


__all__ = [
    "SequenceFilterConfig",
    "load_sequence_filter_config",
    "filter_sequences",
]
