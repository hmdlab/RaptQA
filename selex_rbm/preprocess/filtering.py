"""Utilities for filtering sampled RNA sequences based on edit distance."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd
from rapidfuzz import distance as rf_distance
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein


@dataclass
class SequenceFilterConfig:
    """Configuration payload for sequence diversity filtering."""

    input_csv: Path
    exclude_dist_zero: bool = True
    min_dist_to_original: int = 0
    original_sequences: Sequence[str] | None = None
    target_row_name: str = "sequence"
    additional_info_rows: Sequence[str] = field(
        default_factory=lambda: ("objective", "nearest1_seq", "dist1", "orig_rank1")
    )
    initial_sequence_index: int = 1
    distance_threshold: int = 4
    max_selected: int = 0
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

    original_sequences: Sequence[str] | None = None
    osj = payload.get("original_sequences_json")
    if osj:
        import json as _json

        with Path(osj).open("r", encoding="utf-8") as fh:
            split = _json.load(fh)
        collected: List[str] = []
        for key in ("train_seqs", "test_seqs"):
            collected.extend(str(s).upper().replace("T", "U") for s in split.get(key, []))
        original_sequences = collected or None

    return SequenceFilterConfig(
        input_csv=Path(payload["input_csv"]),
        exclude_dist_zero=bool(payload.get("exclude_dist_zero", True)),
        min_dist_to_original=int(payload.get("min_dist_to_original", 0)),
        original_sequences=original_sequences,
        target_row_name=str(payload.get("target_row_name", "sequence")),
        additional_info_rows=extras,
        initial_sequence_index=int(payload.get("initial_sequence_index", 1)),
        distance_threshold=int(payload.get("distance_threshold", 4)),
        max_selected=int(payload.get("max_selected", 0)),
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


def _normalize_seq(seq: str) -> str:
    return str(seq or "").strip().upper().replace("T", "U")


def _is_long_format_csv(path: Path, target_row_name: str) -> bool:
    header = pd.read_csv(path, nrows=0).columns
    return str(target_row_name) in set(str(c) for c in header)


class _BKTreeNode:
    __slots__ = ("term", "children")

    def __init__(self, term: str) -> None:
        self.term = term
        self.children: Dict[int, "_BKTreeNode"] = {}


class _BKTree:
    """BK-tree for approximate string matching under Levenshtein distance."""

    def __init__(self) -> None:
        self._root: _BKTreeNode | None = None

    def add(self, term: str) -> None:
        term = _normalize_seq(term)
        if not term:
            return
        if self._root is None:
            self._root = _BKTreeNode(term)
            return
        node = self._root
        while True:
            d = int(rf_distance.Levenshtein.distance(term, node.term))
            child = node.children.get(d)
            if child is None:
                node.children[d] = _BKTreeNode(term)
                return
            node = child

    def has_within(self, term: str, max_distance: int) -> bool:
        term = _normalize_seq(term)
        if not term:
            return False
        if self._root is None:
            return False
        max_distance = max(int(max_distance), 0)
        stack = [self._root]
        while stack:
            node = stack.pop()
            d = int(rf_distance.Levenshtein.distance(term, node.term))
            if d <= max_distance:
                return True
            lo = d - max_distance
            hi = d + max_distance
            for cd, child in node.children.items():
                if lo <= cd <= hi:
                    stack.append(child)
        return False


def _iter_long_chunks(input_csv: Path, *, needed_cols: Sequence[str]) -> Iterable[pd.DataFrame]:
    need = set(str(c) for c in needed_cols)

    def _usecols(col: str) -> bool:
        # Handle BOM on the first header field.
        key = str(col).lstrip("\ufeff")
        return key in need

    for chunk in pd.read_csv(
        input_csv,
        usecols=_usecols,
        chunksize=200_000,
        encoding="utf-8-sig",
        dtype=str,
        low_memory=False,
    ):
        # Normalise BOM prefixes if present.
        chunk = chunk.rename(columns=lambda c: str(c).lstrip("\ufeff"))
        yield chunk


def _filter_sequences_long(config: SequenceFilterConfig) -> Path:
    """Apply edit-distance filtering to a long-form CSV (one solution per row)."""

    seq_col = str(config.target_row_name)
    needed = ["rank", seq_col] + list(config.additional_info_rows)

    selected_rows: List[Dict[str, object]] = []
    selected_sequences: List[str] = []

    # initial_sequence_index refers to the candidate stream after initial filters
    candidate_idx = 0

    threshold = int(config.distance_threshold)
    max_near = threshold - 1
    max_selected = max(int(config.max_selected), 0)
    min_dist_to_orig = max(int(config.min_dist_to_original), 0)

    original_set: set[str] = set()
    original_tree = _BKTree()
    if (
        bool(config.exclude_dist_zero) or min_dist_to_orig > 0
    ) and config.original_sequences is not None:
        for seq in config.original_sequences:
            norm = _normalize_seq(seq)
            if not norm:
                continue
            original_set.add(norm)
            if min_dist_to_orig > 0:
                original_tree.add(norm)
    progress_every = 1_000_000

    for chunk in _iter_long_chunks(config.input_csv, needed_cols=needed):
        if seq_col not in chunk.columns:
            raise KeyError(f"Column '{seq_col}' not found in long CSV: {config.input_csv}")

        columns = list(chunk.columns)
        col_idx = {name: i for i, name in enumerate(columns)}
        rank_i = col_idx.get("rank")
        seq_i = col_idx.get(seq_col)
        info_idx = {k: col_idx.get(k) for k in config.additional_info_rows}
        dist_i = (
            col_idx.get("dist1")
            if (bool(config.exclude_dist_zero) or min_dist_to_orig > 0)
            else None
        )

        for row in chunk.itertuples(index=False, name=None):
            seq_raw = row[seq_i] if seq_i is not None else ""
            seq_value = _normalize_seq(seq_raw)
            if not seq_value:
                continue

            dist_value: float | None = None
            if dist_i is not None:
                try:
                    dist_value = float(row[dist_i])
                except Exception:
                    dist_value = None
                if dist_value is not None and math.isnan(dist_value):
                    dist_value = None

            if dist_value is not None:
                if bool(config.exclude_dist_zero) and dist_value == 0.0:
                    continue
                if min_dist_to_orig > 0 and dist_value < float(min_dist_to_orig):
                    continue
            elif bool(config.exclude_dist_zero) or min_dist_to_orig > 0:
                if config.original_sequences is None:
                    # Cannot evaluate novelty constraints; skip to avoid false positives.
                    continue
                if bool(config.exclude_dist_zero) and seq_value in original_set:
                    continue
                if min_dist_to_orig > 0 and original_tree.has_within(
                    seq_value, min_dist_to_orig - 1
                ):
                    continue

            candidate_idx += 1
            if candidate_idx % progress_every == 0:
                print(
                    f"[filter_sequences] scanned={candidate_idx:,} selected={len(selected_rows):,}",
                    flush=True,
                )
            if candidate_idx < int(config.initial_sequence_index):
                continue

            if selected_sequences:
                # Use RapidFuzz's C-accelerated search with early-exit cutoff.
                hit = rf_process.extractOne(
                    seq_value,
                    selected_sequences,
                    scorer=Levenshtein.distance,
                    score_cutoff=max_near,
                    processor=None,
                )
                if hit is not None:
                    continue

            selected_sequences.append(seq_value)

            rank_val = candidate_idx if rank_i is None else row[rank_i]
            rec: Dict[str, object] = {
                "original_col_name": str(rank_val),
                "sequence": seq_value,
            }
            for key in config.additional_info_rows:
                i = info_idx.get(key)
                rec[key] = None if i is None else row[i]
            selected_rows.append(rec)
            if max_selected > 0 and len(selected_rows) >= max_selected:
                break

        if max_selected > 0 and len(selected_rows) >= max_selected:
            break

    if not selected_rows:
        raise ValueError("No sequences satisfied the distance criteria.")

    frame = pd.DataFrame(selected_rows)
    frame = _rename_columns(frame)

    output_dir = config.output_dir or config.input_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / config.output_filename
    frame.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def _filter_sequences_wide(config: SequenceFilterConfig) -> Path:
    df = pd.read_csv(config.input_csv, index_col=0)
    sequences = df.loc[config.target_row_name].dropna().astype(str)

    min_dist_to_orig = max(int(config.min_dist_to_original), 0)
    if (bool(config.exclude_dist_zero) or min_dist_to_orig > 0) and "dist1" in df.index:
        dist1 = pd.to_numeric(df.loc["dist1"], errors="coerce")
        drop_cols = []
        if bool(config.exclude_dist_zero):
            drop_cols.extend(dist1[dist1 == 0].index.tolist())
        if min_dist_to_orig > 0:
            drop_cols.extend(dist1[dist1 < float(min_dist_to_orig)].index.tolist())
        if drop_cols:
            sequences = sequences.drop(index=drop_cols, errors="ignore")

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
    max_selected = max(int(config.max_selected), 0)
    if not (max_selected > 0 and len(selected_cols) >= max_selected):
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
                if max_selected > 0 and len(selected_cols) >= max_selected:
                    break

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


def filter_sequences(config: SequenceFilterConfig) -> Path:
    """Apply edit-distance filtering to sequences from ``config.input_csv``.

    Returns the path to the generated CSV file.
    """
    if _is_long_format_csv(config.input_csv, config.target_row_name):
        return _filter_sequences_long(config)
    return _filter_sequences_wide(config)


__all__ = [
    "SequenceFilterConfig",
    "load_sequence_filter_config",
    "filter_sequences",
]
