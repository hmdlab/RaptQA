"""Utilities for comparing RBM sampling outputs across modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import csv

TopSamples = Sequence[Tuple[str, int]]


def load_top_sequences(csv_path: Path, limit: int) -> List[Tuple[str, int]]:
    """Load the first ``limit`` sequences from an exported sampling CSV."""

    rows: List[Tuple[str, int]] = []
    with csv_path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            seq = row.get("sequence")
            count_str = row.get("count")
            if seq is None or count_str is None:
                continue
            rows.append((seq, int(float(count_str))))
            if len(rows) >= limit:
                break
    return rows


@dataclass(frozen=True)
class SamplingComparison:
    overlap_count: int
    overlap_ratio: float
    gibbs_unique: int
    annealing_unique: int
    mean_count_delta: float
    mean_abs_count_delta: float
    gibbs_total_count: int
    annealing_total_count: int
    intersection_details: Dict[str, Dict[str, int]]
    only_gibbs: Dict[str, int]
    only_annealing: Dict[str, int]


def compare_top_sequences(
    gibbs: TopSamples,
    annealing: TopSamples,
    top_x: int,
) -> SamplingComparison:
    """Compare two ordered top-X sample lists."""

    if top_x <= 0:
        raise ValueError("top_x must be positive")

    gibbs = list(gibbs)[:top_x]
    annealing = list(annealing)[:top_x]

    gibbs_map = {seq: count for seq, count in gibbs}
    annealing_map = {seq: count for seq, count in annealing}

    gibbs_total = sum(gibbs_map.values())
    annealing_total = sum(annealing_map.values())

    intersection = gibbs_map.keys() & annealing_map.keys()
    only_gibbs_set = gibbs_map.keys() - annealing_map.keys()
    only_annealing_set = annealing_map.keys() - gibbs_map.keys()

    count_deltas = []
    abs_deltas = []
    details: Dict[str, Dict[str, int]] = {}
    for seq in intersection:
        g_count = gibbs_map[seq]
        a_count = annealing_map[seq]
        delta = g_count - a_count
        count_deltas.append(delta)
        abs_deltas.append(abs(delta))
        details[seq] = {"gibbs": g_count, "annealing": a_count, "delta": delta}

    mean_delta = sum(count_deltas) / len(count_deltas) if count_deltas else 0.0
    mean_abs_delta = sum(abs_deltas) / len(abs_deltas) if abs_deltas else 0.0

    return SamplingComparison(
        overlap_count=len(intersection),
        overlap_ratio=len(intersection) / max(1, top_x),
        gibbs_unique=len(only_gibbs_set),
        annealing_unique=len(only_annealing_set),
        mean_count_delta=mean_delta,
        mean_abs_count_delta=mean_abs_delta,
        gibbs_total_count=gibbs_total,
        annealing_total_count=annealing_total,
        intersection_details=details,
        only_gibbs={seq: gibbs_map[seq] for seq in only_gibbs_set},
        only_annealing={seq: annealing_map[seq] for seq in only_annealing_set},
    )


__all__ = [
    "SamplingComparison",
    "compare_top_sequences",
    "load_top_sequences",
]
