"""Utilities for comparing RBM sampling outputs across modes."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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


def load_reference_counts(csv_path: Path) -> Dict[str, float]:
    """Load round reference counts (Aptamer_sequence/read_counts columns)."""

    counts: Dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if not {"Aptamer_sequence", "read_counts"}.issubset(reader.fieldnames or {}):
            raise ValueError(f"{csv_path.name}: missing Aptamer_sequence/read_counts columns")
        for row in reader:
            seq = str(row["Aptamer_sequence"]).upper().replace("T", "U").strip()
            counts[seq] = counts.get(seq, 0.0) + float(row["read_counts"])
    return counts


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
    gibbs_reference_coverage: Optional[float]
    annealing_reference_coverage: Optional[float]
    kl_divergence: Optional[float]


def compare_top_sequences(
    gibbs: TopSamples,
    annealing: TopSamples,
    top_x: int,
    *,
    reference_counts: Optional[Dict[str, float]] = None,
    kl_epsilon: float = 1e-9,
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

    # Reference coverage (fraction of round read counts captured)
    gibbs_cov = anneal_cov = None
    if reference_counts:
        total_ref = float(sum(reference_counts.values())) or 1.0
        gibbs_cov = sum(reference_counts.get(seq, 0.0) for seq in gibbs_map) / total_ref
        anneal_cov = sum(reference_counts.get(seq, 0.0) for seq in annealing_map) / total_ref

    # KL divergence between normalized count distributions
    kl_value = None
    if gibbs_map and annealing_map:
        all_sequences = sorted(set(gibbs_map) | set(annealing_map))
        smoothing = kl_epsilon * len(all_sequences)
        gibbs_norm = float(sum(gibbs_map.values())) + smoothing
        anneal_norm = float(sum(annealing_map.values())) + smoothing
        kl_value = 0.0
        for seq in all_sequences:
            p = (gibbs_map.get(seq, 0) + kl_epsilon) / gibbs_norm
            q = (annealing_map.get(seq, 0) + kl_epsilon) / anneal_norm
            kl_value += p * (log(p) - log(q))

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
        gibbs_reference_coverage=gibbs_cov,
        annealing_reference_coverage=anneal_cov,
        kl_divergence=kl_value,
    )


__all__ = [
    "SamplingComparison",
    "compare_top_sequences",
    "load_top_sequences",
    "load_reference_counts",
]
