"""Post-processing helpers for QUBO solver outputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from selex_rbm.data import RnaSeqBetaDataset

from .solvers import QuboSolution


@dataclass
class ReferenceSequences:
    sequences: List[str]
    rank_map: Dict[str, int]
    count_map: Dict[str, float]


def load_reference_sequences(
    data_dir: Path, *, target_length: int, beta_index: int
) -> ReferenceSequences:
    dataset = RnaSeqBetaDataset(str(data_dir))
    round_files = dataset.get_rounds_sorted()
    if not round_files:
        raise RuntimeError(f"No rounds discovered under {data_dir}")
    idx = beta_index % len(round_files)
    target_round = round_files[idx]

    counts: Dict[str, float] = {}
    for seq, rc in _iter_sequences_for_round(dataset, target_round):
        if len(seq) == target_length:
            counts[seq] = counts.get(seq, 0.0) + float(rc)

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    rank_map = {seq: i + 1 for i, (seq, _) in enumerate(ranked)}
    sequences = [seq for seq, _ in ranked]
    return ReferenceSequences(sequences=sequences, rank_map=rank_map, count_map=counts)


def _iter_sequences_for_round(dataset: RnaSeqBetaDataset, round_number: int):
    bidx_to_round = dataset.get_rounds_sorted()
    target_indices = [
        idx
        for idx in range(len(dataset))
        if bidx_to_round[dataset.get_full_record(idx)[1]] == round_number
    ]
    for idx in target_indices:
        one_hot, _, rc, seq_id = dataset.get_full_record(idx)
        seq = dataset.id_to_seq[seq_id]
        yield seq, rc


def annotate_nearest_neighbours(
    solutions: Sequence[QuboSolution],
    reference: ReferenceSequences,
    near_k: int,
) -> None:
    if not solutions or not reference.sequences:
        return

    queries = [sol.sequence for sol in solutions]
    dist_matrix = cdist(queries, reference.sequences, scorer=Levenshtein.distance)

    for row_idx, sol in enumerate(solutions):
        distances = dist_matrix[row_idx]
        candidate_count = min(max(near_k * 5, 32), distances.size)
        idx_small = np.argpartition(distances, candidate_count - 1)[:candidate_count]
        lex_order = np.lexsort(
            (
                [reference.sequences[i] for i in idx_small],
                [reference.rank_map[reference.sequences[i]] for i in idx_small],
                distances[idx_small],
            )
        )
        order = idx_small[lex_order][:near_k]
        neighbours = []
        for idx in order:
            seq = reference.sequences[idx]
            neighbours.append(
                {
                    "seq": seq,
                    "dist": int(distances[idx]),
                    "orig_count": reference.count_map.get(seq, 0.0),
                    "orig_rank": reference.rank_map.get(seq, 0),
                }
            )
        sol.nearest = neighbours


def write_solutions_csv(
    output_dir: Path,
    solutions: Sequence[QuboSolution],
    *,
    near_k: int,
    encoding: str,
) -> Path:
    if not solutions:
        raise ValueError("No solutions to persist.")

    H = len(solutions[0].h_bits)
    columns = (
        ["rank", "objective", "sequence"]
        + [f"h{i}" for i in range(H)]
        + ["h_on"]
        + [f"c{i}" for i in range(H)]
    )
    for k in range(1, near_k + 1):
        columns += [f"nearest{k}_seq", f"dist{k}", f"orig_count{k}", f"orig_rank{k}"]

    rows: List[Dict[str, object]] = []
    for rank, sol in enumerate(solutions, start=1):
        row: Dict[str, object] = {
            "rank": rank,
            "objective": sol.objective,
            "sequence": sol.sequence,
        }
        for i, bit in enumerate(sol.h_bits):
            row[f"h{i}"] = int(bit)
        row["h_on"] = sol.h_on
        for i, contrib in enumerate(sol.contributions):
            row[f"c{i}"] = float(contrib)
        for idx, neighbour in enumerate(sol.nearest, start=1):
            row[f"nearest{idx}_seq"] = neighbour["seq"]
            row[f"dist{idx}"] = neighbour["dist"]
            row[f"orig_count{idx}"] = neighbour["orig_count"]
            row[f"orig_rank{idx}"] = neighbour["orig_rank"]
        rows.append(row)

    df = pd.DataFrame(rows, columns=columns)
    df = df.set_index("rank").T
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"qubo_solutions_{timestamp}.csv"
    df.to_csv(csv_path, encoding=encoding)
    return csv_path


__all__ = [
    "ReferenceSequences",
    "load_reference_sequences",
    "annotate_nearest_neighbours",
    "write_solutions_csv",
]
