"""Post-processing helpers for QUBO solver outputs."""

from __future__ import annotations

import heapq
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.utils import strip_gap_characters

from .struct_annotations import StructuralAnnotationProvider

from .solvers import QuboSolution


@dataclass
class ReferenceSequences:
    sequences: List[str]
    rank_map: Dict[str, int]
    count_map: Dict[str, float]


def load_reference_sequences(
    data_source: Path | RnaSeqBetaDataset,
    *,
    target_length: int,
    beta_index: int,
) -> ReferenceSequences:
    if isinstance(data_source, RnaSeqBetaDataset):
        dataset = data_source
    else:
        dataset = RnaSeqBetaDataset(str(data_source))
    round_files = dataset.get_rounds_sorted()
    if not round_files:
        raise RuntimeError(f"No rounds discovered under {dataset.data_dir}")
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


def _iter_sequences_for_round(
    dataset: RnaSeqBetaDataset, round_number: int
) -> Iterator[Tuple[str, float]]:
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


_CHUNK_ENV = "SELEX_RBM_QUBO_CDIST_CHUNK"


def _resolve_cdist_chunk_size() -> int:
    value = os.getenv(_CHUNK_ENV, "2048")
    try:
        size = int(value)
    except ValueError:
        size = 2048
    return max(1, size)


def annotate_nearest_neighbours(
    solutions: Sequence[QuboSolution],
    reference: ReferenceSequences,
    near_k: int,
) -> None:
    if not solutions or not reference.sequences:
        return

    queries = [sol.sequence for sol in solutions]
    ref_sequences = reference.sequences
    candidate_upper = min(max(near_k * 5, 32), len(ref_sequences))
    if candidate_upper == 0:
        return

    max_query_len = max(len(seq) for seq in queries)
    max_ref_len = max(len(seq) for seq in ref_sequences)
    max_possible_dist = max(max_query_len, max_ref_len)
    dtype = np.uint16 if max_possible_dist <= np.iinfo(np.uint16).max else np.uint32
    chunk_size = _resolve_cdist_chunk_size()

    for sol in solutions:
        heap: list[tuple[int, int]] = []  # (-distance, ref_idx)
        distance_by_idx: dict[int, int] = {}
        seq = sol.sequence
        for start in range(0, len(ref_sequences), chunk_size):
            chunk = ref_sequences[start : start + chunk_size]
            distances = cdist(
                [seq],
                chunk,
                scorer=Levenshtein.distance,
                dtype=dtype,
                workers=-1,
            )[0]
            for offset, dist_value in enumerate(distances):
                ref_idx = start + offset
                dist_int = int(dist_value)
                if len(heap) < candidate_upper:
                    heapq.heappush(heap, (-dist_int, ref_idx))
                    distance_by_idx[ref_idx] = dist_int
                elif dist_int < -heap[0][0]:
                    removed = heapq.heapreplace(heap, (-dist_int, ref_idx))
                    distance_by_idx.pop(removed[1], None)
                    distance_by_idx[ref_idx] = dist_int

        if not heap:
            sol.nearest = []
            continue

        candidates = [(-score, idx) for score, idx in heap]
        candidates.sort(
            key=lambda item: (
                item[0],
                reference.rank_map.get(ref_sequences[item[1]], 0),
                ref_sequences[item[1]],
            )
        )
        order = [idx for _, idx in candidates[:near_k]]
        neighbours = []
        for idx in order:
            ref_seq = ref_sequences[idx]
            neighbours.append(
                {
                    "seq": ref_seq,
                    "dist": distance_by_idx.get(idx, int(Levenshtein.distance(seq, ref_seq))),
                    "orig_count": reference.count_map.get(ref_seq, 0.0),
                    "orig_rank": reference.rank_map.get(ref_seq, 0),
                }
            )
        sol.nearest = neighbours


def write_solutions_csv(
    output_dir: Path,
    solutions: Sequence[QuboSolution],
    *,
    near_k: int,
    encoding: str,
    struct_provider: Optional[StructuralAnnotationProvider] = None,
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
    struct_columns: List[str] = []
    if struct_provider is not None:
        struct_columns = [
            "cluster_id",
            "cluster_alignment_path",
            "cluster_alignment_label",
            "msa_alignment",
            "msa_recovered_sequence",
            "msa_low_conf_mask",
            "dot_bracket",
            "consensus_structure",
            "consensus_delta_g",
            "consensus_sci",
        ]
        columns += struct_columns
    for k in range(1, near_k + 1):
        columns += [f"nearest{k}_seq", f"dist{k}", f"orig_count{k}", f"orig_rank{k}"]

    rows: List[Dict[str, object]] = []
    for rank, sol in enumerate(solutions, start=1):
        row: Dict[str, object] = {
            "rank": rank,
            "objective": sol.objective,
            "sequence": strip_gap_characters(sol.sequence),
        }
        for i, bit in enumerate(sol.h_bits):
            row[f"h{i}"] = int(bit)
        row["h_on"] = sol.h_on
        for i, contrib in enumerate(sol.contributions):
            row[f"c{i}"] = float(contrib)
        for idx, neighbour in enumerate(sol.nearest, start=1):
            row[f"nearest{idx}_seq"] = strip_gap_characters(cast(str, neighbour["seq"]))
            row[f"dist{idx}"] = neighbour["dist"]
            row[f"orig_count{idx}"] = neighbour["orig_count"]
            row[f"orig_rank{idx}"] = neighbour["orig_rank"]
        if struct_provider is not None:
            annotations = struct_provider.annotate(sol.sequence)
            for name in struct_columns:
                row[name] = annotations.get(name)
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
