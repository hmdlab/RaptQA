"""Compare QUBO solution CSV artefacts."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass
class NumericSummary:
    min: float | None
    median: float | None
    max: float | None
    mean: float | None


@dataclass
class QuboRunData:
    csv_path: Path
    sequences: list[str]
    objective: np.ndarray
    dist1: np.ndarray | None
    dist2: np.ndarray | None
    orig_rank1: np.ndarray | None
    orig_rank2: np.ndarray | None


@dataclass
class QuboRunStats:
    csv_path: Path
    solution_count: int
    unique_sequence_count: int
    objective: NumericSummary
    dist1: NumericSummary
    dist2: NumericSummary
    orig_rank1: NumericSummary
    orig_rank2: NumericSummary


@dataclass
class SequenceOverlap:
    top_n: int
    overlap_count: int
    baseline_sample_size: int
    candidate_sample_size: int

    def jaccard_index(self) -> float:
        denom = self.baseline_sample_size + self.candidate_sample_size - self.overlap_count
        return self.overlap_count / denom if denom else 0.0


@dataclass
class HammingSummary:
    label: str
    top_n: int
    min_distance: int | None
    median_distance: float | None
    max_distance: int | None


@dataclass
class QuboComparisonResult:
    baseline: QuboRunStats
    candidate: QuboRunStats
    overlaps: list[SequenceOverlap]
    hamming: list[HammingSummary]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "baseline": _stats_to_dict(self.baseline),
            "candidate": _stats_to_dict(self.candidate),
            "overlaps": [
                asdict(item) | {"jaccard": item.jaccard_index()} for item in self.overlaps
            ],
            "hamming": [asdict(item) for item in self.hamming],
        }
        payload["objective_delta"] = _diff_summary(
            self.candidate.objective, self.baseline.objective
        )
        payload["dist1_delta_median"] = _delta(
            self.candidate.dist1.median, self.baseline.dist1.median
        )
        payload["orig_rank1_delta_median"] = _delta(
            self.candidate.orig_rank1.median, self.baseline.orig_rank1.median
        )
        return payload


def load_qubo_run(csv_path: str | Path) -> QuboRunData:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, header=None)
    if df.empty:
        raise ValueError(f"QUBO CSV is empty: {csv_path}")
    df.iloc[0, 0] = str(df.iloc[0, 0]).lstrip("\ufeff")
    df.set_index(0, inplace=True)
    required = {"objective", "sequence"}
    missing = required - set(df.index)
    if missing:
        raise KeyError(f"Missing required rows {missing} in {csv_path}")
    objective = pd.to_numeric(df.loc["objective"], errors="coerce").to_numpy(dtype=float)
    sequences = df.loc["sequence"].astype(str).tolist()

    def _maybe(row: str) -> np.ndarray | None:
        if row not in df.index:
            return None
        return pd.to_numeric(df.loc[row], errors="coerce").to_numpy(dtype=float)

    return QuboRunData(
        csv_path=csv_path,
        sequences=sequences,
        objective=objective,
        dist1=_maybe("dist1"),
        dist2=_maybe("dist2"),
        orig_rank1=_maybe("orig_rank1"),
        orig_rank2=_maybe("orig_rank2"),
    )


def summarise_run(run: QuboRunData) -> QuboRunStats:
    return QuboRunStats(
        csv_path=run.csv_path,
        solution_count=len(run.sequences),
        unique_sequence_count=len(set(run.sequences)),
        objective=_summary(run.objective),
        dist1=_summary(run.dist1),
        dist2=_summary(run.dist2),
        orig_rank1=_summary(run.orig_rank1),
        orig_rank2=_summary(run.orig_rank2),
    )


def compute_top_overlaps(
    baseline: QuboRunData,
    candidate: QuboRunData,
    thresholds: Sequence[int],
) -> list[SequenceOverlap]:
    results: list[SequenceOverlap] = []
    baseline_vals = baseline.sequences
    candidate_vals = candidate.sequences
    for threshold in thresholds:
        b_slice = baseline_vals[: min(threshold, len(baseline_vals))]
        c_slice = candidate_vals[: min(threshold, len(candidate_vals))]
        overlap = len(set(b_slice) & set(c_slice))
        results.append(
            SequenceOverlap(
                top_n=threshold,
                overlap_count=overlap,
                baseline_sample_size=len(b_slice),
                candidate_sample_size=len(c_slice),
            )
        )
    return results


def compute_hamming_summaries(
    baseline: QuboRunData,
    candidate: QuboRunData,
    *,
    top_n: int = 200,
) -> list[HammingSummary]:
    baseline_limit = min(top_n, len(baseline.sequences))
    candidate_limit = min(top_n, len(candidate.sequences))
    baseline_encoded = _encode_sequences(baseline.sequences)
    candidate_encoded = _encode_sequences(candidate.sequences)
    baseline_top = baseline_encoded[:baseline_limit]
    candidate_top = candidate_encoded[:candidate_limit]

    distances_baseline = _min_hamming_distances(baseline_top, candidate_encoded)
    distances_candidate = _min_hamming_distances(candidate_top, baseline_encoded)

    return [
        _distance_summary("baseline_top_to_candidate_all", baseline_limit, distances_baseline),
        _distance_summary("candidate_top_to_baseline_all", candidate_limit, distances_candidate),
    ]


def compare_qubo_runs(
    baseline_csv: str | Path,
    candidate_csv: str | Path,
    *,
    top_thresholds: Sequence[int] = (50, 100, 500, 1000),
    hamming_top: int = 200,
) -> QuboComparisonResult:
    baseline_data = load_qubo_run(baseline_csv)
    candidate_data = load_qubo_run(candidate_csv)
    baseline_stats = summarise_run(baseline_data)
    candidate_stats = summarise_run(candidate_data)
    overlaps = compute_top_overlaps(baseline_data, candidate_data, top_thresholds)
    hamming = compute_hamming_summaries(baseline_data, candidate_data, top_n=hamming_top)
    return QuboComparisonResult(
        baseline=baseline_stats,
        candidate=candidate_stats,
        overlaps=overlaps,
        hamming=hamming,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare two QUBO solution CSV artefacts.")
    parser.add_argument("--baseline", required=True, help="Path to the legacy/baseline QUBO CSV.")
    parser.add_argument("--candidate", required=True, help="Path to the candidate QUBO CSV.")
    parser.add_argument(
        "--top",
        type=int,
        nargs="+",
        default=[50, 100, 500, 1000],
        help="Top-N thresholds used for overlap reporting.",
    )
    parser.add_argument(
        "--hamming-top",
        type=int,
        default=200,
        help="Number of leading sequences to use when computing nearest-neighbour Hamming distances.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the comparison summary as JSON.",
    )
    args = parser.parse_args(argv)

    result = compare_qubo_runs(
        baseline_csv=args.baseline,
        candidate_csv=args.candidate,
        top_thresholds=tuple(sorted(set(args.top))),
        hamming_top=args.hamming_top,
    )
    payload = json.dumps(result.to_dict(), indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload)


def _summary(values: np.ndarray | None) -> NumericSummary:
    if values is None:
        return NumericSummary(None, None, None, None)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return NumericSummary(None, None, None, None)
    return NumericSummary(
        min=float(finite.min()),
        median=float(np.median(finite)),
        max=float(finite.max()),
        mean=float(finite.mean()),
    )


def _encode_sequences(sequences: Sequence[str]) -> np.ndarray:
    if not sequences:
        return np.empty((0, 0), dtype="<U1")
    seq_length = len(sequences[0].strip())
    encoded = np.empty((len(sequences), seq_length), dtype="<U1")
    for idx, seq in enumerate(sequences):
        clean = seq.strip().upper()
        if len(clean) != seq_length:
            raise ValueError("Sequence length mismatch detected in QUBO solutions.")
        encoded[idx] = list(clean)
    return encoded


def _min_hamming_distances(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if source.size == 0 or reference.size == 0:
        return np.empty(0, dtype=int)
    distances = np.empty(source.shape[0], dtype=int)
    for idx, row in enumerate(source):
        diffs = (reference != row).sum(axis=1)
        distances[idx] = int(diffs.min())
    return distances


def _distance_summary(label: str, top_n: int, distances: np.ndarray) -> HammingSummary:
    if distances.size == 0:
        return HammingSummary(
            label=label, top_n=top_n, min_distance=None, median_distance=None, max_distance=None
        )
    return HammingSummary(
        label=label,
        top_n=top_n,
        min_distance=int(distances.min()),
        median_distance=float(np.median(distances)),
        max_distance=int(distances.max()),
    )


def _stats_to_dict(stats: QuboRunStats) -> dict[str, object]:
    return {
        "csv_path": str(stats.csv_path),
        "solution_count": stats.solution_count,
        "unique_sequence_count": stats.unique_sequence_count,
        "objective": asdict(stats.objective),
        "dist1": asdict(stats.dist1),
        "dist2": asdict(stats.dist2),
        "orig_rank1": asdict(stats.orig_rank1),
        "orig_rank2": asdict(stats.orig_rank2),
    }


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a - b)


def _diff_summary(candidate: NumericSummary, baseline: NumericSummary) -> dict[str, float | None]:
    return {
        "min": _delta(candidate.min, baseline.min),
        "median": _delta(candidate.median, baseline.median),
        "max": _delta(candidate.max, baseline.max),
        "mean": _delta(candidate.mean, baseline.mean),
    }


if __name__ == "__main__":
    main()
