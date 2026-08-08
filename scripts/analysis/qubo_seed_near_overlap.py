#!/usr/bin/env python3
"""Compute "near-overlap" between QUBO candidate sets across seeds via Hamming distance.

Exact Jaccard overlap across training seeds can be extremely strict (often 0),
even when candidate sets share the same motif but differ by a few mutations.
This script provides a softer stability metric:

For each pair of seeds (A, B) and top-N threshold:
  - mean_min_hamming(A,B): average of min Hamming distance from A->B and B->A
  - near_overlap_le_d(A,B): fraction of sequences with a neighbor within distance <= d

Expected directory layout (default):
  <base-dir>/seed<SEED>/qubo_solutions_*.csv

Outputs (under --output-dir):
  - mean_min_hamming_top<N>.csv
  - near_overlap_le<d>_top<N>.csv
  - near_overlap_summary.csv
  - seed_runs.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.qubo_diff import load_qubo_run  # noqa: E402


@dataclass(frozen=True)
class SeedRun:
    seed: str
    csv_path: Path
    sequences: list[str]


_ALPHABET = "ACGU"
_ALPHA_TO_IDX = {c: i for i, c in enumerate(_ALPHABET)}


def _find_latest_qubo_csv(seed_dir: Path) -> Path:
    candidates = sorted(seed_dir.glob("qubo_solutions_*.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No qubo_solutions_*.csv under {seed_dir}")
    return candidates[-1]


def _seed_sort_key(seed: str) -> tuple[int, str]:
    try:
        return (0, f"{int(seed):020d}")
    except ValueError:
        return (1, seed)


def _normalize_seq(seq: str) -> str:
    seq_u = seq.strip().upper().replace("T", "U")
    bad = sorted(set(c for c in seq_u if c not in _ALPHA_TO_IDX))
    if bad:
        raise ValueError(f"Unsupported bases {bad} in sequence: {seq!r}")
    return seq_u


def _encode_seqs(seqs: Sequence[str]) -> np.ndarray:
    if not seqs:
        return np.empty((0, 0), dtype=np.int8)
    norm = [_normalize_seq(s) for s in seqs]
    length = len(norm[0])
    if any(len(s) != length for s in norm):
        raise ValueError("Sequence length mismatch detected.")
    arr = np.empty((len(norm), length), dtype=np.int8)
    for i, s in enumerate(norm):
        arr[i] = np.fromiter((_ALPHA_TO_IDX[c] for c in s), dtype=np.int8, count=length)
    return arr


def _pairwise_hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Encoded sequences must be 2D arrays.")
    if a.shape[1] != b.shape[1]:
        raise ValueError("Sequence length mismatch between A and B.")
    # (N,1,L) != (1,M,L) -> (N,M,L) -> sum over L
    return (a[:, None, :] != b[None, :, :]).sum(axis=2, dtype=np.int16)


def _near_metrics(
    seqs_a: Sequence[str],
    seqs_b: Sequence[str],
    *,
    top_n: int,
    thresholds: Sequence[int],
) -> dict[str, float]:
    a_slice = list(seqs_a[: min(top_n, len(seqs_a))])
    b_slice = list(seqs_b[: min(top_n, len(seqs_b))])
    a_enc = _encode_seqs(a_slice)
    b_enc = _encode_seqs(b_slice)
    if a_enc.size == 0 or b_enc.size == 0:
        raise ValueError("Empty sequence slice encountered.")
    dist = _pairwise_hamming(a_enc, b_enc)
    min_a = dist.min(axis=1)
    min_b = dist.min(axis=0)

    metrics: dict[str, float] = {}
    metrics["mean_min_hamming"] = float(0.5 * (min_a.mean() + min_b.mean()))
    metrics["median_min_hamming"] = float(0.5 * (np.median(min_a) + np.median(min_b)))
    metrics["max_min_hamming"] = float(max(int(min_a.max()), int(min_b.max())))

    for t in thresholds:
        frac_a = float(np.mean(min_a <= t))
        frac_b = float(np.mean(min_b <= t))
        metrics[f"near_overlap_le{t}"] = float(0.5 * (frac_a + frac_b))
    return metrics


def _matrix_df(
    runs: list[SeedRun],
    *,
    top_n: int,
    thresholds: Sequence[int],
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    seeds = [r.seed for r in runs]
    mean_min = np.zeros((len(runs), len(runs)), dtype=np.float64)
    near_mats = {t: np.zeros((len(runs), len(runs)), dtype=np.float64) for t in thresholds}

    for i, r_i in enumerate(runs):
        for j, r_j in enumerate(runs):
            if i == j:
                mean_min[i, j] = 0.0
                for t in thresholds:
                    near_mats[t][i, j] = 1.0
                continue
            m = _near_metrics(r_i.sequences, r_j.sequences, top_n=top_n, thresholds=thresholds)
            mean_min[i, j] = m["mean_min_hamming"]
            for t in thresholds:
                near_mats[t][i, j] = m[f"near_overlap_le{t}"]

    mean_df = pd.DataFrame(mean_min, index=seeds, columns=seeds)
    near_dfs = {t: pd.DataFrame(mat, index=seeds, columns=seeds) for t, mat in near_mats.items()}
    return mean_df, near_dfs


def _pairwise_summary(values: list[float]) -> dict[str, float]:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return {"mean": math.nan, "median": math.nan, "min": math.nan, "max": math.nan}
    arr = np.asarray(finite, dtype=float)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-dir",
        type=Path,
        required=True,
        help="Directory containing per-seed subdirectories (seed<SEED>/).",
    )
    p.add_argument(
        "--top-n",
        nargs="+",
        type=int,
        default=[10, 50],
        help="Top-N thresholds (default: 10 50).",
    )
    p.add_argument(
        "--hamming-thresholds",
        nargs="+",
        type=int,
        default=[1, 2],
        help="Distance thresholds for near-overlap fractions (default: 1 2).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write matrices + summary CSV.",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    base_dir: Path = args.base_dir
    if not base_dir.is_dir():
        raise SystemExit(f"Missing base-dir: {base_dir}")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    thresholds = sorted(set(int(t) for t in args.hamming_thresholds if int(t) >= 0))
    top_ns = sorted(set(int(n) for n in args.top_n if int(n) > 0))
    if not thresholds:
        raise SystemExit("No valid --hamming-thresholds values.")
    if not top_ns:
        raise SystemExit("No valid --top-n values.")

    seed_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("seed")])
    if not seed_dirs:
        raise SystemExit(f"No seed* directories found under {base_dir}")

    runs: list[SeedRun] = []
    for seed_dir in seed_dirs:
        seed = seed_dir.name.removeprefix("seed")
        csv_path = _find_latest_qubo_csv(seed_dir)
        run = load_qubo_run(csv_path)
        runs.append(SeedRun(seed=seed, csv_path=csv_path, sequences=run.sequences))

    runs = sorted(runs, key=lambda r: _seed_sort_key(r.seed))

    summary_rows: list[dict[str, object]] = []
    for top_n in top_ns:
        mean_df, near_dfs = _matrix_df(runs, top_n=top_n, thresholds=thresholds)
        mean_path = output_dir / f"mean_min_hamming_top{top_n}.csv"
        mean_df.to_csv(mean_path, encoding="utf-8")
        print(f"Wrote: {mean_path}")

        for t, df in near_dfs.items():
            out_path = output_dir / f"near_overlap_le{t}_top{top_n}.csv"
            df.to_csv(out_path, encoding="utf-8")
            print(f"Wrote: {out_path}")

        # Pairwise summaries (upper triangle, excluding diagonal)
        def _upper_vals(mat: pd.DataFrame) -> list[float]:
            vals: list[float] = []
            arr = mat.to_numpy(dtype=float)
            for i in range(arr.shape[0]):
                for j in range(i + 1, arr.shape[1]):
                    vals.append(float(arr[i, j]))
            return vals

        mean_sum = _pairwise_summary(_upper_vals(mean_df))
        summary_rows.append(
            {
                "top_n": int(top_n),
                "num_seeds": int(len(runs)),
                "metric": "mean_min_hamming",
                **{f"pairwise_{k}": v for k, v in mean_sum.items()},
            }
        )
        for t, df in near_dfs.items():
            s = _pairwise_summary(_upper_vals(df))
            summary_rows.append(
                {
                    "top_n": int(top_n),
                    "num_seeds": int(len(runs)),
                    "metric": f"near_overlap_le{t}",
                    **{f"pairwise_{k}": v for k, v in s.items()},
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(["top_n", "metric"]).reset_index(drop=True)
    summary_path = output_dir / "near_overlap_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Wrote: {summary_path}")

    runs_path = output_dir / "seed_runs.csv"
    pd.DataFrame([{"seed": r.seed, "csv_path": str(r.csv_path)} for r in runs]).to_csv(
        runs_path, index=False, encoding="utf-8"
    )
    print(f"Wrote: {runs_path}")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
