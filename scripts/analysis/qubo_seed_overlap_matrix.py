#!/usr/bin/env python3
"""Compute seed-to-seed overlap (Jaccard / count) for QUBO candidate lists.

Expected directory layout (default):
  <base-dir>/seed<SEED>/qubo_solutions_*.csv

The script finds one QUBO CSV per seed directory (latest mtime) and computes
pairwise overlaps for the requested top-N thresholds.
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


def _find_latest_qubo_csv(seed_dir: Path) -> Path:
    candidates = sorted(seed_dir.glob("qubo_solutions_*.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No qubo_solutions_*.csv under {seed_dir}")
    return candidates[-1]


def _jaccard(a: Sequence[str], b: Sequence[str], *, top_n: int) -> tuple[float, int, int, int]:
    a_slice = list(a[: min(top_n, len(a))])
    b_slice = list(b[: min(top_n, len(b))])
    a_set = set(a_slice)
    b_set = set(b_slice)
    overlap = len(a_set & b_set)
    denom = len(a_set) + len(b_set) - overlap
    j = overlap / denom if denom else 0.0
    return float(j), int(overlap), len(a_set), len(b_set)


def _matrix_df(
    runs: list[SeedRun],
    *,
    top_n: int,
    kind: str,
) -> pd.DataFrame:
    index = [r.seed for r in runs]
    mat = np.zeros((len(runs), len(runs)), dtype=float)
    for i, r_i in enumerate(runs):
        for j, r_j in enumerate(runs):
            if kind == "jaccard":
                mat[i, j] = _jaccard(r_i.sequences, r_j.sequences, top_n=top_n)[0]
            elif kind == "overlap":
                mat[i, j] = _jaccard(r_i.sequences, r_j.sequences, top_n=top_n)[1]
            else:
                raise ValueError(f"Unsupported kind={kind}")
    return pd.DataFrame(mat, index=index, columns=index)


def _pairwise_summary(runs: list[SeedRun], *, top_n: int) -> dict[str, float]:
    vals: list[float] = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            vals.append(_jaccard(runs[i].sequences, runs[j].sequences, top_n=top_n)[0])
    finite = [v for v in vals if math.isfinite(v)]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        required=True,
        help="Directory containing per-seed subdirectories (seed<SEED>/).",
    )
    parser.add_argument(
        "--top-n",
        nargs="+",
        type=int,
        default=[10, 50],
        help="Top-N thresholds (default: 10 50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write overlap matrices + summaries.",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    base_dir: Path = args.base_dir
    if not base_dir.is_dir():
        raise SystemExit(f"Missing base-dir: {base_dir}")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_dirs = sorted([p for p in base_dir.iterdir() if p.is_dir() and p.name.startswith("seed")])
    if not seed_dirs:
        raise SystemExit(f"No seed* directories found under {base_dir}")

    runs: list[SeedRun] = []
    for seed_dir in seed_dirs:
        seed = seed_dir.name.removeprefix("seed")
        csv_path = _find_latest_qubo_csv(seed_dir)
        run = load_qubo_run(csv_path)
        runs.append(SeedRun(seed=seed, csv_path=csv_path, sequences=run.sequences))

    # Stable order by numeric seed when possible.
    def _seed_sort_key(s: str) -> tuple[int, str]:
        try:
            return (0, f"{int(s):020d}")
        except ValueError:
            return (1, s)

    runs = sorted(runs, key=lambda r: _seed_sort_key(r.seed))

    summary_rows: list[dict[str, object]] = []
    for top_n in sorted(set(int(n) for n in args.top_n if int(n) > 0)):
        jac = _matrix_df(runs, top_n=top_n, kind="jaccard")
        ov = _matrix_df(runs, top_n=top_n, kind="overlap")
        jac_path = output_dir / f"jaccard_top{top_n}.csv"
        ov_path = output_dir / f"overlap_top{top_n}.csv"
        jac.to_csv(jac_path, encoding="utf-8")
        ov.to_csv(ov_path, encoding="utf-8")

        pair = _pairwise_summary(runs, top_n=top_n)
        summary_rows.append(
            {
                "top_n": top_n,
                "num_seeds": len(runs),
                "pairwise_jaccard_mean": pair["mean"],
                "pairwise_jaccard_median": pair["median"],
                "pairwise_jaccard_min": pair["min"],
                "pairwise_jaccard_max": pair["max"],
            }
        )
        print(f"Wrote: {jac_path}")
        print(f"Wrote: {ov_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "seed_overlap_summary.csv"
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
