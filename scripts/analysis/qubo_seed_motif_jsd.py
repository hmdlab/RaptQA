#!/usr/bin/env python3
"""Compute seed-to-seed PWM motif divergence (JSD) for QUBO candidate lists.

Given a directory layout like:
  <base-dir>/seed<SEED>/qubo_solutions_*.csv

This script loads the latest QUBO CSV per seed directory, extracts the top-N
sequences, converts them into a per-position nucleotide PWM, and reports
pairwise Jensen–Shannon divergence (JSD) between PWMs as a stability metric.

Outputs (under --output-dir):
  - pwm_jsd_top<N>.csv                  (pairwise JSD matrix)
  - pwm_jsd_top<N>_heatmap.png          (heatmap for the largest requested N)
  - pwms_top<N>.npz                     (PWMs + seed labels for the largest N)
  - pwm_jsd_summary_multi.csv           (pairwise stats for all requested Ns)
  - pwm_jsd_summary.csv                 (same stats + seq_length for largest N)
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.analysis.qubo_diff import load_qubo_run  # noqa: E402


_ALPHABET = "ACGU"
_ALPHA_TO_IDX = {c: i for i, c in enumerate(_ALPHABET)}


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


def _normalize_sequence(seq: str) -> str:
    seq_u = seq.strip().upper().replace("T", "U")
    if any(c not in _ALPHA_TO_IDX for c in seq_u):
        bad = sorted(set(c for c in seq_u if c not in _ALPHA_TO_IDX))
        raise ValueError(f"Sequence contains unsupported bases {bad}: {seq!r}")
    return seq_u


def _pwm_from_sequences(sequences: Sequence[str], *, pseudocount: float = 1e-6) -> np.ndarray:
    if not sequences:
        raise ValueError("Empty sequence list.")
    seqs = [_normalize_sequence(s) for s in sequences]
    length = len(seqs[0])
    if any(len(s) != length for s in seqs):
        raise ValueError("Sequence length mismatch detected.")

    pwm = np.full((length, len(_ALPHABET)), float(pseudocount), dtype=np.float64)
    for seq in seqs:
        for pos, base in enumerate(seq):
            pwm[pos, _ALPHA_TO_IDX[base]] += 1.0
    pwm /= pwm.sum(axis=1, keepdims=True)
    return pwm


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise ValueError("Shape mismatch in JSD inputs.")
    if p.ndim != 1:
        raise ValueError("JSD inputs must be 1D distributions.")

    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _pwm_jsd(pwm_a: np.ndarray, pwm_b: np.ndarray) -> float:
    if pwm_a.shape != pwm_b.shape:
        raise ValueError("PWM shape mismatch.")
    jsd_vals = [_jsd(pwm_a[i], pwm_b[i]) for i in range(pwm_a.shape[0])]
    return float(np.mean(jsd_vals)) if jsd_vals else float("nan")


def _seed_sort_key(seed: str) -> tuple[int, str]:
    try:
        return (0, f"{int(seed):020d}")
    except ValueError:
        return (1, seed)


def _pairwise_summary(mat: np.ndarray) -> dict[str, float]:
    vals: list[float] = []
    for i in range(mat.shape[0]):
        for j in range(i + 1, mat.shape[1]):
            vals.append(float(mat[i, j]))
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


def _plot_heatmap(mat: np.ndarray, labels: Sequence[str], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(mat, cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Training seed")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("PWM JSD (mean over positions)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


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
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write matrices/plots.",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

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

    runs = sorted(runs, key=lambda r: _seed_sort_key(r.seed))
    seeds = [r.seed for r in runs]

    top_ns = sorted(set(int(n) for n in args.top_n if int(n) > 0))
    if not top_ns:
        raise SystemExit("No valid --top-n values provided.")

    summary_rows: list[dict[str, object]] = []
    largest_n = max(top_ns)
    largest_pwms: np.ndarray | None = None
    seq_length: int | None = None

    for top_n in top_ns:
        pwms = []
        for r in runs:
            limit = min(top_n, len(r.sequences))
            if limit <= 0:
                raise SystemExit(f"Seed {r.seed} has no sequences in {r.csv_path}")
            pwms.append(_pwm_from_sequences(r.sequences[:limit]))

        pwm_arr = np.stack(pwms, axis=0)  # (S, L, 4)
        if seq_length is None:
            seq_length = int(pwm_arr.shape[1])
        elif int(pwm_arr.shape[1]) != seq_length:
            raise SystemExit("Sequence length mismatch across seeds.")

        mat = np.zeros((len(runs), len(runs)), dtype=np.float64)
        for i in range(len(runs)):
            for j in range(len(runs)):
                mat[i, j] = _pwm_jsd(pwm_arr[i], pwm_arr[j])

        out_csv = output_dir / f"pwm_jsd_top{top_n}.csv"
        pd.DataFrame(mat, index=seeds, columns=seeds).to_csv(out_csv, encoding="utf-8")
        print(f"Wrote: {out_csv}")

        pair = _pairwise_summary(mat)
        summary_rows.append(
            {
                "top_n": int(top_n),
                "num_seeds": int(len(runs)),
                "pairwise_jsd_mean": pair["mean"],
                "pairwise_jsd_median": pair["median"],
                "pairwise_jsd_min": pair["min"],
                "pairwise_jsd_max": pair["max"],
            }
        )

        if top_n == largest_n:
            largest_pwms = pwm_arr
            heatmap_png = output_dir / f"pwm_jsd_top{top_n}_heatmap.png"
            _plot_heatmap(mat, seeds, heatmap_png)
            print(f"Wrote: {heatmap_png}")

            npz_path = output_dir / f"pwms_top{top_n}.npz"
            np.savez_compressed(npz_path, seeds=np.asarray(seeds, dtype=object), pwms=pwm_arr)
            print(f"Wrote: {npz_path}")

    summary_multi = pd.DataFrame(summary_rows).sort_values("top_n").reset_index(drop=True)
    summary_multi_path = output_dir / "pwm_jsd_summary_multi.csv"
    summary_multi.to_csv(summary_multi_path, index=False, encoding="utf-8")
    print(f"Wrote: {summary_multi_path}")

    if seq_length is None:
        raise SystemExit("Failed to infer sequence length.")

    # Keep a single-row summary for the largest N (matches the manuscript artefact pattern).
    largest = summary_multi[summary_multi["top_n"] == largest_n].copy()
    largest.insert(2, "seq_length", int(seq_length))
    summary_path = output_dir / "pwm_jsd_summary.csv"
    largest.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Wrote: {summary_path}")

    runs_path = output_dir / "seed_runs.csv"
    pd.DataFrame([{"seed": r.seed, "csv_path": str(r.csv_path)} for r in runs]).to_csv(
        runs_path, index=False, encoding="utf-8"
    )
    print(f"Wrote: {runs_path}")

    if largest_pwms is None:
        raise SystemExit("Internal error: missing PWM array for largest top_n.")

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
