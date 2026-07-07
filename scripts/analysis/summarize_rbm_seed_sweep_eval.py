#!/usr/bin/env python3
"""Summarize RBM training-seed sweep evaluation outputs into a seed-level table.

This script parses `evaluation_summary.txt` produced by `selex_rbm.cli.eval` for
each training seed and writes:
  - rbm_seed_sweep_summary.csv    (one row per training seed)
  - rbm_seed_sweep_aggregate.csv  (mean/std across seeds)
  - rbm_seed_sweep_deltas.png     (quick visual: multi-β minus single-β deltas)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_SEEDS_10 = [27182818, 31415926, 16180339, 123, 456, 789, 1337, 4242, 9001, 10007]


@dataclass(frozen=True)
class MeanMetrics:
    recon_uw: float
    recon_w: float
    pseudo_nll_uw: float
    pseudo_nll_w: float
    ais_nll_uw_mean: float
    ais_nll_uw_std: float
    ais_nll_w: float


@dataclass(frozen=True)
class NovelStats:
    unique: int
    generated: int
    ratio: float


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_RE_AIS = re.compile(rf"(?P<mean>{_FLOAT})(?:\s*±\s*(?P<std>{_FLOAT}))?$")


def _parse_float_or_nan(value: str) -> float:
    value = value.strip()
    if value.lower() in {"n/a", "na", ""}:
        return math.nan
    return float(value)


def _parse_ais_cell(cell: str) -> tuple[float, float]:
    cell = cell.strip()
    if cell.lower() in {"n/a", "na", ""}:
        return (math.nan, math.nan)
    m = _RE_AIS.match(cell)
    if not m:
        return (math.nan, math.nan)
    mean = float(m.group("mean"))
    std = float(m.group("std")) if m.group("std") is not None else math.nan
    return (mean, std)


def _extract_mean_table(text: str) -> dict[str, MeanMetrics]:
    rows: dict[str, MeanMetrics] = {}
    lines = text.splitlines()
    for line in lines:
        if not (line.startswith("Single-") or line.startswith("Multi-")):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 7:
            continue
        label = parts[0]
        recon_uw = _parse_float_or_nan(parts[1])
        recon_w = _parse_float_or_nan(parts[2])
        pseudo_uw = _parse_float_or_nan(parts[3])
        pseudo_w = _parse_float_or_nan(parts[4])
        ais_uw_mean, ais_uw_std = _parse_ais_cell(parts[5])
        ais_w = _parse_float_or_nan(parts[6])
        rows[label] = MeanMetrics(
            recon_uw=recon_uw,
            recon_w=recon_w,
            pseudo_nll_uw=pseudo_uw,
            pseudo_nll_w=pseudo_w,
            ais_nll_uw_mean=ais_uw_mean,
            ais_nll_uw_std=ais_uw_std,
            ais_nll_w=ais_w,
        )
    if "Single-β" not in rows or "Multi-β" not in rows:
        raise ValueError("Failed to parse mean-metrics table (missing Single-β or Multi-β rows).")
    return rows


_RE_NOVEL = re.compile(
    rf"^\s*(?P<which>single-β|multi-β)\s+RBM:\s+"
    rf"(?P<unique>\d+)\s+unique\s+/\s+(?P<gen>\d+)\s+generated\s+"
    rf"\((?P<ratio>{_FLOAT})\)\s*$",
    re.IGNORECASE,
)


def _extract_novel_stats(text: str) -> dict[str, NovelStats]:
    stats: dict[str, NovelStats] = {}
    for line in text.splitlines():
        m = _RE_NOVEL.match(line)
        if not m:
            continue
        which = m.group("which").lower()
        stats[which] = NovelStats(
            unique=int(m.group("unique")),
            generated=int(m.group("gen")),
            ratio=float(m.group("ratio")),
        )
    return stats


def _parse_seed_list(raw: str) -> list[int]:
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    return [int(t) for t in tokens]


def _plot_deltas(df: pd.DataFrame, out_png: Path) -> None:
    metrics = [
        ("delta_recon_w", "Δ Recon (w)"),
        ("delta_pseudo_nll_w", "Δ Pseudo-NLL (w)"),
        ("delta_ais_nll_w", "Δ AIS neg-ll (w)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    seeds = df["train_seed"].astype(int).tolist()
    x = range(len(seeds))
    for ax, (col, title) in zip(axes, metrics, strict=True):
        y = df[col].astype(float).to_list()
        ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
        ax.bar(x, y, color="#4C72B0", alpha=0.85)
        ax.set_ylabel(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    axes[-1].set_xticks(list(x))
    axes[-1].set_xticklabels([str(s) for s in seeds], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--eval-root",
        type=Path,
        required=True,
        help="Local root containing per-seed eval outputs (e.g., .../results/eval/training_sweeps).",
    )
    p.add_argument(
        "--seed-dir-prefix",
        type=str,
        default="rapt3_mb",
        help="Prefix for per-seed directories (default: rapt3_mb → rapt3_mb_seed<SEED>_ep20000).",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS_10),
        help="Comma-separated training seeds (default: canonical 10-seed set).",
    )
    p.add_argument(
        "--eval-subdir",
        type=str,
        default="ep19999_topN200_ns5000_ais_c128_i1000_g2_a4.0",
        help="Eval subdir name under each seed directory (default: paper moderate AIS config).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write CSV/PNG outputs.",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    eval_root: Path = args.eval_root
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = _parse_seed_list(args.seeds)
    rows: list[dict[str, object]] = []
    for train_seed in seeds:
        seed_dir = eval_root / f"{args.seed_dir_prefix}_seed{train_seed}_ep20000" / args.eval_subdir
        summary_path = seed_dir / "evaluation_summary.txt"
        if not summary_path.is_file():
            raise SystemExit(
                f"Missing evaluation_summary.txt for seed={train_seed}: {summary_path}"
            )
        text = summary_path.read_text(encoding="utf-8", errors="replace")

        mean = _extract_mean_table(text)
        novel = _extract_novel_stats(text)

        single = mean["Single-β"]
        multi = mean["Multi-β"]
        novel_single = novel.get("single-β", NovelStats(unique=0, generated=0, ratio=math.nan))
        novel_multi = novel.get("multi-β", NovelStats(unique=0, generated=0, ratio=math.nan))

        rows.append(
            {
                "train_seed": int(train_seed),
                "eval_dir": str(seed_dir),
                "single_recon_uw": single.recon_uw,
                "single_recon_w": single.recon_w,
                "single_pseudo_nll_uw": single.pseudo_nll_uw,
                "single_pseudo_nll_w": single.pseudo_nll_w,
                "single_ais_nll_uw_mean": single.ais_nll_uw_mean,
                "single_ais_nll_uw_std": single.ais_nll_uw_std,
                "single_ais_nll_w": single.ais_nll_w,
                "multi_recon_uw": multi.recon_uw,
                "multi_recon_w": multi.recon_w,
                "multi_pseudo_nll_uw": multi.pseudo_nll_uw,
                "multi_pseudo_nll_w": multi.pseudo_nll_w,
                "multi_ais_nll_uw_mean": multi.ais_nll_uw_mean,
                "multi_ais_nll_uw_std": multi.ais_nll_uw_std,
                "multi_ais_nll_w": multi.ais_nll_w,
                "delta_recon_w": multi.recon_w - single.recon_w,
                "delta_pseudo_nll_w": multi.pseudo_nll_w - single.pseudo_nll_w,
                "delta_ais_nll_w": multi.ais_nll_w - single.ais_nll_w,
                "novel_single_unique": novel_single.unique,
                "novel_single_generated": novel_single.generated,
                "novel_single_ratio": novel_single.ratio,
                "novel_multi_unique": novel_multi.unique,
                "novel_multi_generated": novel_multi.generated,
                "novel_multi_ratio": novel_multi.ratio,
            }
        )

    df = pd.DataFrame(rows).sort_values("train_seed").reset_index(drop=True)
    out_summary = output_dir / "rbm_seed_sweep_summary.csv"
    df.to_csv(out_summary, index=False)

    agg_cols = [
        "single_recon_w",
        "single_pseudo_nll_w",
        "single_ais_nll_w",
        "multi_recon_w",
        "multi_pseudo_nll_w",
        "multi_ais_nll_w",
        "delta_recon_w",
        "delta_pseudo_nll_w",
        "delta_ais_nll_w",
        "novel_single_ratio",
        "novel_multi_ratio",
    ]
    agg_rows = []
    for col in agg_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        agg_rows.append(
            {
                "metric": col,
                "mean": float(vals.mean(skipna=True)),
                "std": float(vals.std(skipna=True, ddof=1)),
                "min": float(vals.min(skipna=True)),
                "max": float(vals.max(skipna=True)),
                "n_non_nan": int(vals.notna().sum()),
            }
        )
    out_agg = output_dir / "rbm_seed_sweep_aggregate.csv"
    pd.DataFrame(agg_rows).to_csv(out_agg, index=False)

    out_png = output_dir / "rbm_seed_sweep_deltas.png"
    _plot_deltas(df, out_png)

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eval_root": str(eval_root),
        "eval_subdir": args.eval_subdir,
        "seeds": [int(s) for s in seeds],
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] Wrote: {out_summary}")
    print(f"[OK] Wrote: {out_agg}")
    print(f"[OK] Wrote: {out_png}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
