#!/usr/bin/env python3
"""Aggregate fairness seed sweep results into summary table.

Reads eval_result.json from each condition × seed directory and produces:
  1. Console summary (mean ± std for each condition)
  2. JSON summary file
  3. LaTeX table fragment for Table S11

Usage:
  python aggregate_fairness_results.py \
      --sweep-dir runs/paper_reinforce_20260303/fairness_seed_sweep \
      --output-dir manuscript/outputs/fairness_seed_sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = [123, 456, 789, 1337, 4242, 9001, 10007, 16180339, 27182818, 31415926]
CONDITIONS = ["r6_h160", "all_h160", "all_h320"]
CONDITION_LABELS = {
    "r6_h160": r"single-$\beta$ (h=160, R6 only)",
    "all_h160": r"single-$\beta$ (h=160, all rounds)",
    "all_h320": r"single-$\beta$ (h=320, all rounds)",
}
CONDITION_HIDDEN_LABEL = {
    "r6_h160": "160",
    "all_h160": "160",
    "all_h320": "320",
}
CONDITION_DATA_LABEL = {
    "r6_h160": r"R6 only",
    "all_h160": r"All rounds",
    "all_h320": r"All rounds",
}


def collect(sweep_dir: Path) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = {c: [] for c in CONDITIONS}
    for cond in CONDITIONS:
        for seed in SEEDS:
            path = sweep_dir / "eval" / cond / f"seed_{seed}" / "eval_result.json"
            if path.exists():
                with open(path) as f:
                    results[cond].append(json.load(f))
    return results


def summarize(results: dict[str, list[dict]]) -> dict[str, dict]:
    summary = {}
    for cond in CONDITIONS:
        entries = results[cond]
        if not entries:
            summary[cond] = {"n_seeds": 0, "status": "no results"}
            continue
        nlls = [e["nll_per_nt"] for e in entries]
        recons = [e["test_recon"] for e in entries]
        summary[cond] = {
            "n_seeds": len(entries),
            "nll_mean": float(np.mean(nlls)),
            "nll_std": float(np.std(nlls)),
            "recon_mean": float(np.mean(recons)),
            "recon_std": float(np.std(recons)),
            "seeds": [e["seed"] for e in entries],
            "nll_values": nlls,
            "recon_values": recons,
        }
    return summary


def print_table(summary: dict[str, dict], mb_nll: float = 0.937, mb_recon: float = 0.198) -> str:
    lines = []
    lines.append("=" * 85)
    lines.append(f"{'Condition':<25} {'Seeds':>5} {'NLL/nt':>18} {'test_recon':>18} {'ΔNLL%':>8}")
    lines.append("-" * 85)
    lines.append(f"{'multi-β (reference)':25s} {'10':>5} " f"{'—':>18s} {'—':>18s} {'base':>8s}")
    for cond in CONDITIONS:
        s = summary[cond]
        if s["n_seeds"] == 0:
            lines.append(f"{cond:25s} {'0':>5}   (no results)")
            continue
        nll_str = f"{s['nll_mean']:.3f} ± {s['nll_std']:.3f}"
        rec_str = f"{s['recon_mean']:.3f} ± {s['recon_std']:.3f}"
        delta_nll = (s["nll_mean"] - mb_nll) / mb_nll * 100
        lines.append(
            f"{cond:25s} {s['n_seeds']:>5d} {nll_str:>18s} {rec_str:>18s} {delta_nll:>+7.0f}%"
        )
    lines.append("=" * 85)
    return "\n".join(lines)


def latex_table(summary: dict[str, dict], mb_nll: float = 0.937, mb_recon: float = 0.198) -> str:
    lines = []
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"\textbf{Condition} & \textbf{Hidden units} & \textbf{Training data} "
        r"& \textbf{test\_recon} & \textbf{NLL/nt} & \textbf{Rel.\ diff.} \\"
    )
    lines.append(r"\midrule")
    lines.append(
        r"multi-$\beta$ RBM (ours) & 160+160 (E+G) & All rounds+$\beta$ "
        r"& \textbf{---} & \textbf{---} & Ref. \\"
    )
    for cond in CONDITIONS:
        s = summary[cond]
        if s["n_seeds"] == 0:
            continue
        label = CONDITION_LABELS[cond]
        h_label = CONDITION_HIDDEN_LABEL[cond]
        d_label = CONDITION_DATA_LABEL[cond]
        recon_str = f"${s['recon_mean']:.3f} \\pm {s['recon_std']:.3f}$"
        nll_str = f"${s['nll_mean']:.3f} \\pm {s['nll_std']:.3f}$"
        delta_recon = (s["recon_mean"] - mb_recon) / mb_recon * 100
        delta_nll = (s["nll_mean"] - mb_nll) / mb_nll * 100
        delta_str = f"+{delta_recon:.0f}\\% / +{delta_nll:.0f}\\%"
        lines.append(
            f"{label} & {h_label} & {d_label} & {recon_str} & {nll_str} & {delta_str} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--mb-nll", type=float, default=None, help="Multi-β reference NLL/nt (10-seed mean)"
    )
    parser.add_argument(
        "--mb-recon", type=float, default=None, help="Multi-β reference recon (10-seed mean)"
    )
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = collect(sweep_dir)
    summary = summarize(results)

    mb_nll = args.mb_nll if args.mb_nll else 0.937
    mb_recon = args.mb_recon if args.mb_recon else 0.198

    table_str = print_table(summary, mb_nll, mb_recon)
    print(table_str)

    # Save JSON
    with open(output_dir / "fairness_seed_sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save LaTeX fragment
    latex = latex_table(summary, mb_nll, mb_recon)
    with open(output_dir / "fairness_table_s11.tex", "w") as f:
        f.write(latex)

    # Save text table
    with open(output_dir / "fairness_seed_sweep_table.txt", "w") as f:
        f.write(table_str)

    print(f"\nSaved to {output_dir}/")
    total = sum(s["n_seeds"] for s in summary.values())
    expected = len(CONDITIONS) * len(SEEDS)
    if total < expected:
        print(f"\n⚠ Only {total}/{expected} eval results found. Some jobs may still be running.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
