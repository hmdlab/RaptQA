#!/usr/bin/env python3
"""Generate the current main-text and supplementary SPR response figures.

For each candidate group, the plot compares `objective_checkpoint_rescore`
with single-concentration relative binding and colors points by `distance_all`.
The reported-value provenance columns are retained in the input but are not
used as plotting variables.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from scipy.stats import spearmanr
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPOSITORY_ROOT = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
DEFAULT_CSV = (
    REPOSITORY_ROOT / "paper_results" / "source_data" / "spr" / "candidate_source_data.csv"
)
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "reproduced_figures" / "manuscript_original"

# Main-text panels: Integrin and hFGF9 SQBM+ candidates.
MAIN_PANELS = [
    ("Integrin alphaVbeta3", "SQBM+", r"(a) Integrin $\alpha_V\beta_3$ (SQBM+)"),
    ("hFGF9", "SQBM+", "(b) hFGF9 (SQBM+)"),
]
# Supplementary panels: the two TG2 candidate sets.
TG2_PANELS = [
    ("TG2", "SQBM+", "(a) TG2 (SQBM+)"),
    ("TG2", "Fixstars Amplify AE", "(b) TG2 (Fixstars Amplify AE)"),
]


def load(csv_path: Path):
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for r in rows:
        groups.setdefault((r["target"], r["solver"]), []).append(r)
    return groups


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=DEFAULT_CSV,
        help="canonical SPR candidate source-data CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for fig_spr_main.pdf and fig_spr_tg2_supp.pdf",
    )
    return parser.parse_args(argv)


def render(groups, panels, output: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.8))
    axes = axes.ravel()
    sc = None
    for ax, (target, solver, title) in zip(axes, panels, strict=True):
        rs = groups[(target, solver)]
        x = [float(r["objective_checkpoint_rescore"]) for r in rs]
        y = [float(r["relative_binding_reported_percent"]) for r in rs]
        d = [float(r["distance_all"]) for r in rs]
        pos = [r["response_positive"].strip().lower() == "true" for r in rs]
        cid = [r["candidate_id"] for r in rs]

        # response criterion and zero baseline
        ax.axhline(0.0, color="0.6", lw=0.8, zorder=1)
        ax.axhline(10.0, color="#c0392b", lw=1.0, ls="--", zorder=1)

        sc = ax.scatter(
            x, y, c=d, cmap="viridis", vmin=0, vmax=9, s=60, edgecolors="none", zorder=3
        )
        # highlight response-positive candidates with a black ring
        px = [x[i] for i in range(len(rs)) if pos[i]]
        py = [y[i] for i in range(len(rs)) if pos[i]]
        ax.scatter(px, py, s=110, facecolors="none", edgecolors="k", linewidths=1.1, zorder=4)

        ax.margins(x=0.18, y=0.14)
        xlo, xhi = ax.get_xlim()
        xmid = 0.5 * (xlo + xhi)

        # annotate: response-positive candidates + Integrin #2 (known positive)
        for i, _ in enumerate(rs):
            boundary = target == "hFGF9" and cid[i] in ("#3", "3")
            note = ""
            if target == "Integrin alphaVbeta3" and cid[i] in ("#2", "2"):
                note = " (=B-PC)"
            if boundary:
                note = " (boundary)"
            if pos[i]:
                # place label left of the point if it sits in the right half
                if x[i] > xmid:
                    dx, ha = -6, "right"
                else:
                    dx, ha = 6, "left"
                ax.annotate(
                    f"{cid[i]}{note}",
                    (x[i], y[i]),
                    textcoords="offset points",
                    xytext=(dx, 4),
                    fontsize=6.5,
                    ha=ha,
                    zorder=5,
                )

        rho, _ = spearmanr(x, y)
        ax.text(
            0.03,
            0.97,
            r"Spearman $\rho$ = %.2f" % rho,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5),
        )
        if target == "TG2" and solver.startswith("Fixstars"):
            ax.text(
                0.03,
                0.03,
                "all candidates: Distance = 0",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7,
                style="italic",
                color="0.3",
            )

        ax.set_title(title, fontsize=9)
        ax.set_xlabel(r"$E_{\mathrm{design}}$ (analytic rescore)", fontsize=8)
        ax.set_ylabel("Relative binding (%)", fontsize=8)
        ax.tick_params(labelsize=7)

    fig.subplots_adjust(left=0.085, right=0.85, top=0.90, bottom=0.20, wspace=0.30)
    # shared colourbar for distance_all in a dedicated axis (no panel overlap)
    cax = fig.add_axes([0.885, 0.20, 0.02, 0.70])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Distance to observed set (all rounds)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # legend for the 10% criterion and positive ring
    handles = [
        Line2D([0], [0], color="#c0392b", ls="--", lw=1.0, label="10% reference line"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="k",
            markersize=8,
            label="above reference line",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.47, 0.005),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print("wrote", output)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    groups = load(args.source_csv)
    render(groups, MAIN_PANELS, args.output_dir / "fig_spr_main.pdf")
    render(groups, TG2_PANELS, args.output_dir / "fig_spr_tg2_supp.pdf")


if __name__ == "__main__":
    main()
