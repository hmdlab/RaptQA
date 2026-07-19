#!/usr/bin/env python3
"""Generate a single overlaid inverse-temperature-schedule figure for the three
datasets (Integrin, hFGF9, TG2).

The three targets ran different numbers of SELEX rounds (Integrin R3-6, hFGF9
R1-6, TG2 R0-8) and reach very different final inverse temperatures, so the
previous per-target panels were hard to compare visually. Here every schedule
is drawn on one shared set of axes against the 0-based round index ``r`` so that
the gauge-fixed baseline (``beta_0 = 0``, ``beta_1 = 1``) is aligned across
targets and the differing growth of ``beta_r`` is directly comparable.

The schedule is reconstructed with the exact ``BetaSchedule.forward`` rule
(``betas = [0, 1, 1 + cumsum(softplus(diff_params))]``) from each multi-beta RBM
checkpoint, so no dataset or model instantiation is required.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt


ROOT_DIR = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
FIG_DIR = Path(
    os.environ.get("RAPTQA_FIGURE_DIR", ROOT_DIR / "reproduced_figures" / "manuscript_original")
).resolve()

# (label, checkpoint path, first actual SELEX round used) for each target.
TARGETS = [
    (
        "Integrin \u03b1V\u03b23 (R3\u20136)",
        "paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth",
        3,
        "#0077BB",
        "o",
    ),
    (
        "hFGF9 (R1\u20136)",
        "paper_results/models/RAPT4/multi_beta/checkpoint_epoch_19999.pth",
        1,
        "#009988",
        "s",
    ),
    (
        "TG2 (R0\u20138)",
        "paper_results/models/RAPT1/multi_beta/checkpoint_epoch_19999.pth",
        0,
        "#CC3311",
        "^",
    ),
]


def _set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "sans-serif"],
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "axes.axisbelow": True,
        }
    )


def _betas_from_ckpt(path: Path) -> np.ndarray:
    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    if "beta_schedule.fixed_betas" in sd:
        return sd["beta_schedule.fixed_betas"].detach().cpu().numpy().astype(float)
    dp = sd["beta_schedule.diff_params"].detach().cpu().float().flatten()
    tail = 1.0 + torch.cumsum(F.softplus(dp), dim=0)
    betas = torch.cat([torch.tensor([0.0, 1.0]), tail], dim=0)
    return betas.numpy().astype(float)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=ROOT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    global ROOT_DIR, FIG_DIR
    args = parse_args(argv)
    ROOT_DIR = args.repository_root.resolve()
    FIG_DIR = args.figure_dir.resolve()
    _set_style()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    max_r = 0
    for label, rel_path, first_round, color, marker in TARGETS:
        betas = _betas_from_ckpt(ROOT_DIR / rel_path)
        r = np.arange(len(betas))
        max_r = max(max_r, int(r[-1]))
        ax.plot(
            r,
            betas,
            marker=marker,
            markersize=5.0,
            linewidth=1.6,
            color=color,
            label=label,
        )

    ax.set_xlabel(r"Round index $r$")
    ax.set_ylabel(r"Effective inverse temperature $\beta_r$")
    ax.set_xticks(np.arange(0, max_r + 1))
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.legend(loc="upper left")

    fig.tight_layout()
    out = FIG_DIR / "fig_beta_schedule_overlay.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
