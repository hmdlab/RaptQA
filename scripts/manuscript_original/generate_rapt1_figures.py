#!/usr/bin/env python3
"""Run the preserved TG2 manuscript figure workflow."""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from rapidfuzz import process as rf_process
from rapidfuzz.distance import Levenshtein
from scipy.stats import wilcoxon

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.eval.metrics import (
    compute_ais_log_likelihood_temperature_annealing,
    compute_beta_metrics,
    compute_single_metrics,
)
from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM

from generate_paper_figures import (
    _COLOR_SINGLE,
    _COLOR_MULTI,
    _COLOR_TRAIN,
    _COLOR_TEST,
    _COLOR_RANDOM,
    _set_matplotlib_style,
    _savefig,
    _load_single_beta_rbm,
    _load_multi_beta_rbm,
    _normalise_recon_error,
    _one_hot_from_sequence,
)

ROOT_DIR = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
MANUSCRIPT_DIR = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", ROOT_DIR)).resolve()
FIG_DIR = Path(
    os.environ.get("RAPTQA_FIGURE_DIR", ROOT_DIR / "reproduced_figures" / "manuscript_original")
).resolve()
SOURCE_DIR = ROOT_DIR


def _resolve_rapt1_model_dir() -> Path:
    candidates = [
        SOURCE_DIR / "artifacts" / "model_data" / "RAPT1",
        SOURCE_DIR / "paper_results" / "RAPT1",
        SOURCE_DIR / "paper_results" / "models" / "RAPT1",
    ]
    for candidate in candidates:
        if (candidate / "multi_beta" / "checkpoint_epoch_19999.pth").is_file() and (
            candidate / "single_beta" / "single_beta_checkpoint_epoch_19999.pth"
        ).is_file():
            return candidate
    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(f"RAPT1 model artifacts were not found in:\n{checked}")


@dataclass(frozen=True)
class Rapt1AnalysisArtifacts:
    data_dir: Path
    split_json: Path
    multi_ckpt: Path
    single_ckpt: Path


def _rapt1_analysis_artifacts() -> Rapt1AnalysisArtifacts:
    model_dir = _resolve_rapt1_model_dir()
    return Rapt1AnalysisArtifacts(
        data_dir=SOURCE_DIR / "selex_data" / "RAPT1" / "processed" / "counts",
        split_json=SOURCE_DIR / "selex_data" / "RAPT1" / "metadata" / "split_info.json",
        multi_ckpt=model_dir / "multi_beta" / "checkpoint_epoch_19999.pth",
        single_ckpt=model_dir / "single_beta" / "single_beta_checkpoint_epoch_19999.pth",
    )


def generate_energy_distributions_rapt1(
    art: Rapt1AnalysisArtifacts, *, device: torch.device
) -> None:
    dataset = RnaSeqBetaDataset(str(art.data_dir))
    model = _load_multi_beta_rbm(art.multi_ckpt, device=device)

    split = shared_utils.load_or_prepare_split(
        dataset,
        art.split_json,
        test_fraction=0.0,
        random_seed=0,
    )
    train_mask = np.zeros(len(dataset), dtype=bool)
    test_mask = np.zeros(len(dataset), dtype=bool)
    train_mask[np.asarray(split.train_indices, dtype=int)] = True
    test_mask[np.asarray(split.test_indices, dtype=int)] = True

    bidx = dataset.bidx_cpu.numpy()
    rounds = dataset.get_rounds_sorted()
    betas = model.beta_schedule().detach().cpu().numpy()

    rng = np.random.default_rng(1234)
    max_samples = 2500
    random_samples = 2500
    bins = 50

    for beta_idx, round_num in enumerate(rounds):
        mask_train = train_mask & (bidx == beta_idx)
        mask_test = test_mask & (bidx == beta_idx)
        idx_train = np.where(mask_train)[0]
        idx_test = np.where(mask_test)[0]

        if idx_train.size > max_samples:
            idx_train = rng.choice(idx_train, size=max_samples, replace=False)
        if idx_test.size > max_samples:
            idx_test = rng.choice(idx_test, size=max_samples, replace=False)

        v_train = dataset.onehot_cpu[idx_train].to(device)
        v_test = dataset.onehot_cpu[idx_test].to(device)

        beta_tensor_train = torch.full(
            (v_train.size(0),), beta_idx, dtype=torch.long, device=device
        )
        beta_tensor_test = torch.full((v_test.size(0),), beta_idx, dtype=torch.long, device=device)

        with torch.no_grad():
            e_train = (
                model.free_energy(v_train, beta_tensor_train).cpu().numpy()
                if v_train.size(0) > 0
                else np.array([])
            )
            e_test = (
                model.free_energy(v_test, beta_tensor_test).cpu().numpy()
                if v_test.size(0) > 0
                else np.array([])
            )

            v_rand = torch.zeros(random_samples, dataset.get_mode_length(), 4, device=device)
            cats = torch.randint(4, (random_samples, dataset.get_mode_length()), device=device)
            v_rand.scatter_(2, cats.unsqueeze(-1), 1.0)
            v_rand = v_rand.view(random_samples, dataset.get_mode_length() * 4)
            beta_tensor_rand = torch.full(
                (random_samples,), beta_idx, dtype=torch.long, device=device
            )
            e_rand = model.free_energy(v_rand, beta_tensor_rand).cpu().numpy()

        all_data = np.concatenate([e for e in [e_train, e_test, e_rand] if e.size > 0])
        lo, hi = float(all_data.min()), float(all_data.max())
        if lo == hi:
            lo -= 0.5
            hi += 0.5
        bins_edges = np.linspace(lo, hi, bins + 1)

        fig, ax = plt.subplots(figsize=(5.4, 4.0))
        if e_train.size:
            ax.hist(
                e_train,
                bins=bins_edges,
                weights=np.ones_like(e_train) * 100.0 / max(1, e_train.size),
                alpha=0.65,
                label="Train",
                color=_COLOR_TRAIN,
                edgecolor="white",
                linewidth=0.3,
            )
        if e_test.size:
            ax.hist(
                e_test,
                bins=bins_edges,
                weights=np.ones_like(e_test) * 100.0 / max(1, e_test.size),
                alpha=0.65,
                label="Test",
                color=_COLOR_TEST,
                edgecolor="white",
                linewidth=0.3,
            )
        if e_rand.size:
            ax.hist(
                e_rand,
                bins=bins_edges,
                weights=np.ones_like(e_rand) * 100.0 / max(1, e_rand.size),
                alpha=0.55,
                label="Random",
                color=_COLOR_RANDOM,
                edgecolor="white",
                linewidth=0.3,
            )

        ax.set_xlabel("Free energy")
        ax.set_ylabel("Percentage (%)")
        ax.legend(loc="upper left")

        out = FIG_DIR / f"fig_energy_hist_RAPT1_round{round_num}.pdf"
        _savefig(fig, out)


def generate_model_comparison_rapt1(art: Rapt1AnalysisArtifacts, *, device: torch.device) -> None:
    dataset = RnaSeqBetaDataset(str(art.data_dir))
    num_betas = dataset.get_num_betas()
    rounds = dataset.get_rounds_sorted()
    final_beta_idx = num_betas - 1

    split = shared_utils.load_or_prepare_split(
        dataset,
        art.split_json,
        test_fraction=0.0,
        random_seed=0,
    )
    final_round_test = [
        idx for idx in split.test_indices if dataset.get_full_record(int(idx))[1] == final_beta_idx
    ]
    if not final_round_test:
        raise RuntimeError("No test sequences found for final round (RAPT1).")

    weights = [(idx, float(dataset.get_full_record(int(idx))[2])) for idx in final_round_test]
    top_indices = [idx for idx, c in sorted(weights, key=lambda x: x[1], reverse=True) if c >= 5.0]

    rc = np.asarray([dataset.get_full_record(int(i))[2] for i in top_indices], dtype=np.float64)
    v = torch.stack([dataset.get_full_record(int(i))[0] for i in top_indices], dim=0).to(device)
    b = torch.tensor(
        [dataset.get_full_record(int(i))[1] for i in top_indices],
        dtype=torch.long,
        device=device,
    )
    D = dataset.get_mode_length()

    torch.manual_seed(1234)
    np.random.seed(1234)

    single = _load_single_beta_rbm(art.single_ckpt, device=device)
    multi = _load_multi_beta_rbm(art.multi_ckpt, device=device)

    recon_single_raw, _ = compute_single_metrics(single, v, reduction="none")
    recon_multi_raw, _ = compute_beta_metrics(multi, v, b, reduction="none")

    recon_single = _normalise_recon_error(recon_single_raw, seq_len=D)
    recon_multi = _normalise_recon_error(recon_multi_raw, seq_len=D)

    ais_chains = 50
    ais_intermediates = 1000
    ais_gibbs_steps = 2
    ais_alpha = 4.0

    ll_single, sem_logZ_single = compute_ais_log_likelihood_temperature_annealing(
        single,
        v,
        None,
        ais_chains,
        ais_intermediates,
        ais_gibbs_steps,
        ais_alpha,
        device,
    )
    ll_multi, sem_logZ_multi = compute_ais_log_likelihood_temperature_annealing(
        multi,
        v,
        b,
        ais_chains,
        ais_intermediates,
        ais_gibbs_steps,
        ais_alpha,
        device,
    )

    nll_single = (-ll_single.detach().cpu().numpy()) / D
    nll_multi = (-ll_multi.detach().cpu().numpy()) / D

    x = np.log10(rc + 1.0)
    x_left = x - 0.02
    x_right = x + 0.02

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(
        x_left,
        recon_single,
        s=26,
        alpha=0.75,
        color=_COLOR_SINGLE,
        label="Single-β RBM",
    )
    ax.scatter(x_right, recon_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("Reconstruction error (Hamming / nt)")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_vs_rc_RAPT1.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(x_left, nll_single, s=26, alpha=0.75, color=_COLOR_SINGLE, label="Single-β RBM")
    ax.scatter(x_right, nll_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("AIS NLL / nt")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_vs_rc_RAPT1.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.scatter(
        recon_single,
        recon_multi,
        s=34,
        alpha=0.8,
        c=x,
        cmap="viridis",
        edgecolors="white",
        linewidths=0.4,
    )
    lim_lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    lim_hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot(
        [lim_lo, lim_hi],
        [lim_lo, lim_hi],
        linestyle="--",
        color="#444444",
        linewidth=1.0,
    )
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Reconstruction error (single-β)")
    ax.set_ylabel("Reconstruction error (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_direct_RAPT1.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.scatter(
        nll_single,
        nll_multi,
        s=34,
        alpha=0.8,
        c=x,
        cmap="viridis",
        edgecolors="white",
        linewidths=0.4,
    )
    lim_lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    lim_hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot(
        [lim_lo, lim_hi],
        [lim_lo, lim_hi],
        linestyle="--",
        color="#444444",
        linewidth=1.0,
    )
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("AIS NLL/nt (single-β)")
    ax.set_ylabel("AIS NLL/nt (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_direct_RAPT1.pdf")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    global FIG_DIR
    args = parse_args(argv)
    FIG_DIR = args.figure_dir.resolve()
    _set_matplotlib_style()
    device = torch.device("cpu")
    art = _rapt1_analysis_artifacts()
    generate_energy_distributions_rapt1(art, device=device)
    generate_model_comparison_rapt1(art, device=device)


if __name__ == "__main__":
    main()
