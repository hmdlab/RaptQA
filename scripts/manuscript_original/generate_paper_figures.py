#!/usr/bin/env python3
"""Run the preserved Integrin and hFGF9 manuscript figure workflow.

Repository and figure roots are configurable, allowing the archived workflow
to consume released checkpoints or a manuscript analysis tree.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt

from logomaker import Logo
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

# -----------------------------
# Style helpers
# -----------------------------


_COLOR_SINGLE = "#0077BB"  # blue
_COLOR_MULTI = "#EE7733"  # orange
_COLOR_TRAIN = "#0077BB"
_COLOR_TEST = "#EE7733"
_COLOR_RANDOM = "#888888"


def _set_matplotlib_style() -> None:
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
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "legend.frameon": False,
            "axes.grid": False,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.5,
            "axes.axisbelow": True,
        }
    )


def _savefig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# -----------------------------
# Paths / configuration
# -----------------------------


ROOT_DIR = Path(
    os.environ.get("RAPTQA_REPOSITORY_ROOT", Path(__file__).resolve().parents[2])
).resolve()
MANUSCRIPT_DIR = Path(os.environ.get("RAPTQA_MANUSCRIPT_ROOT", ROOT_DIR)).resolve()
FIG_DIR = Path(
    os.environ.get("RAPTQA_FIGURE_DIR", ROOT_DIR / "reproduced_figures" / "manuscript_original")
).resolve()

MODEL_DATA_DIR = ROOT_DIR / "paper_results"
SOURCE_DIR = ROOT_DIR


@dataclass(frozen=True)
class Rapt3Artifacts:
    data_dir: Path
    split_json: Path
    multi_ckpt: Path
    single_ckpt: Path
    qubo_csv: Path


def _rapt3_artifacts() -> Rapt3Artifacts:
    return Rapt3Artifacts(
        data_dir=SOURCE_DIR / "selex_data" / "RAPT3" / "processed" / "counts",
        split_json=SOURCE_DIR / "selex_data" / "RAPT3" / "metadata" / "split_info.json",
        multi_ckpt=MODEL_DATA_DIR
        / "models"
        / "RAPT3"
        / "multi_beta"
        / "checkpoint_epoch_19999.pth",
        single_ckpt=MODEL_DATA_DIR
        / "models"
        / "RAPT3"
        / "single_beta"
        / "single_beta_checkpoint_epoch_19999.pth",
        qubo_csv=MODEL_DATA_DIR / "generated" / "RAPT3_qubo_solutions_20260109_092803.csv",
    )


@dataclass(frozen=True)
class Rapt4Artifacts:
    data_dir: Path
    multi_ckpt: Path


def _rapt4_artifacts() -> Rapt4Artifacts:
    return Rapt4Artifacts(
        data_dir=SOURCE_DIR / "selex_data" / "RAPT4" / "processed" / "counts",
        multi_ckpt=MODEL_DATA_DIR
        / "models"
        / "RAPT4"
        / "multi_beta"
        / "checkpoint_epoch_19999.pth",
    )


@dataclass(frozen=True)
class Rapt4AnalysisArtifacts:
    data_dir: Path
    split_json: Path
    multi_ckpt: Path
    single_ckpt: Path
    qubo_csv: Path


def _rapt4_analysis_artifacts() -> Rapt4AnalysisArtifacts:
    return Rapt4AnalysisArtifacts(
        data_dir=SOURCE_DIR / "selex_data" / "RAPT4" / "processed" / "counts",
        split_json=SOURCE_DIR / "selex_data" / "RAPT4" / "metadata" / "split_info.json",
        multi_ckpt=MODEL_DATA_DIR
        / "models"
        / "RAPT4"
        / "multi_beta"
        / "checkpoint_epoch_19999.pth",
        single_ckpt=MODEL_DATA_DIR
        / "models"
        / "RAPT4"
        / "single_beta"
        / "single_beta_checkpoint_epoch_19999.pth",
        qubo_csv=MODEL_DATA_DIR / "generated" / "RAPT4_qubo_solutions_20260110_140347.csv",
    )


# -----------------------------
# Model loading helpers
# -----------------------------


def _load_single_beta_rbm(path: Path, *, device: torch.device) -> SingleTemperatureRBM:
    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload.get("model_state_dict", payload)
    # Some checkpoints were saved with a `rbm.` prefix.
    state = {str(k).replace("rbm.", "", 1): v for k, v in state.items()}

    if "W" not in state:
        raise KeyError(f"Single-beta checkpoint missing W: {path}")
    D, Q, H = state["W"].shape

    model = SingleTemperatureRBM(D, Q, H).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _infer_num_betas(state_dict: dict) -> int:
    if "beta_schedule.fixed_betas" in state_dict:
        return int(state_dict["beta_schedule.fixed_betas"].shape[0])
    if "beta_schedule.diff_params" in state_dict:
        return int(state_dict["beta_schedule.diff_params"].shape[0] + 2)
    return 1


def _load_multi_beta_rbm(path: Path, *, device: torch.device) -> MultiTemperatureRBM:
    payload = torch.load(path, map_location=device, weights_only=True)
    state = payload.get("model_state_dict", payload)
    D, Q, H = state["W"].shape
    hidden_g = state["U"].shape[2] if "U" in state else H
    num_betas = _infer_num_betas(state)
    model = MultiTemperatureRBM(D, Q, H, num_betas, hidden_units_g=hidden_g).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


# -----------------------------
# Utility helpers
# -----------------------------


def _normalise_recon_error(diff_sum: np.ndarray, *, seq_len: int) -> np.ndarray:
    """Convert L1 diff on one-hot vectors to per-nucleotide Hamming distance.

    For one-hot vectors, a single mismatch at one position flips two entries
    (1->0 and 0->1), contributing 2 to the L1 diff. Therefore:

        Hamming/nt = diff_sum / (2 * D)
    """

    return diff_sum / float(2 * seq_len)


def _one_hot_from_sequence(seq: str, *, alphabet: str = "ACGU") -> np.ndarray:
    seq_u = seq.strip().upper().replace("T", "U")
    base_to_idx = {b: i for i, b in enumerate(alphabet)}
    D = len(seq_u)
    Q = len(alphabet)
    mat = np.zeros((D, Q), dtype=np.float64)
    for i, ch in enumerate(seq_u):
        idx = base_to_idx.get(ch)
        if idx is None:
            raise ValueError(f"Unsupported base '{ch}' in sequence.")
        mat[i, idx] = 1.0
    return mat


def _min_levenshtein_nn_distance(sequences: Sequence[str]) -> np.ndarray:
    """Return nearest-neighbor Levenshtein (edit) distance within ``sequences``.

    Notes
    -----
    - This is used as a direct proxy for *solution diversity* among sampled
      QUBO solutions, aligned with the manuscript's "edit distance" notation.
    - QUBO solutions are fixed-length in this study, but we intentionally use
      Levenshtein distance for a single, consistent edit-distance definition.
    """

    if not sequences:
        return np.asarray([], dtype=np.uint8)

    seqs = [str(s).strip().upper().replace("T", "U") for s in sequences]
    dist_mat = rf_process.cdist(
        seqs,
        seqs,
        scorer=Levenshtein.distance,
        dtype=np.uint8,
        workers=-1,
    )
    np.fill_diagonal(dist_mat, np.uint8(255))
    return dist_mat.min(axis=1).astype(np.uint8)


def _min_levenshtein_to_all_round_observed(
    sequences: Sequence[str], dataset: "RnaSeqBetaDataset"
) -> np.ndarray:
    """Nearest-neighbor Levenshtein distance to the all-round observed set.

    The observed set is the union over *all* rounds of the fixed-length
    (mode-length), T->U-normalised unique sequences, i.e. ``dataset.id_to_seq``.
    This matches the manuscript's definition of ``Distance`` (nearest neighbour
    to the all-round observed set), as opposed to the final-round-only set.
    """

    if not sequences:
        return np.asarray([], dtype=np.int64)

    query = [str(s).strip().upper().replace("T", "U") for s in sequences]
    observed = [str(s).strip().upper().replace("T", "U") for s in dataset.id_to_seq]
    dist_mat = rf_process.cdist(
        query,
        observed,
        scorer=Levenshtein.distance,
        dtype=np.uint16,
        workers=-1,
    )
    return dist_mat.min(axis=1).astype(np.int64)


# -----------------------------
# Figure generators
# -----------------------------


def generate_energy_distributions(art: Rapt3Artifacts, *, device: torch.device) -> None:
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
            e_train = model.free_energy(v_train, beta_tensor_train).cpu().numpy()
            e_test = model.free_energy(v_test, beta_tensor_test).cpu().numpy()
            # Random sequences: sample uniformly in base one-hot space.
            v_rand = torch.zeros(random_samples, dataset.get_mode_length(), 4, device=device)
            cats = torch.randint(4, (random_samples, dataset.get_mode_length()), device=device)
            v_rand.scatter_(2, cats.unsqueeze(-1), 1.0)
            v_rand = v_rand.view(random_samples, dataset.get_mode_length() * 4)
            beta_tensor_rand = torch.full(
                (random_samples,), beta_idx, dtype=torch.long, device=device
            )
            e_rand = model.free_energy(v_rand, beta_tensor_rand).cpu().numpy()

        all_data = np.concatenate([e_train, e_test, e_rand])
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

        out = FIG_DIR / f"fig_energy_hist_RAPT3_round{round_num}.pdf"
        _savefig(fig, out)


def generate_beta_schedule(art: Rapt3Artifacts, *, device: torch.device) -> None:
    dataset = RnaSeqBetaDataset(str(art.data_dir))
    model = _load_multi_beta_rbm(art.multi_ckpt, device=device)

    rounds = dataset.get_rounds_sorted()
    betas = model.beta_schedule().detach().cpu().numpy()
    if len(rounds) != len(betas):
        raise RuntimeError(f"Round count ({len(rounds)}) does not match beta count ({len(betas)}).")

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(
        rounds,
        betas,
        marker="o",
        markersize=4.5,
        linewidth=1.4,
        color=_COLOR_MULTI,
    )

    ax.set_xlabel("Round")
    ax.set_ylabel(r"Effective inverse temperature $\beta_r$")
    ax.set_xticks(rounds)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
    _savefig(fig, FIG_DIR / "fig_beta_schedule_RAPT3.pdf")


def generate_energy_distributions_rapt4(
    art: Rapt4AnalysisArtifacts, *, device: torch.device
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
            e_train = model.free_energy(v_train, beta_tensor_train).cpu().numpy()
            e_test = model.free_energy(v_test, beta_tensor_test).cpu().numpy()
            # Random sequences: sample uniformly in base one-hot space.
            v_rand = torch.zeros(random_samples, dataset.get_mode_length(), 4, device=device)
            cats = torch.randint(4, (random_samples, dataset.get_mode_length()), device=device)
            v_rand.scatter_(2, cats.unsqueeze(-1), 1.0)
            v_rand = v_rand.view(random_samples, dataset.get_mode_length() * 4)
            beta_tensor_rand = torch.full(
                (random_samples,), beta_idx, dtype=torch.long, device=device
            )
            e_rand = model.free_energy(v_rand, beta_tensor_rand).cpu().numpy()

        all_data = np.concatenate([e_train, e_test, e_rand])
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

        out = FIG_DIR / f"fig_energy_hist_RAPT4_round{round_num}.pdf"
        _savefig(fig, out)


def generate_beta_schedule_rapt4(art: Rapt4AnalysisArtifacts, *, device: torch.device) -> None:
    dataset = RnaSeqBetaDataset(str(art.data_dir))
    model = _load_multi_beta_rbm(art.multi_ckpt, device=device)

    rounds = dataset.get_rounds_sorted()
    betas = model.beta_schedule().detach().cpu().numpy()
    if len(rounds) != len(betas):
        raise RuntimeError(f"Round count ({len(rounds)}) does not match beta count ({len(betas)}).")

    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(
        rounds,
        betas,
        marker="o",
        markersize=4.5,
        linewidth=1.4,
        color=_COLOR_MULTI,
    )

    ax.set_xlabel("Round")
    ax.set_ylabel(r"Effective inverse temperature $\beta_r$")
    ax.set_xticks(rounds)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
    _savefig(fig, FIG_DIR / "fig_beta_schedule_RAPT4.pdf")


def generate_model_comparison(art: Rapt3Artifacts, *, device: torch.device) -> None:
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
        raise RuntimeError("No test sequences found for final round.")

    weights = [(idx, float(dataset.get_full_record(int(idx))[2])) for idx in final_round_test]
    # Filter sequences with read count >= 5 in the final round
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

    # AIS parameters (lighter than 10-seed eval: M=50 vs 128 for efficiency)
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

    # Wilcoxon signed-rank test (paired).
    #
    # Use the two-sided paired test reported in the manuscript.
    p_recon = float(wilcoxon(recon_single, recon_multi, alternative="two-sided").pvalue)
    p_nll = float(wilcoxon(nll_single, nll_multi, alternative="two-sided").pvalue)

    # Scatter: metric vs read count (log10)
    x = np.log10(rc + 1.0)
    x_left = x - 0.02
    x_right = x + 0.02

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(x_left, recon_single, s=26, alpha=0.75, color=_COLOR_SINGLE, label="Single-β RBM")
    ax.scatter(x_right, recon_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("Reconstruction error (Hamming / nt)")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_vs_rc.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(x_left, nll_single, s=26, alpha=0.75, color=_COLOR_SINGLE, label="Single-β RBM")
    ax.scatter(x_right, nll_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("AIS NLL / nt")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_vs_rc.pdf")

    # Direct comparison scatter plots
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
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#444444", linewidth=1.0)
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Reconstruction error (single-β)")
    ax.set_ylabel("Reconstruction error (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_direct.pdf")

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
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#444444", linewidth=1.0)
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("AIS NLL/nt (single-β)")
    ax.set_ylabel("AIS NLL/nt (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_direct.pdf")

    # Store the plotted summary values alongside the figure.
    summary = {
        "n_sequences": int(len(top_indices)),
        "round_final": int(rounds[final_beta_idx]),
        "recon_single_mean": float(np.mean(recon_single)),
        "recon_multi_mean": float(np.mean(recon_multi)),
        "ais_nll_single_mean": float(np.mean(nll_single)),
        "ais_nll_multi_mean": float(np.mean(nll_multi)),
        # AIS uncertainty is dominated by partition-function estimation error (SEM logZ).
        "ais_sem_logZ_single_per_nt": float(sem_logZ_single.cpu().item()) / float(D),
        "ais_sem_logZ_multi_per_nt": float(sem_logZ_multi.cpu().item()) / float(D),
        "wilcoxon_p_recon": p_recon,
        "wilcoxon_p_ais": p_nll,
    }
    out_json = FIG_DIR / "fig_model_comp_summary.json"
    # NOTE: pandas' to_json defaults to `double_precision=10`, which rounds very
    # small p-values to 0.0. Use the stdlib json module to preserve scientific
    # notation for tiny values.
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def generate_model_comparison_rapt4(art: Rapt4AnalysisArtifacts, *, device: torch.device) -> None:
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
        raise RuntimeError("No test sequences found for final round (RAPT4).")

    weights = [(idx, float(dataset.get_full_record(int(idx))[2])) for idx in final_round_test]
    # Filter sequences with read count >= 5 in the final round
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

    # AIS parameters (lighter than 10-seed eval: M=50 vs 128 for efficiency)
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

    p_recon = float(wilcoxon(recon_single, recon_multi, alternative="two-sided").pvalue)
    p_nll = float(wilcoxon(nll_single, nll_multi, alternative="two-sided").pvalue)

    # Scatter: metric vs read count (log10)
    x = np.log10(rc + 1.0)
    x_left = x - 0.02
    x_right = x + 0.02

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(x_left, recon_single, s=26, alpha=0.75, color=_COLOR_SINGLE, label="Single-β RBM")
    ax.scatter(x_right, recon_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("Reconstruction error (Hamming / nt)")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_vs_rc_RAPT4.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.scatter(x_left, nll_single, s=26, alpha=0.75, color=_COLOR_SINGLE, label="Single-β RBM")
    ax.scatter(x_right, nll_multi, s=26, alpha=0.75, color=_COLOR_MULTI, label="Multi-β RBM")
    ax.set_xlabel(r"$\log_{10}(\mathrm{read\ count}+1)$")
    ax.set_ylabel("AIS NLL / nt")
    ax.legend(loc="upper right")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_vs_rc_RAPT4.pdf")

    # Direct comparison scatter plots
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
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#444444", linewidth=1.0)
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Reconstruction error (single-β)")
    ax.set_ylabel("Reconstruction error (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_recon_direct_RAPT4.pdf")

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
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color="#444444", linewidth=1.0)
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("AIS NLL/nt (single-β)")
    ax.set_ylabel("AIS NLL/nt (multi-β)")
    cbar = fig.colorbar(ax.collections[0], ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log10(read count + 1)")
    _savefig(fig, FIG_DIR / "fig_model_comp_ais_direct_RAPT4.pdf")

    summary = {
        "n_sequences": int(len(top_indices)),
        "round_final": int(rounds[final_beta_idx]),
        "recon_single_mean": float(np.mean(recon_single)),
        "recon_multi_mean": float(np.mean(recon_multi)),
        "ais_nll_single_mean": float(np.mean(nll_single)),
        "ais_nll_multi_mean": float(np.mean(nll_multi)),
        "ais_sem_logZ_single_per_nt": float(sem_logZ_single.cpu().item()) / float(D),
        "ais_sem_logZ_multi_per_nt": float(sem_logZ_multi.cpu().item()) / float(D),
        "wilcoxon_p_recon": p_recon,
        "wilcoxon_p_ais": p_nll,
    }
    (FIG_DIR / "fig_model_comp_summary_RAPT4.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def generate_qubo_analysis(art: Rapt3Artifacts) -> None:
    df_raw = pd.read_csv(art.qubo_csv, header=None)
    df_raw.iloc[0, 0] = str(df_raw.iloc[0, 0]).lstrip("\ufeff")
    df_raw.set_index(0, inplace=True)

    cols = df_raw.columns[:1000]
    objective = pd.to_numeric(df_raw.loc["objective", cols], errors="coerce").to_numpy()
    sequences = df_raw.loc["sequence", cols].astype(str).to_list()
    nn_dist = _min_levenshtein_nn_distance(sequences)

    # Baseline: best (minimum) objective among *observed* final-round sequences.
    # This matches the semantics of "既知最良配列" in the manuscript context.
    dataset = RnaSeqBetaDataset(str(art.data_dir))
    final_beta_idx = dataset.get_num_betas() - 1
    final_indices = np.where(dataset.bidx_cpu.numpy() == final_beta_idx)[0]

    # Distance to the ALL-round observed set (matches manuscript definition).
    dist1 = _min_levenshtein_to_all_round_observed(sequences, dataset)

    state = torch.load(art.multi_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    W = state["W"].numpy()
    b_v = state["b_v"].numpy()
    b_h = state["b_h"].numpy()

    V = dataset.onehot_cpu[final_indices].numpy().reshape(-1, dataset.get_mode_length(), 4)
    # Vectorized baseline objective over observed final-round sequences.
    S = np.einsum("ndq,dqh->nh", V, W)
    P = S + b_h[None, :]
    baseline_best = float(
        (-(V * b_v[None, :, :]).sum(axis=(1, 2)) - np.where(P > 0, P, 0.0).sum(axis=1)).min()
    )

    # (a) objective histogram
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.hist(objective, bins=40, color="#4C72B0", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(baseline_best, color="#222222", linestyle="--", linewidth=1.2)
    ax.set_xlabel("QUBO objective (lower is better)")
    ax.set_ylabel("Count")
    _savefig(fig, FIG_DIR / "fig_qubo_objective.pdf")

    # (b) novelty (edit distance) distribution
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    dist_vals = dist1[~np.isnan(dist1)].astype(int)
    bins = np.arange(dist_vals.min(), dist_vals.max() + 2) - 0.5
    ax.hist(dist_vals, bins=bins, color="#55A868", alpha=0.9, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Edit distance to nearest observed sequence (all rounds)")
    ax.set_ylabel("Count")
    ax.set_xticks(np.arange(dist_vals.min(), dist_vals.max() + 1))
    _savefig(fig, FIG_DIR / "fig_qubo_dist1.pdf")

    # (c) diversity among sampled solutions
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    nn_vals = nn_dist.astype(int)
    bins = np.arange(nn_vals.min(), nn_vals.max() + 2) - 0.5
    ax.hist(nn_vals, bins=bins, color="#C44E52", alpha=0.9, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Levenshtein distance to nearest sampled solution")
    ax.set_ylabel("Count")
    ax.set_xticks(np.arange(nn_vals.min(), nn_vals.max() + 1))
    _savefig(fig, FIG_DIR / "fig_qubo_dist_nn.pdf")

    summary = {
        "top_k": int(len(objective)),
        "baseline_best_objective_final_round": float(baseline_best),
        "dist1_counts": {int(k): int(v) for k, v in zip(*np.unique(dist_vals, return_counts=True))},
        "nn_dist_min": int(nn_vals.min()),
        "nn_dist_max": int(nn_vals.max()),
        "nn_dist_counts": {int(k): int(v) for k, v in zip(*np.unique(nn_vals, return_counts=True))},
    }
    (FIG_DIR / "fig_qubo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def generate_qubo_analysis_rapt4(art: Rapt4AnalysisArtifacts) -> None:
    df_raw = pd.read_csv(art.qubo_csv, header=None)
    df_raw.iloc[0, 0] = str(df_raw.iloc[0, 0]).lstrip("\ufeff")
    df_raw.set_index(0, inplace=True)

    cols = df_raw.columns[:1000]
    objective = pd.to_numeric(df_raw.loc["objective", cols], errors="coerce").to_numpy()
    sequences = df_raw.loc["sequence", cols].astype(str).to_list()
    nn_dist = _min_levenshtein_nn_distance(sequences)

    dataset = RnaSeqBetaDataset(str(art.data_dir))
    D = dataset.get_mode_length()
    final_beta_idx = dataset.get_num_betas() - 1
    final_indices = np.where(dataset.bidx_cpu.numpy() == final_beta_idx)[0]

    state = torch.load(art.multi_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    W = state["W"].numpy()
    b_v = state["b_v"].numpy()
    b_h = state["b_h"].numpy()

    V = dataset.onehot_cpu[final_indices].numpy().reshape(-1, dataset.get_mode_length(), 4)
    # Vectorized baseline objective over observed final-round sequences.
    S = np.einsum("ndq,dqh->nh", V, W)
    P = S + b_h[None, :]
    baseline_best = float(
        (-(V * b_v[None, :, :]).sum(axis=(1, 2)) - np.where(P > 0, P, 0.0).sum(axis=1)).min()
    )

    # Compute novelty as the minimum Levenshtein (edit) distance to any observed
    # sequence across ALL rounds (matches manuscript definition of Distance).
    dist1 = _min_levenshtein_to_all_round_observed(sequences, dataset)

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.hist(objective, bins=40, color="#4C72B0", alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.axvline(baseline_best, color="#222222", linestyle="--", linewidth=1.2)
    ax.set_xlabel("QUBO objective (lower is better)")
    ax.set_ylabel("Count")
    _savefig(fig, FIG_DIR / "fig_qubo_objective_RAPT4.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    dist_vals = dist1
    bins = np.arange(dist_vals.min(), dist_vals.max() + 2) - 0.5
    ax.hist(dist_vals, bins=bins, color="#55A868", alpha=0.9, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Edit distance to nearest observed sequence (all rounds)")
    ax.set_ylabel("Count")
    ax.set_xticks(np.arange(dist_vals.min(), dist_vals.max() + 1))
    _savefig(fig, FIG_DIR / "fig_qubo_dist1_RAPT4.pdf")

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    nn_vals = nn_dist.astype(int)
    bins = np.arange(nn_vals.min(), nn_vals.max() + 2) - 0.5
    ax.hist(nn_vals, bins=bins, color="#C44E52", alpha=0.9, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Levenshtein distance to nearest sampled solution")
    ax.set_ylabel("Count")
    ax.set_xticks(np.arange(nn_vals.min(), nn_vals.max() + 1))
    _savefig(fig, FIG_DIR / "fig_qubo_dist_nn_RAPT4.pdf")

    summary = {
        "top_k": int(len(objective)),
        "baseline_best_objective_final_round": float(baseline_best),
        "dist1_counts": {int(k): int(v) for k, v in zip(*np.unique(dist_vals, return_counts=True))},
        "nn_dist_min": int(nn_vals.min()),
        "nn_dist_max": int(nn_vals.max()),
        "nn_dist_counts": {int(k): int(v) for k, v in zip(*np.unique(nn_vals, return_counts=True))},
    }
    (FIG_DIR / "fig_qubo_summary_RAPT4.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _plot_scores_distribution(
    *,
    x: np.ndarray,
    s_vals: np.ndarray,
    p_vals: np.ndarray,
    out_path: Path,
    x_label: str,
    p_style: str = "scatter",
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.3))

    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.axhline(0.0, color="#333333", linewidth=0.9, alpha=0.8, zorder=1)

    ax.scatter(
        x,
        s_vals,
        s=16,
        alpha=0.7,
        color=_COLOR_SINGLE,
        edgecolors="none",
        label=r"$S_j(\mathbf{v})$",
        zorder=3,
    )

    if p_style == "line":
        ax.plot(
            x,
            p_vals,
            color=_COLOR_MULTI,
            linewidth=1.2,
            marker="o",
            markersize=3.2,
            markeredgewidth=0.0,
            alpha=0.9,
            label=r"$P_j(\mathbf{v})$",
            zorder=2,
        )
        # Visually emphasize positively contributing units without cluttering the panel.
        if np.any(p_vals > 0):
            ax.fill_between(
                x,
                0.0,
                p_vals,
                where=p_vals > 0,
                color=_COLOR_MULTI,
                alpha=0.12,
                zorder=0,
            )
    else:
        ax.scatter(
            x,
            p_vals,
            s=16,
            alpha=0.7,
            color=_COLOR_MULTI,
            edgecolors="none",
            label=r"$P_j(\mathbf{v})$",
            zorder=2,
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, ncols=2, loc="upper right", handlelength=1.4)
    _savefig(fig, out_path)


def generate_motif_analysis(art: Rapt3Artifacts) -> None:
    # Reference sequence (integrin aVb3) used in the manuscript.
    seq_ref = "GCUGUGUCUACGUCCGGAUUGGGGACCUGCACGGCCCAUG"
    seq_ref = seq_ref.replace("T", "U")

    # Use checkpoint parameters (E-component) for motif matching score S_j.
    state = torch.load(art.multi_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    W = state["W"].numpy()

    D, Q, H = W.shape
    v = _one_hot_from_sequence(seq_ref).astype(np.float64)
    if v.shape[0] != D:
        raise ValueError(f"Reference sequence length {v.shape[0]} != model length {D}")

    # Compute motif matching score S_j(v).
    S = (v[:, :, None] * W).sum(axis=(0, 1))
    # Highlight two biologically interpretable motif units for the reference
    # sequence: UACGU motif (positions 9-13) and CUG motif (positions 27-29).
    bases = "ACGU"
    base_to_idx = {b: i for i, b in enumerate(bases)}
    motif1 = ("UACGU", 9)  # 1-based
    motif2 = ("CUG", 27)  # 1-based

    def _motif_weight_sum(motif: str, start_pos_1based: int) -> np.ndarray:
        pos = [start_pos_1based - 1 + i for i in range(len(motif))]
        score = np.zeros(H)
        for off, p in enumerate(pos):
            score += W[p, base_to_idx[motif[off]], :]
        return score

    # Rank fitness-side units by S_j(v), retain the top three, and compare them
    # with the previously reported local motifs. For this checkpoint, the three
    # highest-scoring units are 66, 81, and 85.
    top3 = [int(u) for u in np.argsort(-S)[:3]]
    u_smax = top3[0]  # global maximum of S_j for this sequence
    u_uacgu = max(top3, key=lambda u: float(_motif_weight_sum(*motif1)[u]))
    u_cug = max(top3, key=lambda u: float(_motif_weight_sum(*motif2)[u]))

    # Motif logo plots for these two units (main figure)
    _render_unit_logo(
        W[:, :, u_uacgu],
        seq_ref,
        out_path=FIG_DIR / f"fig_seq1_unit{u_uacgu:03d}_logo.pdf",
        highlight_spans=[(8, 12)],  # 9--13 (1-based)
    )
    _render_unit_logo(
        W[:, :, u_cug],
        seq_ref,
        out_path=FIG_DIR / f"fig_seq1_unit{u_cug:03d}_logo.pdf",
        highlight_spans=[(26, 28)],  # 27--29 (1-based)
    )

    # Supplementary: show the global maximum of S for this sequence.
    _render_unit_logo(
        W[:, :, u_smax],
        seq_ref,
        out_path=FIG_DIR / f"fig_seq1_unit{u_smax:03d}_logo_supp.pdf",
    )

    summary = {
        "reference_sequence": seq_ref,
        "unit_uacgu": u_uacgu,
        "unit_cug": u_cug,
        "unit_smax": u_smax,
        "S_uacgu": float(S[u_uacgu]),
        "S_cug": float(S[u_cug]),
        "S_smax": float(S[u_smax]),
    }
    (FIG_DIR / "fig_motif_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def generate_rapt4_motif_logos(art: Rapt4Artifacts) -> None:
    """Render top motif-score units for the RAPT4 high-response sequence (s691)."""

    # Reference sequence used in Table 4 (R4_260115_s691).
    seq_ref = "GCAAGGUUGCCGCAGCUCAAGGCUGCCGGGCCCCC".replace("T", "U")

    state = torch.load(art.multi_ckpt, map_location="cpu", weights_only=True)["model_state_dict"]
    W = state["W"].numpy()

    D, _, H = W.shape
    v = _one_hot_from_sequence(seq_ref).astype(np.float64)
    if v.shape[0] != D:
        raise ValueError(f"RAPT4 reference sequence length {v.shape[0]} != model length {D}")

    S = (v[:, :, None] * W).sum(axis=(0, 1))
    top_units = np.argsort(-S)[:3]

    u_smax = int(top_units[0])
    _render_unit_logo(
        W[:, :, u_smax],
        seq_ref,
        out_path=FIG_DIR / f"fig_rapt4_unit{u_smax:03d}_logo_smax.pdf",
    )

    for u in map(int, top_units[1:]):
        _render_unit_logo(
            W[:, :, u],
            seq_ref,
            out_path=FIG_DIR / f"fig_rapt4_unit{u:03d}_logo_topS.pdf",
        )

    summary = {
        "reference_sequence": seq_ref,
        "top_units_by_S": [int(x) for x in top_units],
        "S": [float(S[int(x)]) for x in top_units],
        "num_units": int(H),
    }
    (FIG_DIR / "fig_rapt4_motif_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _render_unit_logo(
    w_unit: np.ndarray,
    seq: str,
    *,
    out_path: Path,
    highlight_spans: Iterable[Tuple[int, int]] = (),
) -> None:
    """Render a compact, publication-style weight logo for a single hidden unit."""

    D, _ = w_unit.shape
    ref_seq = seq.strip().upper().replace("T", "U")
    if len(ref_seq) != D:
        raise ValueError(f"Reference sequence length {len(ref_seq)} != unit length {D}")

    df = pd.DataFrame(w_unit, columns=list("ACGU"))
    fig, ax = plt.subplots(figsize=(6.8, 1.7), dpi=300)

    color_map = {"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"}

    for lo, hi in highlight_spans:
        lo_i = max(0, int(lo))
        hi_i = min(D - 1, int(hi))
        if lo_i <= hi_i:
            ax.axvspan(
                lo_i - 0.5,
                hi_i + 0.5,
                color=_COLOR_MULTI,
                alpha=0.08,
                zorder=0,
            )

    base_grey = "#E0E0E0"
    logo = Logo(
        df,
        ax=ax,
        color_scheme=base_grey,
        shade_below=0.0,
        vpad=0.05,
    )

    for pos, base in enumerate(ref_seq):
        color = color_map.get(base)
        if color:
            logo.style_single_glyph(p=pos, c=base, color=color)

    ax.axhline(0.0, color="#333333", linewidth=0.8, alpha=0.8, zorder=1)
    ax.set_xlim(-0.5, D - 0.5)

    # Compact axes: positions for orientation; no y-axis clutter.
    ax.set_ylabel("")
    ax.set_yticks([])
    xticks = [0, 9, 19, 29, 39]
    xticks = [t for t in xticks if 0 <= t < D]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t + 1) for t in xticks])
    ax.set_xlabel("Position")
    _savefig(fig, out_path)


def generate_overview_diagram() -> None:
    """Render a clean, white-background overview diagram (Fig. 1a)."""

    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.8, 4.8), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    bg_panel = "#F7F7F9"
    edge_panel = "#D7D7DD"
    txt = "#222222"

    def _panel(x0: float, x1: float, title: str, color: str) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x0, 0.08),
                x1 - x0,
                0.84,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=1.0,
                edgecolor=edge_panel,
                facecolor=bg_panel,
            )
        )
        ax.text(
            (x0 + x1) / 2.0,
            0.90,
            title,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color=color,
        )

    def _arrow(x0: float, y0: float, x1: float, y1: float, color: str) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=17,
                linewidth=1.6,
                color=color,
                zorder=4,
            )
        )

    def _step_box(
        x: float,
        y: float,
        width: float,
        height: float,
        label: str,
        *,
        edgecolor: str,
        fontsize: float = 12.0,
        fontweight: str = "normal",
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                linewidth=1.2,
                edgecolor=edgecolor,
                facecolor="#FFFFFF",
            )
        )
        ax.text(
            x + width / 2.0,
            y + height / 2.0,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=txt,
            linespacing=1.15,
        )

    # Panels.
    p1 = (0.03, 0.32)
    p2 = (0.36, 0.65)
    p3 = (0.69, 0.97)
    _panel(*p1, title="HT-SELEX data", color=txt)
    _panel(*p2, title="Learn (multi-β RBM)", color=_COLOR_SINGLE)
    _panel(*p3, title="Design and Understand", color=txt)

    # Panel 1: rounds as stacked boxes.
    x0, x1 = p1
    for i, lab in enumerate(["R1", "R2", "R3", "R4"]):
        y = 0.72 - i * 0.14
        ax.add_patch(
            FancyBboxPatch(
                (x0 + 0.05, y),
                (x1 - x0) * 0.55,
                0.10,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                linewidth=0.9,
                edgecolor="#C9C9D2",
                facecolor="#FFFFFF",
            )
        )
        ax.text(
            x0 + 0.05 + (x1 - x0) * 0.275,
            y + 0.05,
            lab,
            ha="center",
            va="center",
            fontsize=13,
            color=txt,
        )
    ax.text(
        x0 + 0.05,
        0.22,
        "Counts across rounds",
        ha="left",
        va="center",
        fontsize=12,
        color="#444444",
    )

    _arrow(p1[1], 0.50, p2[0], 0.50, "#666666")

    # Panel 2: RBM icon + formula.
    x0, x1 = p2
    cx = (x0 + x1) / 2.0
    for i in range(5):
        ax.add_patch(Circle((cx - 0.07, 0.72 - i * 0.07), 0.010, fc="#BFD7EA", ec="none"))
    for i in range(4):
        ax.add_patch(Circle((cx + 0.07, 0.72 - i * 0.09), 0.010, fc="#D7C8E8", ec="none"))
    for i in range(5):
        for j in range(4):
            ax.plot(
                [cx - 0.07, cx + 0.07],
                [0.72 - i * 0.07, 0.72 - j * 0.09],
                color="#8A8A95",
                linewidth=0.6,
                alpha=0.7,
            )
    ax.text(
        cx,
        0.39,
        r"$q_r(s)\propto \exp\{-G(s)-\beta_r E(s)\}$",
        ha="center",
        va="center",
        fontsize=13,
        color=txt,
    )
    ax.text(
        cx,
        0.26,
        r"Infer $E(s)$, $G(s)$ and $\{\beta_r\}$",
        ha="center",
        va="center",
        fontsize=12,
        color="#444444",
    )

    # Panel 3: two distinct uses of the learned model.
    # Design produces candidate sequences for SPR screening, whereas
    # interpretation of hidden units reveals sequence features that can be
    # compared with previously reported motifs.
    x0, x1 = p3
    panel_width = x1 - x0
    design_edge = "#D0A77F"
    understand_edge = "#A99AC8"

    design_x = x0 + 0.06 * panel_width
    design_y = 0.62
    design_width = 0.38 * panel_width
    candidate_x = x0 + 0.56 * panel_width
    candidate_y = 0.62
    candidate_width = 0.36 * panel_width
    _step_box(
        design_x,
        design_y,
        design_width,
        0.16,
        "Design\nQUBO + annealing",
        edgecolor=design_edge,
        fontsize=11.5,
        fontweight="bold",
    )
    _step_box(
        candidate_x,
        candidate_y,
        candidate_width,
        0.16,
        "Candidate\nsequences",
        edgecolor=design_edge,
        fontsize=12,
    )

    spr_x = x0 + 0.21 * panel_width
    spr_y = 0.43
    spr_width = 0.70 * panel_width
    _step_box(
        spr_x,
        spr_y,
        spr_width,
        0.11,
        "SPR screening",
        edgecolor=design_edge,
        fontsize=12.5,
        fontweight="bold",
    )

    understand_x = x0 + 0.06 * panel_width
    understand_y = 0.16
    understand_width = 0.35 * panel_width
    features_x = x0 + 0.51 * panel_width
    features_y = 0.14
    features_width = 0.43 * panel_width
    _step_box(
        understand_x,
        understand_y,
        understand_width,
        0.16,
        "Understand\nhidden units",
        edgecolor=understand_edge,
        fontsize=11.5,
        fontweight="bold",
    )
    _step_box(
        features_x,
        features_y,
        features_width,
        0.20,
        "Sequence features\nMotif correspondence",
        edgecolor=understand_edge,
        fontsize=11.5,
    )

    # Each arrow leaves the learned model independently, making the two causal
    # branches explicit rather than placing motif interpretation after SPR.
    _arrow(p2[1], 0.70, design_x, 0.70, _COLOR_MULTI)
    _arrow(
        design_x + design_width,
        0.70,
        candidate_x,
        0.70,
        _COLOR_MULTI,
    )
    candidate_cx = candidate_x + candidate_width / 2.0
    _arrow(candidate_cx, candidate_y, candidate_cx, spr_y + 0.11, _COLOR_MULTI)

    _arrow(p2[1], 0.24, understand_x, 0.24, understand_edge)
    _arrow(
        understand_x + understand_width,
        0.24,
        features_x,
        0.24,
        understand_edge,
    )

    out = FIG_DIR / "overview.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=FIG_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    global FIG_DIR
    args = parse_args(argv)
    FIG_DIR = args.figure_dir.resolve()
    _set_matplotlib_style()

    device = torch.device("cpu")
    art = _rapt3_artifacts()
    art4 = _rapt4_analysis_artifacts()

    generate_overview_diagram()
    generate_energy_distributions(art, device=device)
    generate_beta_schedule(art, device=device)
    generate_model_comparison(art, device=device)
    generate_qubo_analysis(art)
    generate_motif_analysis(art)
    generate_energy_distributions_rapt4(art4, device=device)
    generate_beta_schedule_rapt4(art4, device=device)
    generate_model_comparison_rapt4(art4, device=device)
    generate_qubo_analysis_rapt4(art4)
    generate_rapt4_motif_logos(_rapt4_artifacts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
