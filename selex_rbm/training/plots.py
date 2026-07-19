"""Plotting helpers for SELEX RBM training workflows."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, cast

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap
import numpy as np
import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    sample_from_rbm,
    sample_from_single_rbm,
)
from selex_rbm.training.metrics import compute_nucleotide_marginal_weighted


def plot_top_n_patterns_bar_chart(
    data_count: Dict[str, float],
    model_count: Dict[str, float],
    top_n: int,
    figure_title: str,
    out_png_path: str,
    train_seq_set: Optional[set[str]] = None,  # kept for signature compatibility
    test_seq_set: Optional[set[str]] = None,  # kept for signature compatibility
) -> None:
    """Plot side-by-side bar chart comparing data/model frequencies for top-N motifs."""

    all_seqs = set(data_count.keys()) | set(model_count.keys())
    if not all_seqs:
        return
    sorted_seqs = sorted(all_seqs, key=lambda s: model_count.get(s, 0.0), reverse=True)
    top_list = sorted_seqs[:top_n]

    data_vals = [data_count.get(seq, 0.0) for seq in top_list]
    model_vals = [model_count.get(seq, 0.0) for seq in top_list]

    x = np.arange(len(top_list))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(6, len(top_list) * 0.5), 4.5))
    ax.bar(x - width / 2, data_vals, width, label="Data")
    ax.bar(x + width / 2, model_vals, width, label="Model")
    ax.set_xticks(x)
    ax.set_xticklabels(top_list, rotation=90)
    ax.set_ylabel("Count")
    ax.set_title(figure_title)
    ax.legend()

    # Allow additional headroom for long tick labels to avoid tight-layout warnings.
    bottom_margin = min(0.65, 0.25 + 0.015 * len(top_list))
    fig.subplots_adjust(bottom=bottom_margin)

    try:
        fig.tight_layout()
    except ValueError:
        # In rare cases Matplotlib still cannot honour the layout request; the
        # adjusted margins above usually prevent this, but we fail gracefully.
        pass

    fig.savefig(out_png_path, dpi=150)
    plt.close(fig)


def plot_free_energy_histogram_singleBeta(
    train_energies: List[float],
    test_energies: List[float],
    rand_energies: List[float],
    epoch: int,
    out_dir: str,
    bins: int = 50,
) -> None:
    """Plot free-energy histogram for SingleTemperatureRBM runs."""

    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(8, 6))
    train_data = np.array(train_energies)
    test_data = np.array(test_energies)
    rand_data = np.array(rand_energies)
    all_data = (
        np.concatenate([train_data, test_data, rand_data])
        if (train_data.size + test_data.size + rand_data.size > 0)
        else np.array([])
    )

    if all_data.size == 0:
        plt.close()
        return

    data_min, data_max = all_data.min(), all_data.max()
    if data_min == data_max:
        data_min -= 0.5
        data_max += 0.5
    bins_array = np.linspace(data_min, data_max, bins + 1)
    bins_list = bins_array.tolist()

    if train_data.size > 0:
        weights = np.ones(len(train_data)) * 100.0 / len(train_data)
        plt.hist(train_data, bins=bins_list, alpha=0.5, label="Train", weights=weights)
    if test_data.size > 0:
        weights = np.ones(len(test_data)) * 100.0 / len(test_data)
        plt.hist(test_data, bins=bins_list, alpha=0.5, label="Test", weights=weights)
    if rand_data.size > 0:
        weights = np.ones(len(rand_data)) * 100.0 / len(rand_data)
        plt.hist(rand_data, bins=bins_list, alpha=0.5, label="Random", weights=weights)

    plt.xlabel("Free Energy", fontsize=10)
    plt.ylabel("Percentage (%)", fontsize=10)
    plt.title(f"SingleTemperatureRBM Free Energy Dist. (Epoch={epoch})", fontsize=12)
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(out_dir, f"single_rbm_free_energy_hist_epoch_{epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved marginal distribution plot => {out_path}")
    print(f"[INFO] Saved singleRBM free energy histogram => {out_path}")


def plot_free_energy_histogram_by_beta(
    energies_train_by_beta: Dict[int, List[float]],
    energies_test_by_beta: Dict[int, List[float]],
    energies_rand_by_beta: Dict[int, List[float]],
    epoch: int,
    out_dir: str,
    bins: int = 50,
) -> None:
    """Plot free-energy histograms per β index."""

    os.makedirs(out_dir, exist_ok=True)
    for beta_index in sorted(energies_train_by_beta.keys()):
        train_data = np.array(energies_train_by_beta.get(beta_index, []))
        test_data = np.array(energies_test_by_beta.get(beta_index, []))
        rand_data = np.array(energies_rand_by_beta.get(beta_index, []))
        all_data = (
            np.concatenate([train_data, test_data, rand_data])
            if (train_data.size + test_data.size + rand_data.size > 0)
            else np.array([])
        )
        if all_data.size == 0:
            continue

        data_min, data_max = all_data.min(), all_data.max()
        if data_min == data_max:
            data_min -= 0.5
            data_max += 0.5
        bins_array = np.linspace(data_min, data_max, bins + 1)
        bins_list = bins_array.tolist()

        plt.figure(figsize=(8, 6))
        if train_data.size > 0:
            weights = np.ones(len(train_data)) * 100.0 / len(train_data)
            plt.hist(train_data, bins=bins_list, alpha=0.5, label="Train", weights=weights)
        if test_data.size > 0:
            weights = np.ones(len(test_data)) * 100.0 / len(test_data)
            plt.hist(test_data, bins=bins_list, alpha=0.5, label="Test", weights=weights)
        if rand_data.size > 0:
            weights = np.ones(len(rand_data)) * 100.0 / len(rand_data)
            plt.hist(rand_data, bins=bins_list, alpha=0.5, label="Random", weights=weights)

        plt.xlabel("Free Energy", fontsize=10)
        plt.ylabel("Percentage (%)", fontsize=10)
        plt.title(f"Free Energy Dist. (Beta={beta_index}, Epoch={epoch})", fontsize=12)
        plt.legend()
        plt.grid(True)

        out_path = os.path.join(out_dir, f"free_energy_hist_beta_{beta_index}_epoch_{epoch}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[INFO] Saved free energy histogram (beta={beta_index}) => {out_path}")


def plot_training_history(
    epoch_list: List[int],
    train_loss_list: List[float],
    test_loss_list: List[float],
    train_recon_list: List[float],
    test_recon_list: List[float],
    train_pl_list: List[float],
    test_pl_list: List[float],
    out_path: str,
) -> None:
    """Plot CD-loss, reconstruction error, and pseudo-likelihood curves."""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes = axes.flatten()

    axes[0].plot(epoch_list, train_loss_list, marker="o", label="Train Loss")
    axes[0].plot(epoch_list, test_loss_list, marker="s", label="Test Loss")
    axes[0].set_title("CD Loss vs Epoch", fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(epoch_list, train_recon_list, marker="o", label="Train Recon")
    axes[1].plot(epoch_list, test_recon_list, marker="s", label="Test Recon")
    axes[1].set_title("Reconstruction Error vs Epoch", fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Error")
    axes[1].grid(True)
    axes[1].legend()

    axes[2].plot(epoch_list, train_pl_list, marker="o", label="Train -logPL")
    axes[2].plot(epoch_list, test_pl_list, marker="s", label="Test -logPL")
    axes[2].set_title("Pseudo-Likelihood vs Epoch", fontsize=12)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("-Log PL (approx)")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved training history => {out_path}")


def plot_distribution_metrics_history(
    distribution_metrics_history: Dict[int, List[Dict[str, float]]],
    round_list: List[int],
    out_path: str,
) -> None:
    """Plot divergence metrics history for each round."""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not distribution_metrics_history:
        return

    epochs_sorted = sorted(distribution_metrics_history.keys())
    metric_names = ["L1", "L2", "KL", "JS"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, metric in enumerate(metric_names):
        ax = axes[idx]
        for round_idx, round_name in enumerate(round_list):
            epoch_values = []
            metric_values = []
            for epoch in epochs_sorted:
                dist_entries = distribution_metrics_history[epoch]
                value = dist_entries[round_idx].get(metric)
                if value is not None:
                    epoch_values.append(epoch)
                    metric_values.append(value)
            if epoch_values:
                ax.plot(epoch_values, metric_values, marker="o", label=f"Round={round_name}")
        ax.set_title(f"{metric} over Epoch", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved distribution metrics history => {out_path}")


def plot_beta_history(
    betas_history: List[Tuple[int, np.ndarray]],
    out_dir: str,
    current_epoch: int,
) -> None:
    """Plot β schedule progression."""

    os.makedirs(out_dir, exist_ok=True)
    if not betas_history:
        return
    epochs = [item[0] for item in betas_history]
    beta_matrix = np.vstack([item[1] for item in betas_history])

    plt.figure(figsize=(8, 6))
    for idx in range(beta_matrix.shape[1]):
        plt.plot(epochs, beta_matrix[:, idx], marker="o", label=f"beta_{idx}")
    plt.xlabel("Epoch")
    plt.ylabel("Beta Value")
    plt.title("Beta Schedule History", fontsize=12)
    plt.legend(loc="best")
    plt.grid(True)
    out_path = os.path.join(out_dir, f"beta_schedule_history_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved beta schedule history => {out_path}")


def plot_rbm_params_stats(
    params_history: List[Tuple[int, float, float, float, float, float, float]],
    out_dir: str,
    current_epoch: int,
) -> None:
    """Plot moving averages of RBM parameter magnitudes."""

    os.makedirs(out_dir, exist_ok=True)
    if not params_history:
        return

    epochs = [item[0] for item in params_history]
    w_vals = [item[1] for item in params_history]
    bv_vals = [item[2] for item in params_history]
    bh_vals = [item[3] for item in params_history]
    u_vals = [item[4] for item in params_history]
    cv_vals = [item[5] for item in params_history]
    bht_vals = [item[6] for item in params_history]

    plt.figure(figsize=(10, 8))
    plt.plot(epochs, w_vals, marker="o", label="|W| mean")
    plt.plot(epochs, bv_vals, marker="s", label="|b_v| mean")
    plt.plot(epochs, bh_vals, marker="^", label="|b_h| mean")
    plt.plot(epochs, u_vals, marker="v", label="|U| mean", linestyle="--")
    plt.plot(epochs, cv_vals, marker="d", label="|c_v| mean", linestyle="-.")
    plt.plot(epochs, bht_vals, marker="x", label="|b_ht| mean", linestyle=":")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Absolute Value")
    plt.title("RBM Parameter Stats", fontsize=12)
    plt.legend(loc="best")
    plt.grid(True)
    out_path = os.path.join(out_dir, f"rbm_params_stats_epoch_{current_epoch}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved RBM params stats => {out_path}")


def plot_round_wise_metrics_history(
    round_list: List[int],
    round_recon_history_train: Dict[int, Dict[int, float]],
    round_recon_history_test: Dict[int, Dict[int, float]],
    round_pl_history_train: Dict[int, Dict[int, float]],
    round_pl_history_test: Dict[int, Dict[int, float]],
    out_path: str,
) -> None:
    """Plot reconstruction and pseudo-likelihood trends per round."""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not round_recon_history_train and not round_recon_history_test:
        return

    epochs_sorted = sorted(
        set(round_recon_history_train.keys()) | set(round_recon_history_test.keys())
    )
    tab_cmap = cast(Colormap, matplotlib.colormaps.get("tab10"))
    colors = getattr(tab_cmap, "colors", None)
    if colors is None:
        colors = tuple(tab_cmap(i) for i in np.linspace(0, 1, len(round_list) or 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_left, ax_right = axes

    for idx, round_id in enumerate(round_list):
        color = colors[idx % len(colors)]
        ep_list_tr: List[int] = []
        val_list_tr: List[float] = []
        ep_list_te: List[int] = []
        val_list_te: List[float] = []
        for epoch in epochs_sorted:
            if epoch in round_recon_history_train:
                val_tr = round_recon_history_train[epoch].get(idx)
                if val_tr is not None:
                    ep_list_tr.append(epoch)
                    val_list_tr.append(val_tr)
            if epoch in round_recon_history_test:
                val_te = round_recon_history_test[epoch].get(idx)
                if val_te is not None:
                    ep_list_te.append(epoch)
                    val_list_te.append(val_te)
        if ep_list_tr:
            ax_left.plot(
                ep_list_tr,
                val_list_tr,
                color=color,
                marker="o",
                linestyle="-",
                label=f"Round={round_id} Train",
            )
        if ep_list_te:
            ax_left.plot(
                ep_list_te,
                val_list_te,
                color=color,
                marker="x",
                linestyle="--",
                label=f"Round={round_id} Test",
            )

    ax_left.set_title("Round-wise Reconstruction Error", fontsize=12)
    ax_left.set_xlabel("Epoch")
    ax_left.set_ylabel("Error")
    ax_left.grid(True)
    handles_left, labels_left = ax_left.get_legend_handles_labels()
    by_label_left = dict(zip(labels_left, handles_left))
    ax_left.legend(by_label_left.values(), by_label_left.keys())

    for idx, round_id in enumerate(round_list):
        color = colors[idx % len(colors)]
        ep_list_tr = []
        val_list_tr = []
        ep_list_te = []
        val_list_te = []
        for epoch in epochs_sorted:
            if epoch in round_pl_history_train:
                val_tr = round_pl_history_train[epoch].get(idx)
                if val_tr is not None:
                    ep_list_tr.append(epoch)
                    val_list_tr.append(val_tr)
            if epoch in round_pl_history_test:
                val_te = round_pl_history_test[epoch].get(idx)
                if val_te is not None:
                    ep_list_te.append(epoch)
                    val_list_te.append(val_te)
        if ep_list_tr:
            ax_right.plot(
                ep_list_tr,
                val_list_tr,
                color=color,
                marker="o",
                linestyle="-",
                label=f"Round={round_id} Train",
            )
        if ep_list_te:
            ax_right.plot(
                ep_list_te,
                val_list_te,
                color=color,
                marker="x",
                linestyle="--",
                label=f"Round={round_id} Test",
            )

    ax_right.set_title("Round-wise -Log Pseudo-Likelihood", fontsize=12)
    ax_right.set_xlabel("Epoch")
    ax_right.set_ylabel("-Log PL")
    ax_right.grid(True)
    handles_right, labels_right = ax_right.get_legend_handles_labels()
    by_label_right = dict(zip(labels_right, handles_right))
    ax_right.legend(by_label_right.values(), by_label_right.keys())

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[INFO] Saved round-wise metrics => {out_path}")


@torch.no_grad()
def plot_marginal_distribution_comparison_by_round(
    rbm: MultiTemperatureRBM | SingleTemperatureRBM,
    dataset: RnaSeqBetaDataset,
    round_list: List[int],
    out_dir: str,
    epoch: int,
    device: torch.device,
    num_samples: int = 2_000,
    burn_in: int = 50,
    file_prefix: str = "",
) -> None:
    """Plot data/model nucleotide marginals for each round."""

    os.makedirs(out_dir, exist_ok=True)
    D = dataset.get_mode_length()
    id_to_seq = dataset.id_to_seq

    seq_id_tensor_all = dataset.seq_id_cpu.to(device)
    weight_tensor_all = dataset.weights_cpu.to(device)
    bidx_tensor_all = dataset.bidx_cpu.to(device)

    round_to_idx = dataset.round_to_idx

    dataset_marginal_by_beta = {}
    for round_id in round_list:
        beta_index = round_to_idx.get(round_id)
        if beta_index is None:
            continue
        mask = bidx_tensor_all == beta_index
        seq_ids = seq_id_tensor_all[mask]
        weights = weight_tensor_all[mask]
        marginal = compute_nucleotide_marginal_weighted(
            seq_ids,
            weights,
            id_to_seq,
            D,
        )
        dataset_marginal_by_beta[beta_index] = marginal

    for round_id in round_list:
        beta_index = round_to_idx.get(round_id)
        if beta_index is None:
            continue
        data_marginal = dataset_marginal_by_beta.get(beta_index)
        if data_marginal is None:
            continue

        if isinstance(rbm, MultiTemperatureRBM):
            v_samps3d = sample_from_rbm(
                rbm,
                beta_idx=beta_index,
                num_samples=num_samples,
                burn_in=burn_in,
                device=device,
            )
        else:
            v_samps3d = sample_from_single_rbm(
                rbm, num_samples=num_samples, burn_in=burn_in, device=device
            )

        v_np = v_samps3d.argmax(dim=2).cpu().numpy()

        known_seq_ids: List[int] = []
        unknown_counts: Dict[str, int] = {}
        for row in v_np:
            seq_str = "".join("ACGU"[int(val)] for val in row)
            if seq_str in dataset.seq_to_id:
                known_seq_ids.append(dataset.seq_to_id[seq_str])
            else:
                unknown_counts[seq_str] = unknown_counts.get(seq_str, 0) + 1

        if known_seq_ids:
            known_tensor = torch.tensor(known_seq_ids, dtype=torch.long, device=device)
            known_counts_tensor = torch.bincount(known_tensor, minlength=dataset.num_seqs).float()
        else:
            known_counts_tensor = torch.zeros(dataset.num_seqs, dtype=torch.float32, device=device)

        nonzero_known_ids = (known_counts_tensor > 0).nonzero(as_tuple=False).view(-1)
        if nonzero_known_ids.numel() > 0:
            weights_known = known_counts_tensor[nonzero_known_ids]
            data_for_known = compute_nucleotide_marginal_weighted(
                nonzero_known_ids,
                weights_known,
                id_to_seq,
                D,
            )
        else:
            data_for_known = np.zeros((D, 4), dtype=np.float64)

        data_for_unknown = np.zeros((D, 4), dtype=np.float64)
        if unknown_counts:
            nucleotide_map = {"A": 0, "C": 1, "G": 2, "U": 3}
            for seq_str, count in unknown_counts.items():
                for pos, base in enumerate(seq_str):
                    if base in nucleotide_map:
                        data_for_unknown[pos, nucleotide_map[base]] += count

        model_count_mat = data_for_known + data_for_unknown
        totals = model_count_mat.sum(axis=1, keepdims=True)
        totals[totals == 0] = 1e-12
        model_marginal = model_count_mat / totals

        out_path = os.path.join(
            out_dir, f"{file_prefix}marginal_round_{round_id}_epoch_{epoch}.png"
        )
        plot_marginal_distribution_comparison(
            data_dist=data_marginal,
            model_dist=model_marginal,
            out_path=out_path,
            title=f"Nucleotide Marginal Round={round_id} (Epoch={epoch})",
        )


def plot_marginal_distribution_comparison(
    data_dist: np.ndarray,
    model_dist: np.ndarray,
    out_path: str,
    title: str = "Nucleotide Marginal Distribution",
) -> None:
    """Plot stacked bar comparison of nucleotide marginals."""

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sequence_length = data_dist.shape[0]
    fig, ax = plt.subplots(figsize=(max(10, sequence_length * 0.3), 6))
    x_pos = np.arange(sequence_length)
    bar_width = 0.2
    nucleotides = ["A", "C", "G", "U"]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for idx, nucleotide in enumerate(nucleotides):
        offset = (idx - 1.5) * bar_width
        ax.bar(
            x_pos + offset,
            data_dist[:, idx] * 100.0,
            bar_width * 0.5,
            alpha=0.5,
            label=f"Data {nucleotide}",
            color=colors[idx],
        )
        ax.bar(
            x_pos + offset + bar_width * 0.5,
            model_dist[:, idx] * 100.0,
            bar_width * 0.5,
            alpha=0.9,
            label=f"Model {nucleotide}",
            color=colors[idx],
            hatch="//",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(i) for i in range(sequence_length)], rotation=90)
    ax.set_xlabel("Position", fontsize=10)
    ax.set_ylabel("Frequency (%)", fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.grid(True)
    ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


__all__ = [
    "plot_top_n_patterns_bar_chart",
    "plot_free_energy_histogram_singleBeta",
    "plot_free_energy_histogram_by_beta",
    "plot_training_history",
    "plot_distribution_metrics_history",
    "plot_beta_history",
    "plot_rbm_params_stats",
    "plot_round_wise_metrics_history",
    "plot_marginal_distribution_comparison",
    "plot_marginal_distribution_comparison_by_round",
]
