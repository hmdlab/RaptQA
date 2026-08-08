"""Reporting helpers for SELEX RBM training diagnostics."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import DefaultDict, Dict, List, Optional

import torch

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    onehot_to_rna_seq,
    sample_from_rbm,
    sample_from_single_rbm,
)
from selex_rbm.training.metrics import compute_distribution_metrics
from selex_rbm.training.plots import plot_top_n_patterns_bar_chart

_EPS = 1e-12


def _write_lines(path: str, lines: List[str]) -> None:
    """Append lines to a UTF-8 text file."""

    with open(path, "a", encoding="utf-8") as fp:
        for line in lines:
            fp.write(line)


def _topn_entries(
    vec: torch.Tensor,
    id_to_seq: List[str],
    top_n: int,
    source: str,
) -> List[shared_utils.TopNEntry]:
    top_n = min(top_n, vec.numel())
    if top_n <= 0:
        return []
    cpu_vec = vec.detach().cpu()
    values, indices = torch.topk(cpu_vec, top_n)
    entries: List[shared_utils.TopNEntry] = []
    rank = 1
    for val, idx in zip(values.tolist(), indices.tolist()):
        if val <= 0:
            continue
        entries.append(
            shared_utils.TopNEntry(
                sequence=id_to_seq[idx],
                weight=float(val),
                source=source,
                rank=rank,
                metadata={"dataset_index": int(idx)},
            )
        )
        rank += 1
    return entries


def _write_topn_lines(
    header: str,
    entries: List[shared_utils.TopNEntry],
    *,
    total_primary: float,
    other_vector: torch.Tensor,
    total_other: float,
    primary_label: str,
    other_label: str,
    out_file: str,
) -> None:
    lines = [header]
    other_cpu = other_vector.detach().cpu()
    for entry in entries:
        idx = int(entry.metadata["dataset_index"])
        other_val = float(other_cpu[idx].item())
        rate_primary = (entry.weight / (total_primary + _EPS)) * 100.0
        rate_other = (other_val / (total_other + _EPS)) * 100.0
        lines.append(
            f"  {entry.sequence}, {primary_label}={entry.weight:.2f} ({rate_primary:.2f}%), "
            f"{other_label}={other_val:.2f} ({rate_other:.2f}%)\n"
        )
    _write_lines(out_file, lines)


def print_top_n_patterns(
    data_vec: torch.Tensor,
    model_vec: torch.Tensor,
    id_to_seq: List[str],
    top_n: int,
    out_file: str,
) -> List[shared_utils.TopNEntry]:
    """Write top-N data patterns alongside model frequencies."""

    entries = _topn_entries(data_vec, id_to_seq, top_n, source="data")
    if not entries:
        return []
    total_data = float(data_vec.detach().cpu().sum().item())
    total_model = float(model_vec.detach().cpu().sum().item())
    _write_topn_lines(
        f"[Top {len(entries)} by Data freq]\n",
        entries,
        total_primary=total_data,
        other_vector=model_vec,
        total_other=total_model,
        primary_label="data",
        other_label="model",
        out_file=out_file,
    )
    return entries


def print_top_n_patterns_by_model(
    model_vec: torch.Tensor,
    data_vec: torch.Tensor,
    id_to_seq: List[str],
    top_n: int,
    out_file: str,
) -> List[shared_utils.TopNEntry]:
    """Write top-N model patterns alongside data frequencies."""

    entries = _topn_entries(model_vec, id_to_seq, top_n, source="model")
    if not entries:
        return []
    total_model = float(model_vec.detach().cpu().sum().item())
    total_data = float(data_vec.detach().cpu().sum().item())
    _write_topn_lines(
        f"[Top {len(entries)} by Model freq]\n",
        entries,
        total_primary=total_model,
        other_vector=data_vec,
        total_other=total_data,
        primary_label="model",
        other_label="data",
        out_file=out_file,
    )
    return entries


def print_distribution_comparison_singleBeta(
    rbm: SingleTemperatureRBM,
    round_list: List[int],
    data_counts_map: List[Dict[str, float]],
    train_data_counts_map: List[Dict[str, float]],
    test_data_counts_map: List[Dict[str, float]],
    output_file: str,
    samples_per_round: int,
    device: torch.device,
    top_n: int,
    epoch: int,
    id_to_seq: Optional[List[str]] = None,
) -> List[Dict[str, float]]:
    """Compare empirical vs model distributions for SingleTemperatureRBM runs."""

    with open(output_file, "w") as fp:
        fp.write("=== SingleTemperatureRBM Distribution Comparison ===\n\n")
        fp.write(f" Epoch={epoch}\n\n")

    model_counts_map: List[DefaultDict[str, float]] = [
        defaultdict(float) for _ in range(len(round_list))
    ]

    for bidx, round_id in enumerate(round_list):
        samples = sample_from_single_rbm(
            rbm, num_samples=samples_per_round, burn_in=50, device=device
        )
        for sample in samples:
            seq = onehot_to_rna_seq(sample)
            model_counts_map[bidx][seq] += 1.0

    metrics_by_round: List[Optional[Dict[str, float]]] = [None] * len(round_list)
    for bidx, round_id in enumerate(round_list):
        data_counts = data_counts_map[bidx]
        model_counts = model_counts_map[bidx]
        if not id_to_seq:
            id_to_seq = sorted({*data_counts.keys(), *model_counts.keys()})

        data_vec = torch.tensor([data_counts.get(seq, 0.0) for seq in id_to_seq])
        model_vec = torch.tensor([model_counts.get(seq, 0.0) for seq in id_to_seq])

        print_top_n_patterns(data_vec, model_vec, id_to_seq, top_n, output_file)
        print_top_n_patterns_by_model(model_vec, data_vec, id_to_seq, top_n, output_file)

        metrics = compute_distribution_metrics(data_vec, model_vec)
        metrics_by_round[bidx] = metrics
        lines = ["[Distribution metrics]\n"] + [
            f"  {key} = {value:.6f}\n" for key, value in metrics.items()
        ]
        _write_lines(output_file, lines)

        fig_title = f"SingleTemperatureRBM Round {round_id} (Epoch={epoch})"
        hist_path = os.path.join(
            os.path.dirname(output_file),
            f"single_rbm_hist_top_{top_n}_round_{round_id}_epoch_{epoch}.png",
        )
        data_dict = train_data_counts_map[bidx].copy()
        data_dict.update(test_data_counts_map[bidx])

        plot_top_n_patterns_bar_chart(
            data_count=data_dict,
            model_count=model_counts,
            top_n=top_n,
            figure_title=fig_title,
            out_png_path=hist_path,
        )
    return [metrics for metrics in metrics_by_round if metrics is not None]


def print_distribution_comparison(
    rbm: MultiTemperatureRBM,
    data_counts_map: torch.Tensor,
    round_list: List[int],
    output_file: str,
    samples_per_round: int,
    device: torch.device,
    top_n: int,
    epoch: int,
    train_data_counts_map: torch.Tensor,
    test_data_counts_map: torch.Tensor,
    id_to_seq: List[str],
    dataset: RnaSeqBetaDataset,
) -> List[Dict[str, float]]:
    """Compare empirical vs model distributions for MultiTemperatureRBM runs."""

    data_counts_map = data_counts_map.to(device)
    train_data_counts_map = train_data_counts_map.to(device)
    test_data_counts_map = test_data_counts_map.to(device)

    all_betas = rbm.beta_schedule().detach().cpu().numpy()

    out_dir = os.path.dirname(output_file) or "."
    os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w") as fp:
        fp.write("=== Distribution Comparison ===\n\n")
        for round_id in round_list:
            beta_idx = dataset.round_to_idx[round_id]
            fp.write(f" round={round_id}, beta_idx={beta_idx}, Beta={all_betas[beta_idx]:.4f}\n")

    num_rounds = len(round_list)
    num_sequences = data_counts_map.size(1)
    model_counts_map = torch.zeros((num_rounds, num_sequences), dtype=torch.float32, device=device)
    model_unknown_dicts: List[Dict[str, int]] = [{} for _ in range(num_rounds)]

    for local_idx, round_id in enumerate(round_list):
        beta_idx = dataset.round_to_idx[round_id]
        samples = sample_from_rbm(
            rbm, beta_idx, num_samples=samples_per_round, burn_in=50, device=device
        )
        sample_np = samples.argmax(dim=2).cpu().numpy()
        known_seq_ids: List[int] = []
        unknown_counts: Dict[str, int] = {}
        for row in sample_np:
            seq = "".join("ACGU"[int(x)] for x in row)
            seq_id = dataset.seq_to_id.get(seq)
            if seq_id is not None:
                known_seq_ids.append(seq_id)
            else:
                unknown_counts[seq] = unknown_counts.get(seq, 0) + 1

        if known_seq_ids:
            seq_ids_tensor = torch.tensor(known_seq_ids, device=device, dtype=torch.long)
            counts = torch.bincount(seq_ids_tensor, minlength=num_sequences).float()
        else:
            counts = torch.zeros(num_sequences, device=device)

        model_counts_map[local_idx] = counts
        model_unknown_dicts[local_idx] = unknown_counts

    metrics_by_round: List[Optional[Dict[str, float]]] = [None] * num_rounds

    with open(output_file, "a") as fp:
        fp.write(f"\n[Compare top {top_n} patterns]\n")
        seq_to_id = {seq: idx for idx, seq in enumerate(id_to_seq)}
        for local_idx, round_id in enumerate(round_list):
            beta_idx = dataset.round_to_idx[round_id]
            fp.write(f"\n--- Round={round_id} => beta_idx={beta_idx} ---\n")

            print_top_n_patterns(
                data_counts_map[beta_idx],
                model_counts_map[local_idx],
                id_to_seq,
                top_n,
                output_file,
            )

            total_model_known = float(model_counts_map[local_idx].sum().item())
            total_model_unknown = float(sum(model_unknown_dicts[local_idx].values()))
            total_model = total_model_known + total_model_unknown
            total_data = float(data_counts_map[beta_idx].sum().item())

            known_entries = [
                (id_to_seq[seq_id], model_counts_map[local_idx, seq_id].item())
                for seq_id in range(num_sequences)
                if model_counts_map[local_idx, seq_id].item() > 0
            ]
            unknown_entries = [
                (seq_str, float(count)) for seq_str, count in model_unknown_dicts[local_idx].items()
            ]
            combined = sorted(known_entries + unknown_entries, key=lambda x: x[1], reverse=True)

            fp.write(f"[Top {top_n} by Model freq]\n")
            for seq_str, count_model in combined[:top_n]:
                if seq_str in seq_to_id:
                    count_data = data_counts_map[beta_idx, seq_to_id[seq_str]].item()
                else:
                    count_data = 0.0
                rate_model = (count_model / (total_model + 1e-12)) * 100.0
                rate_data = (count_data / (total_data + 1e-12)) * 100.0
                fp.write(
                    f"  {seq_str}, model={count_model:.2f} ({rate_model:.2f}%), data={count_data:.2f} ({rate_data:.2f}%)\n"
                )

            unknown_mass = float(sum(model_unknown_dicts[local_idx].values()))
            data_vec = data_counts_map[beta_idx]
            model_vec = model_counts_map[local_idx]
            data_aug = torch.cat([data_vec, torch.tensor([0.0], device=device)], dim=0)
            model_aug = torch.cat([model_vec, torch.tensor([unknown_mass], device=device)], dim=0)

            metrics = compute_distribution_metrics(data_aug, model_aug)
            metrics_by_round[local_idx] = metrics
            fp.write("[Distribution metrics]\n")
            for key, value in metrics.items():
                fp.write(f"  {key} = {value:.6f}\n")

            nonzero_train = (
                torch.nonzero(train_data_counts_map[beta_idx], as_tuple=True)[0].cpu().tolist()
            )
            nonzero_test = (
                torch.nonzero(test_data_counts_map[beta_idx], as_tuple=True)[0].cpu().tolist()
            )
            train_set = {dataset.id_to_seq[idx] for idx in nonzero_train}
            test_set = {dataset.id_to_seq[idx] for idx in nonzero_test}

            figure_title = (
                f"Round {round_id} (beta_idx={beta_idx}) - Top {top_n} patterns (Epoch={epoch})"
            )
            hist_path = os.path.join(
                out_dir,
                f"hist_top_{top_n}_round_{round_id}_beta_{beta_idx}_epoch_{epoch}.png",
            )
            data_dict = {
                dataset.id_to_seq[idx]: float(data_counts_map[beta_idx, idx].item())
                for idx in range(num_sequences)
                if data_counts_map[beta_idx, idx].item() > 0
            }
            model_dict = {
                dataset.id_to_seq[idx]: float(model_counts_map[local_idx, idx].item())
                for idx in range(num_sequences)
                if model_counts_map[local_idx, idx].item() > 0
            }
            for seq_str, count_unknown in model_unknown_dicts[local_idx].items():
                model_dict[seq_str] = float(count_unknown)

            plot_top_n_patterns_bar_chart(
                data_count=data_dict,
                model_count=model_dict,
                top_n=top_n,
                figure_title=figure_title,
                out_png_path=hist_path,
                train_seq_set=train_set,
                test_seq_set=test_set,
            )

    return [metrics for metrics in metrics_by_round if metrics is not None]


__all__ = [
    "print_distribution_comparison",
    "print_distribution_comparison_singleBeta",
    "print_top_n_patterns",
    "print_top_n_patterns_by_model",
]
