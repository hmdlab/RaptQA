"""Metric computation helpers for SELEX RBM training."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    compute_loss,
    compute_pseudo_likelihood_incr,
    reconstruction_error,
)
from selex_rbm.utils import random_one_hot_sequences

BatchTuple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def compute_beta_metrics(
    rbm: MultiTemperatureRBM,
    loader_subset: DataLoader[BatchTuple],
    device: torch.device,
    beta_idx: int,
    cd_k: int = 1,
    pl_chunk_size: int = 0,
) -> Tuple[float, float, float]:
    """Return loss / reconstruction error / pseudo-likelihood for a given β."""

    rbm.eval()
    sum_loss = 0.0
    sum_recon = 0.0
    sum_pl = 0.0
    count = 0

    with torch.no_grad():
        for v_batch, _, _, _ in loader_subset:
            v_batch = v_batch.to(device)
            bidx_batch = torch.full((v_batch.size(0),), beta_idx, dtype=torch.long, device=device)

            v_neg = v_batch.clone()
            for _ in range(cd_k):
                v_neg, _ = rbm(v_neg, bidx_batch)

            loss, recon, pl = compute_loss(
                rbm,
                v_batch,
                bidx_batch,
                v_neg,
                bidx_batch,
                return_metrics=True,
                pl_chunk_size=pl_chunk_size,
            )
            batch_size = v_batch.size(0)
            sum_loss += loss.item() * batch_size
            sum_recon += recon.item() * batch_size
            sum_pl += pl.detach().cpu().item() * batch_size
            count += batch_size

    if count == 0:
        return 0.0, 0.0, 0.0
    return (
        sum_loss / count,
        sum_recon / count,
        sum_pl / count,
    )


def compute_free_energy_for_loader_singleRBM(
    rbm: SingleTemperatureRBM,
    data_loader: Optional[DataLoader[Sequence[torch.Tensor]]],
    device: torch.device,
    max_samples: int = 1_000,
) -> List[float]:
    """Collect free-energy samples from a SingleTemperatureRBM dataloader."""

    if data_loader is None:
        return []

    rbm.eval()
    energies: List[torch.Tensor] = []
    collected = 0

    with torch.no_grad():
        for batch in data_loader:
            v_batch = batch[0].to(device)
            fe_batch = rbm.free_energy(v_batch)
            energies.append(fe_batch)
            collected += v_batch.size(0)
            if collected >= max_samples:
                break

    if not energies:
        return []

    concatenated = torch.cat(energies, dim=0)
    return concatenated[:max_samples].cpu().tolist()


def compute_free_energy_for_random_data_singleRBM(
    rbm: SingleTemperatureRBM,
    D: int,
    Q: int,
    device: torch.device,
    num_samples: int = 1_000,
) -> List[float]:
    """Sample random one-hot sequences and evaluate their free energy."""

    rbm.eval()
    with torch.no_grad():
        v_rand = random_one_hot_sequences(
            num_samples,
            D,
            Q,
            device=device,
        )
        energies = rbm.free_energy(v_rand)
    return energies.cpu().tolist()


def compute_distribution_metrics(
    data_count: torch.Tensor,
    model_count: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute divergence metrics between empirical and model distributions."""

    device = data_count.device
    data_vals = data_count.to(device=device, dtype=torch.float64)
    model_vals = model_count.to(device=device, dtype=torch.float64)

    sum_data = data_vals.sum()
    sum_model = model_vals.sum()
    if sum_data.item() <= 0:
        size = data_vals.numel()
        p_raw = torch.ones(size, dtype=torch.float64, device=device) / size
    else:
        p_raw = data_vals / sum_data

    if sum_model.item() <= 0:
        size = model_vals.numel()
        q_raw = torch.ones(size, dtype=torch.float64, device=device) / size
    else:
        q_raw = model_vals / sum_model

    p = (p_raw + eps).div((p_raw + eps).sum())
    q = (q_raw + eps).div((q_raw + eps).sum())

    diff = p - q
    l1 = diff.abs().sum().item()
    l2 = torch.sqrt((diff * diff).sum()).item()

    mask_pq = (p > 0) & (q > 0)
    kl_pq = (p[mask_pq] * torch.log(p[mask_pq] / q[mask_pq])).sum().item()

    m = 0.5 * (p + q)
    mask_pm = (p > 0) & (m > 0)
    mask_qm = (q > 0) & (m > 0)
    kl_pm = (p[mask_pm] * torch.log(p[mask_pm] / m[mask_pm])).sum().item()
    kl_qm = (q[mask_qm] * torch.log(q[mask_qm] / m[mask_qm])).sum().item()
    js = 0.5 * (kl_pm + kl_qm)

    return {"L1": l1, "L2": l2, "KL": kl_pq, "JS": js}


def compute_free_energy_for_loader_by_beta_subset(
    rbm: MultiTemperatureRBM,
    data_loader: Optional[DataLoader[BatchTuple]],
    device: torch.device,
    max_samples_per_beta: int = 1_000,
) -> Dict[int, List[float]]:
    """Collect free energy samples per β from a dataloader subset."""

    if data_loader is None:
        return {}
    rbm.eval()
    energies: Dict[int, List[float]] = defaultdict(list)
    with torch.no_grad():
        for v_batch, bidx_batch, _, _ in data_loader:
            v_batch = v_batch.to(device)
            bidx_batch = bidx_batch.to(device)
            free_energy = rbm.free_energy(v_batch, bidx_batch).cpu().tolist()
            for beta_idx, fe_val in zip(bidx_batch.cpu().tolist(), free_energy):
                bucket = energies.setdefault(beta_idx, [])
                if len(bucket) < max_samples_per_beta:
                    bucket.append(fe_val)
    return energies


def compute_free_energy_for_random_data_by_beta(
    rbm: MultiTemperatureRBM,
    num_samples: int,
    D: int,
    Q: int,
    beta_index: int,
    device: torch.device,
) -> List[float]:
    """Sample random one-hot sequences and evaluate their free energy."""

    rbm.eval()
    with torch.no_grad():
        base = random_one_hot_sequences(
            num_samples,
            D,
            Q,
            device=device,
        )
        visible = torch.zeros(num_samples, rbm.visible_dim, device=device, dtype=base.dtype)
        visible[:, rbm._base_slice] = base

        if rbm.visible_layout.msa_tokens > 0 and rbm._msa_slice is not None:
            tokens = rbm.visible_layout.msa_tokens
            idx = torch.randint(tokens, (num_samples, D), device=device)
            msa = (
                F.one_hot(idx, num_classes=tokens)
                .to(base.dtype)
                .view(num_samples, rbm.visible_layout.msa_dim)
            )
            visible[:, rbm._msa_slice] = msa

        if rbm.visible_layout.sequence_attr_cluster_dim > 0 and rbm._cluster_slice is not None:
            cluster_dim = rbm.visible_layout.sequence_attr_cluster_dim
            cluster_idx = torch.randint(cluster_dim, (num_samples,), device=device)
            cluster = F.one_hot(cluster_idx, num_classes=cluster_dim).to(base.dtype)
            visible[:, rbm._cluster_slice] = cluster

        beta_tensor = torch.full((num_samples,), beta_index, device=device, dtype=torch.long)
        free_energy = rbm.free_energy(visible, beta_tensor)
    return free_energy.cpu().tolist()


def compute_activation_sparsity_loss(
    p_h_positive: Optional[torch.Tensor], target_sparsity_p: float, eps: float = 1e-9
) -> torch.Tensor:
    """KL-divergence style sparsity penalty used for hidden activations."""

    if p_h_positive is None or p_h_positive.numel() == 0:
        device = p_h_positive.device if p_h_positive is not None else torch.device("cpu")
        return torch.tensor(0.0, device=device)

    avg_activations = p_h_positive.mean(dim=0)
    target = torch.as_tensor(
        target_sparsity_p,
        device=avg_activations.device,
        dtype=avg_activations.dtype,
    )
    one_minus_target = 1.0 - target

    kl_div = target * torch.log(target / (avg_activations + eps))
    kl_div += one_minus_target * torch.log(one_minus_target / (1.0 - avg_activations + eps))

    return kl_div.sum()


def compute_timing_memory(device: torch.device) -> Tuple[float, float]:
    """Return allocated and reserved GPU memory in MB (zero for CPU)."""

    if device.type == "cpu":
        return 0.0, 0.0
    allocated = torch.cuda.memory_allocated(device) / 1024**2
    reserved = torch.cuda.memory_reserved(device) / 1024**2
    return allocated, reserved


@torch.no_grad()
def compute_round_wise_recon_and_pl(
    rbm: MultiTemperatureRBM,
    onehot_tensor: torch.Tensor,
    bidx_tensor: torch.Tensor,
    device: torch.device,
    num_betas: int,
    cd_steps: int = 1,
    single_random_site: bool = True,
    batch_size: int = 1_024,
    pl_chunk_size: int = 0,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Return reconstruction error and pseudo-likelihood per β index."""

    rbm.eval()

    total_samples = onehot_tensor.size(0)
    sum_recon = torch.zeros(num_betas, device=device)
    cnt_recon = torch.zeros(num_betas, device=device)
    sum_pl = torch.zeros(num_betas, device=device)
    cnt_pl = torch.zeros(num_betas, device=device)
    supports_pl = getattr(rbm, "_has_base", True)

    for start in range(0, total_samples, batch_size):
        end = min(start + batch_size, total_samples)
        v_batch = onehot_tensor[start:end]
        bidx_batch = bidx_tensor[start:end]

        per_seq_recon = reconstruction_error(rbm, v_batch, bidx_batch, reduction="none")
        if supports_pl:
            per_seq_pl = compute_pseudo_likelihood_incr(
                rbm,
                v_batch,
                bidx_batch,
                single_random_site=single_random_site,
                reduction="none",
                chunk_size=pl_chunk_size,
            )
        else:
            per_seq_pl = torch.zeros_like(per_seq_recon)

        unique_betas = torch.unique(bidx_batch)
        for beta_index in unique_betas:
            mask = bidx_batch == beta_index
            sum_recon[beta_index] += per_seq_recon[mask].sum()
            cnt_recon[beta_index] += mask.sum()
            sum_pl[beta_index] += per_seq_pl[mask].sum()
            cnt_pl[beta_index] += mask.sum()

    recon_dict: Dict[int, float] = {}
    pl_dict: Dict[int, float] = {}
    for beta_index in range(num_betas):
        if cnt_recon[beta_index] > 0:
            recon_dict[beta_index] = (sum_recon[beta_index] / cnt_recon[beta_index]).item()

        if cnt_pl[beta_index] > 0 and supports_pl:
            pl_dict[beta_index] = (sum_pl[beta_index] / cnt_pl[beta_index]).item()

    return recon_dict, pl_dict


def compute_nucleotide_marginal_weighted(
    seq_id_tensor: torch.Tensor,
    weight_tensor: torch.Tensor,
    id_to_seq: List[str],
    sequence_length: int,
) -> np.ndarray:
    """Compute weighted nucleotide marginal distributions."""

    count_mat = np.zeros((sequence_length, 4), dtype=np.float64)
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}

    for seq_id, weight in zip(seq_id_tensor.cpu().tolist(), weight_tensor.cpu().tolist()):
        seq_str = id_to_seq[seq_id]
        for pos, base in enumerate(seq_str):
            idx = mapping.get(base)
            if idx is not None:
                count_mat[pos, idx] += weight

    totals = count_mat.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1e-12
    return count_mat / totals


__all__ = [
    "compute_beta_metrics",
    "compute_distribution_metrics",
    "compute_free_energy_for_loader_by_beta_subset",
    "compute_free_energy_for_random_data_by_beta",
    "compute_timing_memory",
    "compute_round_wise_recon_and_pl",
    "compute_nucleotide_marginal_weighted",
]
