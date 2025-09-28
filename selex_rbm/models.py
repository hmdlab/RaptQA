"""Model definitions and common utilities for SELEX RBM."""

from __future__ import annotations

import warnings
from typing import List, Literal, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class _BaseRBM(nn.Module):
    """Shared scaffolding for RBM variants."""

    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units: int,
        *,
        l1_square_lambda: float = 0.0,
        l1_lambda: float = 0.0,
        reg_lambda: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        if reg_lambda is not None:
            l1_square_lambda = reg_lambda
        self.l1_square_lambda = l1_square_lambda
        self.l1_lambda = l1_lambda

    def l1_square_regularization(self) -> torch.Tensor:
        if self.l1_square_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        W_abs = self.W.abs()
        reg = (W_abs.sum(dim=(0, 1)) ** 2).sum()
        return 0.5 * self.l1_square_lambda * reg

    def l1_regularization(self) -> torch.Tensor:
        if self.l1_lambda <= 0:
            return torch.tensor(0.0, device=self.W.device)
        return self.l1_lambda * self.W.abs().sum()

    def regularization_loss(self) -> torch.Tensor:
        return self.l1_square_regularization() + self.l1_regularization()


class SingleTemperatureRBM(_BaseRBM):
    """Potts RBM with fixed beta=1."""

    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units: int,
        l1_square_lambda: float = 0.0,
        l1_lambda: float = 0.0,
        reg_lambda: Optional[float] = None,
    ):
        super().__init__(
            D,
            Q,
            hidden_units,
            l1_square_lambda=l1_square_lambda,
            l1_lambda=l1_lambda,
            reg_lambda=reg_lambda,
        )

        scale = 0.1
        self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
        self.b_v = nn.Parameter(torch.zeros(D, Q))
        self.b_h = nn.Parameter(-torch.ones(hidden_units))

    def sample_h(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        W2d = self.W.view(self.D * self.Q, self.hidden_units)
        lin = v @ W2d + self.b_h
        p_h = torch.sigmoid(lin)
        h = torch.bernoulli(p_h)
        return h, p_h

    def sample_v(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = h.size(0)
        W2dT = self.W.permute(2, 0, 1).reshape(self.hidden_units, self.D * self.Q)
        lin = h @ W2dT
        lin = lin.view(B, self.D, self.Q) + self.b_v.unsqueeze(0)
        probs = F.softmax(lin.view(B * self.D, self.Q), dim=1)
        cat = torch.multinomial(probs, 1)
        oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)
        v_out = oh.view(B, self.D * self.Q)
        return v_out, probs.view(B, self.D * self.Q)

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.sample_h(v)
        v_recon, p_v = self.sample_v(h)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        B = v.size(0)
        v3d = v.view(B, self.D, self.Q)
        vbias_term = (v3d * self.b_v.unsqueeze(0)).sum(dim=(1, 2))
        W2d = self.W.view(self.D * self.Q, self.hidden_units)
        lin = v @ W2d + self.b_h
        hidden_term = F.softplus(lin).sum(dim=1)
        return -(vbias_term + hidden_term)


def single_temperature_cd_loss(
    rbm: SingleTemperatureRBM, v0: torch.Tensor, cd_k: int = 1
) -> torch.Tensor:
    F0 = rbm.free_energy(v0).mean()
    vk = v0.clone()
    for _ in range(cd_k):
        vk, _ = rbm(vk)
    Fk = rbm.free_energy(vk).mean()
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    return cd_val + reg_val


def sample_from_single_rbm(
    rbm: SingleTemperatureRBM,
    num_samples: int,
    burn_in: int = 100,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    rbm.eval()
    D = rbm.D
    Q = rbm.Q
    with torch.no_grad():
        v = torch.zeros(num_samples, D, Q, device=device)
        for i in range(D):
            cats = torch.randint(Q, size=(num_samples,), device=device)
            v[torch.arange(num_samples), i, cats] = 1.0
        v = v.view(num_samples, D * Q)
        for _ in range(burn_in):
            v, _ = rbm(v)
    return v.view(num_samples, D, Q)


def collapse_beta_potts_to_single(
    potts: "MultiTemperatureRBM",
    beta_idx: int,
    *,
    include_g: bool = True,
    device: Optional[torch.device] = None,
) -> SingleTemperatureRBM:
    """Collapse a :class:`MultiTemperatureRBM` into a :class:`SingleTemperatureRBM` at ``beta_idx``.

    This mirrors the legacy evaluation/sampling behaviour where the multi-β model is
    converted into a single-β RBM (optionally dropping the G-component) so that
    downstream utilities can reuse single-model tooling such as AIS and sampling.
    """

    if device is None:
        device = potts.W.device

    D, Q, hidden_e = potts.W.shape
    hidden_g = potts.hidden_units_g
    beta_final = potts.beta_schedule()[beta_idx].item()

    if include_g:
        bv_star = beta_final * potts.b_v + potts.c_v
        bh_star = torch.cat([beta_final * potts.b_h, potts.b_ht], dim=0)
        W_star = torch.cat([beta_final * potts.W, potts.U], dim=2)
        hidden_total = hidden_e + hidden_g
    else:
        bv_star = beta_final * potts.b_v
        bh_star = beta_final * potts.b_h
        W_star = beta_final * potts.W
        hidden_total = hidden_e

    single = SingleTemperatureRBM(D, Q, hidden_total).to(device)
    with torch.no_grad():
        single.W.copy_(W_star)
        single.b_v.copy_(bv_star)
        single.b_h.copy_(bh_star)
    return single


class TemperatureSchedule(nn.Module):
    def __init__(self, K: int):
        super().__init__()
        self.K = K
        if K <= 2:
            fixed = torch.arange(K, dtype=torch.float32) + 1.0
            self.register_buffer("fixed_betas", fixed)
        else:
            self.diff_params = nn.Parameter(torch.zeros(K - 2, dtype=torch.float32))
            head = torch.tensor([0.0, 1.0], dtype=torch.float32)
            self.register_buffer("head", head)

    def forward(self) -> torch.Tensor:
        if self.K <= 2:
            return cast(torch.Tensor, self.fixed_betas)
        diffs = F.softplus(self.diff_params)
        tail = 1.0 + torch.cumsum(diffs, dim=0)
        head = cast(torch.Tensor, self.head).to(tail.device)
        betas = torch.cat([head, tail], dim=0)
        return betas


class MultiTemperatureRBM(_BaseRBM):
    def __init__(
        self,
        D: int,
        Q: int,
        hidden_units: int,
        num_betas: int,
        hidden_units_g: Optional[int] = None,
        l1_square_lambda: float = 0.0,
        beta_reg_lambda: float = 1.0e-6,
        l1_lambda: float = 0.0,
        diversity_lambda: float = 0.0,
        use_non_negative: bool = False,
        reg_lambda: Optional[float] = None,
    ):
        super().__init__(
            D,
            Q,
            hidden_units,
            l1_square_lambda=l1_square_lambda,
            l1_lambda=l1_lambda,
            reg_lambda=reg_lambda,
        )
        self.hidden_units_g = hidden_units_g or hidden_units
        self.beta_reg_lambda = beta_reg_lambda
        self.diversity_lambda = diversity_lambda
        self.use_non_negative = use_non_negative
        self.num_betas = num_betas
        self.use_E = num_betas > 1

        scale = 0.1
        if self.use_E:
            self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
            self.b_v = nn.Parameter(torch.zeros(D, Q))
            self.b_h = nn.Parameter(-torch.ones(hidden_units) + 1e-2 * torch.randn(hidden_units))
        else:
            self.W = nn.Parameter(torch.zeros(D, Q, hidden_units), requires_grad=False)
            self.b_v = nn.Parameter(torch.zeros(D, Q), requires_grad=False)
            self.b_h = nn.Parameter(torch.zeros(hidden_units), requires_grad=False)

        self.U = nn.Parameter(torch.randn(D, Q, self.hidden_units_g) * scale)
        self.c_v = nn.Parameter(torch.zeros(D, Q))
        self.b_ht = nn.Parameter(-torch.ones(self.hidden_units_g))
        self.beta_schedule = TemperatureSchedule(num_betas)

    def sample_h(
        self, v: torch.Tensor, beta_idx: torch.Tensor
    ) -> Tuple[
        Tuple[Optional[torch.Tensor], torch.Tensor], Tuple[Optional[torch.Tensor], torch.Tensor]
    ]:
        device = v.device
        v_flat = v

        U2d = self.U.view(self.D * self.Q, self.hidden_units_g)
        lin_G = v_flat @ U2d + self.b_ht
        p_h_G = torch.sigmoid(lin_G)
        h_G = torch.bernoulli(p_h_G)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]
            W2d = self.W.view(self.D * self.Q, self.hidden_units)
            lin_E = v_flat @ W2d + self.b_h
            p_h_E = torch.sigmoid(betas.unsqueeze(1) * lin_E)
            h_E = torch.bernoulli(p_h_E)
        else:
            h_E = None
            p_h_E = None

        return (h_E, h_G), (p_h_E, p_h_G)

    def sample_v(
        self,
        h_pair: Tuple[Optional[torch.Tensor], torch.Tensor],
        beta_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = h_pair[1].device
        B = h_pair[1].size(0)

        h_G = h_pair[1]
        U2dT = self.U.permute(2, 0, 1).reshape(self.hidden_units_g, self.D * self.Q)
        logits_G = h_G @ U2dT
        cv_flat = self.c_v.view(-1).unsqueeze(0)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]
            h_E = h_pair[0]
            W2dT = self.W.permute(2, 0, 1).reshape(self.hidden_units, self.D * self.Q)
            logits_beta = h_E @ W2dT
            bv_flat = self.b_v.view(-1).unsqueeze(0)
            logits = betas.unsqueeze(1) * (logits_beta + bv_flat) + (logits_G + cv_flat)
        else:
            logits = logits_G + cv_flat

        logits_2d = logits.view(B * self.D, self.Q)
        probs = F.softmax(logits_2d, dim=1)
        cat = torch.multinomial(probs, 1)
        oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)
        v_out = oh.view(B, self.D * self.Q)
        return v_out, probs.view(B, self.D * self.Q)

    def forward(self, v: torch.Tensor, beta_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beta_idx = beta_idx.long().to(v.device)
        (h_E, h_G), _ = self.sample_h(v, beta_idx)
        v_recon, p_v = self.sample_v((h_E, h_G), beta_idx)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        B = v.size(0)
        device = v.device
        v3d = v.view(B, self.D, self.Q)

        vbias_G = (v3d * self.c_v.unsqueeze(0)).sum(dim=(1, 2))
        v_flat = v
        U2d = self.U.view(self.D * self.Q, self.hidden_units_g)
        lin_G = v_flat @ U2d + self.b_ht
        hidden_G = F.softplus(lin_G).sum(dim=1)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]
            vbias_E = (v3d * self.b_v.unsqueeze(0)).sum(dim=(1, 2))
            W2d = self.W.view(self.D * self.Q, self.hidden_units)
            lin_beta = v_flat @ W2d + self.b_h
            hidden_beta = F.softplus(betas.unsqueeze(1) * lin_beta).sum(dim=1)
            return -(betas * vbias_E + hidden_beta + vbias_G + hidden_G)
        else:
            return -(vbias_G + hidden_G)

    def diversity_loss(self) -> torch.Tensor:
        if self.diversity_lambda <= 0 or not self.use_E:
            return torch.tensor(0.0, device=self.W.device)
        W_flat = self.W.view(self.D * self.Q, self.hidden_units)
        gram = W_flat.t() @ W_flat
        diff = gram - torch.diag(torch.diagonal(gram))
        return self.diversity_lambda * diff.abs().sum()

    def regularization_loss(self) -> torch.Tensor:
        return super().regularization_loss() + self.diversity_loss()


def sample_from_rbm(
    rbm: MultiTemperatureRBM,
    beta_idx: int,
    num_samples: int,
    burn_in: int = 100,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    rbm.eval()
    D = rbm.D
    Q = rbm.Q
    with torch.no_grad():
        v = torch.zeros(num_samples, D, Q, device=device)
        for i in range(D):
            cats = torch.randint(Q, size=(num_samples,), device=device)
            v[torch.arange(num_samples), i, cats] = 1.0
        v = v.view(num_samples, D * Q)
        bidx_tensor = torch.full((num_samples,), beta_idx, device=device, dtype=torch.long)
        for _ in range(burn_in):
            v, _ = rbm(v, bidx_tensor)
    return v.view(num_samples, D, Q)


def onehot_to_rna_seq(v3d: torch.Tensor) -> str:
    inds = v3d.argmax(dim=1).cpu().tolist()
    mapping = {0: "A", 1: "C", 2: "G", 3: "U"}
    return "".join(mapping[i] for i in inds)


def _apply_reduction(values: torch.Tensor, reduction: str):
    if reduction == "none":
        return values
    if reduction == "mean":
        return values.mean().item()
    if reduction == "sum":
        return values.sum().item()
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def reconstruction_error(
    rbm: MultiTemperatureRBM,
    v: torch.Tensor,
    beta_idx: torch.Tensor,
    reduction: str = "mean",
):
    rbm.eval()
    with torch.no_grad():
        v_recon, _ = rbm(v, beta_idx)
        diff = (v - v_recon).abs().sum(dim=1)
    return _apply_reduction(diff, reduction)


def reconstruction_error_single(
    rbm: SingleTemperatureRBM,
    v: torch.Tensor,
    reduction: str = "mean",
):
    rbm.eval()
    with torch.no_grad():
        v_recon, _ = rbm(v)
        diff = (v - v_recon).abs().sum(dim=1)
    return _apply_reduction(diff, reduction)


@torch.no_grad()
def compute_pseudo_likelihood_incr(
    rbm: MultiTemperatureRBM,
    v: torch.Tensor,
    beta_idx: torch.Tensor,
    *,
    single_random_site: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
    chunk_size: int = 0,
) -> torch.Tensor:
    """Vectorised negative log pseudo-likelihood for the MultiTemperatureRBM."""

    batch_size = v.size(0)
    if chunk_size > 0 and batch_size > chunk_size:
        chunks: List[torch.Tensor] = []
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            chunk_vals = compute_pseudo_likelihood_incr(
                rbm,
                v[start:end],
                beta_idx[start:end],
                single_random_site=single_random_site,
                reduction="none",
                chunk_size=0,
            )
            chunks.append(chunk_vals)

        all_vals = torch.cat(chunks, dim=0)
        if reduction == "none":
            return all_vals
        if reduction == "sum":
            return all_vals.sum()
        if reduction == "mean":
            return all_vals.mean()
        raise ValueError(f"Unsupported reduction mode: {reduction}")

    rbm.eval()

    device = v.device
    B = batch_size
    D = rbm.D
    Q = rbm.Q
    H_beta = rbm.hidden_units
    H_G = rbm.hidden_units_g

    v3d = v.view(B, D, Q)
    v_flat = v

    beta_idx = beta_idx.to(device=device, dtype=torch.long)
    betas_all = rbm.beta_schedule().to(device)
    betas = betas_all[beta_idx]

    # Pre-compute baseline terms for the original configuration.
    W2d_beta = rbm.W.view(D * Q, H_beta)
    lin_h_beta = v_flat @ W2d_beta + rbm.b_h  # (B, H_beta)
    vbias_beta = (v3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

    U2d = rbm.U.view(D * Q, H_G)
    lin_h_G = v_flat @ U2d + rbm.b_ht  # (B, H_G)
    vbias_G = (v3d * rbm.c_v.unsqueeze(0)).sum(dim=(1, 2))  # (B,)

    def _compute_site(site_idx: int, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            v_site = v3d[:, site_idx, :]
            betas_sel = betas
            vbias_beta_sel = vbias_beta
            vbias_G_sel = vbias_G
            lin_beta_sel = lin_h_beta
            lin_G_sel = lin_h_G
        else:
            v_site = v3d[mask, site_idx, :]
            betas_sel = betas[mask]
            vbias_beta_sel = vbias_beta[mask]
            vbias_G_sel = vbias_G[mask]
            lin_beta_sel = lin_h_beta[mask]
            lin_G_sel = lin_h_G[mask]

        B_sel = v_site.size(0)
        if B_sel == 0:
            return torch.empty(0, device=device)

        true_idx = v_site.argmax(dim=1)
        batch_indices = torch.arange(B_sel, device=device)

        if rbm.use_E:
            W_site = rbm.W[site_idx]
            W_true = W_site[true_idx]
            delta_W_beta = W_site.unsqueeze(0) - W_true.unsqueeze(1)
            lin_term_beta = lin_beta_sel.unsqueeze(1) + delta_W_beta
            hidden_beta = F.softplus(betas_sel.view(-1, 1, 1) * lin_term_beta).sum(dim=2)

            b_site = rbm.b_v[site_idx]
            b_true = b_site[true_idx]
            delta_bv_beta = b_site.unsqueeze(0) - b_true.unsqueeze(1)
            energy_beta = -(
                betas_sel.view(-1, 1) * (vbias_beta_sel.view(-1, 1) + delta_bv_beta) + hidden_beta
            )
        else:
            energy_beta = torch.zeros(B_sel, Q, device=device)

        U_site = rbm.U[site_idx]
        U_true = U_site[true_idx]
        delta_U = U_site.unsqueeze(0) - U_true.unsqueeze(1)
        lin_term_G = lin_G_sel.unsqueeze(1) + delta_U
        hidden_G = F.softplus(lin_term_G).sum(dim=2)

        c_site = rbm.c_v[site_idx]
        c_true = c_site[true_idx]
        delta_cv = c_site.unsqueeze(0) - c_true.unsqueeze(1)
        energy_G = -(vbias_G_sel.view(-1, 1) + delta_cv + hidden_G)

        energy = energy_beta + energy_G
        logp = F.log_softmax(-energy, dim=1)
        return logp[batch_indices, true_idx]

    if single_random_site:
        sites = torch.randint(0, D, (B,), device=device)
        logp_true = torch.empty(B, device=device)
        for site_idx in torch.unique(sites):
            mask = sites == site_idx
            logp_true[mask] = _compute_site(int(site_idx), mask)
        per_sample = -logp_true
    else:
        logp_true_sum = torch.zeros(B, device=device)
        for site_idx in range(D):
            logp_true_sum += _compute_site(site_idx, None)
        per_sample = -logp_true_sum / float(D)

    if reduction == "none":
        return per_sample
    if reduction == "sum":
        return per_sample.sum()
    if reduction == "mean":
        return per_sample.mean()
    raise ValueError(f"Unsupported reduction mode: {reduction}")


@torch.no_grad()
def compute_pseudo_likelihood_incr_single(
    rbm: SingleTemperatureRBM,
    v: torch.Tensor,
    *,
    single_random_site: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Vectorised negative log pseudo-likelihood for the SingleTemperatureRBM."""

    rbm.eval()

    device = v.device
    B = v.size(0)
    D = rbm.D
    Q = rbm.Q
    H = rbm.hidden_units

    v3d = v.view(B, D, Q)
    v_flat = v

    W2d = rbm.W.view(D * Q, H)
    h_lin = v_flat @ W2d + rbm.b_h
    vbias = (v3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))

    if single_random_site:
        sites = torch.randint(0, D, (B,), device=device)
        rep = 1
    else:
        sites = torch.arange(D, device=device).repeat(B)
        rep = D

    B_eff = B * rep
    h_lin_eff = h_lin.repeat_interleave(rep, dim=0)
    vbias_eff = vbias.repeat_interleave(rep)

    W_site = rbm.W[sites]
    b_site = rbm.b_v[sites]

    v3d_eff = v3d.repeat_interleave(rep, dim=0)
    true_onehot = v3d_eff[torch.arange(B_eff, device=device), sites]
    k_idx = true_onehot.argmax(dim=1)

    delta_bv = b_site - b_site.gather(1, k_idx.unsqueeze(1))
    idx_W = k_idx.view(-1, 1, 1).expand(-1, 1, H)
    delta_W = W_site - W_site.gather(1, idx_W)

    logits = (
        vbias_eff.view(-1, 1) + delta_bv + F.softplus(h_lin_eff.unsqueeze(1) + delta_W).sum(dim=2)
    )
    logp = F.log_softmax(logits, dim=1)
    logp_true = logp[torch.arange(B_eff, device=device), k_idx]

    if single_random_site:
        per_seq = -logp_true
    else:
        per_seq = -logp_true.view(B, D).mean(dim=1)

    if reduction == "none":
        return per_seq
    if reduction == "sum":
        return per_seq.sum()
    if reduction == "mean":
        return per_seq.mean()
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def compute_loss(
    rbm: MultiTemperatureRBM,
    v_pos: torch.Tensor,
    beta_idx_pos: torch.Tensor,
    v_neg: torch.Tensor,
    beta_idx_neg: torch.Tensor,
    *,
    return_metrics: bool = False,
    pl_chunk_size: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_fe = rbm.free_energy(v_pos, beta_idx_pos)
    neg_fe = rbm.free_energy(v_neg, beta_idx_neg)
    contrastive_divergence = (pos_fe - neg_fe).mean()
    reg_loss = rbm.regularization_loss()
    loss = contrastive_divergence + reg_loss
    recon_tensor = torch.tensor(0.0, device=v_pos.device)
    pl_tensor = torch.tensor(0.0, device=v_pos.device)
    if return_metrics:
        recon_val = reconstruction_error(rbm, v_pos, beta_idx_pos)
        pl_val = compute_pseudo_likelihood_incr(
            rbm,
            v_pos,
            beta_idx_pos,
            chunk_size=pl_chunk_size,
        )
        recon_tensor = torch.tensor(recon_val, device=v_pos.device)
        pl_tensor = pl_val
    return loss, recon_tensor, pl_tensor


class SingleBetaRBM(SingleTemperatureRBM):  # pragma: no cover - shim
    """Deprecated alias for :class:`SingleTemperatureRBM`."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "SingleBetaRBM is deprecated; use SingleTemperatureRBM",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class BetaPottsRBM(MultiTemperatureRBM):  # pragma: no cover - shim
    """Deprecated alias for :class:`MultiTemperatureRBM`."""

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "BetaPottsRBM is deprecated; use MultiTemperatureRBM",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


single_beta_cd_loss = single_temperature_cd_loss

# Backwards compatibility with legacy imports.
BetaSchedule = TemperatureSchedule


__all__ = [
    "SingleTemperatureRBM",
    "TemperatureSchedule",
    "BetaSchedule",
    "MultiTemperatureRBM",
    "SingleBetaRBM",
    "BetaPottsRBM",
    "single_temperature_cd_loss",
    "single_beta_cd_loss",
    "sample_from_single_rbm",
    "sample_from_rbm",
    "onehot_to_rna_seq",
    "reconstruction_error",
    "reconstruction_error_single",
    "compute_pseudo_likelihood_incr",
    "compute_pseudo_likelihood_incr_single",
    "compute_loss",
]
