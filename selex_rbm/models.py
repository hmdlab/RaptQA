"""Model definitions and common utilities for SELEX RBM."""

from __future__ import annotations

from typing import Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleBetaRBM(nn.Module):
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
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        if reg_lambda is not None:
            l1_square_lambda = reg_lambda
        self.l1_square_lambda = l1_square_lambda
        self.l1_lambda = l1_lambda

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


def single_beta_cd_loss(rbm: SingleBetaRBM, v0: torch.Tensor, cd_k: int = 1) -> torch.Tensor:
    F0 = rbm.free_energy(v0).mean()
    vk = v0.clone()
    for _ in range(cd_k):
        vk, _ = rbm(vk)
    Fk = rbm.free_energy(vk).mean()
    cd_val = F0 - Fk
    reg_val = rbm.regularization_loss()
    return cd_val + reg_val


def sample_from_single_rbm(
    rbm: SingleBetaRBM,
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
    potts: "BetaPottsRBM",
    beta_idx: int,
    *,
    include_g: bool = True,
    device: Optional[torch.device] = None,
) -> SingleBetaRBM:
    """Collapse a :class:`BetaPottsRBM` into a :class:`SingleBetaRBM` at ``beta_idx``.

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

    single = SingleBetaRBM(D, Q, hidden_total).to(device)
    with torch.no_grad():
        single.W.copy_(W_star)
        single.b_v.copy_(bv_star)
        single.b_h.copy_(bh_star)
    return single


class BetaSchedule(nn.Module):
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


class BetaPottsRBM(nn.Module):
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
        super().__init__()
        self.D = D
        self.Q = Q
        self.hidden_units = hidden_units
        self.hidden_units_g = hidden_units_g or hidden_units
        if reg_lambda is not None:
            l1_square_lambda = reg_lambda
        self.l1_square_lambda = l1_square_lambda
        self.beta_reg_lambda = beta_reg_lambda
        self.l1_lambda = l1_lambda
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
        self.beta_schedule = BetaSchedule(num_betas)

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

    def diversity_loss(self) -> torch.Tensor:
        if self.diversity_lambda <= 0 or not self.use_E:
            return torch.tensor(0.0, device=self.W.device)
        W_flat = self.W.view(self.D * self.Q, self.hidden_units)
        gram = W_flat.t() @ W_flat
        diff = gram - torch.diag(torch.diagonal(gram))
        return self.diversity_lambda * diff.abs().sum()

    def regularization_loss(self) -> torch.Tensor:
        return self.l1_square_regularization() + self.l1_regularization() + self.diversity_loss()


def sample_from_rbm(
    rbm: BetaPottsRBM,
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
    rbm: BetaPottsRBM,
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
    rbm: SingleBetaRBM,
    v: torch.Tensor,
    reduction: str = "mean",
):
    rbm.eval()
    with torch.no_grad():
        v_recon, _ = rbm(v)
        diff = (v - v_recon).abs().sum(dim=1)
    return _apply_reduction(diff, reduction)


def compute_pseudo_likelihood_incr(
    rbm: BetaPottsRBM,
    v: torch.Tensor,
    beta_idx: torch.Tensor,
    *,
    single_random_site: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    D = rbm.D
    Q = rbm.Q
    v = v.view(v.size(0), D, Q)
    beta_idx = beta_idx.to(v.device, dtype=torch.long)

    if single_random_site:
        batch_indices = torch.arange(v.size(0), device=v.device)
        sites = torch.randint(0, D, (v.size(0),), device=v.device)
        logits = torch.zeros(v.size(0), Q, device=v.device)
        for q in range(Q):
            v_flipped = v.clone()
            v_flipped[batch_indices, sites, :] = 0
            v_flipped[batch_indices, sites, q] = 1
            logits[:, q] = -rbm.free_energy(v_flipped.view(v.size(0), D * Q), beta_idx)
        logprob = logits.log_softmax(dim=1)
        target = v[batch_indices, sites, :]
        values = (target * logprob).sum(dim=1)
    else:
        values = torch.zeros(v.size(0), device=v.device)
        for i in range(D):
            logits = torch.zeros(v.size(0), Q, device=v.device)
            for q in range(Q):
                v_flipped = v.clone()
                v_flipped[:, i, :] = 0
                v_flipped[:, i, q] = 1
                logits[:, q] = -rbm.free_energy(v_flipped.view(v.size(0), D * Q), beta_idx)
            logprob = logits.log_softmax(dim=1)
            target = v[:, i, :]
            values += (target * logprob).sum(dim=1)

    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def compute_pseudo_likelihood_incr_single(
    rbm: SingleBetaRBM,
    v: torch.Tensor,
    *,
    single_random_site: bool = False,
    reduction: str = "mean",
) -> torch.Tensor:
    D = rbm.D
    Q = rbm.Q
    v = v.view(v.size(0), D, Q)

    if single_random_site:
        batch_indices = torch.arange(v.size(0), device=v.device)
        sites = torch.randint(0, D, (v.size(0),), device=v.device)
        logits = torch.zeros(v.size(0), Q, device=v.device)
        for q in range(Q):
            v_flipped = v.clone()
            v_flipped[batch_indices, sites, :] = 0
            v_flipped[batch_indices, sites, q] = 1
            logits[:, q] = -rbm.free_energy(v_flipped.view(v.size(0), D * Q))
        logprob = logits.log_softmax(dim=1)
        target = v[batch_indices, sites, :]
        values = (target * logprob).sum(dim=1)
    else:
        values = torch.zeros(v.size(0), device=v.device)
        for i in range(D):
            logits = torch.zeros(v.size(0), Q, device=v.device)
            for q in range(Q):
                v_flipped = v.clone()
                v_flipped[:, i, :] = 0
                v_flipped[:, i, q] = 1
                logits[:, q] = -rbm.free_energy(v_flipped.view(v.size(0), D * Q))
            logprob = logits.log_softmax(dim=1)
            target = v[:, i, :]
            values += (target * logprob).sum(dim=1)

    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def compute_loss(
    rbm: BetaPottsRBM,
    v_pos: torch.Tensor,
    beta_idx_pos: torch.Tensor,
    v_neg: torch.Tensor,
    beta_idx_neg: torch.Tensor,
    *,
    return_metrics: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos_fe = rbm.free_energy(v_pos, beta_idx_pos)
    neg_fe = rbm.free_energy(v_neg, beta_idx_neg)
    contrastive_divergence = (pos_fe - neg_fe).mean()
    reg_loss = rbm.l1_square_regularization() + rbm.l1_regularization() + rbm.diversity_loss()
    loss = contrastive_divergence + reg_loss
    recon_tensor = torch.tensor(0.0, device=v_pos.device)
    pl_tensor = torch.tensor(0.0, device=v_pos.device)
    if return_metrics:
        recon_val = reconstruction_error(rbm, v_pos, beta_idx_pos)
        pl_val = compute_pseudo_likelihood_incr(rbm, v_pos, beta_idx_pos)
        recon_tensor = torch.tensor(recon_val, device=v_pos.device)
        pl_tensor = pl_val
    return loss, recon_tensor, pl_tensor


__all__ = [
    "SingleBetaRBM",
    "BetaSchedule",
    "BetaPottsRBM",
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
