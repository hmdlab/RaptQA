"""Model definitions and common utilities for SELEX RBM."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F


from selex_rbm.utils import strip_gap_characters


@dataclass(frozen=True)
class AugmentedVisibleLayout:
    """Describe the concatenated visible blocks presented to the RBM."""

    sequence_length: int
    base_states: int = 4
    include_base: bool = True
    sequence_attr_composition_dim: int = 0
    sequence_attr_cluster_dim: int = 0
    sequence_attr_numeric_dim: int = 0
    per_base_states: int = 0
    msa_tokens: int = 0
    dot_tokens: int = 0

    @staticmethod
    def base_only(
        sequence_length: int,
        base_states: int = 4,
        *,
        include_base: bool = True,
    ) -> "AugmentedVisibleLayout":
        return AugmentedVisibleLayout(
            sequence_length=sequence_length,
            base_states=base_states,
            include_base=include_base,
        )

    @property
    def base_dim(self) -> int:
        if not self.include_base:
            return 0
        return self.sequence_length * self.base_states

    @property
    def sequence_attr_dim(self) -> int:
        return (
            self.sequence_attr_composition_dim
            + self.sequence_attr_cluster_dim
            + self.sequence_attr_numeric_dim
        )

    @property
    def per_base_dim(self) -> int:
        return self.sequence_length * self.per_base_states

    @property
    def msa_dim(self) -> int:
        return self.sequence_length * self.msa_tokens

    @property
    def total_dim(self) -> int:
        return (
            self.base_dim + self.sequence_attr_dim + self.per_base_dim + self.msa_dim + self.dot_dim
        )

    @property
    def dot_dim(self) -> int:
        return self.sequence_length * self.dot_tokens

    @property
    def base_slice(self) -> slice:
        return slice(0, self.base_dim)

    @property
    def sequence_attr_slice(self) -> Optional[slice]:
        if self.sequence_attr_dim == 0:
            return None
        start = self.base_dim
        end = start + self.sequence_attr_dim
        return slice(start, end)

    @property
    def sequence_composition_slice(self) -> Optional[slice]:
        if self.sequence_attr_composition_dim == 0:
            return None
        start = self.base_dim
        end = start + self.sequence_attr_composition_dim
        return slice(start, end)

    @property
    def sequence_cluster_slice(self) -> Optional[slice]:
        if self.sequence_attr_cluster_dim == 0:
            return None
        start = self.base_dim + self.sequence_attr_composition_dim
        end = start + self.sequence_attr_cluster_dim
        return slice(start, end)

    @property
    def sequence_numeric_slice(self) -> Optional[slice]:
        if self.sequence_attr_numeric_dim == 0:
            return None
        start = self.base_dim + self.sequence_attr_composition_dim + self.sequence_attr_cluster_dim
        end = start + self.sequence_attr_numeric_dim
        return slice(start, end)

    @property
    def sequence_continuous_slices(self) -> list[slice]:
        slices: list[slice] = []
        comp = self.sequence_composition_slice
        numeric = self.sequence_numeric_slice
        if comp is not None:
            slices.append(comp)
        if numeric is not None:
            slices.append(numeric)
        return slices

    @property
    def per_base_slice(self) -> Optional[slice]:
        if self.per_base_states == 0:
            return None
        start = self.base_dim + self.sequence_attr_dim
        end = start + self.per_base_dim
        return slice(start, end)

    @property
    def msa_slice(self) -> Optional[slice]:
        if self.msa_tokens == 0:
            return None
        start = self.base_dim + self.sequence_attr_dim + self.per_base_dim
        end = start + self.msa_dim
        return slice(start, end)

    @property
    def dot_slice(self) -> Optional[slice]:
        if self.dot_tokens == 0:
            return None
        start = self.base_dim + self.sequence_attr_dim + self.per_base_dim + self.msa_dim
        end = start + self.dot_dim
        return slice(start, end)

    def base_slice_for_position(self, position: int) -> slice:
        if not self.include_base:
            raise ValueError("base block disabled; no base slice available")
        start = position * self.base_states
        end = start + self.base_states
        return slice(start, end)

    def msa_slice_for_position(self, position: int) -> Optional[slice]:
        msa = self.msa_slice
        if msa is None:
            return None
        start = msa.start + position * self.msa_tokens
        end = start + self.msa_tokens
        return slice(start, end)


class SingleTemperatureRBM(nn.Module):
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

    if (
        getattr(potts, "visible_layout", None)
        and potts.visible_layout.total_dim != potts.D * potts.Q
    ):
        raise NotImplementedError(
            "collapse_beta_potts_to_single does not yet support augmented visible layouts"
        )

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


class TemperatureSchedule(BetaSchedule):
    """Legacy alias for BetaSchedule used in characterization tests."""

    pass


class MultiTemperatureRBM(nn.Module):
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
        visible_layout: Optional[AugmentedVisibleLayout] = None,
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

        layout = visible_layout or AugmentedVisibleLayout.base_only(D, Q)
        if layout.sequence_length != D:
            raise ValueError("visible layout sequence length mismatch")
        if layout.include_base and layout.base_states != Q:
            raise ValueError("visible layout base states mismatch")
        self._has_base = layout.include_base
        if layout.per_base_states:
            raise NotImplementedError("per-base structural features are not yet supported")

        self.visible_layout = layout
        self.visible_dim = layout.total_dim
        self._base_slice = layout.base_slice
        self._msa_slice = layout.msa_slice
        self._dot_slice = layout.dot_slice
        self._composition_slice = layout.sequence_composition_slice
        self._cluster_slice = layout.sequence_cluster_slice
        self._numeric_slice = layout.sequence_numeric_slice
        self._continuous_slices = layout.sequence_continuous_slices
        self._cont_dim = sum(sl.stop - sl.start for sl in self._continuous_slices)
        self._has_msa = layout.msa_tokens > 0 and self._msa_slice is not None
        self._has_cluster = layout.sequence_attr_cluster_dim > 0 and self._cluster_slice is not None
        self._has_dot = layout.dot_tokens > 0 and self._dot_slice is not None

        scale = 0.1
        if self.use_E:
            if self._has_base:
                self.W = nn.Parameter(torch.randn(D, Q, hidden_units) * scale)
                self.b_v = nn.Parameter(torch.zeros(D, Q))
            else:
                self.register_parameter("W", None)
                self.register_parameter("b_v", None)
            self.b_h = nn.Parameter(-torch.ones(hidden_units) + 1e-2 * torch.randn(hidden_units))
        else:
            if self._has_base:
                self.W = nn.Parameter(torch.zeros(D, Q, hidden_units), requires_grad=False)
                self.b_v = nn.Parameter(torch.zeros(D, Q), requires_grad=False)
            else:
                self.register_parameter("W", None)
                self.register_parameter("b_v", None)
            self.b_h = nn.Parameter(torch.zeros(hidden_units), requires_grad=False)

        if self._has_msa:
            self.W_msa = nn.Parameter(torch.randn(D, layout.msa_tokens, hidden_units) * scale)
            self.b_msa = nn.Parameter(torch.zeros(D, layout.msa_tokens))
        else:
            self.register_parameter("W_msa", None)
            self.register_parameter("b_msa", None)

        if layout.msa_tokens:
            self.U_msa = nn.Parameter(
                torch.randn(D, layout.msa_tokens, self.hidden_units_g) * scale
            )
            self.c_msa = nn.Parameter(torch.zeros(D, layout.msa_tokens))
        else:
            self.register_parameter("U_msa", None)
            self.register_parameter("c_msa", None)

        if self._has_dot:
            self.W_dot = nn.Parameter(torch.randn(D, layout.dot_tokens, hidden_units) * scale)
            self.b_dot = nn.Parameter(torch.zeros(D, layout.dot_tokens))
            self.U_dot = nn.Parameter(
                torch.randn(D, layout.dot_tokens, self.hidden_units_g) * scale
            )
            self.c_dot = nn.Parameter(torch.zeros(D, layout.dot_tokens))
        else:
            self.register_parameter("W_dot", None)
            self.register_parameter("b_dot", None)
            self.register_parameter("U_dot", None)
            self.register_parameter("c_dot", None)

        if self._has_cluster:
            cluster_dim = layout.sequence_attr_cluster_dim
            self.W_cluster = nn.Parameter(torch.randn(cluster_dim, hidden_units) * scale)
            self.b_cluster = nn.Parameter(torch.zeros(cluster_dim))
        else:
            self.register_parameter("W_cluster", None)
            self.register_parameter("b_cluster", None)

        if self._has_cluster:
            cluster_dim = layout.sequence_attr_cluster_dim
            self.U_cluster = nn.Parameter(torch.randn(cluster_dim, self.hidden_units_g) * scale)
            self.c_cluster = nn.Parameter(torch.zeros(cluster_dim))
        else:
            self.register_parameter("U_cluster", None)
            self.register_parameter("c_cluster", None)

        if self._cont_dim:
            self.W_cont = nn.Parameter(torch.randn(self._cont_dim, hidden_units) * scale)
            self.b_cont = nn.Parameter(torch.zeros(self._cont_dim))
        else:
            self.register_parameter("W_cont", None)
            self.register_parameter("b_cont", None)

        if self._cont_dim:
            self.U_cont = nn.Parameter(torch.randn(self._cont_dim, self.hidden_units_g) * scale)
            self.c_cont = nn.Parameter(torch.zeros(self._cont_dim))
        else:
            self.register_parameter("U_cont", None)
            self.register_parameter("c_cont", None)

        if self._has_base:
            self.U = nn.Parameter(torch.randn(D, Q, self.hidden_units_g) * scale)
            self.c_v = nn.Parameter(torch.zeros(D, Q))
        else:
            self.register_parameter("U", None)
            self.register_parameter("c_v", None)
        self.b_ht = nn.Parameter(-torch.ones(self.hidden_units_g))
        self.beta_schedule = BetaSchedule(num_betas)

    def _continuous_visible(self, v: torch.Tensor) -> Optional[torch.Tensor]:
        if self._cont_dim == 0:
            return None
        parts = [v[:, sl] for sl in self._continuous_slices]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1)

    def sample_h(
        self, v: torch.Tensor, beta_idx: torch.Tensor
    ) -> Tuple[
        Tuple[Optional[torch.Tensor], torch.Tensor], Tuple[Optional[torch.Tensor], torch.Tensor]
    ]:
        device = v.device
        batch = v.size(0)

        if self._has_base and self.U is not None:
            v_base_flat = v[:, self._base_slice]
            U2d = self.U.view(self.D * self.Q, self.hidden_units_g)
            lin_G = v_base_flat @ U2d + self.b_ht
        else:
            v_base_flat = None
            lin_G = self.b_ht.unsqueeze(0).expand(batch, -1)

        if self._has_msa and self.U_msa is not None and self._msa_slice is not None:
            v_msa_flat = v[:, self._msa_slice]
            U_msa = self.U_msa.view(self.D * self.visible_layout.msa_tokens, self.hidden_units_g)
            lin_G = lin_G + v_msa_flat @ U_msa
        else:
            v_msa_flat = None

        if self._has_dot and self.U_dot is not None and self._dot_slice is not None:
            v_dot_flat = v[:, self._dot_slice]
            U_dot = self.U_dot.view(self.D * self.visible_layout.dot_tokens, self.hidden_units_g)
            lin_G = lin_G + v_dot_flat @ U_dot
        else:
            v_dot_flat = None

        if self._has_cluster and self.U_cluster is not None and self._cluster_slice is not None:
            v_cluster = v[:, self._cluster_slice]
            lin_G = lin_G + v_cluster @ self.U_cluster
        else:
            v_cluster = None

        v_cont = self._continuous_visible(v) if self._cont_dim else None
        if self._cont_dim and self.U_cont is not None and v_cont is not None:
            lin_G = lin_G + v_cont @ self.U_cont

        p_h_G = torch.sigmoid(lin_G)
        h_G = torch.bernoulli(p_h_G)

        if self.use_E:
            betas = self.beta_schedule().to(device)[beta_idx]
            if self._has_base and self.W is not None and v_base_flat is not None:
                W2d = self.W.view(self.D * self.Q, self.hidden_units)
                lin_beta = v_base_flat @ W2d
            else:
                lin_beta = torch.zeros(batch, self.hidden_units, device=device)
            if self._has_msa and self.W_msa is not None and v_msa_flat is not None:
                W_msa = self.W_msa.view(self.D * self.visible_layout.msa_tokens, self.hidden_units)
                lin_beta = lin_beta + v_msa_flat @ W_msa
            if self._has_dot and self.W_dot is not None and v_dot_flat is not None:
                W_dot = self.W_dot.view(self.D * self.visible_layout.dot_tokens, self.hidden_units)
                lin_beta = lin_beta + v_dot_flat @ W_dot
            if self._has_cluster and self.W_cluster is not None and v_cluster is not None:
                lin_beta = lin_beta + v_cluster @ self.W_cluster
            lin_beta = lin_beta + self.b_h
            lin_total = betas.unsqueeze(1) * lin_beta
            if v_cont is not None and self.W_cont is not None:
                lin_total = lin_total + v_cont @ self.W_cont
            p_h_E = torch.sigmoid(lin_total)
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
        betas = self.beta_schedule().to(device)[beta_idx]

        v_out = torch.zeros(B, self.visible_dim, device=device)
        probs = torch.zeros_like(v_out)

        h_G = h_pair[1]
        h_E = h_pair[0]

        if self._has_base and self.U is not None and self.c_v is not None:
            U2dT = self.U.permute(2, 0, 1).reshape(self.hidden_units_g, self.D * self.Q)
            logits_G = h_G @ U2dT
            cv_flat = self.c_v.view(-1).unsqueeze(0)

            if self.use_E and h_E is not None and self.W is not None and self.b_v is not None:
                W2dT = self.W.permute(2, 0, 1).reshape(self.hidden_units, self.D * self.Q)
                logits_beta = h_E @ W2dT
                bv_flat = self.b_v.view(-1).unsqueeze(0)
                base_logits = betas.unsqueeze(1) * (logits_beta + bv_flat) + (logits_G + cv_flat)
            else:
                base_logits = logits_G + cv_flat

            base_probs = F.softmax(base_logits.view(B * self.D, self.Q), dim=1)
            base_cat = torch.multinomial(base_probs, 1)
            base_onehot = torch.zeros_like(base_probs).scatter_(1, base_cat, 1.0)
            base_sample = base_onehot.view(B, self.D * self.Q)
            v_out[:, self._base_slice] = base_sample
            probs[:, self._base_slice] = base_probs.view(B, self.D * self.Q)

        # MSA tokens (per position softmax)
        if self._has_msa and self.W_msa is not None:
            if self.use_E and h_E is not None:
                W_msa_T = self.W_msa.permute(2, 0, 1).reshape(
                    self.hidden_units,
                    self.visible_layout.msa_dim,
                )
                logits_msa = h_E @ W_msa_T
                b_msa_flat = self.b_msa.view(-1).unsqueeze(0)
                logits_msa = betas.unsqueeze(1) * (logits_msa + b_msa_flat)
            else:
                logits_msa = torch.zeros(B, self.visible_layout.msa_dim, device=device)
                if self.b_msa is not None:
                    logits_msa += self.b_msa.view(-1).unsqueeze(0)

            if self.U_msa is not None:
                U_msa_T = self.U_msa.permute(2, 0, 1).reshape(
                    self.hidden_units_g,
                    self.visible_layout.msa_dim,
                )
                logits_msa = logits_msa + h_G @ U_msa_T
            if self.c_msa is not None:
                logits_msa = logits_msa + self.c_msa.view(-1).unsqueeze(0)

            tokens = self.visible_layout.msa_tokens
            logits_msa_2d = logits_msa.view(B * self.D, tokens)
            probs_msa = F.softmax(logits_msa_2d, dim=1)
            cat_msa = torch.multinomial(probs_msa, 1)
            oh_msa = torch.zeros_like(probs_msa).scatter_(1, cat_msa, 1.0)
            msa_sample = oh_msa.view(B, self.visible_layout.msa_dim)
            v_out[:, self._msa_slice] = msa_sample
            probs[:, self._msa_slice] = probs_msa.view(B, self.visible_layout.msa_dim)

        if self._has_dot and self.W_dot is not None and self._dot_slice is not None:
            if self.use_E and h_E is not None:
                W_dot_T = self.W_dot.permute(2, 0, 1).reshape(
                    self.hidden_units,
                    self.visible_layout.dot_dim,
                )
                logits_dot = h_E @ W_dot_T
                b_dot_flat = self.b_dot.view(-1).unsqueeze(0)
                logits_dot = betas.unsqueeze(1) * (logits_dot + b_dot_flat)
            else:
                logits_dot = torch.zeros(B, self.visible_layout.dot_dim, device=device)
                if self.b_dot is not None:
                    logits_dot += self.b_dot.view(-1).unsqueeze(0)

            if self.U_dot is not None:
                U_dot_T = self.U_dot.permute(2, 0, 1).reshape(
                    self.hidden_units_g,
                    self.visible_layout.dot_dim,
                )
                logits_dot = logits_dot + h_G @ U_dot_T
            if self.c_dot is not None:
                logits_dot = logits_dot + self.c_dot.view(-1).unsqueeze(0)

            tokens = self.visible_layout.dot_tokens
            logits_dot_2d = logits_dot.view(B * self.D, tokens)
            probs_dot = F.softmax(logits_dot_2d, dim=1)
            cat_dot = torch.multinomial(probs_dot, 1)
            dot_onehot = torch.zeros_like(probs_dot).scatter_(1, cat_dot, 1.0)
            dot_sample = dot_onehot.view(B, self.visible_layout.dot_dim)
            v_out[:, self._dot_slice] = dot_sample
            probs[:, self._dot_slice] = probs_dot.view(B, self.visible_layout.dot_dim)

        # Cluster one-hot
        if self._has_cluster and self.b_cluster is not None and self._cluster_slice is not None:
            if self.use_E and h_E is not None and self.W_cluster is not None:
                logits_cluster = h_E @ self.W_cluster.T + self.b_cluster.unsqueeze(0)
                logits_cluster = betas.unsqueeze(1) * logits_cluster
            else:
                logits_cluster = self.b_cluster.unsqueeze(0).expand(B, -1)
            if self.U_cluster is not None:
                logits_cluster = logits_cluster + h_G @ self.U_cluster.T
            if self.c_cluster is not None:
                logits_cluster = logits_cluster + self.c_cluster.unsqueeze(0)
            probs_cluster = F.softmax(logits_cluster, dim=1)
            cat_cluster = torch.multinomial(probs_cluster, 1)
            cluster_onehot = torch.zeros_like(probs_cluster).scatter_(1, cat_cluster, 1.0)
            v_out[:, self._cluster_slice] = cluster_onehot
            probs[:, self._cluster_slice] = probs_cluster

        # Continuous (composition + numeric) treated as Bernoulli units
        if self._cont_dim and self.b_cont is not None:
            logits_cont = self.b_cont.unsqueeze(0).expand(B, -1)
            if self.use_E and h_E is not None and self.W_cont is not None:
                logits_cont = logits_cont + h_E @ self.W_cont.T
            if self.U_cont is not None:
                logits_cont = logits_cont + h_G @ self.U_cont.T
            if self.c_cont is not None:
                logits_cont = logits_cont + self.c_cont.unsqueeze(0)
            probs_cont = torch.sigmoid(logits_cont)
            sample_cont = torch.bernoulli(probs_cont)
            offset = 0
            if self._composition_slice is not None:
                width = self._composition_slice.stop - self._composition_slice.start
                v_out[:, self._composition_slice] = sample_cont[:, offset : offset + width]
                probs[:, self._composition_slice] = probs_cont[:, offset : offset + width]
                offset += width
            if self._numeric_slice is not None:
                width = self._numeric_slice.stop - self._numeric_slice.start
                v_out[:, self._numeric_slice] = sample_cont[:, offset : offset + width]
                probs[:, self._numeric_slice] = probs_cont[:, offset : offset + width]

        return v_out, probs

    def forward(self, v: torch.Tensor, beta_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beta_idx = beta_idx.long().to(v.device)
        (h_E, h_G), _ = self.sample_h(v, beta_idx)
        v_recon, p_v = self.sample_v((h_E, h_G), beta_idx)
        return v_recon, p_v

    def free_energy(self, v: torch.Tensor, beta_idx: torch.Tensor) -> torch.Tensor:
        B = v.size(0)
        device = v.device

        vbias_G = torch.zeros(B, device=device)
        if self._has_base and self.U is not None and self.c_v is not None:
            v_base = v[:, self._base_slice].view(B, self.D, self.Q)
            v_base_flat = v[:, self._base_slice]
            vbias_G = vbias_G + (v_base * self.c_v.unsqueeze(0)).sum(dim=(1, 2))
            U2d = self.U.view(self.D * self.Q, self.hidden_units_g)
            lin_G = v_base_flat @ U2d + self.b_ht
        else:
            v_base = None
            v_base_flat = None
            lin_G = self.b_ht.unsqueeze(0).expand(B, -1)
        if (
            self._has_msa
            and self.U_msa is not None
            and self.c_msa is not None
            and self._msa_slice is not None
        ):
            v_msa = v[:, self._msa_slice].view(B, self.D, self.visible_layout.msa_tokens)
            v_msa_flat = v[:, self._msa_slice]
            vbias_G = vbias_G + (v_msa * self.c_msa.unsqueeze(0)).sum(dim=(1, 2))
            U_msa = self.U_msa.view(
                self.D * self.visible_layout.msa_tokens,
                self.hidden_units_g,
            )
            lin_G = lin_G + v_msa_flat @ U_msa
        else:
            v_msa = None
            v_msa_flat = None

        if (
            self._has_dot
            and self.U_dot is not None
            and self.c_dot is not None
            and self._dot_slice is not None
        ):
            v_dot = v[:, self._dot_slice].view(B, self.D, self.visible_layout.dot_tokens)
            v_dot_flat = v[:, self._dot_slice]
            vbias_G = vbias_G + (v_dot * self.c_dot.unsqueeze(0)).sum(dim=(1, 2))
            U_dot = self.U_dot.view(
                self.D * self.visible_layout.dot_tokens,
                self.hidden_units_g,
            )
            lin_G = lin_G + v_dot_flat @ U_dot
        else:
            v_dot = None
            v_dot_flat = None

        if (
            self._has_cluster
            and self.U_cluster is not None
            and self.c_cluster is not None
            and self._cluster_slice is not None
        ):
            v_cluster = v[:, self._cluster_slice]
            vbias_G = vbias_G + (v_cluster * self.c_cluster.unsqueeze(0)).sum(dim=1)
            lin_G = lin_G + v_cluster @ self.U_cluster
        else:
            v_cluster = None

        v_cont = self._continuous_visible(v) if self._cont_dim else None
        if (
            self._cont_dim
            and self.U_cont is not None
            and self.c_cont is not None
            and v_cont is not None
        ):
            vbias_G = vbias_G + (v_cont * self.c_cont.unsqueeze(0)).sum(dim=1)
            lin_G = lin_G + v_cont @ self.U_cont

        hidden_G = F.softplus(lin_G).sum(dim=1)

        if not self.use_E:
            return -(vbias_G + hidden_G)

        betas = self.beta_schedule().to(device)[beta_idx]
        total_bias = vbias_G

        if (
            self._has_base
            and self.W is not None
            and self.b_v is not None
            and v_base is not None
            and v_base_flat is not None
        ):
            total_bias = total_bias + betas * (v_base * self.b_v.unsqueeze(0)).sum(dim=(1, 2))
            lin_beta = v_base_flat @ self.W.view(self.D * self.Q, self.hidden_units)
        else:
            lin_beta = torch.zeros(B, self.hidden_units, device=device)

        if self._has_msa and self.W_msa is not None:
            if v_msa is None or v_msa_flat is None:
                v_msa = v[:, self._msa_slice].view(B, self.D, self.visible_layout.msa_tokens)
                v_msa_flat = v[:, self._msa_slice]
            total_bias = total_bias + betas * (v_msa * self.b_msa.unsqueeze(0)).sum(dim=(1, 2))
            lin_beta = lin_beta + v_msa_flat @ self.W_msa.view(
                self.D * self.visible_layout.msa_tokens,
                self.hidden_units,
            )

        if self._has_dot and self.W_dot is not None:
            if v_dot is None or v_dot_flat is None:
                v_dot = v[:, self._dot_slice].view(B, self.D, self.visible_layout.dot_tokens)
                v_dot_flat = v[:, self._dot_slice]
            total_bias = total_bias + betas * (v_dot * self.b_dot.unsqueeze(0)).sum(dim=(1, 2))
            lin_beta = lin_beta + v_dot_flat @ self.W_dot.view(
                self.D * self.visible_layout.dot_tokens,
                self.hidden_units,
            )

        if self._has_cluster and self.W_cluster is not None:
            if v_cluster is None:
                v_cluster = v[:, self._cluster_slice]
            total_bias = total_bias + betas * (v_cluster * self.b_cluster.unsqueeze(0)).sum(dim=1)
            lin_beta = lin_beta + v_cluster @ self.W_cluster

        lin_total = betas.unsqueeze(1) * (lin_beta + self.b_h)

        if self._cont_dim and self.W_cont is not None and self.b_cont is not None:
            if v_cont is None:
                v_cont = self._continuous_visible(v)
            if v_cont is not None:
                total_bias = total_bias + (v_cont * self.b_cont.unsqueeze(0)).sum(dim=1)
                lin_total = lin_total + v_cont @ self.W_cont

        hidden_beta = F.softplus(lin_total).sum(dim=1)
        return -(total_bias + hidden_beta + hidden_G)

    def l1_square_regularization(self) -> torch.Tensor:
        if self.l1_square_lambda <= 0:
            return torch.tensor(0.0, device=self.b_h.device)

        reg: Optional[torch.Tensor] = None
        if self.W is not None:
            W_abs = self.W.abs()
            reg = (W_abs.sum(dim=(0, 1)) ** 2).sum()
        if self.W_dot is not None:
            W_dot_abs = self.W_dot.abs()
            reg_dot = (W_dot_abs.sum(dim=(0, 1)) ** 2).sum()
            reg = reg_dot if reg is None else reg + reg_dot

        if reg is None:
            return torch.tensor(0.0, device=self.b_h.device)
        return 0.5 * self.l1_square_lambda * reg

    def l1_regularization(self) -> torch.Tensor:
        if self.l1_lambda <= 0:
            return torch.tensor(0.0, device=self.b_h.device)

        reg: Optional[torch.Tensor] = None
        if self.W is not None:
            reg = self.W.abs().sum()
        if self.W_dot is not None:
            reg_dot = self.W_dot.abs().sum()
            reg = reg_dot if reg is None else reg + reg_dot

        if reg is None:
            return torch.tensor(0.0, device=self.b_h.device)
        return self.l1_lambda * reg

    def diversity_loss(self) -> torch.Tensor:
        if self.diversity_lambda <= 0 or not self.use_E or self.W is None:
            return torch.tensor(0.0, device=self.b_h.device)
        W_flat = self.W.view(self.D * self.Q, self.hidden_units)
        gram = W_flat.t() @ W_flat
        diff = gram - torch.diag(torch.diagonal(gram))
        return self.diversity_lambda * diff.abs().sum()

    def regularization_loss(self) -> torch.Tensor:
        return self.l1_square_regularization() + self.l1_regularization() + self.diversity_loss()


def sample_from_rbm(
    rbm: MultiTemperatureRBM,
    beta_idx: int,
    num_samples: int,
    burn_in: int = 100,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    if not getattr(rbm, "_has_base", True):
        raise RuntimeError(
            "Base block disabled; sample_from_rbm only supports models with base Potts units."
        )
    rbm.eval()
    D = rbm.D
    Q = rbm.Q
    with torch.no_grad():
        layout = getattr(rbm, "visible_layout", AugmentedVisibleLayout.base_only(D, Q))
        v = torch.zeros(num_samples, layout.total_dim, device=device)

        # Base nucleotides
        base = torch.zeros(num_samples, D, Q, device=device)
        for i in range(D):
            cats = torch.randint(Q, size=(num_samples,), device=device)
            base[torch.arange(num_samples), i, cats] = 1.0
        v[:, layout.base_slice] = base.view(num_samples, D * Q)

        # Cluster one-hot initialisation (uniform)
        if layout.sequence_attr_cluster_dim and layout.sequence_cluster_slice is not None:
            cluster_probs = torch.full(
                (num_samples, layout.sequence_attr_cluster_dim),
                1.0 / layout.sequence_attr_cluster_dim,
                device=device,
            )
            cluster_idx = torch.multinomial(cluster_probs, 1)
            cluster_onehot = torch.zeros_like(cluster_probs).scatter_(1, cluster_idx, 1.0)
            v[:, layout.sequence_cluster_slice] = cluster_onehot

        # Continuous attributes initialised with random values in [0, 1]
        if layout.sequence_composition_slice is not None:
            width = layout.sequence_composition_slice.stop - layout.sequence_composition_slice.start
            v[:, layout.sequence_composition_slice] = torch.rand(num_samples, width, device=device)
        if layout.sequence_numeric_slice is not None:
            width = layout.sequence_numeric_slice.stop - layout.sequence_numeric_slice.start
            v[:, layout.sequence_numeric_slice] = torch.rand(num_samples, width, device=device)

        # MSA tokens initialisation (uniform one-hot)
        if layout.msa_tokens and layout.msa_slice is not None:
            tokens = layout.msa_tokens
            rows = torch.arange(num_samples, device=device)
            for pos in range(D):
                cats = torch.randint(tokens, size=(num_samples,), device=device)
                offset = layout.msa_slice.start + pos * tokens
                v[rows, offset + cats] = 1.0

        v = v.to(device)
        bidx_tensor = torch.full((num_samples,), beta_idx, device=device, dtype=torch.long)
        for _ in range(burn_in):
            v, _ = rbm(v, bidx_tensor)
    return v[:, layout.base_slice].view(num_samples, D, Q)


def onehot_to_rna_seq(v3d: torch.Tensor) -> str:
    """Convert one-hot encoded visible units into an RNA sequence string."""

    if v3d.dim() == 1:
        total = v3d.numel()
        if total % 4 != 0:
            raise ValueError("Flattened visible tensor length must be divisible by 4.")
        v3d = v3d.view(total // 4, 4)
    elif v3d.dim() != 2:
        raise ValueError("onehot_to_rna_seq expects a 1-D or 2-D tensor.")

    if v3d.size(1) < 4:
        raise ValueError("Visible tensor must contain at least four states per position.")

    indices = v3d.argmax(dim=1).cpu().tolist()
    mapping = {0: "A", 1: "C", 2: "G", 3: "U"}
    sequence = "".join(mapping.get(idx, "-") for idx in indices)
    return strip_gap_characters(sequence)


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

    if not getattr(rbm, "_has_base", True):
        raise RuntimeError("Pseudo-likelihood is undefined when base Potts units are disabled.")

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

    if not getattr(rbm, "_has_base", True):
        raise RuntimeError("Pseudo-likelihood is undefined when base Potts units are disabled.")

    device = v.device
    B = batch_size
    D = rbm.D
    Q = rbm.Q
    H_beta = rbm.hidden_units
    H_G = rbm.hidden_units_g

    v_base = v[:, rbm._base_slice]
    v3d = v_base.view(B, D, Q)
    v_flat = v_base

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
    reg_loss = rbm.l1_square_regularization() + rbm.l1_regularization() + rbm.diversity_loss()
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


__all__ = [
    "SingleTemperatureRBM",
    "BetaSchedule",
    "TemperatureSchedule",
    "MultiTemperatureRBM",
    "SingleBetaRBM",
    "BetaPottsRBM",
    "single_temperature_cd_loss",
    "AugmentedVisibleLayout",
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
