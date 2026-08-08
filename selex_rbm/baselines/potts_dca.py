"""Pairwise Potts (DCA-like) baselines.

This module implements a multi-β Potts model that can be trained via either
(negative) pseudo-likelihood or persistent contrastive divergence (PCD).
It is intended as a likelihood-based baseline for SELEX sequence modelling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from selex_rbm.models import BetaSchedule


@dataclass(frozen=True)
class PottsDCASpec:
    D: int
    Q: int
    num_betas: int
    include_g_fields: bool = True
    include_g_couplings: bool = False

    @property
    def L(self) -> int:
        return self.D * self.Q


def _build_intra_position_mask(D: int, Q: int, device: torch.device) -> torch.Tensor:
    """Return a (D*Q, D*Q) mask that zeros couplings within the same position."""

    L = D * Q
    mask = torch.ones((L, L), device=device, dtype=torch.float32)
    for pos in range(D):
        sl = slice(pos * Q, (pos + 1) * Q)
        mask[sl, sl] = 0.0
    return mask


class MultiBetaPottsDCA(nn.Module):
    """Multi-β Potts model trained with pseudo-likelihood.

    The conditional distribution for each site i is parameterised as:

      logits_i(a) = β * (hE_i(a) + Σ_{j≠i} J_E[i,a,j,x_j]) + (hG_i(a) + Σ_{j≠i} J_G[i,a,j,x_j])

    When ``include_g_fields`` is enabled, β=0 samples still contribute via the G-fields,
    mirroring the RBM E/G decomposition used in the multi-β pipeline.
    """

    _coupling_mask: torch.Tensor

    def __init__(self, spec: PottsDCASpec):
        super().__init__()
        if spec.D <= 0 or spec.Q <= 1:
            raise ValueError("Invalid PottsDCASpec: require D>0 and Q>1")
        if spec.num_betas <= 0:
            raise ValueError("Invalid PottsDCASpec: require num_betas>0")

        self.spec = spec
        self.beta_schedule = BetaSchedule(spec.num_betas)

        L = spec.L
        self.h_E = nn.Parameter(torch.zeros(L, dtype=torch.float32))
        self.J_E = nn.Parameter(torch.zeros((L, L), dtype=torch.float32))

        if spec.include_g_fields:
            self.h_G = nn.Parameter(torch.zeros(L, dtype=torch.float32))
        else:
            self.register_parameter("h_G", None)

        if spec.include_g_couplings:
            self.J_G = nn.Parameter(torch.zeros((L, L), dtype=torch.float32))
        else:
            self.register_parameter("J_G", None)

        mask = _build_intra_position_mask(spec.D, spec.Q, device=torch.device("cpu"))
        self.register_buffer("_coupling_mask", mask, persistent=False)

    @property
    def D(self) -> int:
        return self.spec.D

    @property
    def Q(self) -> int:
        return self.spec.Q

    @property
    def num_betas(self) -> int:
        return self.spec.num_betas

    def betas(self, *, device: torch.device | None = None) -> torch.Tensor:
        betas = cast(torch.Tensor, self.beta_schedule())
        if device is not None:
            betas = betas.to(device)
        return betas

    def _masked_couplings(self, J: torch.Tensor) -> torch.Tensor:
        if self._coupling_mask.device != J.device:
            self._coupling_mask = _build_intra_position_mask(self.D, self.Q, device=J.device)
        return J * self._coupling_mask

    def conditional_logits(
        self,
        onehot_flat: torch.Tensor,
        beta_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Return conditional logits with shape (B, D, Q)."""

        if onehot_flat.dim() != 2 or onehot_flat.size(1) != self.D * self.Q:
            raise ValueError("onehot_flat must have shape (B, D*Q)")
        if beta_idx.dim() != 1 or beta_idx.size(0) != onehot_flat.size(0):
            raise ValueError("beta_idx must have shape (B,)")

        device = onehot_flat.device
        betas = self.betas(device=device)
        beta_vals = betas[beta_idx].to(dtype=onehot_flat.dtype)

        J_E = self._masked_couplings(self.J_E)
        logits_E = onehot_flat @ J_E.T + self.h_E.unsqueeze(0)
        logits = beta_vals.unsqueeze(1) * logits_E

        if self.h_G is not None:
            logits = logits + self.h_G.unsqueeze(0)

        if self.J_G is not None:
            J_G = self._masked_couplings(self.J_G)
            logits = logits + onehot_flat @ J_G.T

        return logits.view(onehot_flat.size(0), self.D, self.Q)

    def pseudo_neg_loglik(
        self,
        onehot_flat: torch.Tensor,
        beta_idx: torch.Tensor,
        *,
        reduction: str = "none",
    ) -> torch.Tensor:
        """Negative log pseudo-likelihood summed over positions.

        Returns:
          - shape (B,) when reduction="none"
          - scalar when reduction in {"mean","sum"}
        """

        logits = self.conditional_logits(onehot_flat, beta_idx)
        targets = onehot_flat.view(onehot_flat.size(0), self.D, self.Q).argmax(dim=2)

        loss_flat = F.cross_entropy(
            logits.reshape(-1, self.Q),
            targets.reshape(-1),
            reduction="none",
        )
        loss_per_seq = loss_flat.view(onehot_flat.size(0), self.D).sum(dim=1)

        if reduction == "none":
            return loss_per_seq
        if reduction == "mean":
            return loss_per_seq.mean()
        if reduction == "sum":
            return loss_per_seq.sum()
        raise ValueError(f"Unsupported reduction={reduction!r}")

    # ------------------------------------------------------------------
    # PCD training support
    # ------------------------------------------------------------------

    def free_energy(
        self,
        onehot_flat: torch.Tensor,
        beta_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Potts energy E(v; β_r) with gradient flow for CD/PCD training.

        E(v; β_r) = -β_r·(v^T h_E + ½ v^T J_E v) - (v^T h_G [+ ½ v^T J_G v])

        Returns shape ``(B,)``.
        """
        device = onehot_flat.device
        betas = self.betas(device=device)
        beta_vals = betas[beta_idx].to(dtype=onehot_flat.dtype)

        J_E = self._masked_couplings(self.J_E)
        J_E_sym = 0.5 * (J_E + J_E.T)

        field_E = onehot_flat @ self.h_E
        coupling_E = 0.5 * (onehot_flat @ J_E_sym * onehot_flat).sum(dim=1)
        energy = -beta_vals * (field_E + coupling_E)

        if self.h_G is not None:
            energy = energy - (onehot_flat @ self.h_G)

        if self.J_G is not None:
            J_G = self._masked_couplings(self.J_G)
            J_G_sym = 0.5 * (J_G + J_G.T)
            coupling_G = 0.5 * (onehot_flat @ J_G_sym * onehot_flat).sum(dim=1)
            energy = energy - coupling_G

        return cast(torch.Tensor, energy)

    @torch.no_grad()
    def gibbs_step(
        self,
        onehot_flat: torch.Tensor,
        beta_idx: torch.Tensor,
    ) -> torch.Tensor:
        """One full Gibbs sweep for PCD (no gradient).

        Returns a new one-hot flat tensor ``(B, D*Q)`` with each position
        resampled conditioned on all other positions.
        """
        B = onehot_flat.size(0)
        D, Q = self.D, self.Q
        device = onehot_flat.device

        betas = self.betas(device=device)
        beta_vals = betas[beta_idx].to(dtype=onehot_flat.dtype)

        J_E = self._masked_couplings(self.J_E)
        J_E_sym = 0.5 * (J_E + J_E.T)

        J_G_sym = None
        if self.J_G is not None:
            J_G = self._masked_couplings(self.J_G)
            J_G_sym = 0.5 * (J_G + J_G.T)

        vis = onehot_flat.clone()
        for pos in range(D):
            sl = slice(pos * Q, (pos + 1) * Q)

            logits_E = self.h_E[sl].unsqueeze(0) + vis @ J_E_sym[sl, :].T
            logits = beta_vals.unsqueeze(1) * logits_E

            if self.h_G is not None:
                logits = logits + self.h_G[sl].unsqueeze(0)
            if J_G_sym is not None:
                logits = logits + vis @ J_G_sym[sl, :].T

            probs = F.softmax(logits, dim=-1)
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
            new_oh = torch.zeros(B, Q, device=device, dtype=vis.dtype)
            new_oh.scatter_(1, sampled.unsqueeze(1), 1.0)
            vis[:, sl] = new_oh

        return vis

    def l2_regularization(self) -> torch.Tensor:
        """L2 penalty on coupling matrices for PCD training."""
        J_E = self._masked_couplings(self.J_E)
        reg = J_E.pow(2).sum()
        if self.J_G is not None:
            J_G = self._masked_couplings(self.J_G)
            reg = reg + J_G.pow(2).sum()
        return reg
