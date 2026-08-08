"""AIS-based log-likelihood estimation for multi-β Potts DCA models.

This module estimates the log-partition function and per-sequence negative
log-likelihood for :class:`MultiBetaPottsDCA` models using Annealed Importance
Sampling (AIS).

Terminology (to avoid confusion between two different "β"):
- **beta_selex** (β_r): The SELEX-round inverse-temperature from the model's
  ``BetaSchedule``.  Each round *r* has its own β_r that scales the fitness
  energy term *E(s)*.
- **lambda_ais** (λ): The AIS interpolation parameter that ramps from 0
  (base distribution — uniform over one-hot sequences) to 1 (full Potts
  distribution at a given β_r).  This is *unrelated* to the SELEX rounds.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA
from selex_rbm.utils import random_one_hot_sequences

LogFn = Callable[[str], None]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _symmetrize_and_mask(
    model: MultiBetaPottsDCA,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return symmetrised, intra-position-masked coupling matrices.

    Pseudo-likelihood training does not enforce symmetry on *J*, but the joint
    Boltzmann distribution requires symmetric couplings.  Symmetrising via
    ``(J + Jᵀ)/2`` is the standard DCA practice and preserves the conditional
    distributions (since ``Σ_j J[i,j] x_j = Σ_j Jᵀ[i,j] x_j`` for symmetric
    *J*).

    Returns ``(J_E_sym, J_G_sym)`` where ``J_G_sym`` is ``None`` when the
    model has no *G*-couplings.
    """
    J_E_masked = model._masked_couplings(model.J_E)
    J_E_sym = 0.5 * (J_E_masked + J_E_masked.T)

    J_G_sym: Optional[torch.Tensor] = None
    if model.J_G is not None:
        J_G_masked = model._masked_couplings(model.J_G)
        J_G_sym = 0.5 * (J_G_masked + J_G_masked.T)

    return J_E_sym, J_G_sym


def _potts_energy(
    vis_flat: torch.Tensor,  # (B, L)  one-hot flat
    h_E: torch.Tensor,  # (L,)
    J_E_sym: torch.Tensor,  # (L, L) symmetric & masked
    h_G: Optional[torch.Tensor],  # (L,) or None
    J_G_sym: Optional[torch.Tensor],  # (L, L) or None
    beta_selex: float,  # SELEX-round β_r
) -> torch.Tensor:
    r"""Potts energy at SELEX round *β_r*.

    .. math::

        E(v;\,\beta_r) \;=\;
          -\beta_r \bigl(v^\top h_E + \tfrac12 v^\top J_E v\bigr)
          \;-\;\bigl(v^\top h_G \;[+\; \tfrac12 v^\top J_G v]\bigr)

    Returns shape ``(B,)``.  Lower energy ↔ higher fitness.
    """
    # Fitness (E) term
    field_E = vis_flat @ h_E  # (B,)
    # v^T J v where J is symmetric & intra-position-zero:
    coupling_E = 0.5 * (vis_flat @ J_E_sym * vis_flat).sum(dim=1)  # (B,)
    energy = -beta_selex * (field_E + coupling_E)

    # Background (G) field
    if h_G is not None:
        energy = energy - (vis_flat @ h_G)

    # Background (G) coupling (rare, but handle for completeness)
    if J_G_sym is not None:
        coupling_G = 0.5 * (vis_flat @ J_G_sym * vis_flat).sum(dim=1)
        energy = energy - coupling_G

    return energy


def _potts_gibbs_sweep(
    vis_flat: torch.Tensor,  # (B, L) — **modified in-place**
    h_E: torch.Tensor,
    J_E_sym: torch.Tensor,
    h_G: Optional[torch.Tensor],
    J_G_sym: Optional[torch.Tensor],
    beta_selex: float,
    lambda_ais: float,  # AIS interpolation parameter (0 → 1)
    D: int,
    Q: int,
) -> None:
    r"""One sequential Gibbs sweep over all *D* positions (in-place).

    At AIS interpolation λ the conditional for site *pos* is:

    .. math::

        P(v_{\text{pos}} = a \mid v_{-\text{pos}})
          \;\propto\; \exp\!\bigl[\,\lambda \cdot \text{logit}_{\text{pos}}(a;\,\beta_r)\bigr]

    Because the intra-position block of *J* is zero, the current value at
    *pos* does not affect the logits — no masking of ``vis_flat`` is needed.
    """
    B = vis_flat.size(0)
    for pos in range(D):
        sl = slice(pos * Q, (pos + 1) * Q)

        # E-term logits: h_E[pos_block] + J_E_sym[pos_block, :] @ vis_flat^T
        logits_E = h_E[sl].unsqueeze(0) + vis_flat @ J_E_sym[sl, :].T  # (B, Q)
        logits = beta_selex * logits_E

        # G-term
        if h_G is not None:
            logits = logits + h_G[sl].unsqueeze(0)
        if J_G_sym is not None:
            logits = logits + vis_flat @ J_G_sym[sl, :].T

        # Scale by AIS interpolation λ
        logits = lambda_ais * logits

        # Sample from categorical
        probs = F.softmax(logits, dim=-1)  # (B, Q)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)  # (B,)

        # Write back in-place
        new_oh = torch.zeros(B, Q, device=vis_flat.device, dtype=vis_flat.dtype)
        new_oh.scatter_(1, sampled.unsqueeze(1), 1.0)
        vis_flat[:, sl] = new_oh


def _make_power_schedule(K: int, alpha: float, device: torch.device) -> torch.Tensor:
    """λ_k = (k / K)^α  for k = 0, …, K."""
    if K == 0:
        return torch.tensor([0.0, 1.0], device=device, dtype=torch.float32)
    k = torch.arange(K + 1, device=device, dtype=torch.float32)
    return (k / K).pow(alpha)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_log_Z_potts_dca(
    model: MultiBetaPottsDCA,
    beta_idx: int,
    *,
    num_chains: int = 128,
    num_intermediate_steps: int = 1000,
    num_gibbs_sweeps: int = 2,
    schedule_exponent: float = 4.0,
    device: torch.device,
    log_fn: Optional[LogFn] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Estimate :math:`\log Z(\beta_r)` via AIS for the Potts DCA.

    The AIS interpolation uses a power-law schedule
    :math:`\lambda_k = (k/K)^{\alpha}` where :math:`\lambda` ramps from 0
    (uniform base distribution with :math:`\log Z_0 = D \ln Q`) to 1 (the
    full Potts distribution at the given SELEX-round :math:`\beta_r`).

    Parameters
    ----------
    model :
        Trained :class:`MultiBetaPottsDCA`.
    beta_idx :
        Index into the model's ``BetaSchedule`` — selects SELEX-round β_r.
    num_chains :
        Number of independent AIS chains (*M*).
    num_intermediate_steps :
        Number of intermediate AIS temperatures *K*.
    num_gibbs_sweeps :
        Full Gibbs sweeps per AIS step (*S*).
    schedule_exponent :
        Exponent *α* for the power-law schedule.
    device :
        Computation device.
    log_fn :
        Optional logging callback.

    Returns
    -------
    log_Z :
        Scalar tensor — estimated log-partition function.
    sem_log_Z :
        Scalar tensor — standard error of the log *Z* estimate.
    """
    log = log_fn or (lambda _msg: None)

    D, Q = model.D, model.Q

    with torch.no_grad():
        # --- extract & prepare model parameters ---
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        J_E_sym = J_E_sym.to(device)
        h_E = model.h_E.detach().to(device)
        h_G = model.h_G.detach().to(device) if model.h_G is not None else None
        if J_G_sym is not None:
            J_G_sym = J_G_sym.to(device)

        betas_all = model.betas(device=device)
        beta_selex = float(betas_all[beta_idx].item())

        log(
            f"[AIS-Potts] beta_idx={beta_idx}, beta_selex={beta_selex:.6f}, "
            f"chains={num_chains}, K={num_intermediate_steps}, "
            f"S={num_gibbs_sweeps}, alpha={schedule_exponent}"
        )

        # --- base distribution: uniform one-hot  →  log Z_0 = D·ln(Q) ---
        log_Z0 = D * torch.log(torch.tensor(float(Q), device=device, dtype=torch.float64))

        # --- AIS schedule: λ_0=0, …, λ_K=1 ---
        lambdas = _make_power_schedule(num_intermediate_steps, schedule_exponent, device)

        # --- initialise chains from base (uniform one-hot) ---
        vis_flat = random_one_hot_sequences(
            num_chains, D, Q, device=device, dtype=torch.float32, flatten=True
        )  # (M, D*Q)

        # Energy at the initial state (only used in the first weight update)
        energy_prev = _potts_energy(vis_flat, h_E, J_E_sym, h_G, J_G_sym, beta_selex)

        # --- AIS main loop ---
        log_w = torch.zeros(num_chains, device=device, dtype=torch.float64)

        for k in range(1, num_intermediate_steps + 1):
            lambda_prev = float(lambdas[k - 1].item())
            lambda_curr = float(lambdas[k].item())

            # Importance weight update:
            #   log w += -(λ_curr − λ_prev) · E(v; β_r)
            log_w += -(lambda_curr - lambda_prev) * energy_prev.to(torch.float64)

            # Gibbs transition at λ_curr
            for _ in range(num_gibbs_sweeps):
                _potts_gibbs_sweep(
                    vis_flat,
                    h_E,
                    J_E_sym,
                    h_G,
                    J_G_sym,
                    beta_selex,
                    lambda_curr,
                    D,
                    Q,
                )

            # Recompute energy at the new state
            energy_prev = _potts_energy(vis_flat, h_E, J_E_sym, h_G, J_G_sym, beta_selex)

        # --- log Z estimate via log-sum-exp ---
        shift = log_w.max()
        exp_w_shifted = torch.exp(log_w - shift)
        mean_exp = exp_w_shifted.mean()
        log_Z_increment = torch.log(mean_exp) + shift

        log_Z = log_Z0 + log_Z_increment

        # --- SEM of log Z ---
        if num_chains > 1:
            var_exp = (
                (exp_w_shifted.pow(2).mean() - mean_exp.pow(2)) * num_chains / (num_chains - 1)
            )
            sem = torch.sqrt(var_exp / num_chains) / mean_exp
        else:
            sem = torch.tensor(float("nan"), device=device, dtype=torch.float64)

        log(f"[AIS-Potts] log_Z={log_Z.item():.4f}, SEM={sem.item():.6f}")

        return log_Z.to(torch.float32), sem.to(torch.float32)


def compute_potts_dca_ais_nll(
    model: MultiBetaPottsDCA,
    vis_data: torch.Tensor,
    beta_idx: int,
    *,
    num_chains: int = 128,
    num_intermediate_steps: int = 1000,
    num_gibbs_sweeps: int = 2,
    schedule_exponent: float = 4.0,
    device: torch.device,
    log_fn: Optional[LogFn] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Compute AIS-estimated negative log-likelihood per sequence.

    .. math::

        \mathrm{NLL}(v) \;=\; E(v;\,\beta_r) \;+\; \log Z(\beta_r)

    Parameters
    ----------
    model :
        Trained :class:`MultiBetaPottsDCA`.
    vis_data :
        Input sequences — shape ``(B, D, Q)`` or ``(B, D*Q)``.
    beta_idx :
        Index into the model's ``BetaSchedule`` — selects SELEX-round β_r.
    num_chains, num_intermediate_steps, num_gibbs_sweeps, schedule_exponent :
        AIS hyper-parameters (see :func:`estimate_log_Z_potts_dca`).
    device :
        Computation device.
    log_fn :
        Optional logging callback.

    Returns
    -------
    nll_per_seq :
        Shape ``(B,)`` — NLL for each input sequence.
    sem_log_Z :
        Scalar — SEM of the log *Z* estimate (shared across all sequences).
    """
    D, Q = model.D, model.Q
    L = D * Q

    with torch.no_grad():
        vis_flat = vis_data.view(vis_data.size(0), L).to(device)

        # 1) Estimate log Z via AIS (most expensive step)
        log_Z, sem = estimate_log_Z_potts_dca(
            model,
            beta_idx,
            num_chains=num_chains,
            num_intermediate_steps=num_intermediate_steps,
            num_gibbs_sweeps=num_gibbs_sweeps,
            schedule_exponent=schedule_exponent,
            device=device,
            log_fn=log_fn,
        )

        # 2) Compute energy for each data sequence
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        J_E_sym = J_E_sym.to(device)
        h_E = model.h_E.detach().to(device)
        h_G = model.h_G.detach().to(device) if model.h_G is not None else None
        if J_G_sym is not None:
            J_G_sym = J_G_sym.to(device)

        betas_all = model.betas(device=device)
        beta_selex = float(betas_all[beta_idx].item())

        energy = _potts_energy(vis_flat, h_E, J_E_sym, h_G, J_G_sym, beta_selex)

        # NLL = E(v) + log Z   (since P(v) = exp(-E(v)) / Z)
        nll = energy + log_Z.to(energy.dtype)

        return nll, sem


def compute_exact_log_Z_potts_dca(
    model: MultiBetaPottsDCA,
    beta_idx: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    r"""Compute **exact** :math:`\log Z` by brute-force enumeration.

    Only feasible for very small models (D ≤ ~8 with Q=4 → 4^8 = 65536
    states).  Intended for unit-testing the AIS implementation.
    """
    D, Q = model.D, model.Q
    L = D * Q
    num_states = Q**D

    if num_states > 2**20:
        raise ValueError(
            f"Exact log Z requires enumerating {num_states} states — "
            f"too large (D={D}, Q={Q}).  Use AIS instead."
        )

    with torch.no_grad():
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        J_E_sym = J_E_sym.to(device)
        h_E = model.h_E.detach().to(device)
        h_G = model.h_G.detach().to(device) if model.h_G is not None else None
        if J_G_sym is not None:
            J_G_sym = J_G_sym.to(device)

        betas_all = model.betas(device=device)
        beta_selex = float(betas_all[beta_idx].item())

        # Enumerate all Q^D one-hot sequences
        # Build indices: each row is a D-tuple of values in [0, Q)
        indices = torch.zeros(num_states, D, dtype=torch.long, device=device)
        for i in range(D):
            period = Q ** (D - 1 - i)
            indices[:, i] = (torch.arange(num_states, device=device) // period) % Q

        # Convert to one-hot flat
        one_hot = F.one_hot(indices, num_classes=Q).to(torch.float32)  # (N, D, Q)
        vis_flat = one_hot.view(num_states, L)

        energies = _potts_energy(vis_flat, h_E, J_E_sym, h_G, J_G_sym, beta_selex)

        # log Z = log Σ exp(-E)  via log-sum-exp
        log_Z = torch.logsumexp(-energies.to(torch.float64), dim=0)

        return log_Z.to(torch.float32)
