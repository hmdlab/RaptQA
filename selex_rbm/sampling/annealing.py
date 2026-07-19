"""Simulated annealing sampler utilities for RBM models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM

MIN_TEMPERATURE = 1e-3


@dataclass(frozen=True)
class AnnealingSchedule:
    """Parameters controlling a simulated annealing sampling run."""

    temperatures: Sequence[float]
    steps_per_temp: int = 5
    burn_in: int = 50

    def __post_init__(self) -> None:
        if not self.temperatures:
            raise ValueError("AnnealingSchedule requires at least one temperature value")
        if self.steps_per_temp <= 0:
            raise ValueError("steps_per_temp must be positive")
        if self.burn_in < 0:
            raise ValueError("burn_in must be non-negative")


def _initialise_visible(num_samples: int, D: int, Q: int, device: torch.device) -> torch.Tensor:
    v = torch.zeros(num_samples, D, Q, device=device)
    for i in range(D):
        cats = torch.randint(Q, size=(num_samples,), device=device)
        v[torch.arange(num_samples), i, cats] = 1.0
    return v.view(num_samples, D * Q)


def _gibbs_step_single(
    rbm: SingleTemperatureRBM,
    v_flat: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    temperature = float(max(temperature, MIN_TEMPERATURE))
    h, _ = rbm.sample_h(v_flat)
    B = h.size(0)
    W2dT = rbm.W.permute(2, 0, 1).reshape(rbm.hidden_units, rbm.D * rbm.Q)
    logits = h @ W2dT
    logits = logits.view(B, rbm.D, rbm.Q) + rbm.b_v.unsqueeze(0)
    logits = (logits / temperature).view(B * rbm.D, rbm.Q)
    probs = torch.softmax(logits, dim=1)
    cat = torch.multinomial(probs, 1)
    oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)
    return oh.view(B, rbm.D * rbm.Q)


def _gibbs_step_multi(
    rbm: MultiTemperatureRBM,
    v_flat: torch.Tensor,
    beta_idx: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    temperature = float(max(temperature, MIN_TEMPERATURE))
    (h_E, h_G), _ = rbm.sample_h(v_flat, beta_idx)
    device = v_flat.device
    B = v_flat.size(0)

    U2dT = rbm.U.permute(2, 0, 1).reshape(rbm.hidden_units_g, rbm.D * rbm.Q)
    logits_G = h_G @ U2dT
    cv_flat = rbm.c_v.view(-1).unsqueeze(0)

    if rbm.use_E:
        if h_E is None or rbm.W is None or rbm.b_v is None:
            raise ValueError("Multi-temperature annealing requires base-sequence parameters")
        betas = rbm.beta_schedule().to(device)[beta_idx]
        W2dT = rbm.W.permute(2, 0, 1).reshape(rbm.hidden_units, rbm.D * rbm.Q)
        logits_beta = (h_E @ W2dT) + rbm.b_v.view(1, -1)
        logits = betas.unsqueeze(1) * logits_beta + logits_G + cv_flat
    else:
        logits = logits_G + cv_flat

    logits = logits / temperature
    logits_view = logits.view(B * rbm.D, rbm.Q)
    probs = torch.softmax(logits_view, dim=1)
    cat = torch.multinomial(probs, 1)
    oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)
    return oh.view(B, rbm.D * rbm.Q)


def _gibbs_step_e_only(
    rbm: MultiTemperatureRBM,
    v_flat: torch.Tensor,
    beta_idx: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Gibbs step using only the E-component (W, b_v, b_h). No G-component."""
    temperature = float(max(temperature, MIN_TEMPERATURE))
    device = v_flat.device
    B = v_flat.size(0)

    # Sample h_E from E-component only: p(h|v) = sigmoid(β * (W·v + b_h))
    betas = rbm.beta_schedule().to(device)[beta_idx]
    W2d = rbm.W.view(rbm.D * rbm.Q, rbm.hidden_units)
    lin_E = v_flat @ W2d + rbm.b_h.unsqueeze(0)
    p_h_E = torch.sigmoid((betas.unsqueeze(1) * lin_E) / temperature)
    h_E = torch.bernoulli(p_h_E)

    # Reconstruct v from E-component only: logits = β * (W^T·h + b_v)
    W2dT = rbm.W.permute(2, 0, 1).reshape(rbm.hidden_units, rbm.D * rbm.Q)
    logits = betas.unsqueeze(1) * ((h_E @ W2dT) + rbm.b_v.view(1, -1))

    logits = logits / temperature
    logits_view = logits.view(B * rbm.D, rbm.Q)
    probs = torch.softmax(logits_view, dim=1)
    cat = torch.multinomial(probs, 1)
    oh = torch.zeros_like(probs).scatter_(1, cat, 1.0)
    return oh.view(B, rbm.D * rbm.Q)


def _compute_energy_multi(
    rbm: MultiTemperatureRBM,
    v_flat: torch.Tensor,
    beta_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute E(s) energy for multi-β RBM visible states. Returns (B,)."""
    B = v_flat.size(0)
    v_3d = v_flat.view(B, rbm.D, rbm.Q)
    b_v_term = (v_3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))
    W2d = rbm.W.permute(2, 0, 1).reshape(rbm.hidden_units, rbm.D * rbm.Q)
    pre_h = v_flat @ W2d.T + rbm.b_h.unsqueeze(0)
    hidden_term = torch.clamp(pre_h, min=0.0).sum(dim=1)
    return -(b_v_term + hidden_term)


def _iterate_temperatures(schedule: AnnealingSchedule) -> Iterable[float]:
    for temp in schedule.temperatures:
        if temp <= 0:
            raise ValueError("Annealing temperatures must be positive")
        for _ in range(schedule.steps_per_temp):
            yield temp


@torch.no_grad()
def simulated_annealing_samples(
    rbm: MultiTemperatureRBM | SingleTemperatureRBM,
    *,
    beta_idx: int,
    num_samples: int,
    schedule: AnnealingSchedule,
    device: torch.device,
) -> torch.Tensor:
    """Generate samples via simulated annealing for the supplied RBM."""

    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    rbm = rbm.to(device)
    v_flat = _initialise_visible(num_samples, rbm.D, rbm.Q, device)

    if isinstance(rbm, MultiTemperatureRBM):
        beta_tensor = torch.full((num_samples,), int(beta_idx), device=device, dtype=torch.long)
    else:
        beta_tensor = None

    # Initial burn-in at default temperature (1.0)
    for _ in range(schedule.burn_in):
        if isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            v_flat = _gibbs_step_multi(rbm, v_flat, beta_tensor, temperature=1.0)
        else:
            v_flat = _gibbs_step_single(rbm, v_flat, temperature=1.0)

    # Simulated annealing phase
    for temp in _iterate_temperatures(schedule):
        if isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            v_flat = _gibbs_step_multi(rbm, v_flat, beta_tensor, temperature=temp)
        else:
            v_flat = _gibbs_step_single(rbm, v_flat, temperature=temp)

    return v_flat.view(num_samples, rbm.D, rbm.Q)


def default_schedule() -> AnnealingSchedule:
    """Return a default temperature schedule."""

    return AnnealingSchedule(temperatures=[2.0, 1.5, 1.0, 0.8, 0.6], steps_per_temp=10, burn_in=50)


@torch.no_grad()
def parallel_tempering_samples(
    rbm: MultiTemperatureRBM | SingleTemperatureRBM,
    *,
    beta_idx: int,
    chains_per_temp: int,
    temperatures: Sequence[float],
    num_sweeps: int,
    swap_interval: int = 5,
    device: torch.device,
) -> torch.Tensor:
    """Generate samples via parallel tempering Gibbs on RBM.

    Runs *chains_per_temp* independent chains at each temperature in
    *temperatures*.  Every *swap_interval* sweeps, adjacent-temperature
    replica pairs are proposed for Metropolis swap.

    Returns the final visible states of the **coldest** replica set,
    shape (chains_per_temp, D, Q).
    """
    n_temps = len(temperatures)
    temps = sorted(temperatures)
    N = chains_per_temp

    rbm = rbm.to(device)
    replicas: list[torch.Tensor] = []
    for _ in range(n_temps):
        v = _initialise_visible(N, rbm.D, rbm.Q, device)
        replicas.append(v)

    if isinstance(rbm, MultiTemperatureRBM):
        beta_tensor = torch.full((N,), int(beta_idx), device=device, dtype=torch.long)
    else:
        beta_tensor = None

    for sweep in range(1, num_sweeps + 1):
        for i, temp in enumerate(temps):
            if isinstance(rbm, MultiTemperatureRBM):
                assert beta_tensor is not None
                replicas[i] = _gibbs_step_multi(rbm, replicas[i], beta_tensor, temperature=temp)
            else:
                replicas[i] = _gibbs_step_single(rbm, replicas[i], temperature=temp)

        if sweep % swap_interval == 0:
            start = sweep % 2
            for i in range(start, n_temps - 1, 2):
                if isinstance(rbm, MultiTemperatureRBM):
                    assert beta_tensor is not None
                    e_i = _compute_energy_multi(rbm, replicas[i], beta_tensor)
                    e_j = _compute_energy_multi(rbm, replicas[i + 1], beta_tensor)
                else:
                    e_i = torch.zeros(N, device=device)
                    e_j = torch.zeros(N, device=device)
                delta = (1.0 / temps[i] - 1.0 / temps[i + 1]) * (e_j - e_i)
                accept_prob = torch.clamp(torch.exp(-delta), max=1.0)
                accept = torch.rand(N, device=device) < accept_prob
                mask = accept.unsqueeze(1).float()
                vi, vj = replicas[i].clone(), replicas[i + 1].clone()
                replicas[i] = mask * vj + (1.0 - mask) * vi
                replicas[i + 1] = mask * vi + (1.0 - mask) * vj

    return replicas[0].view(N, rbm.D, rbm.Q)


@torch.no_grad()
def timeboxed_gibbs_sa(
    rbm: MultiTemperatureRBM | SingleTemperatureRBM,
    *,
    beta_idx: int,
    num_chains: int,
    wall_seconds: float,
    schedule: AnnealingSchedule,
    collect_interval: int = 1,
    e_only: bool = False,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, int | float | bool]]:
    """Run Gibbs SA repeatedly within a wall-time budget.

    Each round: random init → burn-in → SA anneal → collect final states.
    Repeats until *wall_seconds* elapsed.  Returns all collected samples
    concatenated, shape (total_collected, D, Q), and metadata dict.

    If *e_only* is True (requires MultiTemperatureRBM), Gibbs steps use
    only the E-component (W, b_v, b_h), excluding the G-component entirely.
    """
    import time as _time

    rbm = rbm.to(device)
    if isinstance(rbm, MultiTemperatureRBM):
        beta_tensor = torch.full((num_chains,), int(beta_idx), device=device, dtype=torch.long)
    else:
        beta_tensor = None

    def _step(v: torch.Tensor, temp: float) -> torch.Tensor:
        if e_only and isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            return _gibbs_step_e_only(rbm, v, beta_tensor, temperature=temp)
        if isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            return _gibbs_step_multi(rbm, v, beta_tensor, temperature=temp)
        return _gibbs_step_single(rbm, v, temperature=temp)

    collected: list[torch.Tensor] = []
    rounds = 0
    t0 = _time.monotonic()

    while (_time.monotonic() - t0) < wall_seconds:
        v_flat = _initialise_visible(num_chains, rbm.D, rbm.Q, device)
        for _ in range(schedule.burn_in):
            v_flat = _step(v_flat, 1.0)
        for temp in _iterate_temperatures(schedule):
            v_flat = _step(v_flat, temp)
        collected.append(v_flat.view(num_chains, rbm.D, rbm.Q).cpu())
        rounds += 1

    elapsed = _time.monotonic() - t0
    all_samples = torch.cat(collected, dim=0)
    meta = {
        "rounds": rounds,
        "total_samples": all_samples.shape[0],
        "elapsed_s": elapsed,
        "e_only": e_only,
    }
    return all_samples, meta


@torch.no_grad()
def timeboxed_pt_gibbs(
    rbm: MultiTemperatureRBM | SingleTemperatureRBM,
    *,
    beta_idx: int,
    chains_per_temp: int,
    temperatures: Sequence[float],
    wall_seconds: float,
    swap_interval: int = 5,
    collect_interval: int = 50,
    e_only: bool = False,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, int | float | bool]]:
    """Run parallel tempering Gibbs within a wall-time budget.

    Continuously runs PT sweeps, collecting coldest-replica states every
    *collect_interval* sweeps, until *wall_seconds* elapsed.

    If *e_only* is True (requires MultiTemperatureRBM), Gibbs steps use
    only the E-component (W, b_v, b_h), excluding the G-component entirely.
    """
    import time as _time

    n_temps = len(temperatures)
    temps = sorted(temperatures)
    N = chains_per_temp

    rbm = rbm.to(device)
    replicas = [_initialise_visible(N, rbm.D, rbm.Q, device) for _ in range(n_temps)]
    if isinstance(rbm, MultiTemperatureRBM):
        beta_tensor = torch.full((N,), int(beta_idx), device=device, dtype=torch.long)
    else:
        beta_tensor = None

    def _step(v: torch.Tensor, temp: float) -> torch.Tensor:
        if e_only and isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            return _gibbs_step_e_only(rbm, v, beta_tensor, temperature=temp)
        if isinstance(rbm, MultiTemperatureRBM):
            assert beta_tensor is not None
            return _gibbs_step_multi(rbm, v, beta_tensor, temperature=temp)
        return _gibbs_step_single(rbm, v, temperature=temp)

    collected: list[torch.Tensor] = []
    sweep = 0
    swaps_accepted = 0
    swaps_proposed = 0
    t0 = _time.monotonic()

    while (_time.monotonic() - t0) < wall_seconds:
        sweep += 1
        for i, temp in enumerate(temps):
            replicas[i] = _step(replicas[i], temp)

        if sweep % swap_interval == 0:
            start = sweep % 2
            for i in range(start, n_temps - 1, 2):
                if isinstance(rbm, MultiTemperatureRBM):
                    assert beta_tensor is not None
                    e_i = _compute_energy_multi(rbm, replicas[i], beta_tensor)
                    e_j = _compute_energy_multi(rbm, replicas[i + 1], beta_tensor)
                else:
                    e_i = torch.zeros(N, device=device)
                    e_j = torch.zeros(N, device=device)
                delta = (1.0 / temps[i] - 1.0 / temps[i + 1]) * (e_j - e_i)
                accept_prob = torch.clamp(torch.exp(-delta), max=1.0)
                accept = torch.rand(N, device=device) < accept_prob
                n_accept = int(accept.sum().item())
                swaps_accepted += n_accept
                swaps_proposed += N
                mask = accept.unsqueeze(1).float()
                vi, vj = replicas[i].clone(), replicas[i + 1].clone()
                replicas[i] = mask * vj + (1.0 - mask) * vi
                replicas[i + 1] = mask * vi + (1.0 - mask) * vj

        if sweep % collect_interval == 0:
            collected.append(replicas[0].view(N, rbm.D, rbm.Q).cpu())

    # Collect final state
    collected.append(replicas[0].view(N, rbm.D, rbm.Q).cpu())

    elapsed = _time.monotonic() - t0
    all_samples = torch.cat(collected, dim=0)
    swap_rate = swaps_accepted / max(swaps_proposed, 1)
    meta = {
        "sweeps": sweep,
        "total_samples": all_samples.shape[0],
        "elapsed_s": elapsed,
        "swap_acceptance_rate": swap_rate,
        "e_only": e_only,
    }
    return all_samples, meta


__all__ = [
    "AnnealingSchedule",
    "default_schedule",
    "simulated_annealing_samples",
    "parallel_tempering_samples",
    "timeboxed_gibbs_sa",
    "timeboxed_pt_gibbs",
]
