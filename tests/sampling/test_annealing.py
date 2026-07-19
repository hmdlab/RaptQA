from __future__ import annotations

from types import SimpleNamespace
from typing import List

import torch

from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM
from selex_rbm.sampling.annealing import (
    AnnealingSchedule,
    _gibbs_step_e_only,
    simulated_annealing_samples,
)


def test_simulated_annealing_calls_schedule_multi(monkeypatch):
    rbm = MultiTemperatureRBM(D=1, Q=4, hidden_units=1, num_betas=2)
    calls: List[float] = []

    def fake_step_multi(rbm_obj, v_flat, beta_idx, *, temperature: float):
        calls.append(float(temperature))
        return v_flat

    monkeypatch.setattr("selex_rbm.sampling.annealing._gibbs_step_multi", fake_step_multi)

    schedule = AnnealingSchedule(temperatures=[2.0, 1.0], steps_per_temp=2, burn_in=1)
    simulated_annealing_samples(
        rbm,
        beta_idx=0,
        num_samples=5,
        schedule=schedule,
        device=torch.device("cpu"),
    )

    assert calls == [1.0, 2.0, 2.0, 1.0, 1.0]


def test_simulated_annealing_returns_onehot_single():
    rbm = SingleTemperatureRBM(D=2, Q=4, hidden_units=3)
    schedule = AnnealingSchedule(temperatures=[1.5, 1.0], steps_per_temp=1, burn_in=1)
    samples = simulated_annealing_samples(
        rbm,
        beta_idx=0,
        num_samples=4,
        schedule=schedule,
        device=torch.device("cpu"),
    )

    assert samples.shape == (4, 2, 4)
    assert torch.allclose(samples.sum(dim=2), torch.ones(4, 2))


def test_simulated_annealing_returns_onehot_multi():
    rbm = MultiTemperatureRBM(D=2, Q=4, hidden_units=3, num_betas=2)
    schedule = AnnealingSchedule(temperatures=[1.5, 1.0], steps_per_temp=1, burn_in=1)
    samples = simulated_annealing_samples(
        rbm,
        beta_idx=1,
        num_samples=4,
        schedule=schedule,
        device=torch.device("cpu"),
    )

    assert samples.shape == (4, 2, 4)
    assert torch.allclose(samples.sum(dim=2), torch.ones(4, 2))


def test_e_only_temperature_scales_both_conditional_distributions(monkeypatch):
    """A temperature change must represent one common effective energy scale."""
    rbm = SimpleNamespace(
        D=1,
        Q=2,
        hidden_units=1,
        W=torch.tensor([[[1.0], [-0.5]]]),
        b_h=torch.tensor([0.2]),
        b_v=torch.tensor([[0.3, -0.1]]),
        beta_schedule=lambda: torch.tensor([2.0]),
    )
    visible = torch.tensor([[1.0, 0.0]])
    beta_idx = torch.tensor([0], dtype=torch.long)
    captured: dict[str, torch.Tensor] = {}

    def capture_hidden(probabilities: torch.Tensor) -> torch.Tensor:
        captured["hidden"] = probabilities.detach().clone()
        return torch.ones_like(probabilities)

    def capture_visible(probabilities: torch.Tensor, _: int) -> torch.Tensor:
        captured["visible"] = probabilities.detach().clone()
        return probabilities.argmax(dim=1, keepdim=True)

    monkeypatch.setattr(torch, "bernoulli", capture_hidden)
    monkeypatch.setattr(torch, "multinomial", capture_visible)

    _gibbs_step_e_only(
        rbm,
        visible,
        beta_idx,
        temperature=0.5,
    )

    expected_hidden = torch.sigmoid(torch.tensor([[2.0 * (1.0 + 0.2) / 0.5]]))
    visible_logits = torch.tensor([[2.0 * (1.0 + 0.3), 2.0 * (-0.5 - 0.1)]]) / 0.5
    expected_visible = torch.softmax(visible_logits, dim=1)
    assert torch.allclose(captured["hidden"], expected_hidden)
    assert torch.allclose(captured["visible"], expected_visible)


def test_e_only_unit_temperature_preserves_native_beta_conditionals(monkeypatch):
    rbm = SimpleNamespace(
        D=1,
        Q=2,
        hidden_units=1,
        W=torch.tensor([[[1.0], [-0.5]]]),
        b_h=torch.tensor([0.2]),
        b_v=torch.tensor([[0.3, -0.1]]),
        beta_schedule=lambda: torch.tensor([2.0]),
    )
    captured: dict[str, torch.Tensor] = {}

    def capture_hidden(probabilities: torch.Tensor) -> torch.Tensor:
        captured["hidden"] = probabilities.detach().clone()
        return torch.ones_like(probabilities)

    monkeypatch.setattr(torch, "bernoulli", capture_hidden)
    monkeypatch.setattr(
        torch,
        "multinomial",
        lambda probabilities, _: probabilities.argmax(dim=1, keepdim=True),
    )

    _gibbs_step_e_only(
        rbm,
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([0], dtype=torch.long),
        temperature=1.0,
    )

    assert torch.allclose(
        captured["hidden"],
        torch.sigmoid(torch.tensor([[2.0 * (1.0 + 0.2)]])),
    )
