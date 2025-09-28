from __future__ import annotations

from typing import List

import torch

from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM
from selex_rbm.sampling.annealing import AnnealingSchedule, simulated_annealing_samples


def test_simulated_annealing_calls_schedule_multi(monkeypatch):
    rbm = MultiTemperatureRBM(D=1, Q=4, hidden_units=1, num_betas=2)
    calls: List[float] = []

    def fake_step_multi(rbm_obj, v_flat, beta_idx, *, temperature: float):
        calls.append(float(temperature))
        return v_flat

    monkeypatch.setattr(
        "selex_rbm.sampling.annealing._gibbs_step_multi", fake_step_multi
    )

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
