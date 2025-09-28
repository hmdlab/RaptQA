"""Characterization tests for RBM model classes.

These tests document the legacy semantics relied on by training/eval pipelines so
future refactors can depend on them without changing behaviour.
"""

from __future__ import annotations

import torch

from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    TemperatureSchedule,
    collapse_beta_potts_to_single,
)


def _make_tensor(start: float, shape: tuple[int, ...]) -> torch.Tensor:
    """Return a tensor filled with deterministic values for repeatable assertions."""

    total = torch.tensor(start)
    out = torch.empty(shape, dtype=torch.float32)
    for idx in torch.cartesian_prod(*(torch.arange(dim) for dim in shape)):
        coords = tuple(idx.flatten().tolist())
        out[coords] = total
        total = total + 1.0
    return out


def test_single_temperature_initial_parameters_are_legacy_defaults() -> None:
    model = SingleTemperatureRBM(D=3, Q=4, hidden_units=5)

    assert model.W.shape == (3, 4, 5)
    assert model.b_v.shape == (3, 4)
    assert model.b_h.shape == (5,)

    assert torch.allclose(model.b_v, torch.zeros_like(model.b_v))
    assert torch.allclose(model.b_h, -torch.ones_like(model.b_h))


def test_single_temperature_regularization_matches_component_terms() -> None:
    model = SingleTemperatureRBM(
        D=2,
        Q=3,
        hidden_units=2,
        l1_lambda=0.5,
        l1_square_lambda=0.2,
    )
    model.W.data = torch.tensor(
        [
            [[1.0, -2.0], [3.0, -4.0], [5.0, -6.0]],
            [[-1.0, 2.0], [-3.0, 4.0], [-5.0, 6.0]],
        ]
    )

    l1_sq = model.l1_square_regularization()
    l1 = model.l1_regularization()
    total = model.regularization_loss()

    assert torch.isclose(total, l1_sq + l1)
    assert l1_sq.item() > 0
    assert l1.item() > 0


def test_multi_temperature_initialisation_flags_and_schedules() -> None:
    model = MultiTemperatureRBM(
        D=3,
        Q=4,
        hidden_units=6,
        num_betas=4,
        hidden_units_g=2,
    )

    assert model.use_E is True
    assert model.beta_schedule.K == 4
    assert model.W.requires_grad is True
    assert model.U.requires_grad is True
    assert model.b_v.requires_grad is True
    assert model.b_h.requires_grad is True
    assert model.c_v.requires_grad is True


def test_multi_temperature_single_beta_path_freezes_e_branch() -> None:
    model = MultiTemperatureRBM(D=2, Q=3, hidden_units=4, num_betas=1)

    assert model.use_E is False
    assert model.beta_schedule.K == 1
    assert model.W.requires_grad is False
    assert model.b_v.requires_grad is False
    assert model.b_h.requires_grad is False


def test_temperature_schedule_outputs_are_monotonic_for_trainable_branch() -> None:
    schedule = TemperatureSchedule(K=5)
    schedule.diff_params.data = torch.tensor([0.0, 0.5, -1.0])

    betas = schedule()

    assert betas.shape == (5,)
    diffs = torch.diff(betas)
    assert torch.all(diffs >= 0), betas


def test_temperature_schedule_fixed_branch_matches_linear_sequence() -> None:
    schedule = TemperatureSchedule(K=2)
    betas = schedule()
    assert torch.allclose(betas, torch.tensor([1.0, 2.0]))


def test_collapse_beta_potts_to_single_preserves_parameters() -> None:
    potts = MultiTemperatureRBM(
        D=2,
        Q=3,
        hidden_units=2,
        num_betas=3,
        hidden_units_g=1,
    )

    potts.W.data = _make_tensor(0.1, (2, 3, 2))
    potts.b_v.data = _make_tensor(1.0, (2, 3))
    potts.b_h.data = _make_tensor(-0.5, (2,))
    potts.U.data = _make_tensor(0.5, (2, 3, 1))
    potts.c_v.data = _make_tensor(-1.0, (2, 3))
    potts.b_ht.data = _make_tensor(0.3, (1,))

    # Freeze the schedule for deterministic output.
    potts.beta_schedule.diff_params.data = torch.log(torch.tensor([1.0, 1.0]))

    collapsed = collapse_beta_potts_to_single(potts, beta_idx=2, include_g=True)
    betas = potts.beta_schedule()
    beta_final = betas[2]

    torch.testing.assert_close(collapsed.W[:, :, :2], beta_final * potts.W)
    torch.testing.assert_close(collapsed.W[:, :, 2:], potts.U)
    torch.testing.assert_close(collapsed.b_v, beta_final * potts.b_v + potts.c_v)
    torch.testing.assert_close(
        collapsed.b_h,
        torch.cat([beta_final * potts.b_h, potts.b_ht], dim=0),
    )

    assert collapsed.hidden_units == potts.hidden_units + potts.hidden_units_g


def test_collapse_beta_potts_to_single_without_g_component() -> None:
    potts = MultiTemperatureRBM(
        D=2,
        Q=3,
        hidden_units=2,
        num_betas=3,
        hidden_units_g=1,
    )

    potts.W.data = _make_tensor(0.0, (2, 3, 2))
    potts.b_v.data = _make_tensor(0.5, (2, 3))
    potts.b_h.data = _make_tensor(0.2, (2,))

    potts.beta_schedule.diff_params.data = torch.log(torch.tensor([1.5, 2.0]))

    collapsed = collapse_beta_potts_to_single(potts, beta_idx=1, include_g=False)
    betas = potts.beta_schedule()
    beta_selected = betas[1]

    torch.testing.assert_close(collapsed.W, beta_selected * potts.W)
    torch.testing.assert_close(collapsed.b_v, beta_selected * potts.b_v)
    torch.testing.assert_close(collapsed.b_h, beta_selected * potts.b_h)
    assert collapsed.hidden_units == potts.hidden_units
