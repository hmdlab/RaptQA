"""Tests for Potts DCA AIS log-likelihood estimation.

The key correctness check is ``test_ais_log_Z_matches_exact`` which compares
the AIS estimate against brute-force enumeration on a small model.
"""

from __future__ import annotations

import math

import pytest
import torch

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from selex_rbm.baselines.potts_dca_ais import (
    _potts_energy,
    _potts_gibbs_sweep,
    _symmetrize_and_mask,
    compute_exact_log_Z_potts_dca,
    compute_potts_dca_ais_nll,
    estimate_log_Z_potts_dca,
)

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_onehot(batch: int, D: int, Q: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    cats = torch.randint(Q, (batch, D), generator=gen)
    out = torch.zeros((batch, D, Q), dtype=torch.float32)
    out.scatter_(2, cats.unsqueeze(2), 1.0)
    return out.view(batch, D * Q)


def _make_small_trained_model(
    D: int = 4,
    Q: int = 4,
    num_betas: int = 3,
    *,
    include_g_fields: bool = True,
    include_g_couplings: bool = False,
    seed: int = 42,
) -> MultiBetaPottsDCA:
    """Create a small model with non-trivial parameters.

    ``num_betas`` must be ≥ 3 so that ``BetaSchedule`` has learnable
    ``diff_params`` (for K ≤ 2 the schedule is fixed).
    """
    assert num_betas >= 3, "need num_betas >= 3 for learnable BetaSchedule"
    torch.manual_seed(seed)
    spec = PottsDCASpec(
        D=D,
        Q=Q,
        num_betas=num_betas,
        include_g_fields=include_g_fields,
        include_g_couplings=include_g_couplings,
    )
    model = MultiBetaPottsDCA(spec)

    # Assign non-trivial parameters to make the test meaningful
    L = D * Q
    with torch.no_grad():
        model.h_E.copy_(torch.randn(L) * 0.3)
        model.J_E.copy_(torch.randn(L, L) * 0.1)
        if model.h_G is not None:
            model.h_G.copy_(torch.randn(L) * 0.2)
        if model.J_G is not None:
            model.J_G.copy_(torch.randn(L, L) * 0.05)
        # diff_params has shape (K − 2,) for K > 2
        model.beta_schedule.diff_params.copy_(torch.tensor([0.5] * (num_betas - 2)))

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Tests: symmetrisation
# ---------------------------------------------------------------------------


class TestSymmetrize:
    def test_output_is_symmetric(self) -> None:
        model = _make_small_trained_model()
        J_E_sym, _ = _symmetrize_and_mask(model)
        torch.testing.assert_close(J_E_sym, J_E_sym.T)

    def test_intra_position_zeroed(self) -> None:
        model = _make_small_trained_model(D=5, Q=4)
        J_E_sym, _ = _symmetrize_and_mask(model)
        D, Q = 5, 4
        for pos in range(D):
            sl = slice(pos * Q, (pos + 1) * Q)
            block = J_E_sym[sl, sl]
            assert block.abs().max().item() < 1e-12

    def test_j_g_none_when_disabled(self) -> None:
        model = _make_small_trained_model(include_g_couplings=False)
        _, J_G_sym = _symmetrize_and_mask(model)
        assert J_G_sym is None

    def test_j_g_symmetric_when_enabled(self) -> None:
        model = _make_small_trained_model(include_g_couplings=True)
        _, J_G_sym = _symmetrize_and_mask(model)
        assert J_G_sym is not None
        torch.testing.assert_close(J_G_sym, J_G_sym.T)


# ---------------------------------------------------------------------------
# Tests: energy function
# ---------------------------------------------------------------------------


class TestPottsEnergy:
    def test_shape(self) -> None:
        model = _make_small_trained_model(D=6, Q=4, num_betas=3)
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        vis = _random_onehot(8, 6, 4, seed=10)
        betas = model.betas()
        energy = _potts_energy(vis, model.h_E, J_E_sym, model.h_G, J_G_sym, float(betas[-1]))
        assert energy.shape == (8,)

    def test_zero_params_gives_zero_energy(self) -> None:
        """With all-zero parameters, E(v) = 0 for any v."""
        spec = PottsDCASpec(D=4, Q=4, num_betas=2, include_g_fields=False)
        model = MultiBetaPottsDCA(spec)
        model.eval()
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        vis = _random_onehot(5, 4, 4, seed=7)
        energy = _potts_energy(vis, model.h_E, J_E_sym, None, None, 1.0)
        assert energy.abs().max().item() < 1e-12

    def test_energy_consistent_with_conditional_logits(self) -> None:
        """Verify energy differences match conditional log-ratio.

        For site *pos*, changing allele from a→b while fixing all others:
          E(v_b) − E(v_a) should equal −(logit_b − logit_a) from conditional_logits.
        This only holds exactly when J is symmetric, so we symmetrise first.
        """
        D, Q = 4, 4
        model = _make_small_trained_model(D=D, Q=Q, num_betas=3)
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)

        # Overwrite J_E with the symmetrised version for conditional_logits check
        with torch.no_grad():
            model.J_E.copy_(J_E_sym)
            if model.J_G is not None and J_G_sym is not None:
                model.J_G.copy_(J_G_sym)

        betas = model.betas()
        beta_idx_val = model.num_betas - 1
        beta_selex = float(betas[beta_idx_val])

        vis = _random_onehot(1, D, Q, seed=99)  # (1, L)
        beta_idx_tensor = torch.tensor([beta_idx_val], dtype=torch.long)

        # Get conditional logits (shape (1, D, Q))
        logits = model.conditional_logits(vis, beta_idx_tensor)

        # Check energy consistency for position 0
        pos = 0
        current_allele = vis[0, pos * Q : (pos + 1) * Q].argmax().item()
        other_allele = (current_allele + 1) % Q

        # Create vis_b: change position 0 to other_allele
        vis_b = vis.clone()
        vis_b[0, pos * Q : (pos + 1) * Q] = 0.0
        vis_b[0, pos * Q + other_allele] = 1.0

        e_a = _potts_energy(vis, model.h_E, J_E_sym, model.h_G, J_G_sym, beta_selex)
        e_b = _potts_energy(vis_b, model.h_E, J_E_sym, model.h_G, J_G_sym, beta_selex)

        energy_diff = (e_b - e_a).item()
        logit_diff = -(logits[0, pos, other_allele] - logits[0, pos, current_allele]).item()

        assert (
            abs(energy_diff - logit_diff) < 1e-4
        ), f"energy_diff={energy_diff:.6f} vs logit_diff={logit_diff:.6f}"


# ---------------------------------------------------------------------------
# Tests: Gibbs sweep
# ---------------------------------------------------------------------------


class TestGibbsSweep:
    def test_preserves_one_hot(self) -> None:
        """After a Gibbs sweep, each position should still be one-hot."""
        D, Q = 5, 4
        model = _make_small_trained_model(D=D, Q=Q)
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)

        vis = _random_onehot(10, D, Q, seed=3)
        _potts_gibbs_sweep(
            vis,
            model.h_E,
            J_E_sym,
            model.h_G,
            J_G_sym,
            beta_selex=1.0,
            lambda_ais=0.5,
            D=D,
            Q=Q,
        )

        reshaped = vis.view(10, D, Q)
        # Each position should sum to 1
        sums = reshaped.sum(dim=2)
        torch.testing.assert_close(sums, torch.ones_like(sums), atol=1e-6, rtol=0)
        # Each position should be 0 or 1
        assert ((reshaped == 0) | (reshaped == 1)).all()

    def test_lambda_zero_gives_uniform(self) -> None:
        """At λ=0, logits are all zero → uniform sampling."""
        D, Q = 3, 4
        model = _make_small_trained_model(D=D, Q=Q)
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)

        # Run many sweeps and collect position-0 statistics
        counts = torch.zeros(Q)
        n_trials = 5000
        for i in range(n_trials):
            vis = _random_onehot(1, D, Q, seed=i)
            _potts_gibbs_sweep(
                vis,
                model.h_E,
                J_E_sym,
                model.h_G,
                J_G_sym,
                beta_selex=1.0,
                lambda_ais=0.0,
                D=D,
                Q=Q,
            )
            allele = vis[0, :Q].argmax().item()
            counts[allele] += 1

        freq = counts / n_trials
        expected = 1.0 / Q
        # Each allele should be close to 25% (±5% tolerance for 5000 samples)
        assert (
            freq - expected
        ).abs().max().item() < 0.05, f"frequencies={freq.tolist()} — expected ~{expected}"


# ---------------------------------------------------------------------------
# Tests: AIS log Z — the critical correctness check
# ---------------------------------------------------------------------------


class TestAISLogZ:
    @pytest.mark.parametrize("include_g_fields", [True, False])
    @pytest.mark.parametrize("include_g_couplings", [True, False])
    def test_ais_log_Z_matches_exact(
        self, include_g_fields: bool, include_g_couplings: bool
    ) -> None:
        """Compare AIS log Z to brute-force exact log Z on a small model.

        This is the gold-standard test.  With D=4, Q=4, the state space
        is 4^4 = 256 — easily enumerable.
        """
        D, Q = 4, 4
        model = _make_small_trained_model(
            D=D,
            Q=Q,
            num_betas=3,
            include_g_fields=include_g_fields,
            include_g_couplings=include_g_couplings,
            seed=12345,
        )
        beta_idx = model.num_betas - 1  # final round

        exact_log_Z = compute_exact_log_Z_potts_dca(model, beta_idx, device=DEVICE)

        # Use generous AIS settings for accuracy on this small model
        torch.manual_seed(7777)
        ais_log_Z, sem = estimate_log_Z_potts_dca(
            model,
            beta_idx,
            num_chains=512,
            num_intermediate_steps=500,
            num_gibbs_sweeps=3,
            schedule_exponent=4.0,
            device=DEVICE,
        )

        diff = abs(ais_log_Z.item() - exact_log_Z.item())
        assert diff < 0.5, (
            f"AIS log_Z={ais_log_Z.item():.4f} vs "
            f"exact log_Z={exact_log_Z.item():.4f}, diff={diff:.4f}"
        )

    def test_uniform_model_log_Z(self) -> None:
        """All-zero parameters → log Z = D·ln(Q)."""
        D, Q = 5, 4
        spec = PottsDCASpec(D=D, Q=Q, num_betas=3, include_g_fields=False)
        model = MultiBetaPottsDCA(spec)
        model.eval()

        exact_log_Z = compute_exact_log_Z_potts_dca(model, beta_idx=0, device=DEVICE)
        expected = D * math.log(Q)
        assert abs(exact_log_Z.item() - expected) < 1e-3

        # AIS should also recover this
        torch.manual_seed(0)
        ais_log_Z, _ = estimate_log_Z_potts_dca(
            model,
            beta_idx=0,
            num_chains=64,
            num_intermediate_steps=100,
            num_gibbs_sweeps=1,
            schedule_exponent=4.0,
            device=DEVICE,
        )
        assert abs(ais_log_Z.item() - expected) < 0.3


# ---------------------------------------------------------------------------
# Tests: NLL computation
# ---------------------------------------------------------------------------


class TestAISNLL:
    def test_nll_matches_exact(self) -> None:
        """NLL from AIS should match exact NLL on a small model."""
        D, Q = 4, 4
        model = _make_small_trained_model(D=D, Q=Q, num_betas=3, seed=555)
        beta_idx = model.num_betas - 1

        vis = _random_onehot(10, D, Q, seed=88)

        # Exact NLL
        exact_log_Z = compute_exact_log_Z_potts_dca(model, beta_idx, device=DEVICE)
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        betas = model.betas()
        beta_selex = float(betas[beta_idx])
        energy = _potts_energy(vis, model.h_E, J_E_sym, model.h_G, J_G_sym, beta_selex)
        exact_nll = energy + exact_log_Z

        # AIS NLL
        torch.manual_seed(9999)
        ais_nll, sem = compute_potts_dca_ais_nll(
            model,
            vis,
            beta_idx,
            num_chains=256,
            num_intermediate_steps=500,
            num_gibbs_sweeps=2,
            schedule_exponent=4.0,
            device=DEVICE,
        )

        max_diff = (ais_nll - exact_nll).abs().max().item()
        assert max_diff < 0.5, f"max NLL diff = {max_diff:.4f}"

    def test_nll_positive(self) -> None:
        """NLL should be positive (probability < 1)."""
        D, Q = 4, 4
        model = _make_small_trained_model(D=D, Q=Q, seed=111)
        vis = _random_onehot(5, D, Q, seed=22)

        torch.manual_seed(333)
        nll, _ = compute_potts_dca_ais_nll(
            model,
            vis,
            beta_idx=model.num_betas - 1,
            num_chains=64,
            num_intermediate_steps=200,
            num_gibbs_sweeps=1,
            schedule_exponent=4.0,
            device=DEVICE,
        )
        assert (nll > 0).all(), f"Some NLL values are non-positive: {nll}"

    def test_nll_shape(self) -> None:
        D, Q = 4, 4
        model = _make_small_trained_model(D=D, Q=Q)
        vis = _random_onehot(7, D, Q, seed=44)

        torch.manual_seed(55)
        nll, sem = compute_potts_dca_ais_nll(
            model,
            vis,
            beta_idx=0,
            num_chains=32,
            num_intermediate_steps=50,
            num_gibbs_sweeps=1,
            schedule_exponent=4.0,
            device=DEVICE,
        )
        assert nll.shape == (7,)
        assert sem.dim() == 0  # scalar
