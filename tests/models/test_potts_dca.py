from __future__ import annotations

import math

import torch

from selex_rbm.baselines import MultiBetaPottsDCA
from selex_rbm.baselines.potts_dca import PottsDCASpec


def _random_onehot(batch: int, D: int, Q: int, *, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    cats = torch.randint(Q, (batch, D), generator=gen)
    out = torch.zeros((batch, D, Q), dtype=torch.float32)
    out.scatter_(2, cats.unsqueeze(2), 1.0)
    return out.view(batch, D * Q)


def test_potts_dca_shapes() -> None:
    D, Q, K = 7, 4, 4
    model = MultiBetaPottsDCA(PottsDCASpec(D=D, Q=Q, num_betas=K))
    v = _random_onehot(batch=11, D=D, Q=Q, seed=123)
    beta_idx = torch.randint(0, K, (v.size(0),), dtype=torch.long)
    logits = model.conditional_logits(v, beta_idx)
    assert logits.shape == (v.size(0), D, Q)
    nll = model.pseudo_neg_loglik(v, beta_idx, reduction="none")
    assert nll.shape == (v.size(0),)


def test_potts_dca_beta0_uniform_when_g_disabled() -> None:
    D, Q, K = 5, 4, 4
    model = MultiBetaPottsDCA(
        PottsDCASpec(D=D, Q=Q, num_betas=K, include_g_fields=False, include_g_couplings=False)
    )
    v = _random_onehot(batch=13, D=D, Q=Q, seed=999)
    beta_idx = torch.zeros((v.size(0),), dtype=torch.long)
    with torch.no_grad():
        nll = model.pseudo_neg_loglik(v, beta_idx, reduction="mean").item()
    assert math.isfinite(nll)
    assert abs(nll - D * math.log(Q)) < 1e-3


def test_potts_dca_trains_g_fields_at_beta0() -> None:
    D, Q, K = 8, 4, 4
    model = MultiBetaPottsDCA(
        PottsDCASpec(D=D, Q=Q, num_betas=K, include_g_fields=True, include_g_couplings=False)
    )
    batch = 256
    v = torch.zeros((batch, D, Q), dtype=torch.float32)
    v[:, :, 0] = 1.0
    v = v.view(batch, D * Q)
    beta_idx = torch.zeros((batch,), dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    initial = model.pseudo_neg_loglik(v, beta_idx, reduction="mean").item()
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        loss = model.pseudo_neg_loglik(v, beta_idx, reduction="mean")
        loss.backward()
        opt.step()
    final = model.pseudo_neg_loglik(v, beta_idx, reduction="mean").item()
    assert final < initial - 0.5
