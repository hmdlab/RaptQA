"""Benchmark the pseudo-likelihood implementation against the legacy path."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selex_rbm.models import BetaPottsRBM, compute_pseudo_likelihood_incr


@dataclass
class BenchmarkResult:
    batch_size: int
    num_sites: int
    num_categories: int
    hidden_e: int
    hidden_g: int
    num_betas: int
    trials: int
    device: str
    new_impl_ms: float
    legacy_impl_ms: float
    new_impl_std_ms: float
    legacy_impl_std_ms: float
    speedup: float


def _legacy_compute_pseudo_likelihood(
    rbm: BetaPottsRBM, v: torch.Tensor, beta_idx: torch.Tensor
) -> torch.Tensor:
    B, DQ = v.shape
    D = rbm.D
    Q = rbm.Q
    H_beta = rbm.hidden_units
    H_G = rbm.hidden_units_g

    device = v.device
    v3d = v.view(B, D, Q)
    betas_all = rbm.beta_schedule().to(device)
    betas = betas_all[beta_idx]

    W2d_beta = rbm.W.view(D * Q, H_beta)
    lin_h_beta = v @ W2d_beta + rbm.b_h
    vbias_beta = (v3d * rbm.b_v.unsqueeze(0)).sum(dim=(1, 2))

    U2d = rbm.U.view(D * Q, H_G)
    lin_h_G = v @ U2d + rbm.b_ht
    vbias_G = (v3d * rbm.c_v.unsqueeze(0)).sum(dim=(1, 2))

    sites = torch.arange(D, device=device).repeat(B)
    rep = D
    B_eff = B * rep

    betas_eff = betas.repeat_interleave(rep)
    vbias_beta_eff = vbias_beta.repeat_interleave(rep)
    vbias_G_eff = vbias_G.repeat_interleave(rep)
    lin_beta_eff = lin_h_beta.repeat_interleave(rep, dim=0)
    lin_G_eff = lin_h_G.repeat_interleave(rep, dim=0)

    W_site = rbm.W[sites]
    U_site = rbm.U[sites]
    b_site = rbm.b_v[sites]
    c_site = rbm.c_v[sites]

    v3d_eff = v3d.repeat_interleave(rep, dim=0)
    true_onehot = v3d_eff[torch.arange(B_eff, device=device), sites]
    k_idx = true_onehot.argmax(dim=1)

    if rbm.use_E:
        delta_bv_beta = b_site - b_site.gather(1, k_idx.unsqueeze(1))
        idx_W = k_idx.view(-1, 1, 1).expand(-1, 1, H_beta)
        delta_W_beta = W_site - W_site.gather(1, idx_W)
        lin_term_beta = lin_beta_eff.unsqueeze(1) + delta_W_beta
        hidden_beta = F.softplus(betas_eff.view(-1, 1, 1) * lin_term_beta).sum(dim=2)
        energy_beta = -(
            betas_eff.view(-1, 1) * (vbias_beta_eff.view(-1, 1) + delta_bv_beta) + hidden_beta
        )
    else:
        energy_beta = torch.zeros(B_eff, Q, device=device)

    delta_cv = c_site - c_site.gather(1, k_idx.unsqueeze(1))
    idx_U = k_idx.view(-1, 1, 1).expand(-1, 1, H_G)
    delta_U = U_site - U_site.gather(1, idx_U)
    lin_term_G = lin_G_eff.unsqueeze(1) + delta_U
    hidden_G = F.softplus(lin_term_G).sum(dim=2)
    energy_G = -(vbias_G_eff.view(-1, 1) + delta_cv + hidden_G)

    energy = energy_beta + energy_G
    logp = F.log_softmax(-energy, dim=1)
    logp_true = logp[torch.arange(B_eff, device=device), k_idx]
    return -logp_true.view(B, D).mean(dim=1)


def _time_call(fn, *args) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


def run_benchmark(batch_size: int, trials: int, device: str) -> BenchmarkResult:
    torch.manual_seed(1234)

    D = 40
    Q = 4
    num_betas = 4
    hidden_E = 160
    hidden_G = 160

    rbm = BetaPottsRBM(
        D=D,
        Q=Q,
        hidden_units=hidden_E,
        num_betas=num_betas,
        hidden_units_g=hidden_G,
        l1_square_lambda=0.0,
        beta_reg_lambda=0.0,
        l1_lambda=0.0,
        diversity_lambda=0.0,
        use_non_negative=False,
    ).to(device)

    v_idx = torch.randint(Q, (batch_size, D), device=device)
    v = F.one_hot(v_idx, num_classes=Q).float().view(batch_size, D * Q)
    beta_idx = torch.randint(num_betas, (batch_size,), device=device)

    # warm-up
    compute_pseudo_likelihood_incr(rbm, v, beta_idx, reduction="mean")
    _legacy_compute_pseudo_likelihood(rbm, v, beta_idx)

    new_times = []
    old_times = []
    for _ in range(trials):
        new_times.append(
            _time_call(lambda: compute_pseudo_likelihood_incr(rbm, v, beta_idx, reduction="mean"))
        )
        old_times.append(_time_call(lambda: _legacy_compute_pseudo_likelihood(rbm, v, beta_idx)))

    result = BenchmarkResult(
        batch_size=batch_size,
        num_sites=D,
        num_categories=Q,
        hidden_e=hidden_E,
        hidden_g=hidden_G,
        num_betas=num_betas,
        trials=trials,
        device=device,
        new_impl_ms=statistics.mean(new_times),
        legacy_impl_ms=statistics.mean(old_times),
        new_impl_std_ms=statistics.pstdev(new_times),
        legacy_impl_std_ms=statistics.pstdev(old_times),
        speedup=statistics.mean(old_times) / statistics.mean(new_times),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pseudo-likelihood throughput.")
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but not available")

    result = run_benchmark(args.batch_size, args.trials, str(device))
    payload = asdict(result)
    output = json.dumps(payload, indent=2, sort_keys=True)

    if args.json_out is not None:
        args.json_out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
