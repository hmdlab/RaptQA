"""Benchmark the pseudo-likelihood implementation against the legacy path."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from selex_rbm.models import MultiTemperatureRBM, compute_pseudo_likelihood_incr


@dataclass
class BenchmarkResult:
    batch_size: int
    chunk_size: int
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
    new_impl_peak_allocated_mb: float
    new_impl_peak_reserved_mb: float
    legacy_impl_peak_allocated_mb: float
    legacy_impl_peak_reserved_mb: float


def _legacy_compute_pseudo_likelihood(
    rbm: MultiTemperatureRBM, v: torch.Tensor, beta_idx: torch.Tensor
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


def _iter_slices(total: int, chunk_size: int) -> Iterable[Tuple[int, int]]:
    if chunk_size <= 0 or chunk_size >= total:
        yield 0, total
        return
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


def _time_compute(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    rbm: MultiTemperatureRBM,
    v: torch.Tensor,
    beta_idx: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int,
) -> Tuple[float, float, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    torch.cuda.synchronize() if device.type == "cuda" else None
    start = time.perf_counter()

    if chunk_size <= 0 or chunk_size >= v.size(0):
        fn(v, beta_idx)
    else:
        for start_idx, end_idx in _iter_slices(v.size(0), chunk_size):
            fn(v[start_idx:end_idx], beta_idx[start_idx:end_idx])

    torch.cuda.synchronize() if device.type == "cuda" else None
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if device.type == "cuda":
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
    else:
        peak_alloc = 0.0
        peak_reserved = 0.0

    return elapsed_ms, peak_alloc, peak_reserved


def run_benchmark(
    batch_size: int, chunk_size: int, trials: int, device: torch.device
) -> BenchmarkResult:
    torch.manual_seed(1234)

    D = 40
    Q = 4
    num_betas = 4
    hidden_E = 160
    hidden_G = 160

    rbm = MultiTemperatureRBM(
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

    def new_impl(batch: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return compute_pseudo_likelihood_incr(
            rbm,
            batch,
            beta,
            reduction="mean",
        )

    def legacy_impl(batch: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return _legacy_compute_pseudo_likelihood(rbm, batch, beta)

    # warm-up (not timed)
    for start_idx, end_idx in _iter_slices(batch_size, chunk_size):
        new_impl(v[start_idx:end_idx], beta_idx[start_idx:end_idx])
        legacy_impl(v[start_idx:end_idx], beta_idx[start_idx:end_idx])

    new_times: List[float] = []
    new_alloc_peaks: List[float] = []
    new_reserved_peaks: List[float] = []
    old_times: List[float] = []
    old_alloc_peaks: List[float] = []
    old_reserved_peaks: List[float] = []

    for _ in range(trials):
        elapsed, alloc_peak, reserved_peak = _time_compute(
            lambda batch, beta: new_impl(batch, beta),
            rbm,
            v,
            beta_idx,
            device=device,
            chunk_size=chunk_size,
        )
        new_times.append(elapsed)
        new_alloc_peaks.append(alloc_peak)
        new_reserved_peaks.append(reserved_peak)

        elapsed_legacy, alloc_peak_legacy, reserved_peak_legacy = _time_compute(
            lambda batch, beta: legacy_impl(batch, beta),
            rbm,
            v,
            beta_idx,
            device=device,
            chunk_size=chunk_size,
        )
        old_times.append(elapsed_legacy)
        old_alloc_peaks.append(alloc_peak_legacy)
        old_reserved_peaks.append(reserved_peak_legacy)

    result = BenchmarkResult(
        batch_size=batch_size,
        chunk_size=chunk_size,
        num_sites=D,
        num_categories=Q,
        hidden_e=hidden_E,
        hidden_g=hidden_G,
        num_betas=num_betas,
        trials=trials,
        device=str(device),
        new_impl_ms=statistics.mean(new_times),
        legacy_impl_ms=statistics.mean(old_times),
        new_impl_std_ms=statistics.pstdev(new_times),
        legacy_impl_std_ms=statistics.pstdev(old_times),
        speedup=statistics.mean(old_times) / statistics.mean(new_times),
        new_impl_peak_allocated_mb=max(new_alloc_peaks) if new_alloc_peaks else 0.0,
        new_impl_peak_reserved_mb=max(new_reserved_peaks) if new_reserved_peaks else 0.0,
        legacy_impl_peak_allocated_mb=max(old_alloc_peaks) if old_alloc_peaks else 0.0,
        legacy_impl_peak_reserved_mb=max(old_reserved_peaks) if old_reserved_peaks else 0.0,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pseudo-likelihood throughput.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=65_536,
        help="Single batch size to benchmark (kept for backwards compatibility).",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of batch sizes to sweep. Overrides --batch-size if provided.",
    )
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="Process batches in chunks of this size (0 disables chunking).",
    )
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of chunk sizes to sweep. Overrides --chunk-size if provided.",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but not available")

    batch_sizes = args.batch_sizes if args.batch_sizes else [args.batch_size]
    chunk_sizes = args.chunk_sizes if args.chunk_sizes else [args.chunk_size]

    results = []
    for batch_size in batch_sizes:
        for chunk_size in chunk_sizes:
            results.append(run_benchmark(batch_size, chunk_size, args.trials, device))

    if len(results) == 1:
        payload = asdict(results[0])
    else:
        payload = [asdict(result) for result in results]

    output = json.dumps(payload, indent=2, sort_keys=True)

    if args.json_out is not None:
        args.json_out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
