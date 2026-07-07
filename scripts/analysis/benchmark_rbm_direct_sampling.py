#!/usr/bin/env python3
"""Benchmark RBM direct Gibbs sampling vs QUBO solvers.

Runs a single sampling method (Gibbs SA or PT Gibbs) at a specified
effective inverse temperature (β_final or 10×β_final), then scores
candidates with the same QUBO energy used in the solver benchmark.

Scoring is done on-the-fly to avoid OOM from sample accumulation.

Usage:
  python benchmark_rbm_direct_sampling.py \
      --checkpoint runs/.../checkpoint.pth \
      --dataset RAPT3 \
      --method sa \
      --beta-mult 1 \
      --wall-seconds 10000 \
      --output-dir runs/.../rbm_direct_benchmark/rapt3_sa_1x
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.qubo.builder import RbmParameters, load_rbm_parameters
from selex_rbm.sampling.annealing import (
    AnnealingSchedule,
    _initialise_visible,
    _gibbs_step_e_only,
    _iterate_temperatures,
    _compute_energy_multi,
)

BASES = np.array(["A", "C", "G", "U"])


def _score_indices(params: RbmParameters, indices: np.ndarray) -> float:
    """QUBO energy for a sequence (lower = better). Same as solver benchmark."""
    length = params.sequence_length
    visible_term = -params.visible_bias[np.arange(length), indices].sum()
    hidden_linear = params.hidden_bias.copy()
    for i in range(length):
        hidden_linear += params.weights[i, indices[i], :]
    objective = visible_term - np.maximum(hidden_linear, 0.0).sum()
    return float(objective)


def _score_batch_vectorized(params: RbmParameters, samples_3d: np.ndarray) -> np.ndarray:
    """Fully vectorized QUBO energy for a batch. Returns (N,) energies."""
    N, D, Q = samples_3d.shape
    idx = samples_3d.argmax(axis=2)  # (N, D)
    pos = np.arange(D)[None, :]  # (1, D) for broadcasting
    vis_term = -params.visible_bias[pos, idx].sum(axis=1)  # (N,)
    hid_linear = params.weights[pos, idx].sum(axis=1) + params.hidden_bias  # (N, H)
    return vis_term - np.maximum(hid_linear, 0.0).sum(axis=1)


class TopKTracker:
    """Track top-K unique sequences by energy (lower=better)."""

    def __init__(self, k: int = 200):
        self.k = k
        self.best: dict[str, float] = {}
        self.total_seen = 0

    def update(self, samples_3d: np.ndarray, params: RbmParameters):
        idx = samples_3d.argmax(axis=2)
        energies = _score_batch_vectorized(params, samples_3d)
        self.total_seen += len(energies)
        for i in range(len(energies)):
            seq = "".join(BASES[j] for j in idx[i])
            e = float(energies[i])
            if seq not in self.best or e < self.best[seq]:
                self.best[seq] = e

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.best.items(), key=lambda x: x[1])

    def metrics(self) -> dict:
        ranked = self.ranked()
        n = len(ranked)
        energies = [e for _, e in ranked]
        return {
            "n_unique": n,
            "total_seen": self.total_seen,
            "E@1": energies[0] if n >= 1 else None,
            "E@10": energies[9] if n >= 10 else None,
            "E@200": energies[199] if n >= 200 else None,
            "mean_top200": float(np.mean(energies[:200])) if n >= 200 else float(np.mean(energies)),
        }


def _load_model(checkpoint: Path, device: torch.device):
    """Load multi-β RBM model from checkpoint."""
    from selex_rbm.models import MultiTemperatureRBM

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyperparameters", ckpt.get("hparams", {}))
    state = ckpt.get("model_state_dict", ckpt)

    if hp:
        D = hp["D"]
        Q = hp.get("Q", 4)
        H = hp["hidden_units"]
        H_G = hp.get("hidden_units_g", H)
        num_betas = hp.get("num_betas", hp.get("n_betas", 4))
        use_non_negative = hp.get("use_non_negative", hp.get("use_nonneg", False))
    else:
        W = state["W"]
        D, Q, H = W.shape
        H_G = state["U"].shape[2]
        num_betas = state["beta_schedule.diff_params"].shape[0] + 2
        use_non_negative = False

    model = MultiTemperatureRBM(
        D=D,
        Q=Q,
        hidden_units=H,
        hidden_units_g=H_G,
        num_betas=num_betas,
        use_non_negative=use_non_negative,
    )
    model.load_state_dict(state, strict=False)
    model.eval()
    hp_out = {"D": D, "Q": Q, "hidden_units": H, "hidden_units_g": H_G, "n_betas": num_betas}
    return model.to(device), hp_out


def _detect_last_beta_idx(hp: dict) -> int:
    return hp["n_betas"] - 1


def _get_last_beta(model, device: torch.device) -> float:
    """Extract the last (highest) beta from the learned schedule."""
    betas = model.beta_schedule().to(device)
    return float(betas[-1].item())


def main():
    parser = argparse.ArgumentParser(description="RBM direct sampling benchmark (single method)")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=["RAPT3", "RAPT4"])
    parser.add_argument(
        "--method",
        required=True,
        choices=["sa", "pt"],
        help="Sampling method: sa=Gibbs SA, pt=PT Gibbs",
    )
    parser.add_argument(
        "--beta-mult",
        required=True,
        type=float,
        help="Effective β multiplier (1=native β, 10=10×β)",
    )
    parser.add_argument("--wall-seconds", type=float, default=10000.0)
    parser.add_argument("--num-chains", type=int, default=8192, help="Parallel chains for Gibbs SA")
    parser.add_argument(
        "--pt-chains-per-temp", type=int, default=4096, help="Chains per temperature for PT Gibbs"
    )
    parser.add_argument("--pt-swap-interval", type=int, default=5)
    parser.add_argument("--pt-collect-interval", type=int, default=50)
    parser.add_argument("--sa-steps-per-temp", type=int, default=20)
    parser.add_argument("--sa-burn-in", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mult_label = (
        f"{args.beta_mult:.0f}x" if args.beta_mult == int(args.beta_mult) else f"{args.beta_mult}x"
    )
    method_label = {"sa": "Gibbs SA", "pt": "PT Gibbs"}[args.method]

    print("=== RBM Direct Sampling Benchmark ===")
    print(f"Dataset: {args.dataset}")
    print(f"Method: {method_label} @ {mult_label}β (E-only)")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Wall time: {args.wall_seconds:.0f}s")
    print(f"Device: {device}")

    # Load model and parameters
    model, hp = _load_model(args.checkpoint, device)
    params = load_rbm_parameters(args.checkpoint)
    beta_idx = _detect_last_beta_idx(hp)
    last_beta = _get_last_beta(model, device)

    print(
        f"Model: D={hp['D']}, H={hp['hidden_units']}, n_betas={hp['n_betas']}, "
        f"beta_idx={beta_idx}, last_β={last_beta:.4f}"
    )

    t_target = 1.0 / args.beta_mult
    eff_beta = last_beta * args.beta_mult
    print(f"β_mult={args.beta_mult}, T_target={t_target:.4f}, effective β={eff_beta:.4f}")

    model = model.to(device)
    beta_tensor_sa = torch.full((args.num_chains,), int(beta_idx), device=device, dtype=torch.long)
    tracker = TopKTracker(k=200)

    if args.method == "sa":
        t_hot = t_target * 10.0
        n_levels = 9
        sa_temps = [
            round(t_hot * (t_target / t_hot) ** (i / (n_levels - 1)), 6) for i in range(n_levels)
        ]
        schedule = AnnealingSchedule(
            temperatures=sa_temps,
            steps_per_temp=args.sa_steps_per_temp,
            burn_in=args.sa_burn_in,
        )
        print(f"SA schedule: {sa_temps}")
        print(f"Chains: {args.num_chains}")

        rounds = 0
        t0 = time.monotonic()
        with torch.no_grad():
            while (time.monotonic() - t0) < args.wall_seconds:
                v = _initialise_visible(args.num_chains, model.D, model.Q, device)
                for _ in range(schedule.burn_in):
                    v = _gibbs_step_e_only(model, v, beta_tensor_sa, temperature=1.0)
                for temp in _iterate_temperatures(schedule):
                    v = _gibbs_step_e_only(model, v, beta_tensor_sa, temperature=temp)
                # Score on-the-fly, discard raw samples
                samples_np = v.view(args.num_chains, model.D, model.Q).cpu().numpy()
                tracker.update(samples_np, params)
                del v, samples_np
                rounds += 1
                if rounds % 100 == 0:
                    elapsed = time.monotonic() - t0
                    print(
                        f"  Round {rounds}, elapsed={elapsed:.0f}s, "
                        f"unique={len(tracker.best)}, seen={tracker.total_seen}"
                    )

        elapsed = time.monotonic() - t0
        meta = {
            "rounds": rounds,
            "total_samples": tracker.total_seen,
            "elapsed_s": elapsed,
            "sa_temperatures": sa_temps,
        }
        method_name = f"Gibbs SA ({mult_label}β)"
        print(f"Rounds: {rounds}, Total samples: {tracker.total_seen}, Elapsed: {elapsed:.1f}s")

    else:  # pt
        t_cold = t_target * 0.5
        t_hot = t_target * 10.0
        n_levels = 8
        pt_temps = sorted(
            [round(t_cold * (t_hot / t_cold) ** (i / (n_levels - 1)), 6) for i in range(n_levels)]
        )
        N = args.pt_chains_per_temp
        beta_tensor_pt = torch.full((N,), int(beta_idx), device=device, dtype=torch.long)

        print(f"PT ladder: {pt_temps}")
        print(f"Chains/temp: {N}")

        swaps_accepted = 0
        swaps_proposed = 0
        sweep = 0
        t0 = time.monotonic()
        with torch.no_grad():
            replicas = [
                _initialise_visible(N, model.D, model.Q, device) for _ in range(len(pt_temps))
            ]

            while (time.monotonic() - t0) < args.wall_seconds:
                sweep += 1
                for i, temp in enumerate(pt_temps):
                    replicas[i] = _gibbs_step_e_only(
                        model, replicas[i], beta_tensor_pt, temperature=temp
                    )

                if sweep % args.pt_swap_interval == 0:
                    start = sweep % 2
                    for i in range(start, len(pt_temps) - 1, 2):
                        e_i = _compute_energy_multi(model, replicas[i], beta_tensor_pt)
                        e_j = _compute_energy_multi(model, replicas[i + 1], beta_tensor_pt)
                        delta = (1.0 / pt_temps[i] - 1.0 / pt_temps[i + 1]) * (e_j - e_i)
                        accept_prob = torch.clamp(torch.exp(-delta), max=1.0)
                        accept = torch.rand(N, device=device) < accept_prob
                        swaps_accepted += accept.sum().item()
                        swaps_proposed += N
                        mask = accept.unsqueeze(1).float()
                        vi, vj = replicas[i].clone(), replicas[i + 1].clone()
                        replicas[i] = mask * vj + (1.0 - mask) * vi
                        replicas[i + 1] = mask * vi + (1.0 - mask) * vj

                if sweep % args.pt_collect_interval == 0:
                    samples_np = replicas[0].view(N, model.D, model.Q).cpu().numpy()
                    tracker.update(samples_np, params)
                    del samples_np
                    if sweep % (args.pt_collect_interval * 100) == 0:
                        elapsed = time.monotonic() - t0
                        print(
                            f"  Sweep {sweep}, elapsed={elapsed:.0f}s, "
                            f"unique={len(tracker.best)}, seen={tracker.total_seen}"
                        )

            # Collect final state
            samples_np = replicas[0].view(N, model.D, model.Q).cpu().numpy()
            tracker.update(samples_np, params)
            del samples_np

        elapsed = time.monotonic() - t0
        swap_rate = swaps_accepted / max(swaps_proposed, 1)
        meta = {
            "sweeps": sweep,
            "total_samples": tracker.total_seen,
            "elapsed_s": elapsed,
            "swap_acceptance_rate": swap_rate,
            "pt_temperatures": pt_temps,
        }
        method_name = f"PT Gibbs ({mult_label}β)"
        print(
            f"Sweeps: {sweep}, Total samples: {tracker.total_seen}, "
            f"Elapsed: {elapsed:.1f}s, Swap rate: {swap_rate:.3f}"
        )

    # Compute final metrics
    metrics = tracker.metrics()
    metrics.update(meta)
    metrics["method"] = method_name

    print(f"\n=== Results: {method_name} ({args.dataset}) ===")
    print(f"Unique sequences: {metrics['n_unique']}")
    for k in ["E@1", "E@10", "E@200", "mean_top200"]:
        v = metrics.get(k)
        if v is not None:
            print(f"  {k}: {v:.4f}")

    ranked = tracker.ranked()
    with open(out_dir / "top200.json", "w") as f:
        json.dump(ranked[:200], f, indent=2)

    summary = {
        "dataset": args.dataset,
        "method": args.method,
        "beta_mult": args.beta_mult,
        "method_name": method_name,
        "checkpoint": str(args.checkpoint),
        "wall_seconds": args.wall_seconds,
        "last_beta": last_beta,
        "effective_beta": eff_beta,
        "t_target": t_target,
        "e_only": True,
        "metrics": metrics,
    }
    with open(out_dir / "benchmark_result.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
