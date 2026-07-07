#!/usr/bin/env python3
"""Evaluate NLL/nt (RC>=5, unweighted) + reconstruction error for one fairness model.

Usage:
  python eval_fairness_single_seed.py \
      --condition r6_h160 --seed 27182818 \
      --model-dir runs/fairness_seed_sweep/r6_h160/seed_27182818 \
      --data-dir selex_data/RAPT3/processed/counts \
      --split-json selex_data/RAPT3/metadata/split_info.json \
      --output-dir runs/fairness_seed_sweep/eval/r6_h160/seed_27182818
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

from selex_rbm.data import RnaSeqBetaDataset  # noqa: E402
from selex_rbm.data import shared as shared_utils  # noqa: E402
from selex_rbm.eval.metrics import compute_ais_log_likelihood_temperature_annealing  # noqa: E402
from selex_rbm.models import SingleTemperatureRBM  # noqa: E402

RC_THRESHOLD = 5
AIS_CHAINS = 128
AIS_INTERMEDIATES = 1000
AIS_GIBBS = 2
AIS_ALPHA = 4.0
EVAL_SEED = 4321
Q = 4

CONDITION_HIDDEN = {
    "r6_h160": 160,
    "all_h160": 160,
    "all_h320": 320,
}


def load_rc5_test_data(
    data_dir: str, split_json: str, device: torch.device
) -> tuple[torch.Tensor, np.ndarray]:
    """Load RC>=5 test sequences from the final round."""
    dataset = RnaSeqBetaDataset(data_dir)
    split_result = shared_utils.load_or_prepare_split(
        dataset, split_json, test_fraction=0.0, random_seed=0
    )
    test_indices = list(split_result.test_indices)
    num_betas = dataset.get_num_betas()

    final_round_test = [
        idx for idx in test_indices if dataset.get_full_record(idx)[1] == num_betas - 1
    ]

    v_list, rc_list = [], []
    for idx in final_round_test:
        seq_onehot, _bidx, rc_val, _sid = dataset.get_full_record(idx)
        if rc_val >= RC_THRESHOLD:
            v_list.append(seq_onehot.clone().detach().float())
            rc_list.append(float(rc_val))

    D = dataset.D
    v_batch = torch.stack(v_list).to(device)
    if v_batch.dim() == 3:
        v_batch = v_batch.view(v_batch.size(0), -1)
    rc_array = np.array(rc_list, dtype=np.float64)
    return v_batch, rc_array, D


def load_all_test_data(
    data_dir: str, split_json: str, device: torch.device
) -> tuple[torch.Tensor, int]:
    """Load all test sequences (for reconstruction error)."""
    dataset = RnaSeqBetaDataset(data_dir)
    split_result = shared_utils.load_or_prepare_split(
        dataset, split_json, test_fraction=0.0, random_seed=0
    )
    test_indices = list(split_result.test_indices)
    D = dataset.D

    v_list = []
    for idx in test_indices:
        seq_onehot, _bidx, _rc, _sid = dataset.get_full_record(idx)
        v_list.append(seq_onehot.clone().detach().float())

    v_batch = torch.stack(v_list).to(device)
    if v_batch.dim() == 3:
        v_batch = v_batch.view(v_batch.size(0), -1)
    return v_batch, D


def main() -> int:
    parser = argparse.ArgumentParser(description="AIS evaluation for one fairness baseline model.")
    parser.add_argument("--condition", required=True, choices=list(CONDITION_HIDDEN))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--model-dir", required=True, help="Dir containing final_model.pth")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--n-hidden",
        type=int,
        default=None,
        help="Override hidden units (default: infer from --condition)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    out_file = output_dir / "eval_result.json"

    if out_file.exists():
        print(f"[SKIP] Already evaluated: {out_file}")
        return 0

    torch.set_grad_enabled(False)
    torch.manual_seed(EVAL_SEED)
    np.random.seed(EVAL_SEED)

    device = torch.device(args.device)
    n_hidden = args.n_hidden if args.n_hidden is not None else CONDITION_HIDDEN[args.condition]

    print(f"=== Eval: {args.condition} seed={args.seed} h={n_hidden} ===")

    # Load model
    model_path = Path(args.model_dir) / "final_model.pth"
    if not model_path.exists():
        ckpt_path = Path(args.model_dir) / "checkpoint_epoch_19999.pth"
        if ckpt_path.exists():
            model_path = ckpt_path
        else:
            print(f"[ERROR] No model found in {args.model_dir}")
            return 1

    # Load RC>=5 test data
    v_rc5, rc_array, D = load_rc5_test_data(args.data_dir, args.split_json, device)
    print(f"  RC>={RC_THRESHOLD} test sequences: {len(rc_array)}")

    # Load all test data (for reconstruction error)
    v_all_test, _ = load_all_test_data(args.data_dir, args.split_json, device)
    print(f"  All test sequences: {v_all_test.size(0)}")

    # Build and load model
    model = SingleTemperatureRBM(D, Q, n_hidden).to(device)
    state = torch.load(str(model_path), map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    current_keys = set(model.state_dict().keys())
    filtered = {k: v for k, v in state.items() if k in current_keys}
    model.load_state_dict(filtered, strict=False)
    model.eval()

    # Reconstruction error (all test data)
    v_recon, _ = model(v_all_test)
    test_recon_all = torch.mean((v_all_test - v_recon) ** 2).item()
    print(f"  test_recon (all) = {test_recon_all:.4f}")

    # Reconstruction error (RC>=5 only — same cohort as NLL)
    v_recon_rc5, _ = model(v_rc5)
    test_recon_rc5 = torch.mean((v_rc5 - v_recon_rc5) ** 2).item()
    print(f"  test_recon (RC>={RC_THRESHOLD}) = {test_recon_rc5:.4f}")

    # AIS NLL on RC>=5
    t0 = time.time()
    ais_log_ll, sem_logZ = compute_ais_log_likelihood_temperature_annealing(
        rbm_model_instance=model,
        v_data_batch_input=v_rc5,
        b_data_batch_for_potts_model=None,
        num_ais_chains=AIS_CHAINS,
        K_intermediate_betas_ais=AIS_INTERMEDIATES,
        S_gibbs_steps_ais=AIS_GIBBS,
        ais_beta_exponent_alpha=AIS_ALPHA,
        target_device=device,
    )
    elapsed = time.time() - t0

    nll_per_nt = (-ais_log_ll / D).cpu().numpy()
    nll_uw = float(np.mean(nll_per_nt))
    nll_std = float(np.std(nll_per_nt))

    print(
        f"  NLL/nt = {nll_uw:.4f} ± {nll_std:.4f}  SEM(logZ)={sem_logZ.item():.4f}  ({elapsed:.1f}s)"
    )

    result = {
        "condition": args.condition,
        "seed": args.seed,
        "n_hidden": n_hidden,
        "n_rc5_seqs": len(rc_array),
        "n_all_test_seqs": v_all_test.size(0),
        "nll_per_nt": nll_uw,
        "nll_per_nt_std": nll_std,
        "ais_sem_logZ": sem_logZ.item(),
        "test_recon": test_recon_rc5,
        "test_recon_all": test_recon_all,
        "elapsed_s": elapsed,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved: {out_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
