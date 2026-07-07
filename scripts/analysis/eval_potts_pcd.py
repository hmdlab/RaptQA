#!/usr/bin/env python3
"""Evaluate a PCD-trained Potts DCA model: AIS NLL and reconstruction error on RC≥5.

Usage:
    python eval_potts_pcd.py \
        --data-dir selex_data/RAPT3/processed/counts \
        --split-json selex_data/RAPT3/metadata/split_info.json \
        --checkpoint runs/potts_pcd/rapt3_seed123/checkpoint_epoch_19999.pth \
        --output runs/potts_pcd/rapt3_seed123/eval_result.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from selex_rbm.baselines.potts_dca_ais import compute_potts_dca_ais_nll


RC_THRESHOLD = 5
AIS_CHAINS = 128
AIS_INTERMEDIATES = 1000
AIS_GIBBS = 2
AIS_ALPHA = 4.0
RECON_SAMPLES = 50


def load_rc5_test_data(data_dir: str, split_json: str, D: int, last_round: int | None = None):
    """Load test sequences from the last round with RC >= threshold."""
    split = json.loads(Path(split_json).read_text())
    test_seqs = set(split["test_seqs"])

    # Auto-detect last-round CSV: try both naming conventions
    data_path = Path(data_dir)
    dataset_name = data_path.parent.parent.name  # e.g., selex_data/RAPT4/processed/counts → RAPT4

    # Find all round CSVs and pick the last one
    csvs = sorted(data_path.glob(f"{dataset_name}-*R*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files matching {dataset_name}-*R*.csv in {data_dir}")
    csv_path = csvs[-1]  # last round (lexicographic sort works for single-digit rounds)
    print(f"  Using last-round CSV: {csv_path.name}")

    df = pd.read_csv(csv_path)
    df["seq_u"] = df["Aptamer_sequence"].str.replace("T", "U")
    df = df[df["seq_u"].isin(test_seqs) & (df["read_counts"] >= RC_THRESHOLD)]

    nuc_map = {"A": 0, "C": 1, "G": 2, "U": 3}
    Q = 4
    seqs = df["Aptamer_sequence"].values
    v = torch.zeros(len(seqs), D, dtype=torch.long)
    for i, seq in enumerate(seqs):
        for j, c in enumerate(seq.replace("T", "U")):
            v[i, j] = nuc_map[c]

    v_oh = F.one_hot(v, Q).float().view(len(seqs), D * Q)
    # Infer last_beta_idx: num_betas - 1 (always the last index)
    num_csvs = len(csvs)
    last_beta_idx = num_csvs - 1
    beta_idx = torch.full((len(seqs),), last_beta_idx, dtype=torch.long)

    return v_oh, v, beta_idx, len(seqs)


def compute_recon_mse(model, v_oh, beta_idx, D, Q, n_samples=RECON_SAMPLES):
    """Compute MSE reconstruction error consistent with fairness eval."""
    model.eval()
    mse_list = []
    with torch.no_grad():
        for _ in range(n_samples):
            v_recon = model.gibbs_step(v_oh, beta_idx)
            mse = torch.mean((v_oh - v_recon) ** 2).item()
            mse_list.append(mse)
    return float(np.mean(mse_list))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-json", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state = ckpt.get("model_state_dict", ckpt)
    spec_dict = ckpt.get("spec", None)

    if spec_dict:
        spec = PottsDCASpec(**spec_dict)
    else:
        raise ValueError(
            "Checkpoint missing 'spec' dict; cannot infer model dimensions. "
            "Re-train with current train_potts_pcd.py which saves spec."
        )

    model = MultiBetaPottsDCA(spec).to(device)
    model.load_state_dict(state)
    model.eval()

    D, Q = spec.D, spec.Q
    print(f"Model loaded: D={D}, Q={Q}, betas={spec.num_betas}")

    # Load data
    v_oh, v_int, beta_idx, n = load_rc5_test_data(args.data_dir, args.split_json, D)
    v_oh = v_oh.to(device)
    beta_idx = beta_idx.to(device)
    print(f"RC≥{RC_THRESHOLD} test sequences: {n}")

    # Reconstruction error
    t0 = time.time()
    test_recon = compute_recon_mse(model, v_oh, beta_idx, D, Q)
    recon_time = time.time() - t0
    print(f"  test_recon (MSE, {RECON_SAMPLES} samples) = {test_recon:.6f} ({recon_time:.1f}s)")

    # AIS NLL
    t0 = time.time()
    last_beta_idx = int(beta_idx[0].item())
    nll_per_seq, sem_logZ = compute_potts_dca_ais_nll(
        model,
        v_oh,
        last_beta_idx,
        num_chains=AIS_CHAINS,
        num_intermediate_steps=AIS_INTERMEDIATES,
        num_gibbs_sweeps=AIS_GIBBS,
        schedule_exponent=AIS_ALPHA,
        device=device,
        log_fn=lambda msg: print(f"  {msg}"),
    )
    nll_per_nt = (nll_per_seq / D).cpu().numpy()
    nll_mean = float(np.mean(nll_per_nt))
    nll_std = float(np.std(nll_per_nt))
    sem_logZ_val = float(sem_logZ.item())
    ais_time = time.time() - t0
    print(
        f"  NLL/nt = {nll_mean:.4f} ± {nll_std:.4f} (SEM logZ: {sem_logZ_val:.4f}, {ais_time:.1f}s)"
    )

    # Save result
    result = {
        "n_sequences": n,
        "rc_threshold": RC_THRESHOLD,
        "test_recon": test_recon,
        "nll_per_nt_mean": nll_mean,
        "nll_per_nt_std": nll_std,
        "sem_logZ": sem_logZ_val,
        "recon_samples": RECON_SAMPLES,
        "ais_chains": AIS_CHAINS,
        "ais_intermediates": AIS_INTERMEDIATES,
        "ais_gibbs": AIS_GIBBS,
        "ais_alpha": AIS_ALPHA,
        "checkpoint": args.checkpoint,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()
