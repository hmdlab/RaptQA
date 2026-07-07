#!/usr/bin/env python3
"""Train a single-β RBM for one condition × one seed (fairness baseline).

Conditions (matching Table S11):
  r6_h160  — single-β, h=160, R6 only
  all_h160 — single-β, h=160, all rounds (count=1)
  all_h320 — single-β, h=320, all rounds (count=1)

Usage:
  python train_fairness_single_seed.py \
      --condition r6_h160 --seed 27182818 \
      --data-dir selex_data/RAPT3/processed/counts \
      --split-json selex_data/RAPT3/metadata/split_info.json \
      --output-dir runs/fairness_seed_sweep/r6_h160/seed_27182818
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

from selex_rbm.models import SingleTemperatureRBM, single_temperature_cd_loss  # noqa: E402

SEED_LIST_DEFAULT = "123,456,789,1337,4242,9001,10007,16180339,27182818,31415926"
NUCLEOTIDE_MAP = {"A": 0, "C": 1, "G": 2, "U": 3}

CONDITION_SPEC = {
    "r6_h160": {"n_hidden": 160, "use_all_rounds": False},
    "all_h160": {"n_hidden": 160, "use_all_rounds": True},
    "all_h320": {"n_hidden": 320, "use_all_rounds": True},
}

# Training hyperparams — identical to original fairness experiment
EPOCHS = 20000
BATCH_SIZE = 65536
LR = 1e-4
CD_K = 2
L1_SQUARE_LAMBDA = 1e-3
CHECKPOINT_INTERVAL = 5000
Q = 4


def sequence_to_onehot(seq: str) -> np.ndarray:
    oh = np.zeros((len(seq), Q), dtype=np.float32)
    for i, base in enumerate(seq):
        oh[i, NUCLEOTIDE_MAP[base]] = 1.0
    return oh.flatten()


def load_split(split_json: Path) -> tuple[list[str], list[str]]:
    with open(split_json) as f:
        info = json.load(f)
    return info["train_seqs"], info["test_seqs"]


def load_r6_sequences(
    counts_dir: Path,
    train_seqs: list[str],
    test_seqs: list[str],
) -> tuple[list[str], list[str]]:
    """Load R6-only sequences, filtered by train/test split."""
    import pandas as pd

    r6_files = sorted(counts_dir.glob("*-6R_*_Counts.csv"))
    if not r6_files:
        raise FileNotFoundError(f"No R6 count file found in {counts_dir}")

    df = pd.read_csv(r6_files[0])
    r6_seqs = set(df["Aptamer_sequence"].str.replace("T", "U").tolist())
    train_set, test_set = set(train_seqs), set(test_seqs)

    r6_train = [s for s in train_seqs if s in r6_seqs]
    r6_test = [s for s in test_seqs if s in r6_seqs]
    return r6_train, r6_test


def load_all_rounds_count1(
    counts_dir: Path,
    train_seqs: list[str],
    test_seqs: list[str],
) -> tuple[list[str], list[str]]:
    """Merge all rounds, deduplicate, count=1."""
    import pandas as pd

    train_set, test_set = set(train_seqs), set(test_seqs)
    all_seqs: set[str] = set()

    for csv_file in sorted(counts_dir.glob("*_Counts.csv")):
        df = pd.read_csv(csv_file)
        seqs = df["Aptamer_sequence"].str.replace("T", "U").tolist()
        all_seqs.update(seqs)

    valid = all_seqs & (train_set | test_set)
    all_train = [s for s in valid if s in train_set]
    all_test = [s for s in valid if s in test_set]
    return all_train, all_test


def train(
    train_seqs: list[str],
    test_seqs: list[str],
    n_hidden: int,
    seed: int,
    output_dir: Path,
    device: str = "cuda:0",
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    seq_len = len(train_seqs[0])
    D = seq_len

    dev = torch.device(device)
    train_data = torch.tensor(
        np.array([sequence_to_onehot(s) for s in train_seqs]),
        dtype=torch.float32,
        device=dev,
    )
    test_data = torch.tensor(
        np.array([sequence_to_onehot(s) for s in test_seqs]),
        dtype=torch.float32,
        device=dev,
    )

    rbm = SingleTemperatureRBM(
        D=D,
        Q=Q,
        hidden_units=n_hidden,
        l1_square_lambda=L1_SQUARE_LAMBDA,
    ).to(dev)

    optimizer = torch.optim.Adam(rbm.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LR,
        total_steps=EPOCHS,
        pct_start=0.05,
        div_factor=8.0,
        final_div_factor=100.0,
        three_phase=False,
    )

    n_params = sum(p.numel() for p in rbm.parameters())
    print(f"  D={D}, Q={Q}, H={n_hidden}, params={n_params}")
    print(f"  train={len(train_seqs)}, test={len(test_seqs)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_log: list[dict] = []
    t0 = time.time()

    for epoch in range(EPOCHS):
        rbm.train()
        perm = torch.randperm(len(train_data), device=dev)
        train_shuffled = train_data[perm]

        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_shuffled), BATCH_SIZE):
            batch = train_shuffled[i : i + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss = single_temperature_cd_loss(rbm, batch, cd_k=CD_K)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if (epoch + 1) % 200 == 0 or epoch == 0:
            rbm.eval()
            with torch.no_grad():
                v_recon, _ = rbm(test_data)
                test_recon = torch.mean((test_data - v_recon) ** 2).item()
                test_fe = rbm.free_energy(test_data).mean().item()
            avg_loss = epoch_loss / max(n_batches, 1)
            metrics_log.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_loss,
                    "test_recon": test_recon,
                    "test_free_energy": test_fe,
                }
            )
            if (epoch + 1) % 2000 == 0:
                elapsed = time.time() - t0
                print(
                    f"  epoch {epoch+1:>5d}: loss={avg_loss:.4f} "
                    f"recon={test_recon:.4f} FE={test_fe:.1f} [{elapsed:.0f}s]"
                )

        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": rbm.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                output_dir / f"checkpoint_epoch_{epoch}.pth",
            )

    # Final save
    rbm.eval()
    with torch.no_grad():
        v_recon, _ = rbm(test_data)
        final_recon = torch.mean((test_data - v_recon) ** 2).item()
        final_fe = rbm.free_energy(test_data).mean().item()

    torch.save(rbm.state_dict(), output_dir / "final_model.pth")
    torch.save(
        {
            "epoch": EPOCHS - 1,
            "model_state_dict": rbm.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        output_dir / f"checkpoint_epoch_{EPOCHS - 1}.pth",
    )

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_log, f, indent=2)

    result = {
        "seed": seed,
        "n_hidden": n_hidden,
        "n_params": n_params,
        "train_size": len(train_seqs),
        "test_size": len(test_seqs),
        "final_test_recon": final_recon,
        "final_test_fe": final_fe,
        "epochs": EPOCHS,
    }
    with open(output_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"  → recon={final_recon:.4f}, FE={final_fe:.1f}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train single-β RBM for fairness baseline (one condition × one seed)."
    )
    parser.add_argument(
        "--condition",
        required=True,
        choices=list(CONDITION_SPEC),
        help="Experiment condition",
    )
    parser.add_argument("--seed", required=True, type=int, help="Training seed")
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Path to counts directory (e.g. selex_data/RAPT3/processed/counts)",
    )
    parser.add_argument(
        "--split-json",
        required=True,
        help="Path to split_info.json",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for this run",
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    spec = CONDITION_SPEC[args.condition]
    counts_dir = Path(args.data_dir)
    split_json = Path(args.split_json)
    output_dir = Path(args.output_dir)

    # Check if already done
    if (output_dir / "result.json").exists():
        print(f"[SKIP] Already completed: {output_dir}")
        return 0

    print(f"=== Fairness training: {args.condition} seed={args.seed} ===")
    train_seqs, test_seqs = load_split(split_json)

    if spec["use_all_rounds"]:
        tr, te = load_all_rounds_count1(counts_dir, train_seqs, test_seqs)
    else:
        tr, te = load_r6_sequences(counts_dir, train_seqs, test_seqs)

    train(
        train_seqs=tr,
        test_seqs=te,
        n_hidden=spec["n_hidden"],
        seed=args.seed,
        output_dir=output_dir,
        device=args.device,
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
