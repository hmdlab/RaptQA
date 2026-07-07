#!/usr/bin/env python3
"""Train a multi-β Potts DCA model using Persistent Contrastive Divergence.

This script is designed to produce a fair comparison with the multi-β RBM
by matching the learning algorithm (PCD) and regularisation scheme, leaving
only the model structure (pairwise vs hidden-unit mediated interactions) as
the variable under test.

Usage:
    python train_potts_pcd.py \
        --dataset RAPT3 \
        --data-dir selex_data/RAPT3/processed/counts \
        --split-json selex_data/RAPT3/metadata/split_info.json \
        --seed 123 \
        --output-dir runs/potts_pcd/rapt3_seed123
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec
from selex_rbm.data import RnaSeqBetaDataset, load_or_prepare_split
from selex_rbm.utils import random_one_hot_sequences


@dataclass(frozen=True)
class PottsPCDConfig:
    dataset: str = "RAPT3"
    data_dir: str = ""
    split_json: str = ""
    seed: int = 123
    device: str = "cuda"

    # Model
    include_g_fields: bool = True
    include_g_couplings: bool = False

    # Training — matched to RBM defaults
    epochs: int = 20000
    batch_size: int = 65536
    lr: float = 1e-4
    cd_steps: int = 2
    l2_lambda: float = 1e-3  # Comparable to RBM l1_square_lambda
    log_interval: int = 500
    checkpoint_interval: int = 5000

    output_dir: str = ""


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(cfg: PottsPCDConfig):
    """Load SELEX dataset and return train/test DataLoaders."""
    ds = RnaSeqBetaDataset(cfg.data_dir)
    D = ds.D
    Q = ds.Q
    num_betas = ds.num_betas

    split = load_or_prepare_split(
        ds,
        cfg.split_json,
        test_fraction=0.1,
        random_seed=1234,
    )
    train_indices = split.train_indices
    test_indices = split.test_indices

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, train_indices),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, test_indices),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, test_loader, D, Q, num_betas


def train(cfg: PottsPCDConfig) -> None:
    set_seeds(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check for existing result
    result_path = out_dir / "result.json"
    if result_path.exists():
        print(f"[SKIP] {result_path} already exists.")
        return

    # Save config
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train_loader, test_loader, D, Q, num_betas = load_data(cfg)
    print(f"D={D}, Q={Q}, num_betas={num_betas}")
    print(f"Train batches: {len(train_loader)}, batch_size: {cfg.batch_size}")

    # Build model
    spec = PottsDCASpec(
        D=D,
        Q=Q,
        num_betas=num_betas,
        include_g_fields=cfg.include_g_fields,
        include_g_couplings=cfg.include_g_couplings,
    )
    model = MultiBetaPottsDCA(spec).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Potts DCA params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # Initialize persistent chains — one buffer per beta
    persistent = {}
    for beta_i in range(num_betas):
        buf = random_one_hot_sequences(
            cfg.batch_size,
            D,
            Q,
            device=device,
            dtype=torch.float32,
            flatten=True,
        )
        persistent[beta_i] = buf

    # Training loop
    t0 = time.time()
    epoch_losses = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batch_losses = []

        for batch in train_loader:
            onehot = batch[0].to(device)
            beta_idx = batch[1].to(device).long()

            optimizer.zero_grad(set_to_none=True)

            # Per-beta PCD updates
            total_loss = torch.tensor(0.0, device=device)
            unique_betas = beta_idx.unique()

            for b in unique_betas:
                b_int = int(b.item())
                mask = beta_idx == b
                v_data = onehot[mask]
                n_sub = v_data.size(0)

                if n_sub == 0:
                    continue

                # Get persistent chain for this beta
                buf = persistent[b_int]
                n_chain = min(n_sub, buf.size(0))
                buf_sub = buf[:n_chain].clone()

                # CD-k Gibbs steps on persistent chain
                bidx_chain = torch.full((n_chain,), b_int, device=device, dtype=torch.long)
                for _ in range(cfg.cd_steps):
                    buf_sub = model.gibbs_step(buf_sub, bidx_chain)

                # Update persistent buffer
                persistent[b_int][:n_chain] = buf_sub

                # CD loss: E(v_data) - E(v_model)
                bidx_data = torch.full((n_sub,), b_int, device=device, dtype=torch.long)
                fe_data = model.free_energy(v_data[:n_chain], bidx_data[:n_chain])
                fe_model = model.free_energy(buf_sub.detach(), bidx_chain)
                cd_loss = (fe_data - fe_model).mean()

                total_loss = total_loss + cd_loss * float(n_chain)

            total_loss = total_loss / float(onehot.size(0))

            # L2 regularization
            reg = cfg.l2_lambda * model.l2_regularization()
            loss = total_loss + reg

            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        avg_loss = np.mean(batch_losses)
        epoch_losses.append(avg_loss)

        if epoch % cfg.log_interval == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(
                f"Epoch {epoch:>6d}/{cfg.epochs} | loss={avg_loss:.6f} | " f"elapsed={elapsed:.0f}s"
            )

        if epoch % cfg.checkpoint_interval == 0:
            ckpt_path = out_dir / f"checkpoint_epoch_{epoch - 1}.pth"
            torch.save(
                {
                    "epoch": epoch - 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "spec": asdict(spec),
                    "config": asdict(cfg),
                },
                str(ckpt_path),
            )

    # Save final checkpoint
    final_ckpt = out_dir / f"checkpoint_epoch_{cfg.epochs - 1}.pth"
    torch.save(
        {
            "epoch": cfg.epochs - 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "spec": asdict(spec),
            "config": asdict(cfg),
        },
        str(final_ckpt),
    )

    # Save training result
    result = {
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "final_loss": float(epoch_losses[-1]),
        "n_params": n_params,
        "elapsed_s": time.time() - t0,
        "checkpoint": str(final_ckpt.name),
    }
    result_path.write_text(json.dumps(result, indent=2))
    print(f"Training complete. Checkpoint: {final_ckpt}")


def main():
    p = argparse.ArgumentParser(description="Train Potts DCA with PCD")
    p.add_argument("--dataset", default="RAPT3")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split-json", required=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=65536)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cd-steps", type=int, default=2)
    p.add_argument("--l2-lambda", type=float, default=1e-3)
    p.add_argument("--include-g-fields", action="store_true", default=True)
    p.add_argument("--no-g-fields", dest="include_g_fields", action="store_false")
    p.add_argument("--include-g-couplings", action="store_true", default=False)
    p.add_argument("--log-interval", type=int, default=500)
    p.add_argument("--checkpoint-interval", type=int, default=5000)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    cfg = PottsPCDConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        split_json=args.split_json,
        seed=args.seed,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        cd_steps=args.cd_steps,
        l2_lambda=args.l2_lambda,
        include_g_fields=args.include_g_fields,
        include_g_couplings=args.include_g_couplings,
        log_interval=args.log_interval,
        checkpoint_interval=args.checkpoint_interval,
        output_dir=args.output_dir,
    )
    train(cfg)


if __name__ == "__main__":
    main()
