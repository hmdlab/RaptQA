#!/usr/bin/env python3
"""Train an independent SingleTemperatureRBM on a single SELEX round."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.eval.services import load_split_artifacts
from selex_rbm.models import (
    SingleTemperatureRBM,
    compute_pseudo_likelihood_incr_single,
    reconstruction_error_single,
    single_beta_cd_loss,
)
from selex_rbm.training.logging import ExperimentLogger
from selex_rbm.training.plots import plot_training_history
from selex_rbm.utils import pick_free_gpu


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_round_index(round_arg: str, num_betas: int) -> int:
    raw = round_arg.strip().lower()
    if raw in {"final", "last"}:
        return num_betas - 1
    if raw in {"first", "0"}:
        return 0
    try:
        idx = int(raw)
    except Exception as exc:  # pragma: no cover - argument parsing guard
        raise ValueError(f"Invalid round spec: {round_arg}") from exc
    if idx < 0 or idx >= num_betas:
        raise ValueError(f"Round index out of range: {idx} (num_betas={num_betas})")
    return idx


def _make_weighted_loader(
    dataset: RnaSeqBetaDataset,
    indices: List[int],
    weights: List[float],
    batch_size: int,
    *,
    sample_multiplier: int,
) -> DataLoader:
    subset = Subset(dataset, indices)
    sample_count = max(len(indices) * sample_multiplier, batch_size)
    sampler = WeightedRandomSampler(weights=weights, num_samples=sample_count, replacement=True)
    return DataLoader(
        subset, batch_size=batch_size, sampler=sampler, drop_last=False, num_workers=0
    )


def _compute_single_metrics(
    rbm: SingleTemperatureRBM,
    loader: DataLoader,
    device: torch.device,
    cd_k: int,
) -> Tuple[float, float, float]:
    rbm.eval()
    sum_loss = 0.0
    sum_recon = 0.0
    sum_pl = 0.0
    cnt = 0
    with torch.no_grad():
        for v_batch, _, _, _ in loader:
            v_batch = v_batch.to(device)
            bsz = v_batch.size(0)
            cnt += bsz
            loss_val = single_beta_cd_loss(rbm, v_batch, cd_k=cd_k).item()
            sum_loss += loss_val * bsz
            recon_val = reconstruction_error_single(rbm, v_batch)
            if isinstance(recon_val, torch.Tensor):
                recon_item = recon_val.detach().cpu().item()
            else:
                recon_item = float(recon_val)
            sum_recon += recon_item * bsz

            pl_val = compute_pseudo_likelihood_incr_single(rbm, v_batch, single_random_site=True)
            if isinstance(pl_val, torch.Tensor):
                pl_item = pl_val.detach().cpu().item()
            else:
                pl_item = float(pl_val)
            sum_pl += pl_item * bsz
    if cnt == 0:
        return 0.0, 0.0, 0.0
    return sum_loss / cnt, sum_recon / cnt, sum_pl / cnt


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--round", dest="round_arg", default="final")
    p.add_argument("--split-json", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=65536)
    p.add_argument("--cd-k", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--hidden-factor", type=int, default=4)
    p.add_argument("--l1-square-lambda", type=float, default=0.001)
    p.add_argument("--l1-lambda", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--light-interval", type=int, default=200)
    p.add_argument("--checkpoint-interval", type=int, default=1000)
    p.add_argument("--sample-multiplier", type=int, default=5)
    p.add_argument("--counts-are-log", action="store_true")
    p.add_argument("--device", type=str, default="")
    return p


def main() -> int:
    args = _build_parser().parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = RnaSeqBetaDataset(str(data_dir))
    num_betas = dataset.get_num_betas()
    round_idx = _resolve_round_index(args.round_arg, num_betas)
    split_path = args.split_json or (data_dir / "split_info.json")
    split = load_split_artifacts(dataset, split_path)

    train_indices = [
        i for i in split.train_indices if dataset.get_full_record(int(i))[1] == round_idx
    ]
    test_indices = [
        i for i in split.test_indices if dataset.get_full_record(int(i))[1] == round_idx
    ]
    if not train_indices:
        raise RuntimeError(f"No training samples found for round index {round_idx}.")

    def _weight(idx: int) -> float:
        _, _, rc, _ = dataset.get_full_record(int(idx))
        return float(np.power(10, rc)) if args.counts_are_log else float(rc)

    train_weights = [_weight(i) for i in train_indices]
    test_weights = [_weight(i) for i in test_indices] if test_indices else []

    weight_sum = float(np.sum(train_weights))
    if weight_sum <= 0.0:
        raise RuntimeError("Training weights sum to zero; check counts or log flag.")

    device = torch.device(args.device or pick_free_gpu())
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    D_len = dataset.get_mode_length()
    hidden_units = int(D_len * args.hidden_factor)
    rbm = SingleTemperatureRBM(
        D_len,
        4,
        hidden_units,
        l1_square_lambda=float(args.l1_square_lambda),
        l1_lambda=float(args.l1_lambda),
    ).to(device)
    optimizer = torch.optim.AdamW(
        rbm.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
    )

    onehot_all, _, _ = dataset.to_gpu_tensors(device)
    train_idx_tensor = torch.tensor(train_indices, dtype=torch.long, device=device)
    train_probs = torch.tensor(train_weights, dtype=torch.float32, device=device)
    train_probs = train_probs / train_probs.sum()

    train_eval_loader = _make_weighted_loader(
        dataset,
        train_indices,
        train_weights,
        args.batch_size,
        sample_multiplier=args.sample_multiplier,
    )
    test_eval_loader = None
    if test_indices:
        test_eval_loader = _make_weighted_loader(
            dataset,
            test_indices,
            test_weights,
            args.batch_size,
            sample_multiplier=args.sample_multiplier,
        )

    logger = ExperimentLogger(output_dir)

    epoch_list: List[int] = []
    tr_loss_list: List[float] = []
    te_loss_list: List[float] = []
    tr_recon_list: List[float] = []
    te_recon_list: List[float] = []
    tr_pl_list: List[float] = []
    te_pl_list: List[float] = []

    steps_per_epoch = max(1, math.ceil(len(train_indices) / args.batch_size))

    for ep in range(args.epochs):
        rbm.train()
        sum_loss = 0.0
        for _ in range(steps_per_epoch):
            idx_in_subset = torch.multinomial(train_probs, args.batch_size, replacement=True)
            batch_idx = train_idx_tensor[idx_in_subset]
            v_batch = onehot_all[batch_idx]
            optimizer.zero_grad()
            loss = single_beta_cd_loss(rbm, v_batch, cd_k=args.cd_k)
            loss.backward()
            optimizer.step()
            sum_loss += loss.item() * v_batch.size(0)

        avg_loss = sum_loss / max(len(train_indices), 1)

        if ep % args.light_interval == 0 or ep == args.epochs - 1:
            tr_loss, tr_recon, tr_pl = _compute_single_metrics(
                rbm, train_eval_loader, device, args.cd_k
            )
            te_loss, te_recon, te_pl = (0.0, 0.0, 0.0)
            if test_eval_loader is not None:
                te_loss, te_recon, te_pl = _compute_single_metrics(
                    rbm, test_eval_loader, device, args.cd_k
                )

            logger.log(
                "single_beta",
                epoch=ep,
                split="train",
                metrics={
                    "loss_epoch": avg_loss,
                    "loss_eval": tr_loss,
                    "recon": tr_recon,
                    "pseudo_likelihood": tr_pl,
                },
            )
            if test_eval_loader is not None:
                logger.log(
                    "single_beta",
                    epoch=ep,
                    split="test",
                    metrics={
                        "loss_eval": te_loss,
                        "recon": te_recon,
                        "pseudo_likelihood": te_pl,
                    },
                )

            epoch_list.append(ep)
            tr_loss_list.append(tr_loss)
            te_loss_list.append(te_loss)
            tr_recon_list.append(tr_recon)
            te_recon_list.append(te_recon)
            tr_pl_list.append(tr_pl)
            te_pl_list.append(te_pl)

            plot_training_history(
                epoch_list,
                tr_loss_list,
                te_loss_list,
                tr_recon_list,
                te_recon_list,
                tr_pl_list,
                te_pl_list,
                str(output_dir / f"single_beta_history_epoch_{ep}.png"),
            )

        if args.checkpoint_interval > 0 and (
            ep % args.checkpoint_interval == 0 or ep == args.epochs - 1
        ):
            ckpt_path = output_dir / f"single_beta_checkpoint_epoch_{ep}.pth"
            torch.save(
                {
                    "model_state_dict": rbm.state_dict(),
                    "epoch": ep,
                    "round_index": round_idx,
                    "created_at": _now_iso(),
                },
                ckpt_path,
            )

    config_path = output_dir / "single_beta_train_config.json"
    config_path.write_text(
        json.dumps(
            {
                "data_dir": str(data_dir),
                "round_index": round_idx,
                "split_json": str(split_path),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "cd_k": args.cd_k,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "adam_beta1": args.adam_beta1,
                "adam_beta2": args.adam_beta2,
                "hidden_factor": args.hidden_factor,
                "l1_square_lambda": args.l1_square_lambda,
                "l1_lambda": args.l1_lambda,
                "seed": args.seed,
                "light_interval": args.light_interval,
                "checkpoint_interval": args.checkpoint_interval,
                "counts_are_log": args.counts_are_log,
                "train_size": len(train_indices),
                "test_size": len(test_indices),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
