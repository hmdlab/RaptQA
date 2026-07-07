#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import DataLoader, Subset

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec  # noqa: E402
from selex_rbm.data import RnaSeqBetaDataset, load_or_prepare_split  # noqa: E402


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    data_dir: str
    split_file: str
    split_seed: int
    test_fraction: float
    device: str
    seed: int
    epochs: int
    batch_size: int
    lr: float
    use_weights: bool
    include_g_fields: bool
    include_g_couplings: bool
    l2_j_e: float
    l2_h_e: float
    l2_h_g: float
    l2_j_g: float
    l2_beta_diff: float
    max_train: int
    max_test: int
    num_workers: int


def _parse_float_list(values: str) -> list[float]:
    parts = [p.strip() for p in values.split(",") if p.strip()]
    return [float(p) for p in parts]


def _parse_int_list(values: str) -> list[int]:
    parts = [p.strip() for p in values.split(",") if p.strip()]
    return [int(p) for p in parts]


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    wsum = weights.sum()
    if wsum <= 0:
        return values.mean()
    return (values * weights).sum() / wsum


def _deterministic_subsample(indices: Sequence[int], max_items: int, *, seed: int) -> list[int]:
    if max_items <= 0 or len(indices) <= max_items:
        return list(indices)
    rng = random.Random(seed)
    indices_list = list(indices)
    rng.shuffle(indices_list)
    return indices_list[:max_items]


def _make_loader(
    dataset: RnaSeqBetaDataset,
    indices: Sequence[int],
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    subset = Subset(dataset, list(indices))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=False,
    )


@torch.no_grad()
def _eval_split(
    model: MultiBetaPottsDCA,
    loader: DataLoader,
    *,
    device: torch.device,
    use_weights: bool,
) -> dict[str, object]:
    D = model.D
    K = model.num_betas
    betas = model.betas(device=device).detach().cpu().tolist()

    sum_unweighted = torch.zeros(K, dtype=torch.float64)
    sum_weighted = torch.zeros(K, dtype=torch.float64)
    cnt = torch.zeros(K, dtype=torch.int64)
    wsum = torch.zeros(K, dtype=torch.float64)

    for onehot, bidx, rc, _ in loader:
        onehot = onehot.to(device)
        bidx = bidx.to(device)
        rc = rc.to(device)
        nll = model.pseudo_neg_loglik(onehot, bidx, reduction="none") / float(D)
        weights = rc if use_weights else torch.ones_like(rc)

        for k in range(K):
            mask = bidx == k
            if not torch.any(mask):
                continue
            vals_k = nll[mask].to(dtype=torch.float64)
            w_k = weights[mask].to(dtype=torch.float64)
            sum_unweighted[k] += vals_k.sum()
            sum_weighted[k] += (vals_k * w_k).sum()
            cnt[k] += mask.sum().item()
            wsum[k] += w_k.sum().item()

    per_beta_rows: list[dict[str, object]] = []
    overall_unw_num = 0.0
    overall_unw_den = 0
    overall_w_num = 0.0
    overall_w_den = 0.0
    for k in range(K):
        n_k = int(cnt[k].item())
        w_k = float(wsum[k].item())
        mean_unw = float("nan") if n_k == 0 else float(sum_unweighted[k].item() / n_k)
        mean_w = float("nan") if w_k <= 0 else float(sum_weighted[k].item() / w_k)
        per_beta_rows.append(
            {
                "beta_idx": k,
                "beta_value": betas[k] if k < len(betas) else float("nan"),
                "n_samples": n_k,
                "weight_sum": w_k,
                "pseudo_nll_per_site_unweighted": mean_unw,
                "pseudo_nll_per_site_weighted": mean_w,
            }
        )
        if n_k > 0 and math.isfinite(mean_unw):
            overall_unw_num += sum_unweighted[k].item()
            overall_unw_den += n_k
        if w_k > 0 and math.isfinite(mean_w):
            overall_w_num += sum_weighted[k].item()
            overall_w_den += w_k

    overall_unweighted = (
        float("nan") if overall_unw_den == 0 else float(overall_unw_num / overall_unw_den)
    )
    overall_weighted = float("nan") if overall_w_den <= 0 else float(overall_w_num / overall_w_den)

    return {
        "overall": {
            "pseudo_nll_per_site_unweighted": overall_unweighted,
            "pseudo_nll_per_site_weighted": overall_weighted,
        },
        "per_beta": per_beta_rows,
    }


def _train_one(
    cfg: RunConfig,
    dataset: RnaSeqBetaDataset,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    *,
    out_dir: Path,
) -> dict[str, object]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device(cfg.device)
    model = MultiBetaPottsDCA(
        PottsDCASpec(
            D=dataset.D,
            Q=dataset.Q,
            num_betas=dataset.num_betas,
            include_g_fields=cfg.include_g_fields,
            include_g_couplings=cfg.include_g_couplings,
        )
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)

    train_loader = _make_loader(
        dataset,
        train_indices,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    test_loader = _make_loader(
        dataset,
        test_indices,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    curve_rows: list[dict[str, object]] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for onehot, bidx, rc, _ in train_loader:
            onehot = onehot.to(device)
            bidx = bidx.to(device)
            rc = rc.to(device)
            nll_per_seq = model.pseudo_neg_loglik(onehot, bidx, reduction="none")
            nll_per_site = nll_per_seq / float(model.D)
            weights = rc if cfg.use_weights else torch.ones_like(rc)
            loss_data = _weighted_mean(nll_per_site, weights)

            loss_reg = torch.tensor(0.0, device=device)
            if cfg.l2_j_e > 0:
                loss_reg = loss_reg + cfg.l2_j_e * (model._masked_couplings(model.J_E).pow(2).sum())
            if cfg.l2_h_e > 0:
                loss_reg = loss_reg + cfg.l2_h_e * model.h_E.pow(2).sum()
            if cfg.l2_h_g > 0 and model.h_G is not None:
                loss_reg = loss_reg + cfg.l2_h_g * model.h_G.pow(2).sum()
            if cfg.l2_j_g > 0 and model.J_G is not None:
                loss_reg = loss_reg + cfg.l2_j_g * (model._masked_couplings(model.J_G).pow(2).sum())
            if (
                cfg.l2_beta_diff > 0
                and getattr(model.beta_schedule, "diff_params", None) is not None
            ):
                loss_reg = (
                    loss_reg + cfg.l2_beta_diff * model.beta_schedule.diff_params.pow(2).sum()
                )

            loss = loss_data + loss_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss_data.detach().cpu().item()))

        curve_rows.append(
            {
                "epoch": epoch,
                "train_pseudo_nll_per_site": float(sum(losses) / max(1, len(losses))),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(asdict(cfg), fp, indent=2)

    with (out_dir / "train_curve.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["epoch", "train_pseudo_nll_per_site"])
        writer.writeheader()
        writer.writerows(curve_rows)

    torch.save(model.state_dict(), out_dir / "model.pt")
    with (out_dir / "betas.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["beta_idx", "beta_value"])
        writer.writeheader()
        betas = model.betas(device=device).detach().cpu().tolist()
        for idx, val in enumerate(betas):
            writer.writerow({"beta_idx": idx, "beta_value": float(val)})

    model.eval()
    train_metrics = _eval_split(model, train_loader, device=device, use_weights=cfg.use_weights)
    test_metrics = _eval_split(model, test_loader, device=device, use_weights=cfg.use_weights)

    metrics = {
        "train": train_metrics,
        "test": test_metrics,
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    for split_name, payload in [("train", train_metrics), ("test", test_metrics)]:
        rows = payload["per_beta"]
        with (out_dir / f"metrics_by_beta_{split_name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as fp:
            writer = csv.DictWriter(
                fp,
                fieldnames=[
                    "beta_idx",
                    "beta_value",
                    "n_samples",
                    "weight_sum",
                    "pseudo_nll_per_site_unweighted",
                    "pseudo_nll_per_site_weighted",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)  # type: ignore[arg-type]

    return {
        "seed": cfg.seed,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "batch_size": cfg.batch_size,
        "use_weights": cfg.use_weights,
        "include_g_fields": cfg.include_g_fields,
        "include_g_couplings": cfg.include_g_couplings,
        "l2_j_e": cfg.l2_j_e,
        "l2_h_e": cfg.l2_h_e,
        "l2_h_g": cfg.l2_h_g,
        "l2_j_g": cfg.l2_j_g,
        "l2_beta_diff": cfg.l2_beta_diff,
        "train_pseudo_nll_per_site_unweighted": train_metrics["overall"][
            "pseudo_nll_per_site_unweighted"
        ],
        "train_pseudo_nll_per_site_weighted": train_metrics["overall"][
            "pseudo_nll_per_site_weighted"
        ],
        "test_pseudo_nll_per_site_unweighted": test_metrics["overall"][
            "pseudo_nll_per_site_unweighted"
        ],
        "test_pseudo_nll_per_site_weighted": test_metrics["overall"][
            "pseudo_nll_per_site_weighted"
        ],
        "out_dir": str(out_dir),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train/eval a multi-β Potts (DCA-like) baseline.")
    p.add_argument("--dataset", required=True, choices=("RAPT3", "RAPT4"))
    p.add_argument("--data-dir", default="", help="Default: selex_data/<DATASET>/processed/counts")
    p.add_argument(
        "--split-file", default="", help="Default: selex_data/<DATASET>/metadata/split_info.json"
    )
    p.add_argument("--split-seed", type=int, default=1234)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--device", default="cpu")

    p.add_argument("--seeds", default="27182818", help="Comma-separated seeds.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--use-weights", action="store_true")

    p.add_argument("--include-g-fields", action="store_true")
    p.add_argument("--include-g-couplings", action="store_true")

    p.add_argument("--l2-j-e", default="1e-4", help="Comma-separated values.")
    p.add_argument("--l2-h-e", type=float, default=0.0)
    p.add_argument("--l2-h-g", type=float, default=1e-4)
    p.add_argument("--l2-j-g", type=float, default=0.0)
    p.add_argument("--l2-beta-diff", type=float, default=1e-6)

    p.add_argument("--max-train", type=int, default=0, help="Cap number of train indices (0=all).")
    p.add_argument("--max-test", type=int, default=0, help="Cap number of test indices (0=all).")

    p.add_argument("--output-dir", required=True, help="Root directory for outputs.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    dataset_name = args.dataset
    data_dir = args.data_dir or f"selex_data/{dataset_name}/processed/counts"
    split_file = args.split_file or f"selex_data/{dataset_name}/metadata/split_info.json"

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading dataset from {data_dir}")
    dataset = RnaSeqBetaDataset(data_dir)
    print(
        f"[INFO] dataset={dataset_name} len={len(dataset)} num_seqs={dataset.num_seqs} D={dataset.D} betas={dataset.num_betas}"
    )

    split = load_or_prepare_split(
        dataset,
        split_file,
        test_fraction=float(args.test_fraction),
        random_seed=int(args.split_seed),
    )
    train_indices = split.train_indices
    test_indices = split.test_indices

    if args.max_train:
        train_indices = _deterministic_subsample(
            train_indices, int(args.max_train), seed=int(args.split_seed)
        )
    if args.max_test:
        test_indices = _deterministic_subsample(
            test_indices, int(args.max_test), seed=int(args.split_seed) + 1
        )

    seeds = _parse_int_list(args.seeds)
    l2_j_e_list = _parse_float_list(args.l2_j_e)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    aggregate_rows: list[dict[str, object]] = []

    for seed in seeds:
        for l2_j_e in l2_j_e_list:
            run_name = f"{dataset_name}_potts_mb_seed{seed}_l2je{l2_j_e:g}_{ts}"
            out_dir = out_root / run_name
            cfg = RunConfig(
                dataset=dataset_name,
                data_dir=str(Path(data_dir).resolve()),
                split_file=str(Path(split_file).resolve()),
                split_seed=int(args.split_seed),
                test_fraction=float(args.test_fraction),
                device=str(args.device),
                seed=int(seed),
                epochs=int(args.epochs),
                batch_size=int(args.batch_size),
                lr=float(args.lr),
                use_weights=bool(args.use_weights),
                include_g_fields=bool(args.include_g_fields),
                include_g_couplings=bool(args.include_g_couplings),
                l2_j_e=float(l2_j_e),
                l2_h_e=float(args.l2_h_e),
                l2_h_g=float(args.l2_h_g),
                l2_j_g=float(args.l2_j_g),
                l2_beta_diff=float(args.l2_beta_diff),
                max_train=int(args.max_train),
                max_test=int(args.max_test),
                num_workers=int(args.num_workers),
            )
            print(f"[INFO] Training {run_name} -> {out_dir}")
            row = _train_one(cfg, dataset, train_indices, test_indices, out_dir=out_dir)
            aggregate_rows.append(row)

    agg_path = out_root / "aggregate.csv"
    with agg_path.open("w", encoding="utf-8", newline="") as fp:
        fieldnames = [
            "seed",
            "epochs",
            "lr",
            "batch_size",
            "use_weights",
            "include_g_fields",
            "include_g_couplings",
            "l2_j_e",
            "l2_h_e",
            "l2_h_g",
            "l2_j_g",
            "l2_beta_diff",
            "train_pseudo_nll_per_site_unweighted",
            "train_pseudo_nll_per_site_weighted",
            "test_pseudo_nll_per_site_unweighted",
            "test_pseudo_nll_per_site_weighted",
            "out_dir",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate_rows)

    print(f"[DONE] Wrote aggregate -> {agg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
