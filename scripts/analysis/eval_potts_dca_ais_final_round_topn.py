#!/usr/bin/env python3
"""Evaluate a trained multi-β Potts (DCA-like) baseline via AIS on final-round Top-N.

This script expects a Potts run directory produced by:
  scripts/analysis/train_eval_potts_dca_multibeta.py

Specifically, the directory must contain:
  - model.pt        (torch state_dict)
  - config.json     (RunConfig snapshot)

The evaluation protocol matches the RBM evaluation convention used in the paper:
  1) pick the requested split (train/test)
  2) restrict to the final SELEX round (beta_idx == num_betas - 1)
  3) select Top-N sequences by final-round read count
  4) estimate log Z(beta_final) by AIS and report NLL/nt for the Top-N sequences
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.baselines.potts_dca import MultiBetaPottsDCA, PottsDCASpec  # noqa: E402
from selex_rbm.baselines.potts_dca_ais import (  # noqa: E402
    _potts_energy,
    _symmetrize_and_mask,
    estimate_log_Z_potts_dca,
)
from selex_rbm.data import RnaSeqBetaDataset  # noqa: E402
from selex_rbm.eval.services.dataset import (  # noqa: E402
    dataset_top_n_sequences,
    load_split_artifacts,
)


@dataclass(frozen=True)
class EvalPaths:
    potts_run_dir: Path
    model_path: Path
    config_path: Path


def _device_from_arg(value: str) -> torch.device:
    value = value.strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_potts_run_dir(path: Path) -> tuple[EvalPaths, dict[str, object]]:
    potts_run_dir = path
    if not potts_run_dir.is_dir():
        raise FileNotFoundError(potts_run_dir)

    model_path = potts_run_dir / "model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    config_path = potts_run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        raise TypeError(f"Invalid config.json payload in {config_path}")

    return (
        EvalPaths(potts_run_dir=potts_run_dir, model_path=model_path, config_path=config_path),
        cfg,
    )


def _load_model(
    dataset: RnaSeqBetaDataset,
    cfg: dict[str, object],
    *,
    model_path: Path,
    device: torch.device,
) -> MultiBetaPottsDCA:
    include_g_fields = bool(cfg.get("include_g_fields", True))
    include_g_couplings = bool(cfg.get("include_g_couplings", False))
    spec = PottsDCASpec(
        D=int(dataset.D),
        Q=int(dataset.Q),
        num_betas=int(dataset.num_betas),
        include_g_fields=include_g_fields,
        include_g_couplings=include_g_couplings,
    )
    model = MultiBetaPottsDCA(spec).to(device)
    state = torch.load(model_path, map_location=device)
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected model.pt payload type: {type(state)}")
    model.load_state_dict(state)
    model.eval()
    return model


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    weights = np.asarray(weights, dtype=np.float64)
    if weights.size != values.size:
        raise ValueError("weights length mismatch")
    wsum = float(weights.sum())
    if not np.isfinite(wsum) or wsum <= 0:
        return float(np.mean(values))
    return float(np.sum(values * weights) / wsum)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=("RAPT3", "RAPT4"))
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Default: selex_data/<DATASET>/processed/counts",
    )
    p.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Default: selex_data/<DATASET>/metadata/split_info.json",
    )
    p.add_argument(
        "--potts-run-dir",
        type=Path,
        required=True,
        help="Directory containing model.pt + config.json (Potts DCA baseline run).",
    )
    p.add_argument(
        "--split",
        choices=("test", "train"),
        default="test",
        help="Which split to evaluate (default: test).",
    )
    p.add_argument(
        "--top-n",
        type=int,
        default=200,
        help="Top-N sequences by final-round read count (default: 200).",
    )
    p.add_argument(
        "--beta-idx",
        type=int,
        default=-1,
        help="SELEX beta index to evaluate (default: -1 → final round).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for evaluation: auto|cpu|cuda[:idx].",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=4321,
        help="Random seed for AIS (default: 4321).",
    )
    p.add_argument("--ais-chains", type=int, default=128)
    p.add_argument("--ais-intermediates", type=int, default=1000)
    p.add_argument("--ais-gibbs-steps", type=int, default=2)
    p.add_argument("--ais-alpha", type=float, default=4.0)
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write evaluation outputs.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output directory contents if present.",
    )
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    device = _device_from_arg(args.device)
    _set_all_seeds(int(args.seed))

    data_dir = args.data_dir or Path(f"selex_data/{args.dataset}/processed/counts")
    split_file = args.split_file or Path(f"selex_data/{args.dataset}/metadata/split_info.json")

    dataset = RnaSeqBetaDataset(str(data_dir))
    split_artifacts = load_split_artifacts(dataset, split_file)
    split_indices = (
        split_artifacts.test_indices if args.split == "test" else split_artifacts.train_indices
    )

    final_beta_idx = int(dataset.num_betas) - 1
    beta_idx = final_beta_idx if int(args.beta_idx) < 0 else int(args.beta_idx)
    if not 0 <= beta_idx < int(dataset.num_betas):
        raise ValueError(f"beta_idx={beta_idx} out of range for num_betas={dataset.num_betas}")

    final_round_indices = [
        idx for idx in split_indices if dataset.get_full_record(int(idx))[1] == final_beta_idx
    ]
    if not final_round_indices:
        raise RuntimeError("No indices found for final round in the requested split.")

    top_n = int(args.top_n)
    if top_n <= 0:
        raise ValueError("--top-n must be positive")

    top_tuples = dataset_top_n_sequences(dataset, final_round_indices, top_n)
    if not top_tuples:
        raise RuntimeError(f"No Top-{top_n} sequences available.")

    # Load Potts model
    paths, potts_cfg = _load_potts_run_dir(args.potts_run_dir)
    model = _load_model(dataset, potts_cfg, model_path=paths.model_path, device=device)

    # Prepare top-N tensors
    top_indices = [int(t[0]) for t in top_tuples]
    sequences = [str(t[1]) for t in top_tuples]
    read_counts = np.asarray([float(t[2]) for t in top_tuples], dtype=np.float64)
    onehots = [dataset.get_full_record(idx)[0] for idx in top_indices]
    vis = torch.stack(onehots, dim=0).to(device=device, dtype=torch.float32)

    # Output directory
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"Output dir is not empty: {output_dir} (use --overwrite to overwrite)"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # AIS logZ at beta_idx
    log_Z, sem_log_Z = estimate_log_Z_potts_dca(
        model,
        beta_idx,
        num_chains=int(args.ais_chains),
        num_intermediate_steps=int(args.ais_intermediates),
        num_gibbs_sweeps=int(args.ais_gibbs_steps),
        schedule_exponent=float(args.ais_alpha),
        device=device,
        log_fn=None,
    )

    # Energy + NLL + pseudo NLL (per seq)
    with torch.no_grad():
        J_E_sym, J_G_sym = _symmetrize_and_mask(model)
        h_E = model.h_E.detach()
        h_G = model.h_G.detach() if model.h_G is not None else None
        betas_all = model.betas(device=device)
        beta_selex = float(betas_all[beta_idx].item())
        energy = _potts_energy(vis, h_E, J_E_sym, h_G, J_G_sym, beta_selex)
        nll = energy.to(torch.float64) + log_Z.to(torch.float64)

        beta_idx_tensor = torch.full((vis.size(0),), beta_idx, device=device, dtype=torch.long)
        pseudo_nll = model.pseudo_neg_loglik(vis, beta_idx_tensor, reduction="none").to(
            torch.float64
        )

    D = float(dataset.D)
    nll_per_site = (nll.cpu().numpy() / D).astype(np.float64)
    pseudo_per_site = (pseudo_nll.cpu().numpy() / D).astype(np.float64)

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "potts_run_dir": str(paths.potts_run_dir),
        "potts_training_seed": int(potts_cfg.get("seed", -1)),
        "l2_j_e": float(potts_cfg.get("l2_j_e", float("nan"))),
        "include_g_fields": bool(potts_cfg.get("include_g_fields", True)),
        "include_g_couplings": bool(potts_cfg.get("include_g_couplings", False)),
        "top_n": int(len(sequences)),
        "D": int(dataset.D),
        "Q": int(dataset.Q),
        "num_betas": int(dataset.num_betas),
        "beta_idx_eval": int(beta_idx),
        "ais_seed": int(args.seed),
        "ais_chains": int(args.ais_chains),
        "ais_intermediates": int(args.ais_intermediates),
        "ais_gibbs_steps": int(args.ais_gibbs_steps),
        "ais_alpha": float(args.ais_alpha),
        "log_Z_per_site": float(log_Z.cpu().item() / D),
        "sem_log_Z_per_site": float(sem_log_Z.cpu().item() / D),
        "nll_per_site_mean_unweighted": float(np.mean(nll_per_site)),
        "nll_per_site_mean_weighted": _weighted_mean(nll_per_site, read_counts),
        "pseudo_nll_per_site_mean_unweighted": float(np.mean(pseudo_per_site)),
        "pseudo_nll_per_site_mean_weighted": _weighted_mean(pseudo_per_site, read_counts),
    }

    per_seq = pd.DataFrame(
        {
            "sequence": sequences,
            "readcount": read_counts,
            "nll_per_site": nll_per_site,
            "pseudo_nll_per_site": pseudo_per_site,
        }
    )
    per_seq_path = output_dir / "potts_dca_ais_per_sequence.csv"
    per_seq.to_csv(per_seq_path, index=False, encoding="utf-8")

    summary_path = output_dir / "potts_dca_ais_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False, encoding="utf-8")

    cfg_out = output_dir / "potts_dca_run_config.json"
    with cfg_out.open("w", encoding="utf-8") as fh:
        json.dump(potts_cfg, fh, indent=2, sort_keys=True)

    print(f"Wrote: {per_seq_path}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {cfg_out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
