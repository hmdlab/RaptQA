#!/usr/bin/env python3
"""Quantify how extreme QUBO candidates are in energy space.

For each dataset, this script:
  1) draws uniformly random RNA sequences
  2) samples observed sequences from the final SELEX round
  3) loads the RBM checkpoint and computes energies E(s)
  4) reports the percentile / z-score of top-QUBO candidates vs random/observed

Outputs (under --output-dir):
  - energy_percentiles_summary.csv  (dataset-level summary per top-N)
  - energy_percentiles_details.csv  (per-sequence metrics for QUBO top-N)
  - energy_distributions_<DATASET>.png (hist overlay: Random vs Final vs QUBO top energies)
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.data import RnaSeqBetaDataset


@dataclass(frozen=True)
class DatasetPaths:
    data_dir: Path
    checkpoint_path: Path
    qubo_csv: Path


DEFAULT_PATHS: dict[str, DatasetPaths] = {
    "RAPT3": DatasetPaths(
        data_dir=Path("selex_data/RAPT3/processed/counts"),
        checkpoint_path=Path("paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth"),
        qubo_csv=Path("paper_results/generated/RAPT3_qubo_solutions_20260109_092803.csv"),
    ),
    "RAPT4": DatasetPaths(
        data_dir=Path("selex_data/RAPT4/processed/counts"),
        checkpoint_path=Path("paper_results/models/RAPT4/multi_beta/checkpoint_epoch_19999.pth"),
        qubo_csv=Path("paper_results/generated/RAPT4_qubo_solutions_20260110_140347.csv"),
    ),
}


def _device_from_arg(value: str) -> torch.device:
    value = value.strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _read_qubo_csv(path: Path) -> pd.DataFrame:
    df_raw = pd.read_csv(path, header=None)
    if df_raw.empty:
        raise ValueError(f"QUBO CSV is empty: {path}")
    df_raw.iloc[0, 0] = str(df_raw.iloc[0, 0]).lstrip("\ufeff")
    df_raw.set_index(0, inplace=True)
    if "objective" not in df_raw.index or "sequence" not in df_raw.index:
        raise KeyError(f"Missing required rows in QUBO CSV: {path}")
    objective = pd.to_numeric(df_raw.loc["objective"], errors="coerce")
    sequences = df_raw.loc["sequence"].astype(str)
    df = pd.DataFrame({"sequence": sequences, "objective": objective})
    df = df.dropna(subset=["sequence", "objective"])
    df["sequence"] = df["sequence"].astype(str)
    df["objective"] = pd.to_numeric(df["objective"], errors="coerce")
    df = df.dropna(subset=["objective"])
    return df.sort_values("objective", ascending=True, kind="mergesort").reset_index(drop=True)


def _encode_sequences(sequences: Sequence[str], alphabet: str) -> np.ndarray:
    alpha = {c: i for i, c in enumerate(alphabet)}
    seq_length = len(sequences[0]) if sequences else 0
    encoded = np.zeros((len(sequences), seq_length * len(alphabet)), dtype=np.float32)
    for idx, seq in enumerate(sequences):
        seq_u = seq.strip().upper().replace("T", "U")
        if len(seq_u) != seq_length:
            raise ValueError("Sequence length mismatch detected.")
        for pos, base in enumerate(seq_u):
            if base not in alpha:
                continue
            encoded[idx, pos * len(alphabet) + alpha[base]] = 1.0
    return encoded


def _infer_num_betas(state_dict: dict[str, torch.Tensor]) -> int:
    if "beta_schedule.fixed_betas" in state_dict:
        return int(state_dict["beta_schedule.fixed_betas"].shape[0])
    if "beta_schedule.diff_params" in state_dict:
        return int(state_dict["beta_schedule.diff_params"].shape[0] + 2)
    return 1


def _load_single_model(
    ckpt_path: Path,
    beta_idx: int,
    *,
    device: torch.device,
) -> torch.nn.Module:
    from selex_rbm.models import (
        MultiTemperatureRBM,
        SingleTemperatureRBM,
        collapse_beta_potts_to_single,
    )

    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = payload.get("model_state_dict", payload)
    state = {k.replace("rbm.", ""): v for k, v in state.items()}
    weight_param = next(v for k, v in state.items() if k.endswith("W"))
    D, Q, hidden_e = weight_param.shape

    if any(k.startswith("beta_schedule") for k in state):
        u_param = next((v for k, v in state.items() if k.endswith("U")), None)
        hidden_g = u_param.shape[2] if u_param is not None else hidden_e
        num_betas = _infer_num_betas(state)
        potts_model = MultiTemperatureRBM(
            D,
            Q,
            hidden_units=hidden_e,
            num_betas=num_betas,
            hidden_units_g=hidden_g,
            l1_square_lambda=0.0,
            beta_reg_lambda=0.0,
            l1_lambda=0.0,
            diversity_lambda=0.0,
            use_non_negative=False,
        ).to(device)
        potts_model.load_state_dict(state, strict=False)
        single_model = collapse_beta_potts_to_single(
            potts_model, beta_idx=beta_idx % num_betas, include_g=True, device=device
        )
        single_model.eval()
        return single_model
    single_model = SingleTemperatureRBM(D, Q, hidden_e).to(device)
    single_model.load_state_dict(state, strict=False)
    single_model.eval()
    return single_model


def _compute_energies(
    model: torch.nn.Module,
    sequences: Sequence[str],
    alphabet: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not sequences:
        return np.array([])
    encoded = _encode_sequences(sequences, alphabet)
    tensor = torch.tensor(encoded, dtype=torch.float32, device=device)
    energies: list[float] = []
    with torch.no_grad():
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            free_energy = getattr(model, "free_energy", None)
            if free_energy is None:
                raise AttributeError("Model does not define free_energy().")
            energies.extend(free_energy(batch).detach().cpu().numpy().tolist())
    return np.asarray(energies, dtype=np.float64)


def _percentile(sorted_reference: np.ndarray, value: float) -> float:
    if sorted_reference.size == 0 or not math.isfinite(value):
        return math.nan
    idx = int(np.searchsorted(sorted_reference, value, side="right"))
    return 100.0 * (idx / float(sorted_reference.size))


def _zscore(mean: float, std: float, value: float) -> float:
    if not (math.isfinite(mean) and math.isfinite(std) and std > 0 and math.isfinite(value)):
        return math.nan
    return (value - mean) / std


def _sample_sequences(population: Sequence[str], k: int, rng: random.Random) -> list[str]:
    if k <= 0 or not population:
        return []
    if len(population) <= k:
        return list(population)
    return rng.sample(list(population), k)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["RAPT3", "RAPT4"],
        help="Datasets to process (default: RAPT3 RAPT4).",
    )
    parser.add_argument(
        "--top-n",
        nargs="+",
        type=int,
        default=[10, 50],
        help="Top-N thresholds for QUBO candidates (default: 10 50).",
    )
    parser.add_argument(
        "--num-random",
        type=int,
        default=50_000,
        help="Number of uniformly random sequences (default: 50000).",
    )
    parser.add_argument(
        "--max-final",
        type=int,
        default=10_000,
        help="Max observed sequences sampled from final round (default: 10000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write CSV/PNG outputs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for energy evaluation: auto|cpu|cuda[:idx].",
    )
    parser.add_argument(
        "--alphabet",
        type=str,
        default="ACGU",
        help="Alphabet used for random sequence generation (default: ACGU).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Batch size for energy evaluation (default: 4096).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed (default: 42).",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    device = _device_from_arg(args.device)
    rng = random.Random(int(args.seed))

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    for dataset_name in args.datasets:
        if dataset_name not in DEFAULT_PATHS:
            raise SystemExit(
                f"Unsupported dataset {dataset_name}. Supported: {sorted(DEFAULT_PATHS)}"
            )
        paths = DEFAULT_PATHS[dataset_name]
        if not paths.data_dir.is_dir():
            raise SystemExit(f"Missing data_dir for {dataset_name}: {paths.data_dir}")
        if not paths.checkpoint_path.is_file():
            raise SystemExit(f"Missing checkpoint for {dataset_name}: {paths.checkpoint_path}")
        if not paths.qubo_csv.is_file():
            raise SystemExit(f"Missing QUBO CSV for {dataset_name}: {paths.qubo_csv}")

        dataset = RnaSeqBetaDataset(str(paths.data_dir))
        rounds = dataset.get_rounds_sorted()
        final_round = max(rounds)
        final_idx = rounds.index(final_round)

        sequences_final: list[str] = []
        final_idx_val = dataset.round_to_idx[final_round]
        for i in range(len(dataset)):
            _, bidx, _, seq_id = dataset.get_full_record(i)
            if bidx == final_idx_val:
                sequences_final.append(dataset.id_to_seq[seq_id])
        sequences_final = list(dict.fromkeys(sequences_final))  # stable unique

        seq_length = dataset.get_mode_length()

        model = _load_single_model(paths.checkpoint_path, beta_idx=final_idx, device=device)

        qubo_df = _read_qubo_csv(paths.qubo_csv)
        max_top = max(int(n) for n in args.top_n if int(n) > 0)
        qubo_top_df = qubo_df.head(max_top).copy()

        random_sequences = [
            "".join(rng.choices(str(args.alphabet), k=seq_length))
            for _ in range(int(args.num_random))
        ]
        final_sample = _sample_sequences(sequences_final, int(args.max_final), rng)

        energies_random = _compute_energies(
            model, random_sequences, str(args.alphabet), device, batch_size=int(args.batch_size)
        )
        energies_final = _compute_energies(
            model, final_sample, str(args.alphabet), device, batch_size=int(args.batch_size)
        )

        random_sorted = np.sort(energies_random[np.isfinite(energies_random)])
        final_sorted = np.sort(energies_final[np.isfinite(energies_final)])
        random_mean = float(np.mean(random_sorted)) if random_sorted.size else math.nan
        random_std = float(np.std(random_sorted, ddof=0)) if random_sorted.size else math.nan

        # Plot distributions
        fig_path = output_dir / f"energy_distributions_{dataset_name}.png"
        plt.figure(figsize=(7.5, 4.5))
        if random_sorted.size:
            plt.hist(random_sorted, bins=60, alpha=0.45, label="Random", density=True)
        if final_sorted.size:
            plt.hist(
                final_sorted,
                bins=60,
                alpha=0.45,
                label=f"Final round (R{final_round})",
                density=True,
            )
        plt.xlabel("Energy (E(s))")
        plt.ylabel("Density")
        plt.title(f"{dataset_name}: Energy distributions")

        for top_n in sorted(set(int(n) for n in args.top_n if int(n) > 0)):
            top_df = qubo_top_df.head(top_n)
            top_sequences = top_df["sequence"].astype(str).tolist()
            energies_top = _compute_energies(
                model, top_sequences, str(args.alphabet), device, batch_size=int(args.batch_size)
            )

            for rank, (seq, obj, e_val) in enumerate(
                zip(top_sequences, top_df["objective"].tolist(), energies_top.tolist()), start=1
            ):
                detail_rows.append(
                    {
                        "dataset": dataset_name,
                        "final_round": final_round,
                        "top_n": top_n,
                        "rank": rank,
                        "sequence": seq,
                        "objective": float(obj),
                        "energy": float(e_val),
                        "percentile_vs_random": _percentile(random_sorted, float(e_val)),
                        "percentile_vs_final": _percentile(final_sorted, float(e_val)),
                        "delta_vs_random_mean": float(e_val) - random_mean,
                        "z_vs_random": _zscore(random_mean, random_std, float(e_val)),
                    }
                )

            finite_top = energies_top[np.isfinite(energies_top)]
            if finite_top.size:
                percentiles = [_percentile(random_sorted, float(v)) for v in finite_top.tolist()]
                percentiles = [p for p in percentiles if math.isfinite(p)]
                p_min = float(min(percentiles)) if percentiles else math.nan
                p_med = float(np.median(percentiles)) if percentiles else math.nan
                p_max = float(max(percentiles)) if percentiles else math.nan
            else:
                p_min = p_med = p_max = math.nan

            summary_rows.append(
                {
                    "dataset": dataset_name,
                    "final_round": final_round,
                    "top_n": top_n,
                    "num_random": int(args.num_random),
                    "num_final_sample": len(final_sample),
                    "random_energy_mean": random_mean,
                    "random_energy_std": random_std,
                    "qubo_percentile_vs_random_min": p_min,
                    "qubo_percentile_vs_random_median": p_med,
                    "qubo_percentile_vs_random_max": p_max,
                }
            )

            if finite_top.size:
                for e_val in finite_top.tolist():
                    plt.axvline(float(e_val), color="black", linewidth=0.6, alpha=0.35)

        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        plt.close()

        print(f"Wrote: {fig_path}")

    summary_df = pd.DataFrame(summary_rows)
    details_df = pd.DataFrame(detail_rows)

    summary_path = output_dir / "energy_percentiles_summary.csv"
    details_path = output_dir / "energy_percentiles_details.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    details_df.to_csv(details_path, index=False, encoding="utf-8")

    print(f"Wrote: {summary_path}")
    print(f"Wrote: {details_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
