#!/usr/bin/env python3
"""Compare naive frequency baseline candidates to QUBO candidates.

This script is intended to produce small, paper-ready tables that highlight the
value-add of QUBO-generated candidates versus simply taking the most frequent
reads from the final SELEX round.

Metrics (per dataset, per top-N, per method):
  - out_of_all_rounds_rate: fraction of sequences not observed in any round
  - diversity_mean_levenshtein: mean pairwise Levenshtein distance
  - energy_*: summary stats computed under the RBM free-energy at the final round

Defaults assume the repository layout used by this project:
  - data:       selex_data/<DATASET>/processed/counts
  - checkpoint: paper_results/models/<DATASET>/multi_beta/checkpoint_epoch_19999.pth
  - QUBO CSV:   paper_results/generated/<DATASET>_qubo_solutions_*.csv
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
from rapidfuzz.distance import Levenshtein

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


def _mean_pairwise_levenshtein(sequences: Sequence[str]) -> float:
    if len(sequences) < 2:
        return 0.0
    distances: list[int] = []
    for i in range(len(sequences)):
        s_i = sequences[i]
        for j in range(i + 1, len(sequences)):
            distances.append(int(Levenshtein.distance(s_i, sequences[j])))
    return float(np.mean(distances)) if distances else 0.0


def _energy_summary(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"mean": math.nan, "median": math.nan, "min": math.nan, "max": math.nan}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _top_freq_sequences(
    dataset: RnaSeqBetaDataset,
    final_round: int,
    *,
    top_n: int,
) -> pd.DataFrame:
    rounds = dataset.get_rounds_sorted()
    round_to_idx = {r: i for i, r in enumerate(rounds)}
    if final_round not in round_to_idx:
        raise ValueError(f"Final round {final_round} not present in dataset rounds {rounds}")
    final_idx = round_to_idx[final_round]

    records: list[tuple[str, float]] = []
    for i in range(len(dataset)):
        _, bidx, read_count, seq_id = dataset.get_full_record(i)
        if bidx != final_idx:
            continue
        records.append((dataset.id_to_seq[seq_id], float(read_count)))
    if not records:
        raise ValueError(f"No records found for final round {final_round} in {dataset.data_dir}")

    df = pd.DataFrame(records, columns=["sequence", "read_count"])
    df = df.groupby("sequence", as_index=False)["read_count"].sum()
    df = df.sort_values("read_count", ascending=False, kind="mergesort").head(top_n)
    df = df.reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=int)
    return df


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
        help="Top-N thresholds to compare (default: 10 50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write CSV outputs.",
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
        help="Alphabet used for one-hot encoding (default: ACGU).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Batch size for energy evaluation (default: 2048).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="RNG seed used when sampling (default: 1234).",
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

        observed_any = set(dataset.seq_to_id.keys())
        observed_final = set()
        final_idx_val = dataset.round_to_idx[final_round]
        for i in range(len(dataset)):
            _, bidx, _, seq_id = dataset.get_full_record(i)
            if bidx == final_idx_val:
                observed_final.add(dataset.id_to_seq[seq_id])

        model = _load_single_model(paths.checkpoint_path, beta_idx=final_idx, device=device)

        qubo_df = _read_qubo_csv(paths.qubo_csv)

        for top_n in sorted(set(int(n) for n in args.top_n if int(n) > 0)):
            freq_df = _top_freq_sequences(dataset, final_round, top_n=top_n)
            qubo_top = qubo_df.head(top_n).copy()
            qubo_top["rank"] = np.arange(1, len(qubo_top) + 1, dtype=int)

            candidates = {
                "freq_final_round": {
                    "df": freq_df,
                    "sequences": freq_df["sequence"].astype(str).tolist(),
                },
                "qubo": {
                    "df": qubo_top,
                    "sequences": qubo_top["sequence"].astype(str).tolist(),
                },
            }

            for method, payload in candidates.items():
                sequences = payload["sequences"]
                novelty_any = [seq not in observed_any for seq in sequences]
                novelty_rate = float(np.mean(novelty_any)) if sequences else 0.0

                diversity = _mean_pairwise_levenshtein(sequences)
                energies = _compute_energies(
                    model,
                    sequences,
                    args.alphabet,
                    device,
                    batch_size=int(args.batch_size),
                )
                energy_stats = _energy_summary(energies)

                summary_rows.append(
                    {
                        "dataset": dataset_name,
                        "final_round": final_round,
                        "top_n": top_n,
                        "method": method,
                        "n_sequences": len(sequences),
                        "out_of_all_rounds_rate": novelty_rate,
                        "diversity_mean_levenshtein": diversity,
                        "energy_mean": energy_stats["mean"],
                        "energy_median": energy_stats["median"],
                        "energy_min": energy_stats["min"],
                        "energy_max": energy_stats["max"],
                    }
                )

                df_src = payload["df"].copy()
                df_src["dataset"] = dataset_name
                df_src["final_round"] = final_round
                df_src["method"] = method
                df_src["observed_any_round"] = [seq in observed_any for seq in sequences]
                df_src["observed_final_round"] = [seq in observed_final for seq in sequences]
                df_src["energy"] = energies
                detail_rows.extend(df_src.to_dict(orient="records"))

        # keep RNG consumption deterministic even if we add sampling later
        rng.random()

    summary_df = pd.DataFrame(summary_rows)
    details_df = pd.DataFrame(detail_rows)

    summary_path = output_dir / "freq_baseline_vs_qubo_summary.csv"
    details_path = output_dir / "freq_baseline_vs_qubo_details.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    details_df.to_csv(details_path, index=False, encoding="utf-8")

    print(f"Wrote: {summary_path}")
    print(f"Wrote: {details_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
