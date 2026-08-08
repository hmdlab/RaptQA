"""Modern QUBO metrics analytics pipeline."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, cast

import matplotlib

matplotlib.use("Agg", force=True)
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import PolyCollection
from matplotlib.colors import Colormap
from rapidfuzz.distance import Levenshtein
from rapidfuzz import process as rf_process

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    collapse_beta_potts_to_single,
)
from selex_rbm.serialization import load_tensor_payload

LOGGER = logging.getLogger(__name__)

__all__ = [
    "QuboMetricsConfig",
    "QuboMetricsOutput",
    "load_qubo_metrics_config",
    "run_from_config",
    "run_qubo_metrics_analysis",
]


@dataclass
class QuboMetricsConfig:
    csv_file_path: Path
    checkpoint_path: Path
    data_dir: Path
    seq_length: int
    initial_round: int
    final_round: int
    n_hid_e: Optional[int] = None
    alphabet: str = "ACGU"
    num_random_seqs: int = 1_000
    batch_size: int = 1_024
    output_dir: Optional[Path] = None
    copy_csv_to_output: bool = True
    seed: int = 42
    max_dataset_sequences: int = 2_000


@dataclass
class QuboMetricsOutput:
    output_dir: Path
    metrics_csv: Path
    summary_json: Path
    top_sequences_csv: Path
    top_sequences_tex: Path
    figure_paths: Dict[str, Path]
    metrics: pd.DataFrame


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------


def load_qubo_metrics_config(path: str | Path) -> QuboMetricsConfig:
    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    def _path(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required key: {key}")
        return Path(payload[key])

    return QuboMetricsConfig(
        csv_file_path=_path("csv_file_path"),
        checkpoint_path=_path("checkpoint_path"),
        data_dir=_path("data_dir"),
        seq_length=int(payload.get("seq_length", 0)),
        initial_round=int(payload.get("initial_round", 0)),
        final_round=int(payload.get("final_round", 0)),
        n_hid_e=(int(payload["n_hid_e"]) if "n_hid_e" in payload else None),
        alphabet=str(payload.get("alphabet", "ACGU")),
        num_random_seqs=int(payload.get("num_random_seqs", 1_000)),
        batch_size=int(payload.get("batch_size", 1_024)),
        output_dir=(Path(payload["output_dir"]) if "output_dir" in payload else None),
        copy_csv_to_output=bool(payload.get("copy_csv_to_output", True)),
        seed=int(payload.get("seed", 42)),
        max_dataset_sequences=int(payload.get("max_dataset_sequences", 2_000)),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_output_dir(cfg: QuboMetricsConfig) -> Path:
    if cfg.output_dir is not None:
        base = Path(cfg.output_dir)
    else:
        base = Path(cfg.csv_file_path).parent
    base.mkdir(parents=True, exist_ok=True)
    return base


def _read_qubo_csv(csv_path: Path) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path, header=None)
    if df_raw.empty:
        raise ValueError(f"QUBO CSV is empty: {csv_path}")
    df_raw.iloc[0, 0] = str(df_raw.iloc[0, 0]).lstrip("\ufeff")
    df_raw.set_index(0, inplace=True)
    required_rows = ["objective", "sequence"]
    for row in required_rows:
        if row not in df_raw.index:
            raise KeyError(f"Row '{row}' missing from QUBO CSV {csv_path}")
    objective = pd.to_numeric(df_raw.loc["objective"], errors="coerce")
    sequences = df_raw.loc["sequence"].astype(str)
    df = pd.DataFrame({"sequence": sequences, "objective": objective})
    df = df.dropna(subset=["sequence", "objective"])
    return df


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


def _load_single_model(
    ckpt_path: Path,
    beta_idx: int,
    *,
    device: torch.device,
) -> SingleTemperatureRBM:
    payload = load_tensor_payload(ckpt_path, map_location=device)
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


def _infer_num_betas(state_dict: Dict[str, torch.Tensor]) -> int:
    if "beta_schedule.fixed_betas" in state_dict:
        return int(state_dict["beta_schedule.fixed_betas"].shape[0])
    if "beta_schedule.diff_params" in state_dict:
        return int(state_dict["beta_schedule.diff_params"].shape[0] + 2)
    return 1


def _compute_energies(
    model: SingleTemperatureRBM,
    sequences: Sequence[str],
    alphabet: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if not sequences:
        return np.array([])
    encoded = _encode_sequences(sequences, alphabet)
    tensor = torch.tensor(encoded, dtype=torch.float32, device=device)
    energies: List[float] = []
    with torch.no_grad():
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            energies.extend(model.free_energy(batch).cpu().numpy().tolist())
    return np.asarray(energies, dtype=np.float64)


def _sample_sequences(
    sequences: Sequence[str],
    max_count: int,
    rng: random.Random,
) -> List[str]:
    unique = list(dict.fromkeys(seq.strip().upper().replace("T", "U") for seq in sequences))
    if max_count is not None and len(unique) > max_count:
        return rng.sample(unique, max_count)
    return unique


def _novelty_scores(
    generated: Sequence[str],
    reference: Sequence[str],
) -> List[int]:
    """Compute novelty as min Levenshtein distance to any reference sequence.

    Semantics are unchanged from the original Python loop implementation, but
    the computation uses RapidFuzz's ``process.cdist`` in small row chunks to
    reduce Python overhead and memory usage for large inputs. The chunk size can
    be tuned via the environment variable ``SELEX_RBM_QUBO_CDIST_CHUNK``
    (default 2048).
    """
    if not generated:
        return []

    reference_set = list(dict.fromkeys(reference))
    if not reference_set:
        return [0] * len(generated)

    # Normalise generated sequences to RNA alphabet, as before.
    queries = [seq.strip().upper().replace("T", "U") for seq in generated]

    # Determine chunk size (number of query rows per cdist call).
    import os

    try:
        chunk_size = int(os.getenv("SELEX_RBM_QUBO_CDIST_CHUNK", "2048"))
        if chunk_size <= 0:
            chunk_size = 2048
    except Exception:
        chunk_size = 2048

    scores: List[int] = []
    for start in range(0, len(queries), chunk_size):
        end = min(start + chunk_size, len(queries))
        block = rf_process.cdist(
            queries[start:end], reference_set, scorer=Levenshtein.distance, workers=1
        )
        # Take the min distance in each row.
        block_min = block.min(axis=1) if block.size else []
        scores.extend(int(x) for x in block_min)

    return scores


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def _plot_energy_histogram(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    categories = df["category"].unique()
    cmap = cast(Colormap, matplotlib.colormaps.get("tab10"))
    colors = cmap(np.linspace(0, 1, len(categories)))
    for color, cat in zip(colors, categories):
        subset = df[df["category"] == cat]
        plt.hist(
            subset["energy"],
            bins=40,
            alpha=0.6,
            label=cat,
            color=color,
            edgecolor="black",
        )
    plt.yscale("log")
    plt.xlabel("Energy (E(s))")
    plt.ylabel("Frequency (log scale)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_energy_violin(df: pd.DataFrame, output_path: Path) -> None:
    categories = df["category"].unique()
    data = [df[df["category"] == cat]["energy"].values for cat in categories]
    plt.figure(figsize=(8, 5))
    parts = plt.violinplot(data, showmeans=True, showextrema=False)
    bodies = cast(Sequence[PolyCollection], parts.get("bodies", []))
    for poly in bodies:
        poly.set_alpha(0.6)
    if categories.size > 0:
        plt.xticks(range(1, len(categories) + 1), categories, rotation=15, ha="right")
    plt.xlabel("Sequence category")
    plt.ylabel("Energy (E(s))")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_ridgeline(df: pd.DataFrame, output_path: Path) -> None:
    categories = list(df["category"].unique())
    if not categories:
        return
    plt.figure(figsize=(8, 1.8 * len(categories)))
    x_grid = np.linspace(df["energy"].min(), df["energy"].max(), 200)
    offset = 0
    for idx, cat in enumerate(reversed(categories)):
        subset = df[df["category"] == cat]["energy"].values
        if subset.size == 0:
            continue
        hist, bins = np.histogram(subset, bins=40, density=True)
        centers = 0.5 * (bins[1:] + bins[:-1])
        plt.fill_between(centers, offset, hist + offset, alpha=0.6)
        plt.plot(centers, hist + offset, color="black", linewidth=1)
        plt.text(x_grid[0], offset + hist.max() * 0.6, cat, fontsize=10)
        offset += hist.max() * 1.2
    plt.yticks([])
    plt.xlabel("Energy (E(s))")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_energy_vs_novelty(df: pd.DataFrame, output_path: Path) -> None:
    generated = df[df["category"] == "Generated"]
    if generated.empty:
        return
    plt.figure(figsize=(7, 5))
    hb = plt.hexbin(
        generated["novelty"],
        generated["energy"],
        gridsize=20,
        cmap="inferno",
        bins="log",
    )
    cb = plt.colorbar(hb)
    cb.set_label("Count (log scale)")
    plt.xlabel("Levenshtein distance to nearest training sequence")
    plt.ylabel("Energy (E(s))")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_from_config(cfg: QuboMetricsConfig) -> QuboMetricsOutput:
    rng = random.Random(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = _resolve_output_dir(cfg)

    df_qubo = _read_qubo_csv(cfg.csv_file_path)

    dataset = RnaSeqBetaDataset(str(cfg.data_dir))
    rounds = dataset.get_rounds_sorted()
    round_to_idx = {r: i for i, r in enumerate(rounds)}
    if cfg.initial_round not in round_to_idx or cfg.final_round not in round_to_idx:
        raise ValueError("Initial or final round not present in dataset.")

    final_idx = round_to_idx[cfg.final_round]

    sequences_by_round: Dict[int, List[str]] = {r: [] for r in rounds}
    for i in range(len(dataset)):
        _, bidx, _, seq_id = dataset.get_full_record(i)
        sequences_by_round[rounds[bidx]].append(dataset.id_to_seq[seq_id])

    generated_sequences = df_qubo["sequence"].astype(str).tolist()
    initial_sequences = _sample_sequences(
        sequences_by_round[cfg.initial_round], cfg.max_dataset_sequences, rng
    )
    final_sequences = _sample_sequences(
        sequences_by_round[cfg.final_round], cfg.max_dataset_sequences, rng
    )
    random_sequences = [
        "".join(rng.choices(cfg.alphabet, k=cfg.seq_length)) for _ in range(cfg.num_random_seqs)
    ]

    model = _load_single_model(cfg.checkpoint_path, beta_idx=final_idx, device=device)

    energies_generated = _compute_energies(
        model, generated_sequences, cfg.alphabet, device, cfg.batch_size
    )
    energies_final = _compute_energies(model, final_sequences, cfg.alphabet, device, cfg.batch_size)
    energies_initial = _compute_energies(
        model, initial_sequences, cfg.alphabet, device, cfg.batch_size
    )
    energies_random = _compute_energies(
        model, random_sequences, cfg.alphabet, device, cfg.batch_size
    )

    novelty_scores = _novelty_scores(generated_sequences, final_sequences)

    records: List[Dict[str, object]] = []

    def _extend(
        series_sequences: Sequence[str],
        energies: np.ndarray,
        label: str,
        novelty: Optional[List[int]] = None,
    ) -> None:
        for idx, seq in enumerate(series_sequences):
            energy_val = float(energies[idx]) if idx < len(energies) else float("nan")
            record = {
                "sequence": seq,
                "energy": energy_val,
                "category": label,
                "novelty": (
                    int(novelty[idx]) if novelty is not None and idx < len(novelty) else None
                ),
            }
            records.append(record)

    _extend(generated_sequences, energies_generated, "Generated", novelty_scores)
    _extend(final_sequences, energies_final, f"Final Round (R{cfg.final_round})")
    _extend(initial_sequences, energies_initial, f"Initial Round (R{cfg.initial_round})")
    _extend(random_sequences, energies_random, "Random")

    metrics_df = pd.DataFrame(records)
    metrics_df.dropna(subset=["energy"], inplace=True)

    metrics_csv = output_dir / "energy_novelty_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False, encoding="utf-8")

    summary = (
        metrics_df.groupby("category")["energy"]
        .agg(["count", "mean", "min", "max", "std"])
        .reset_index()
    )
    summary_json = output_dir / "energy_metrics_summary.json"
    summary_json.write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")

    sorted_generated = metrics_df[metrics_df["category"] == "Generated"].nsmallest(20, "energy")
    top_sequences_csv = output_dir / "top_generated_sequences.csv"
    sorted_generated.to_csv(top_sequences_csv, index=False, encoding="utf-8")
    top_sequences_tex = output_dir / "top_generated_sequences.tex"
    top_sequences_tex.write_text(
        sorted_generated.to_latex(index=False, escape=False), encoding="utf-8"
    )

    figure_paths: Dict[str, Path] = {}
    energy_hist = output_dir / "energy_histogram.png"
    _plot_energy_histogram(metrics_df, energy_hist)
    figure_paths["histogram"] = energy_hist

    violin = output_dir / "energy_violin.png"
    _plot_energy_violin(metrics_df, violin)
    figure_paths["violin"] = violin

    ridgeline = output_dir / "energy_ridgeline.png"
    _plot_ridgeline(metrics_df, ridgeline)
    figure_paths["ridgeline"] = ridgeline

    novelty_plot = output_dir / "energy_vs_novelty_hexbin.png"
    _plot_energy_vs_novelty(metrics_df, novelty_plot)
    figure_paths["energy_vs_novelty"] = novelty_plot

    return QuboMetricsOutput(
        output_dir=output_dir,
        metrics_csv=metrics_csv,
        summary_json=summary_json,
        top_sequences_csv=top_sequences_csv,
        top_sequences_tex=top_sequences_tex,
        figure_paths=figure_paths,
        metrics=metrics_df,
    )


def run_qubo_metrics_analysis(cfg: QuboMetricsConfig) -> Path:
    result = run_from_config(cfg)
    return result.output_dir


# Backwards compatible alias
run_from_config.__doc__ = "Run the QUBO metrics analytics pipeline."  # pragma: no cover
