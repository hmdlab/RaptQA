"""Sequence diversity analytics built on the modular SELEX RBM stack."""

from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from logomaker import Logo
from rapidfuzz.distance import Levenshtein
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

LOGGER = logging.getLogger(__name__)

__all__ = [
    "SequenceDiversityConfig",
    "SequenceDiversityResult",
    "load_diversity_config",
    "run_from_config",
]


@dataclass
class SequenceDiversityConfig:
    input_csv_path: Path
    target_row_name: str = "sequence"
    objective_row_name: str = "objective"
    output_file_prefix: str = "diversity_visualization"
    output_dir: Optional[Path] = None
    copy_csv_to_output: bool = True
    max_sequences: int = 500
    random_seed: int = 42


@dataclass
class SequenceDiversityResult:
    output_dir: Path
    summary_json: Path
    pairwise_csv: Path
    figure_paths: Dict[str, Path]
    sequences: List[str]
    energies: List[float]
    distance_matrix: np.ndarray


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------


def load_diversity_config(path: str | Path) -> SequenceDiversityConfig:
    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    def _path(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required key: {key}")
        return Path(payload[key])

    return SequenceDiversityConfig(
        input_csv_path=_path("input_csv_path"),
        target_row_name=str(payload.get("target_row_name", "sequence")),
        objective_row_name=str(payload.get("objective_row_name", "objective")),
        output_file_prefix=str(payload.get("output_file_prefix", "diversity_visualization")),
        output_dir=(Path(payload["output_dir"]) if "output_dir" in payload else None),
        copy_csv_to_output=bool(payload.get("copy_csv_to_output", True)),
        max_sequences=int(payload.get("max_sequences", 500)),
        random_seed=int(payload.get("random_seed", 42)),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_output_dir(cfg: SequenceDiversityConfig) -> Path:
    if cfg.output_dir is not None:
        base = Path(cfg.output_dir)
    else:
        base = Path(cfg.input_csv_path).parent
    base.mkdir(parents=True, exist_ok=True)
    return base


def _read_sequences(cfg: SequenceDiversityConfig) -> pd.DataFrame:
    df = pd.read_csv(cfg.input_csv_path, index_col=0)
    if cfg.target_row_name not in df.index:
        raise KeyError(f"Row '{cfg.target_row_name}' not found in {cfg.input_csv_path}")

    sequences_raw = df.loc[cfg.target_row_name]
    valid_mask = sequences_raw.notna()
    if sequences_raw.dtype == object:
        valid_mask &= sequences_raw.astype(str).str.strip().ne("")

    seq_series = sequences_raw[valid_mask].astype(str)

    if cfg.objective_row_name in df.index:
        energy_series = pd.to_numeric(df.loc[cfg.objective_row_name], errors="coerce")
        energies = energy_series[valid_mask].reindex(seq_series.index)
    else:
        energies = pd.Series(math.nan, index=seq_series.index)

    return pd.DataFrame(
        {
            "sequence": seq_series.to_numpy(),
            "energy": energies.to_numpy(),
        }
    )


def _sample_sequences(df: pd.DataFrame, cfg: SequenceDiversityConfig) -> pd.DataFrame:
    rng = random.Random(cfg.random_seed)
    df = df.copy()
    df["sequence"] = df["sequence"].str.upper().str.replace("T", "U")
    unique_df = df.drop_duplicates(subset="sequence")
    if len(unique_df) <= cfg.max_sequences:
        return unique_df
    sampled_indices = rng.sample(list(unique_df.index), cfg.max_sequences)
    return unique_df.loc[sampled_indices]


def _compute_distance_matrix(sequences: Sequence[str]) -> np.ndarray:
    n = len(sequences)
    dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            d = Levenshtein.distance(sequences[i], sequences[j])
            dist[i, j] = dist[j, i] = d
    return dist


def _write_pairwise_csv(
    sequences: Sequence[str],
    energies: Sequence[float],
    distances: np.ndarray,
    output_path: Path,
) -> None:
    upper_idx = np.triu_indices(len(sequences), k=1)
    rows = []
    for i_raw, j_raw in zip(*upper_idx):
        i = int(i_raw)
        j = int(j_raw)
        rows.append(
            {
                "seq_a": sequences[i],
                "seq_b": sequences[j],
                "distance": float(distances[i, j]),
                "energy_a": float(energies[i]) if i < len(energies) else math.nan,
                "energy_b": float(energies[j]) if j < len(energies) else math.nan,
            }
        )
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8")


def _plot_sequence_logo(sequences: Sequence[str], output_path: Path) -> None:
    if not sequences or not all(len(seq) == len(sequences[0]) for seq in sequences):
        LOGGER.warning("Skipping sequence logo (sequences empty or unequal length).")
        return
    counts = pd.DataFrame(0, index=range(len(sequences[0])), columns=list("ACGU"))
    for seq in sequences:
        for idx, base in enumerate(seq):
            if base in counts.columns:
                counts.at[idx, base] += 1
    plt.figure(figsize=(12, 4))
    df = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
    logo = Logo(df, ax=plt.gca())
    logo.ax.set_xlabel("Position")
    logo.ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_heatmap(
    distances: np.ndarray, labels: Sequence[str], output_path: Path, *, clustered: bool
) -> None:
    if distances.size == 0:
        LOGGER.warning("Skipping heatmap (distance matrix empty).")
        return
    import seaborn as sns

    df = pd.DataFrame(distances, index=labels, columns=labels)
    if clustered:
        if distances.shape[0] < 2:
            LOGGER.warning("Skipping clustered heatmap (insufficient sequences).")
            return
        condensed = squareform(distances, checks=False)
        if condensed.size == 0:
            LOGGER.warning("Skipping clustered heatmap (degenerate distance matrix).")
            return
        link = linkage(condensed, method="average")
        g = sns.clustermap(
            df,
            cmap="coolwarm",
            figsize=(10, 10),
            row_linkage=link,
            col_linkage=link,
        )
        g.fig.savefig(output_path, dpi=300)
        plt.close(g.fig)
    else:
        plt.figure(figsize=(10, 8))
        sns.heatmap(df, cmap="coolwarm")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()


def _plot_histogram(distances: np.ndarray, output_path: Path) -> None:
    if distances.size == 0:
        LOGGER.warning("Skipping histogram (distance matrix empty).")
        return
    upper = distances[np.triu_indices(distances.shape[0], k=1)]
    plt.figure(figsize=(8, 5))
    plt.hist(upper, bins=30, alpha=0.7, edgecolor="black")
    plt.xlabel("Edit distance")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_tsne(
    distances: np.ndarray,
    energies: Sequence[float],
    output_path: Path,
) -> None:
    if len(energies) <= 1 or distances.size == 0:
        LOGGER.warning("Skipping t-SNE plot (insufficient data).")
        return
    perplexity = min(30, len(energies) - 1)
    tsne = TSNE(
        n_components=2,
        metric="precomputed",
        init="random",
        random_state=42,
        perplexity=perplexity,
        max_iter=1000,
    )
    embedding = tsne.fit_transform(distances)
    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=energies,
        cmap="coolwarm",
        s=20,
        alpha=0.8,
        linewidths=0,
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label("Energy", rotation=270, labelpad=15)
    plt.xticks([])
    plt.yticks([])
    for spine in plt.gca().spines.values():
        spine.set_edgecolor("black")
        spine.set_linewidth(1.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_from_config(cfg: SequenceDiversityConfig) -> SequenceDiversityResult:
    output_dir = _resolve_output_dir(cfg)
    if cfg.copy_csv_to_output:
        target_csv = output_dir / cfg.input_csv_path.name
        if target_csv.resolve() != cfg.input_csv_path.resolve():
            target_csv.write_bytes(cfg.input_csv_path.read_bytes())
    df = _read_sequences(cfg)
    sampled = _sample_sequences(df, cfg)
    sequences = sampled["sequence"].tolist()
    energies = sampled["energy"].tolist()
    distance_matrix = _compute_distance_matrix(sequences)

    pairwise_csv = output_dir / f"{cfg.output_file_prefix}_pairwise_distances.csv"
    _write_pairwise_csv(sequences, energies, distance_matrix, pairwise_csv)

    figures: Dict[str, Path] = {}
    logo_path = output_dir / f"{cfg.output_file_prefix}_sequence_logo.png"
    _plot_sequence_logo(sequences, logo_path)
    figures["sequence_logo"] = logo_path

    clustered_path = output_dir / f"{cfg.output_file_prefix}_heatmap_clustered.png"
    _plot_heatmap(distance_matrix, sequences, clustered_path, clustered=True)
    figures["heatmap_clustered"] = clustered_path

    raw_heatmap = output_dir / f"{cfg.output_file_prefix}_heatmap_raw.png"
    _plot_heatmap(distance_matrix, sequences, raw_heatmap, clustered=False)
    figures["heatmap_raw"] = raw_heatmap

    hist_path = output_dir / f"{cfg.output_file_prefix}_histogram.png"
    _plot_histogram(distance_matrix, hist_path)
    figures["histogram"] = hist_path

    tsne_path = output_dir / f"{cfg.output_file_prefix}_tsne.png"
    _plot_tsne(distance_matrix, energies, tsne_path)
    figures["tsne"] = tsne_path

    summary_json = output_dir / f"{cfg.output_file_prefix}_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "sequence_count": len(sequences),
                "max_sequences": cfg.max_sequences,
                "random_seed": cfg.random_seed,
                "input_csv": str(cfg.input_csv_path),
                "figures": {k: str(v) for k, v in figures.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return SequenceDiversityResult(
        output_dir=output_dir,
        summary_json=summary_json,
        pairwise_csv=pairwise_csv,
        figure_paths=figures,
        sequences=sequences,
        energies=energies,
        distance_matrix=distance_matrix,
    )


def run_diversity_analysis(cfg: SequenceDiversityConfig) -> Path:
    result = run_from_config(cfg)
    return result.output_dir
