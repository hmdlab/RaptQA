"""Energy vs enrichment analytics built on the modular SELEX RBM stack."""

from __future__ import annotations

import gzip
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from selex_rbm.qubo.builder import load_rbm_parameters

LOGGER = logging.getLogger(__name__)

ROUND_PATTERN = re.compile(r"(\d+)R", re.IGNORECASE)
ALPHABET = ("A", "C", "G", "U")
BASE_TO_INDEX = {base: idx for idx, base in enumerate(ALPHABET)}
DEFAULT_FORWARD = "TAATACGACTCACTATAGGGAGAACTTCGACCAGAAG".replace("T", "U")
DEFAULT_REVERSE = "TATGTGCGCATACATGGATCCTC".replace("T", "U")

__all__ = [
    "CorrelationStats",
    "EnergyVsEnrichmentConfig",
    "EnergyVsEnrichmentResult",
    "load_energy_config",
    "run_from_config",
]


@dataclass
class CorrelationStats:
    """Correlation metrics for a particular split/target."""

    split: str
    target: str
    sample_size: int
    pearson_r: float
    pearson_p: float
    spearman_rho: float
    spearman_p: float
    slope: float
    intercept: float


@dataclass
class EnergyVsEnrichmentResult:
    """Structured outputs created by the analytics pipeline."""

    output_dir: Path
    merged_csv: Path
    stats_csv: Path
    plot_paths: Dict[str, Path]
    dataframe: pd.DataFrame
    stats: List[CorrelationStats]


@dataclass
class EnergyVsEnrichmentConfig:
    data_dir: Path
    checkpoint_dir: Path
    epoch: int
    final_round: int
    prev_round: int
    split_json: Optional[Path] = None
    fastq_dir: Optional[Path] = None
    seq_length: int = 40
    alphabet: str = "ACGU"
    forward_primer: str = DEFAULT_FORWARD
    reverse_primer: str = DEFAULT_REVERSE
    batch_size: int = 1024
    min_read_count_prev: int = 5
    min_read_count_final: int = 5
    output_dir: Optional[Path] = None
    csv_encoding: str = "utf-8-sig"


# ---------------------------------------------------------------------------
# Configuration loading helpers
# ---------------------------------------------------------------------------


def load_energy_config(path: str | Path) -> EnergyVsEnrichmentConfig:
    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    def _required_path(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required key: {key}")
        return Path(payload[key])

    def _optional_path(key: str) -> Optional[Path]:
        return Path(payload[key]) if key in payload else None

    data_dir = _required_path("data_dir")
    checkpoint_dir = _required_path("checkpoint_dir")
    return EnergyVsEnrichmentConfig(
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        epoch=int(payload.get("epoch", 0)),
        final_round=int(payload.get("final_round", 0)),
        prev_round=int(payload.get("prev_round", 0)),
        split_json=_optional_path("split_json"),
        fastq_dir=_optional_path("fastq_dir"),
        seq_length=int(payload.get("seq_length", 40)),
        alphabet=str(payload.get("alphabet", "ACGU")),
        forward_primer=str(payload.get("forward_primer", DEFAULT_FORWARD)),
        reverse_primer=str(payload.get("reverse_primer", DEFAULT_REVERSE)),
        batch_size=int(payload.get("batch_size", 1024)),
        min_read_count_prev=int(payload.get("min_read_count_prev", 5)),
        min_read_count_final=int(payload.get("min_read_count_final", 5)),
        output_dir=_optional_path("output_dir"),
        csv_encoding=str(payload.get("csv_encoding", "utf-8-sig")),
    )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _discover_split_json(cfg: EnergyVsEnrichmentConfig) -> Path:
    candidates = [
        cfg.split_json,
        cfg.data_dir / "split_info.json",
        cfg.data_dir / "metadata" / "split_info.json",
        cfg.data_dir.parent / "metadata" / "split_info.json",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError(
        "Unable to locate split_info.json. Provide 'split_json' in the configuration."
    )


def _discover_fastq_dir(cfg: EnergyVsEnrichmentConfig) -> Path:
    candidates = [
        cfg.fastq_dir,
        cfg.data_dir / "fastq",
        cfg.data_dir / "raw" / "fastq",
        cfg.data_dir.parent / "fastq",
        cfg.data_dir.parent / "raw" / "fastq",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return Path(candidate)
    raise FileNotFoundError(
        "Unable to locate FASTQ directory. Provide 'fastq_dir' in the configuration."
    )


def _load_split_labels(split_path: Path) -> Tuple[set[str], set[str]]:
    with split_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    train = {str(seq).upper().replace("T", "U") for seq in payload.get("train_seqs", [])}
    test = {str(seq).upper().replace("T", "U") for seq in payload.get("test_seqs", [])}
    if not train and not test:
        raise ValueError(f"Split file {split_path} does not contain sequence lists.")
    LOGGER.info("Loaded split info: %d train / %d test sequences", len(train), len(test))
    return train, test


def _iter_fastq_sequences(path: Path) -> Iterable[str]:
    opener = gzip.open if path.suffix == ".gz" or path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh):
            if idx % 4 == 1:
                yield line.strip().upper().replace("T", "U")


def _trim_sequence(seq: str, forward: str, reverse: str, length: int) -> Optional[str]:
    start = seq.find(forward)
    if start == -1:
        return None
    start += len(forward)
    end = seq.find(reverse, start)
    if end == -1:
        return None
    window = seq[start:end]
    if len(window) != length:
        return None
    return window


def _collect_round_counts(
    fastq_dir: Path,
    round_num: int,
    forward: str,
    reverse: str,
    seq_length: int,
) -> Counter:
    files = [p for p in fastq_dir.glob("*.fastq*") if ROUND_PATTERN.search(p.name)]
    selected: List[Path] = []
    for path in files:
        match = ROUND_PATTERN.search(path.name)
        if match and int(match.group(1)) == round_num:
            selected.append(path)
    if not selected:
        raise FileNotFoundError(f"No FASTQ files for round {round_num} under {fastq_dir}")

    counts: Counter = Counter()
    for fq_path in selected:
        LOGGER.debug("Parsing FASTQ file: %s", fq_path)
        for raw_seq in _iter_fastq_sequences(fq_path):
            trimmed = _trim_sequence(raw_seq, forward, reverse, seq_length)
            if trimmed is not None:
                counts[trimmed] += 1
    LOGGER.info(
        "Round %d yielded %d unique sequences (total reads=%d)",
        round_num,
        len(counts),
        sum(counts.values()),
    )
    return counts


# ---------------------------------------------------------------------------
# Core analytics helpers
# ---------------------------------------------------------------------------


def _filter_sequences(
    counts_prev: Counter,
    counts_final: Counter,
    min_prev: int,
    min_final: int,
    train: set[str],
    test: set[str],
) -> pd.DataFrame:
    total_prev = sum(counts_prev.values())
    total_final = sum(counts_final.values())
    if total_prev == 0 or total_final == 0:
        raise ValueError("One of the rounds has zero total read counts.")

    rows = []
    for seq in set(counts_prev) & set(counts_final):
        prev_rc = counts_prev[seq]
        final_rc = counts_final[seq]
        if prev_rc < min_prev or final_rc < min_final:
            continue
        if seq in train:
            split = "Train"
        elif seq in test:
            split = "Test"
        else:
            continue
        enrichment = (final_rc / total_final) / (prev_rc / total_prev)
        rows.append(
            {
                "sequence": seq,
                "readcount": float(final_rc),
                "enrichment": float(enrichment),
                "split": split,
            }
        )
    df = pd.DataFrame(rows)
    LOGGER.info("Filtered to %d sequences meeting thresholds and present in split sets.", len(df))
    return df


def _encode_sequences(sequences: Sequence[str], seq_length: int) -> torch.Tensor:
    data = torch.zeros(len(sequences), seq_length * len(ALPHABET), dtype=torch.float32)
    for row, seq in enumerate(sequences):
        if len(seq) != seq_length:
            raise ValueError(
                f"Sequence length mismatch: expected {seq_length}, got {len(seq)} for '{seq}'."
            )
        for pos, base in enumerate(seq):
            idx = BASE_TO_INDEX.get(base)
            if idx is not None:
                data[row, pos * len(ALPHABET) + idx] = 1.0
    return data


def _compute_relu_energy(
    sequences: Sequence[str],
    weights: np.ndarray,
    visible_bias: np.ndarray,
    hidden_bias: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if not sequences:
        return np.array([], dtype=np.float64)

    D, Q, H = weights.shape
    torch_dtype = torch.float32
    W = torch.from_numpy(weights.reshape(D * Q, H)).to(device=device, dtype=torch_dtype)
    b_v = torch.from_numpy(visible_bias.reshape(D * Q)).to(device=device, dtype=torch_dtype)
    b_h = torch.from_numpy(hidden_bias).to(device=device, dtype=torch_dtype)

    energies: List[float] = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        v = _encode_sequences(chunk, D).to(device=device, dtype=torch_dtype)
        v_b = torch.matmul(v, b_v)
        hidden_term = torch.relu(torch.matmul(v, W) + b_h).sum(dim=1)
        batch_energy = -(v_b + hidden_term)
        energies.extend(batch_energy.detach().cpu().numpy().tolist())
    return np.asarray(energies, dtype=np.float64)


def _prepare_dataframe(
    cfg: EnergyVsEnrichmentConfig,
    sequences: Sequence[str],
    energies: np.ndarray,
    experimental: pd.DataFrame,
) -> pd.DataFrame:
    df_energy = pd.DataFrame({"sequence": sequences, "energy": energies})
    merged = experimental.merge(df_energy, on="sequence", how="inner")
    if merged.empty:
        raise ValueError("No overlap between energy results and experimental data.")

    merged["log10_readcount"] = np.log10(merged["readcount"].clip(lower=1e-9))
    merged["log10_enrichment"] = np.log10(merged["enrichment"].clip(lower=1e-9))
    merged["epoch"] = cfg.epoch
    merged["prev_round"] = cfg.prev_round
    merged["final_round"] = cfg.final_round
    return merged


def _compute_correlation_stats(df: pd.DataFrame) -> List[CorrelationStats]:
    stats: List[CorrelationStats] = []
    for target, column in [("readcount", "log10_readcount"), ("enrichment", "log10_enrichment")]:
        for split in ("Train", "Test"):
            subset = df[df["split"] == split]
            if len(subset) < 2:
                continue
            x = subset["energy"].to_numpy()
            y = subset[column].to_numpy()
            pearson = pearsonr(x, y)
            spearman = spearmanr(x, y)
            slope, intercept = np.polyfit(x, y, 1)
            stats.append(
                CorrelationStats(
                    split=split,
                    target=target,
                    sample_size=int(len(subset)),
                    pearson_r=float(pearson.statistic),
                    pearson_p=float(pearson.pvalue),
                    spearman_rho=float(spearman.statistic),
                    spearman_p=float(spearman.pvalue),
                    slope=float(slope),
                    intercept=float(intercept),
                )
            )
    return stats


def _format_p_value(p: float) -> str:
    return f"p={p:.2e}" if p < 1e-3 else f"p={p:.3f}"


def _plot_correlation(
    df: pd.DataFrame,
    target_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    if df.empty:
        LOGGER.warning("Skipping plot %s because dataframe is empty.", output_path.name)
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    stats_lines: List[str] = []
    palette = {"Train": "#0B6E4F", "Test": "#D1495B"}
    markers = {"Train": "o", "Test": "s"}

    for split in ("Train", "Test"):
        subset = df[df["split"] == split]
        if subset.empty:
            continue
        ax.scatter(
            subset["energy"],
            subset[target_col],
            alpha=0.65,
            s=32,
            color=palette.get(split, "#333333"),
            marker=markers.get(split, "o"),
            edgecolors="black",
            linewidths=0.4,
            label=f"{split} ({len(subset)})",
        )
        if len(subset) >= 2:
            pearson = pearsonr(subset["energy"], subset[target_col])
            spearman = spearmanr(subset["energy"], subset[target_col])
            slope, intercept = np.polyfit(subset["energy"], subset[target_col], 1)
            x_vals = np.array([subset["energy"].min(), subset["energy"].max()])
            ax.plot(
                x_vals,
                slope * x_vals + intercept,
                linestyle="--",
                linewidth=1.8,
                color=palette.get(split, "#333333"),
                label=f"Fit ({split})",
            )
            stats_lines.append(
                "\n".join(
                    [
                        f"{split} dataset",
                        f"Pearson r={pearson.statistic:.3f} ({_format_p_value(pearson.pvalue)})",
                        f"Spearman ρ={spearman.statistic:.3f} ({_format_p_value(spearman.pvalue)})",
                    ]
                )
            )

    ax.set_xlabel("ReLU Energy", fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_title(title, fontsize=16, pad=20)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend()

    if stats_lines:
        ax.text(
            0.03,
            0.97,
            "\n\n".join(stats_lines),
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", alpha=0.85),
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    LOGGER.info("Saved correlation plot -> %s", output_path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_from_config(cfg: EnergyVsEnrichmentConfig) -> EnergyVsEnrichmentResult:
    LOGGER.info("Starting energy vs enrichment analysis for epoch %d", cfg.epoch)
    checkpoint_path = Path(cfg.checkpoint_dir) / f"checkpoint_epoch_{cfg.epoch}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    split_json = _discover_split_json(cfg)
    fastq_dir = _discover_fastq_dir(cfg)
    train_seqs, test_seqs = _load_split_labels(split_json)

    alphabet = cfg.alphabet.upper()
    if alphabet != "ACGU":
        raise ValueError("Energy vs enrichment analysis currently supports alphabet 'ACGU' only.")

    counts_prev = _collect_round_counts(
        fastq_dir, cfg.prev_round, cfg.forward_primer, cfg.reverse_primer, cfg.seq_length
    )
    counts_final = _collect_round_counts(
        fastq_dir, cfg.final_round, cfg.forward_primer, cfg.reverse_primer, cfg.seq_length
    )

    experimental_df = _filter_sequences(
        counts_prev,
        counts_final,
        cfg.min_read_count_prev,
        cfg.min_read_count_final,
        train_seqs,
        test_seqs,
    )
    if experimental_df.empty:
        raise ValueError("No sequences met the filtering criteria for plotting.")

    sequences = experimental_df["sequence"].tolist()

    params = load_rbm_parameters(checkpoint_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Using device %s for energy computation", device)
    energies = _compute_relu_energy(
        sequences,
        params.weights,
        params.visible_bias,
        params.hidden_bias,
        batch_size=cfg.batch_size,
        device=device,
    )

    merged = _prepare_dataframe(cfg, sequences, energies, experimental_df)
    stats = _compute_correlation_stats(merged)

    out_dir = (
        Path(cfg.output_dir)
        if cfg.output_dir is not None
        else Path(cfg.checkpoint_dir) / "plots_energy"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = f"R{cfg.prev_round}-R{cfg.final_round}_minPrev{cfg.min_read_count_prev}_minFinal{cfg.min_read_count_final}"
    merged_csv = out_dir / f"energy_vs_enrichment_ep{cfg.epoch}_{tag}.csv"
    stats_csv = out_dir / f"energy_vs_enrichment_stats_ep{cfg.epoch}_{tag}.csv"
    merged.to_csv(merged_csv, index=False, encoding=cfg.csv_encoding)
    stats_records = [s.__dict__ for s in stats]
    stats_columns = [f.name for f in fields(CorrelationStats)]
    stats_df = pd.DataFrame(stats_records, columns=stats_columns)
    stats_df.to_csv(stats_csv, index=False, encoding=cfg.csv_encoding)

    df_plot = merged.copy()
    df_plot["log10_readcount"] = np.log10(df_plot["readcount"].clip(lower=1e-9))
    df_plot["log10_enrichment"] = np.log10(df_plot["enrichment"].clip(lower=1e-9))

    plot_paths = {
        "readcount": out_dir / f"energy_vs_readcount_ep{cfg.epoch}_{tag}.png",
        "enrichment": out_dir / f"energy_vs_enrichment_ep{cfg.epoch}_{tag}.png",
    }
    _plot_correlation(
        df_plot,
        "log10_readcount",
        f"Log10(Read Count R{cfg.final_round})",
        "ReLU Energy vs Read Count",
        plot_paths["readcount"],
    )
    _plot_correlation(
        df_plot,
        "log10_enrichment",
        f"Log10(Enrichment R{cfg.final_round}/R{cfg.prev_round})",
        "ReLU Energy vs Enrichment",
        plot_paths["enrichment"],
    )

    LOGGER.info("Energy vs enrichment analysis complete. Outputs stored in %s", out_dir)
    return EnergyVsEnrichmentResult(
        output_dir=out_dir,
        merged_csv=merged_csv,
        stats_csv=stats_csv,
        plot_paths=plot_paths,
        dataframe=merged,
        stats=stats,
    )


# Backwards compatibility alias
def run_energy_vs_enrichment(cfg: EnergyVsEnrichmentConfig) -> EnergyVsEnrichmentResult:
    return run_from_config(cfg)


__all__ = [
    "CorrelationStats",
    "EnergyVsEnrichmentConfig",
    "EnergyVsEnrichmentResult",
    "load_energy_config",
    "run_energy_vs_enrichment",
    "run_from_config",
]
