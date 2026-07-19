"""Contribution analysis built on modular QUBO utilities."""

from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from logomaker import Logo

from selex_rbm.qubo.builder import load_rbm_parameters

LOGGER = logging.getLogger(__name__)

_ALPHABET: Sequence[str] = ("A", "C", "G", "U")
_BASE_INDEX = {base: idx for idx, base in enumerate(_ALPHABET)}
_BASE_INDEX["T"] = _BASE_INDEX["U"]  # Treat thymine as uracil for legacy inputs.
_LOGO_COLORS = {"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"}
_CSV_NAME = "contribution_analysis_results_long.csv"
_LOGO_SUBDIR = "logo_plots"

__all__ = [
    "ContributionAnalyzer",
    "ContributionRecord",
    "ContributionResult",
    "QuboContributionConfig",
    "load_contribution_config",
    "run_from_config",
]


@dataclass
class ContributionRecord:
    """Container holding per-sequence contribution data."""

    sequence: str
    motif_scores: np.ndarray
    contributions: np.ndarray
    h_bits: np.ndarray

    @property
    def h_on(self) -> int:
        return int(self.h_bits.sum())

    def iter_rows(self, seq_idx: int) -> Iterable[dict[str, object]]:
        h_on_total = self.h_on
        for unit_idx in range(self.contributions.size):
            yield {
                "seq_idx": seq_idx,
                "sequence": self.sequence,
                "unit_idx": unit_idx,
                "h_on_total": h_on_total,
                "h_bit": int(self.h_bits[unit_idx]),
                "motif_score": float(self.motif_scores[unit_idx]),
                "contribution": float(self.contributions[unit_idx]),
            }


@dataclass
class ContributionResult:
    """Outcome bundle for contribution analysis runs."""

    output_dir: Path
    csv_path: Path
    logo_dir: Path
    records: Sequence[ContributionRecord]


@dataclass
class QuboContributionConfig:
    """Configuration payload for contribution analysis."""

    data_dir: Path
    checkpoint_dir: Path
    epoch: int
    sequences: List[str] = field(default_factory=list)
    output_dir: Optional[Path] = None
    csv_encoding: str = "utf-8-sig"
    plot_dpi: int = 300
    normalise_t_to_u: bool = True


def load_contribution_config(path: str | Path) -> QuboContributionConfig:
    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    def _path(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required key: {key}")
        return Path(payload[key])

    sequences = payload.get("sequences", [])
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("'sequences' must be a non-empty list in the configuration file.")

    return QuboContributionConfig(
        data_dir=_path("data_dir"),
        checkpoint_dir=_path("checkpoint_dir"),
        epoch=int(payload.get("epoch", 0)),
        sequences=[str(seq) for seq in sequences],
        output_dir=Path(payload["output_dir"]) if "output_dir" in payload else None,
        csv_encoding=str(payload.get("csv_encoding", "utf-8-sig")),
        plot_dpi=int(payload.get("plot_dpi", 300)),
        normalise_t_to_u=bool(payload.get("normalise_t_to_u", True)),
    )


class ContributionAnalyzer:
    """Compute per-motif contributions for user-specified sequences."""

    def __init__(self, config: QuboContributionConfig) -> None:
        self.config = config

    def run(self) -> ContributionResult:
        chk_path = self._checkpoint_path()
        LOGGER.info("Loading RBM parameters from %s", chk_path)
        params = load_rbm_parameters(chk_path)

        sequences = self._prepare_sequences(params.sequence_length)
        LOGGER.info(
            "Analyzing %d sequences with %d hidden units",
            len(sequences),
            params.hidden_units,
        )

        records = self._calculate_records(sequences, params.weights, params.hidden_bias)
        if not records:
            raise ValueError("No valid sequences remained after validation.")

        output_dir = self._resolve_output_dir()
        csv_path = self._write_results(records, output_dir)
        logo_dir = self._render_logos(records, params.weights, output_dir)
        self._preview(records, params.hidden_units)

        return ContributionResult(
            output_dir=output_dir,
            csv_path=csv_path,
            logo_dir=logo_dir,
            records=records,
        )

    # ------------------------------------------------------------------
    def _checkpoint_path(self) -> Path:
        return Path(self.config.checkpoint_dir) / f"checkpoint_epoch_{self.config.epoch}.pth"

    def _resolve_output_dir(self) -> Path:
        if self.config.output_dir is not None:
            out_dir = Path(self.config.output_dir)
        else:
            out_dir = Path(self.config.checkpoint_dir) / f"epoch_{self.config.epoch}"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _prepare_sequences(self, expected_length: int) -> List[str]:
        prepared: List[str] = []
        for idx, raw in enumerate(self.config.sequences, start=1):
            normalised = self._normalise_sequence(str(raw))
            if not normalised:
                LOGGER.warning("Sequence %d is empty after normalisation; skipping.", idx)
                continue
            if len(normalised) != expected_length:
                LOGGER.warning(
                    "Sequence %d (len=%d) mismatches RBM length %d; skipping.",
                    idx,
                    len(normalised),
                    expected_length,
                )
                continue
            invalid = {base for base in normalised if base not in _BASE_INDEX}
            if invalid:
                LOGGER.warning(
                    "Sequence %d contains unsupported bases %s; skipping.",
                    idx,
                    sorted(invalid),
                )
                continue
            prepared.append(normalised)
        if not prepared:
            raise ValueError(
                "No sequences available after validation. Ensure inputs match RBM length and alphabet."
            )
        return prepared

    def _normalise_sequence(self, sequence: str) -> str:
        seq = sequence.strip().upper()
        if self.config.normalise_t_to_u:
            seq = seq.replace("T", "U")
        return seq

    def _encode_sequence(self, sequence: str, length: int) -> np.ndarray:
        matrix = np.zeros((length, len(_ALPHABET)), dtype=np.float64)
        for pos, base in enumerate(sequence):
            idx = _BASE_INDEX.get(base)
            if idx is None:
                raise ValueError(f"Encountered unsupported base '{base}' while encoding sequence.")
            matrix[pos, idx] = 1.0
        return matrix

    def _calculate_records(
        self,
        sequences: Sequence[str],
        weights: np.ndarray,
        hidden_bias: np.ndarray,
    ) -> List[ContributionRecord]:
        D, Q, H = weights.shape
        if Q != len(_ALPHABET):
            raise ValueError(f"Expected Q={len(_ALPHABET)}, received {Q}.")
        W_flat = weights.reshape(D * Q, H)

        records: List[ContributionRecord] = []
        for seq in sequences:
            v = self._encode_sequence(seq, D).reshape(D * Q)
            motif_scores = v @ W_flat
            contributions = motif_scores + hidden_bias
            h_bits = (contributions > 0).astype(np.int8)
            records.append(
                ContributionRecord(
                    sequence=seq,
                    motif_scores=np.asarray(motif_scores, dtype=np.float64),
                    contributions=np.asarray(contributions, dtype=np.float64),
                    h_bits=np.asarray(h_bits, dtype=np.int8),
                )
            )
        return records

    def _write_results(
        self,
        records: Sequence[ContributionRecord],
        output_dir: Path,
    ) -> Path:
        rows: List[dict[str, object]] = []
        for seq_idx, record in enumerate(records, start=1):
            rows.extend(record.iter_rows(seq_idx))
        if not rows:
            raise ValueError("Contribution computation produced no rows.")

        df = pd.DataFrame.from_records(rows)
        csv_path = output_dir / _CSV_NAME
        df.to_csv(csv_path, index=False, encoding=self.config.csv_encoding)
        LOGGER.info("Contribution table saved to %s", csv_path)
        return csv_path

    def _render_logos(
        self,
        records: Sequence[ContributionRecord],
        weights: np.ndarray,
        output_dir: Path,
    ) -> Path:
        logo_dir = output_dir / _LOGO_SUBDIR
        logo_dir.mkdir(parents=True, exist_ok=True)

        for seq_idx, record in enumerate(records, start=1):
            for unit_idx, contrib in enumerate(record.contributions):
                if contrib <= 0:
                    continue
                score = float(record.motif_scores[unit_idx])
                weight_matrix = weights[:, :, unit_idx]
                out_path = logo_dir / f"seq{seq_idx}_unit{unit_idx:03d}.png"
                self._render_logo(
                    weight_matrix, record.sequence, unit_idx, contrib, score, out_path
                )
        LOGGER.info("Logo plots written under %s", logo_dir)
        return logo_dir

    def _render_logo(
        self,
        weight_matrix: np.ndarray,
        sequence: str,
        unit_idx: int,
        contribution: float,
        score: float,
        output_path: Path,
    ) -> None:
        df = pd.DataFrame(weight_matrix, columns=_ALPHABET)
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        logo = Logo(df, ax=ax, color_scheme="#E0E0E0", shade_below=0.0, vpad=0.05)

        for pos, base in enumerate(sequence):
            glyph = "U" if base == "T" else base
            color = _LOGO_COLORS.get(glyph)
            if color:
                logo.style_single_glyph(p=pos, c=glyph, color=color)

        ax.set_ylabel("Weights")
        ax.set_xlabel("Position")
        ax.set_title(
            f"Sequence: {sequence}\nUnit: {unit_idx} (Contrib: {contribution:.3f}, Score: {score:.3f})",
            fontsize=12,
        )

        seq_len = weight_matrix.shape[0]
        tick_positions = [i - 0.5 for i in range(5, seq_len + 1, 5)]
        for tick_pos in tick_positions:
            ax.axvline(x=tick_pos, color="gray", linestyle="--", linewidth=0.7, alpha=0.8)

        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(i) for i in range(5, seq_len + 1, 5)])

        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
        fig.savefig(output_path, dpi=self.config.plot_dpi)
        plt.close(fig)

    def _preview(self, records: Sequence[ContributionRecord], hidden_units: int) -> None:
        LOGGER.info("--- Contribution Analysis Preview ---")
        for idx, record in enumerate(records[:5], start=1):
            LOGGER.info(
                "Seq %d: %s | h_on: %d/%d",
                idx,
                record.sequence,
                record.h_on,
                hidden_units,
            )
        LOGGER.info("Analysis complete.")


def run_from_config(cfg: QuboContributionConfig) -> Path:
    """Run contribution analysis from a resolved configuration."""

    result = ContributionAnalyzer(cfg).run()
    return result.output_dir
