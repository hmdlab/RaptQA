"""Synthetic dataset generation helpers used for smoke tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from selex_rbm.models import SingleBetaRBM


@dataclass
class ToyDatasetConfig:
    """Configuration parameters for generating synthetic SELEX-style data."""

    rounds: int = 3
    sequence_length: int = 20
    alphabet_size: int = 4
    hidden_units: int = 5
    samples_per_round: int = 10_000
    burn_in: int = 100
    betas: Sequence[float] | None = None
    output_dir: Path = Path("./toy_data")
    device: str | None = None


def load_toy_dataset_config(path: str | Path) -> ToyDatasetConfig:
    """Load :class:`ToyDatasetConfig` from a TOML file."""

    import tomllib

    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    return ToyDatasetConfig(
        rounds=int(payload.get("rounds", 3)),
        sequence_length=int(payload.get("sequence_length", 20)),
        alphabet_size=int(payload.get("alphabet_size", 4)),
        hidden_units=int(payload.get("hidden_units", 5)),
        samples_per_round=int(payload.get("samples_per_round", 10_000)),
        burn_in=int(payload.get("burn_in", 100)),
        betas=payload.get("betas"),
        output_dir=Path(payload.get("output_dir", "./toy_data")),
        device=payload.get("device"),
    )


def _generate_one_hot_init(
    batch_size: int, D: int, Q: int, *, device: torch.device
) -> torch.Tensor:
    cats_2d = torch.randint(0, Q, (batch_size, D), device=device)
    return F.one_hot(cats_2d, num_classes=Q).float().view(batch_size, D * Q)


def _onehot_to_rna_seq(one_hot: torch.Tensor) -> str:
    mapping = ["A", "C", "G", "U"]
    if one_hot.numel() % 4 != 0:
        raise ValueError("One-hot vector length must be divisible by 4.")
    length = one_hot.numel() // 4
    reshaped = one_hot.view(length, 4)
    cat_ids = reshaped.argmax(dim=1).tolist()
    return "".join(mapping[idx] for idx in cat_ids)


def generate_toy_dataset(config: ToyDatasetConfig) -> List[Path]:
    """Generate CSV files that mimic SELEX round counts."""

    device_str = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    config.output_dir.mkdir(parents=True, exist_ok=True)

    rbm = SingleBetaRBM(
        D=config.sequence_length,
        Q=config.alphabet_size,
        hidden_units=config.hidden_units,
    ).to(device)
    rbm.eval()

    if config.betas is None:
        betas = np.linspace(1.0, 2.0, config.rounds).tolist()
    else:
        if len(config.betas) != config.rounds:
            raise ValueError("Number of betas must match number of rounds.")
        betas = list(config.betas)

    output_paths: List[Path] = []
    for round_idx, beta in enumerate(betas, start=1):
        init_v = _generate_one_hot_init(
            config.samples_per_round,
            config.sequence_length,
            config.alphabet_size,
            device=device,
        )

        v = init_v.clone()
        for _ in range(config.burn_in):
            h, _ = rbm.sample_h(v)
            v, _ = rbm.sample_v(h)

        counts: dict[str, int] = {}
        v_cpu = v.cpu()
        for row in v_cpu:
            seq = _onehot_to_rna_seq(row)
            counts[seq] = counts.get(seq, 0) + 1

        output_path = config.output_dir / f"{round_idx}R.csv"
        with output_path.open("w", encoding="utf-8") as fh:
            fh.write(",,Aptamer_sequence,read_counts\n")
            for seq, cnt in counts.items():
                fh.write(f",,{seq},{cnt}\n")
        output_paths.append(output_path)

    return output_paths


__all__ = [
    "ToyDatasetConfig",
    "load_toy_dataset_config",
    "generate_toy_dataset",
]
