"""Backward-compatible wrapper for synthetic dataset generation."""

from __future__ import annotations

from selex_rbm.preprocess.synthetic import (
    ToyDatasetConfig,
    generate_toy_dataset,
    load_toy_dataset_config,
)

__all__ = [
    "ToyDatasetConfig",
    "generate_toy_dataset",
    "load_toy_dataset_config",
]


def main(config_path: str) -> None:
    cfg = load_toy_dataset_config(config_path)
    generate_toy_dataset(cfg)

