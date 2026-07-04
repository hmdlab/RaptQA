"""Backward-compatible wrapper for sequence filtering utilities."""

from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

from selex_rbm.preprocess.filtering import (
    SequenceFilterConfig,
    filter_sequences,
    load_sequence_filter_config,
)

# Re-exported symbols for legacy callers.
__all__ = [
    "SequenceFilterConfig",
    "filter_sequences",
    "load_sequence_filter_config",
]

warn_legacy_module(__name__)


def main(config_path: str) -> None:
    """Entry point retained for script compatibility."""

    cfg = load_sequence_filter_config(config_path)
    filter_sequences(cfg)
