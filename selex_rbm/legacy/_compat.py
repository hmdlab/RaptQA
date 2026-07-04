"""Shared helpers for legacy module deprecation warnings."""

from __future__ import annotations

import warnings

_DEPRECATION_BASE = (
    "selex_rbm.legacy modules are deprecated and scheduled for removal in v0.3.0 "
    "(target date 2025-10-05). Please migrate to selex_rbm.cli / selex_rbm.preprocess / "
    "selex_rbm.analysis entry points."
)


def warn_legacy_module(module_name: str) -> None:
    """Emit a deprecation warning when legacy modules are imported."""

    warnings.warn(
        f"{_DEPRECATION_BASE} (imported: {module_name})",
        DeprecationWarning,
        stacklevel=3,
    )


__all__ = ["warn_legacy_module"]
