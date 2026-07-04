#!/usr/bin/env python3
"""CLI wrapper for inspecting SELEX round statistics."""

from __future__ import annotations

import sys
import warnings

warnings.simplefilter("default", DeprecationWarning)

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.legacy.inspect_rna_seq_beta import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
