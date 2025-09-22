#!/usr/bin/env python3
"""CLI wrapper for the HT-SELEX FASTQ dataset extraction workflow."""

from __future__ import annotations

import sys
import warnings

warnings.simplefilter("default", DeprecationWarning)

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.legacy.fastq_htselex_dataset_extractor import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
