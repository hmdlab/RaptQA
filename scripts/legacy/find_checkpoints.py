#!/usr/bin/env python3
"""CLI wrapper for locating checkpoints updated within a time window."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

warnings.simplefilter("default", DeprecationWarning)

warnings.simplefilter("default", DeprecationWarning)

from selex_rbm.legacy.find_checkpoints import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
