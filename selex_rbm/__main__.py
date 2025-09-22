"""Module executed when running ``python -m selex_rbm``."""

from __future__ import annotations

import sys

from selex_rbm.cli.train import main as train_main


if __name__ == "__main__":  # pragma: no cover
    sys.exit(train_main())

