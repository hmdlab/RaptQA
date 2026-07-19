from __future__ import annotations

import pytest

from selex_rbm.cli import eval as eval_cli
from selex_rbm.cli import preprocess as preprocess_cli
from selex_rbm.cli import qubo as qubo_cli
from selex_rbm.cli import sample as sample_cli
from selex_rbm.cli import train as train_cli


@pytest.mark.parametrize(
    ("module", "entrypoint"),
    [
        (train_cli, "raptqa-train"),
        (preprocess_cli, "raptqa-preprocess"),
        (qubo_cli, "raptqa-qubo"),
        (eval_cli, "raptqa-eval"),
        (sample_cli, "raptqa-sample"),
    ],
)
def test_cli_help_uses_the_installed_entrypoint_name(module: object, entrypoint: str) -> None:
    parser = module._build_parser()  # type: ignore[attr-defined]

    assert parser.prog == entrypoint
