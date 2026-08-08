from __future__ import annotations

import pytest

from selex_rbm.cli import train as train_cli


@pytest.mark.parametrize(
    "arguments",
    [
        ["--trainer-services"],
        ["--no-trainer-services"],
        ["--vram-threshold", "2048"],
        ["--annealing-schedule", "mode=linear,start=1,end=0.1,steps=3"],
        ["--single-beta", "R6"],
    ],
)
def test_public_train_cli_rejects_internal_service_options(arguments: list[str]) -> None:
    parser = train_cli._build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(arguments)
