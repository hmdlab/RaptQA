from __future__ import annotations

from pathlib import Path

from selex_rbm.qubo.config import (
    QuboRunConfig,
    SolverConfig,
    load_qubo_config,
    serialise_qubo_config,
)
from selex_rbm.cli import qubo as qubo_cli


def test_qubo_cli_help_lists_supported_external_backends() -> None:
    help_text = qubo_cli._build_parser().format_help()

    assert "sqbm" in help_text
    assert "simulated" in help_text
    assert "fixstars" in help_text
    assert "fujitsu-da4" in help_text


def test_load_qubo_config_reads_fixstars_solver(tmp_path: Path) -> None:
    config_path = tmp_path / "qubo.toml"
    config_path.write_text(
        "\n".join(
            [
                'data_dir = "./data"',
                'checkpoint_dir = "./checkpoints"',
                "epoch = 1",
                "",
                "[solver]",
                'mode = "fixstars"',
                "",
                "[solver.fixstars]",
                'solver = "pubo"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = load_qubo_config(config_path)
    assert cfg.solver.mode == "fixstars"
    assert cfg.solver.fixstars_solver == "PUBO"


def test_serialise_qubo_config_writes_fixstars_solver() -> None:
    cfg = QuboRunConfig(
        data_dir=Path("./data"),
        checkpoint_dir=Path("./checkpoints"),
        epoch=0,
        solver=SolverConfig(mode="fixstars", fixstars_solver="PUBO"),
    )

    payload = serialise_qubo_config(cfg)
    assert payload["solver"]["fixstars"]["solver"] == "PUBO"
