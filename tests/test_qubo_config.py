from __future__ import annotations

from pathlib import Path

from selex_rbm.qubo.config import (
    QuboRunConfig,
    SolverConfig,
    load_qubo_config,
    serialise_qubo_config,
)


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
