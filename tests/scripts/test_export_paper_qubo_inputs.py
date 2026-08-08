from __future__ import annotations

import json
from pathlib import Path

from scripts.analysis import export_paper_qubo_inputs as exporter

EXPECTED_PROTOCOL_CONFIGS = {
    "RAPT3": "config/reference/qubo_rapt3.toml",
    "RAPT4": "config/reference/qubo_rapt4.toml",
    "RAPT1": "config/reference/qubo_rapt1.toml",
    "RAPT1_FIXSTARS": "config/reference/qubo_rapt1_fixstars.toml",
}


def _install_lightweight_export_stubs(monkeypatch) -> None:
    monkeypatch.setattr(exporter, "load_rbm_parameters", lambda path: object())
    monkeypatch.setattr(
        exporter,
        "build_qubo_problem",
        lambda params, *, weight_constraint, max_hiddens: object(),
    )

    def fake_write_bundle(
        problem,
        *,
        output_dir,
        dataset,
        target,
        checkpoint_path,
        source_config,
    ):
        output_dir.mkdir(parents=True, exist_ok=True)
        files = {
            "coefficients": output_dir / "coefficients.csv",
            "variables": output_dir / "variables.csv",
            "metadata": output_dir / "metadata.json",
        }
        files["coefficients"].write_text("row,column,value\n", encoding="utf-8")
        files["variables"].write_text("index,name\n", encoding="utf-8")
        files["metadata"].write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "target": target,
                    "checkpoint": checkpoint_path.as_posix(),
                    "source_config": source_config,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return files

    monkeypatch.setattr(exporter, "write_qubo_input_bundle", fake_write_bundle)


def test_exporter_covers_all_four_paper_qubo_protocols() -> None:
    assert {
        protocol: str(specification["config"])
        for protocol, specification in exporter.PAPER_TARGETS.items()
    } == EXPECTED_PROTOCOL_CONFIGS


def test_released_manifest_uses_recorded_publication_description() -> None:
    manifest_path = exporter.REPO_ROOT / "paper_results/qubo_inputs/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["description"] == exporter.MANIFEST_DESCRIPTION
    assert "paper-exact" not in manifest["description"].lower()


def test_export_target_supports_output_root_outside_repository(tmp_path: Path, monkeypatch) -> None:
    _install_lightweight_export_stubs(monkeypatch)

    entry = exporter.export_target("RAPT3", tmp_path)

    assert entry["dataset"] == "RAPT3"
    for record in entry["files"].values():
        relative = Path(record["path"])
        assert not relative.is_absolute()
        assert (tmp_path / relative).is_file()

    metadata_path = tmp_path / entry["files"]["metadata"]["path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["checkpoint"] == (
        "paper_results/models/RAPT3/multi_beta/checkpoint_epoch_19999.pth"
    )
    assert str(tmp_path) not in metadata_path.read_text(encoding="utf-8")


def test_paper_qubo_configs_resolve_shipped_checkpoint_and_protocol() -> None:
    for protocol, expected_config in EXPECTED_PROTOCOL_CONFIGS.items():
        specification = exporter.PAPER_TARGETS[protocol]
        config_path = exporter.REPO_ROOT / expected_config
        config = exporter.load_qubo_config(config_path)
        checkpoint = (
            exporter.REPO_ROOT / config.checkpoint_dir / (f"checkpoint_epoch_{config.epoch}.pth")
        )

        assert specification["config"] == expected_config
        assert config.epoch == 19999
        assert checkpoint.is_file()
        assert config.max_hiddens == 0
        assert config.num_solves == 1_000
        assert config.struct_features.enabled == []
        assert config.solver.token is None

        expected_dataset = "RAPT1" if protocol.startswith("RAPT1") else protocol
        assert config.data_dir == Path(f"selex_data/{expected_dataset}/processed/counts")
        assert config.checkpoint_dir == Path(f"paper_results/models/{expected_dataset}/multi_beta")
