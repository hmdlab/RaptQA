from __future__ import annotations

from pathlib import Path

import json
import pytest

from selex_rbm.training.experiments import (
    StructExperimentMode,
    run_struct_feature_experiment,
)


def test_run_struct_feature_experiment_writes_summaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = {}

    def _fake_run(cfg, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        calls.setdefault("outputs", []).append(output_dir)
        return {
            "struct_features": {
                "enabled_blocks": cfg.runtime.struct_features.enabled,
                "visible_dim": 42,
                "dot_bracket": {"source": "stub"},
            }
        }

    monkeypatch.setattr(
        "selex_rbm.training.experiments.run_trainer_with_services",
        _fake_run,
    )
    monkeypatch.setattr(
        "selex_rbm.training.experiments.load_training_config",
        lambda path: pytest.importorskip("selex_rbm.training.config").load_training_config(str(path)),
    )

    config_path = "config/tests/toy_struct_dot_bracket.toml"
    output_root = tmp_path / "outputs"
    modes = (
        StructExperimentMode(name="dot", features=["dot_bracket"]),
        StructExperimentMode(name="msa", features=["msa"]),
    )

    results = run_struct_feature_experiment(
        config_path=config_path,
        output_root=output_root,
        modes=modes,
    )

    assert set(results.keys()) == {"dot", "msa"}
    for name in ("dot", "msa"):
        summary_file = output_root / name / "struct_feature_summary.json"
        assert summary_file.is_file()
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        assert payload["mode"] == name
    aggregate = json.loads((output_root / "struct_feature_experiments.json").read_text(encoding="utf-8"))
    assert len(aggregate) == 2


def test_script_main_invokes_experiment(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def _fake_run(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(
        "scripts.performance.run_struct_feature_experiment.run_struct_feature_experiment",
        _fake_run,
    )

    argv = [
        "--config",
        "config/tests/toy_struct_dot_bracket.toml",
        "--modes",
        "dot=dot_bracket,msa=msa",
        "--output-root",
        "./tmp/output",
    ]

    from scripts.performance.run_struct_feature_experiment import main

    exit_code = main(argv)
    assert exit_code == 0
    assert captured["config_path"] == "config/tests/toy_struct_dot_bracket.toml"
    assert captured["output_root"] == Path("./tmp/output")
    assert [mode.name for mode in captured["modes"]] == ["dot", "msa"]
