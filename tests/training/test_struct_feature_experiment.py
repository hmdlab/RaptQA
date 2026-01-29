from __future__ import annotations

from pathlib import Path

import json
import pytest

from selex_rbm.training.experiments import (
    StructExperimentMode,
    run_struct_feature_experiment,
)


def test_run_struct_feature_experiment_writes_summaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = {}

    def _fake_run(cfg, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        calls.setdefault("outputs", []).append(output_dir)
        enabled = tuple(cfg.runtime.struct_features.enabled)
        visible_dim = 42 if "dot_bracket" in enabled else 36
        dot_meta = {"source": "stub"} if "dot_bracket" in enabled else None
        return {
            "struct_features": {
                "enabled_blocks": cfg.runtime.struct_features.enabled,
                "visible_dim": visible_dim,
                "sequence_length": 20,
                "per_base_states": 0,
                "msa_tokens": 3 if "msa" in enabled else 0,
                "dot_bracket_tokens": 3 if "dot_bracket" in enabled else 0,
                "mask_channels": 1,
                "include_base_one_hot": cfg.runtime.struct_features.include_base_one_hot,
                "dot_bracket": dot_meta,
            }
        }

    monkeypatch.setattr(
        "selex_rbm.training.experiments.run_trainer_with_services",
        _fake_run,
    )
    monkeypatch.setattr(
        "selex_rbm.training.experiments.load_training_config",
        lambda path: pytest.importorskip("selex_rbm.training.config").load_training_config(
            str(path)
        ),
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
    aggregate_path = output_root / "struct_feature_experiments.json"
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert len(aggregate) == 2
    for entry in aggregate:
        assert "include_base_one_hot" in entry

    summary_md = output_root / "struct_feature_summary.md"
    assert summary_md.exists()
    contents = summary_md.read_text(encoding="utf-8")
    assert "dot" in contents and "msa" in contents
    assert "visible dim" in contents.lower()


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
