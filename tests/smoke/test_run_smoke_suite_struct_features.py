from __future__ import annotations

import sys
from pathlib import Path
import subprocess
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests.run_smoke_suite as smoke


def test_training_command_without_struct_features() -> None:
    cmd = smoke.training_command()
    assert cmd[:4] == [
        smoke.sys.executable,
        "-m",
        "selex_rbm.cli.train",
        "--config",
    ]
    assert "--struct-features" not in cmd


def test_training_command_with_struct_features(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(smoke, "STRUCT_CACHE_ROOT", tmp_path)
    features = ("sequence", "per-base")
    cmd = smoke.training_command(features)
    assert "--struct-features" in cmd
    idx = cmd.index("--struct-features")
    assert cmd[idx + 1] == "sequence,per-base"
    cache_idx = cmd.index("--struct-cache-root")
    expected_cache = tmp_path / "sequence-per-base"
    assert Path(cmd[cache_idx + 1]) == expected_cache


def test_run_all_passes_invokes_struct_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorded: list[tuple[Sequence[str] | None, Path]] = []
    monkeypatch.setenv("SELEX_RBM_SMOKE_MSA", "1")
    monkeypatch.setattr(smoke, "_missing_msa_tools", lambda *_: [])

    def fake_ensure(struct_features=None, *, config_path=None):
        recorded.append((tuple(struct_features) if struct_features else None, Path(config_path)))
        return tmp_path / f"run_{len(recorded)}"

    monkeypatch.setattr(smoke, "ensure_training", fake_ensure)
    monkeypatch.setattr(smoke, "latest_epoch", lambda run_dir: 1)

    def fake_path_factory(name: str):
        def _inner(*args, **kwargs):  # pragma: no cover - simple helper
            return Path(f"/tmp/{name}_{len(recorded)}")

        return _inner

    monkeypatch.setattr(smoke, "run_evaluation", fake_path_factory("eval"))
    monkeypatch.setattr(smoke, "run_qubo", fake_path_factory("qubo"))
    monkeypatch.setattr(smoke, "run_sample_rbm", fake_path_factory("sample"))
    monkeypatch.setattr(smoke, "run_qubo_contribution", fake_path_factory("contrib"))
    monkeypatch.setattr(smoke, "run_energy_vs_enrichment", fake_path_factory("energy"))
    monkeypatch.setattr(smoke, "run_qubo_metrics", fake_path_factory("qubo_metrics"))
    monkeypatch.setattr(smoke, "run_hidden_plots", fake_path_factory("hidden"))
    monkeypatch.setattr(smoke, "run_diversity_plots", fake_path_factory("diversity"))

    results = smoke.run_all_passes()

    assert [spec.label for spec in smoke.SMOKE_PASSES] == ["baseline", "dot", "msa"]
    assert len(recorded) == len(smoke.SMOKE_PASSES)
    assert recorded[0][0] is None
    assert recorded[1][0] == ("dot_bracket",)
    assert recorded[2][0] == tuple(smoke.DEFAULT_STRUCT_FEATURES)
    expected_configs = [spec.train_config for spec in smoke.SMOKE_PASSES]
    assert [cfg for _, cfg in recorded] == expected_configs
    assert set(results.keys()) == {spec.label for spec in smoke.SMOKE_PASSES}
    for payload in results.values():
        assert "training" in payload
        assert isinstance(payload["training"], Path)


def test_msa_training_failure_is_not_reported_as_an_unavailable_tool_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msa_pass = next(spec for spec in smoke.SMOKE_PASSES if spec.label == "msa")
    monkeypatch.setenv("SELEX_RBM_SMOKE_MSA", "1")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(smoke, "_missing_msa_tools", lambda *_: [])

    failure = subprocess.CalledProcessError(1, ["raptqa-train"])

    def fail_training(*args, **kwargs):
        raise failure

    monkeypatch.setattr(smoke, "ensure_training", fail_training)

    with pytest.raises(subprocess.CalledProcessError) as caught:
        smoke.run_smoke_pass(msa_pass)

    assert caught.value is failure
