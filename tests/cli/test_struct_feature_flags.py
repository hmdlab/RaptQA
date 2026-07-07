from __future__ import annotations

from pathlib import Path
from typing import Dict

import pytest

from selex_rbm.cli import eval as eval_cli
from selex_rbm.cli import sample as sample_cli
from selex_rbm.cli import train as train_cli
from selex_rbm import training as training_module
from selex_rbm.eval import EvalRunConfig
from selex_rbm.sampling import SampleRunConfig


class _StubTrainer:
    def __init__(self, cfg) -> None:
        self.config = cfg

    def run(self) -> None:  # pragma: no cover - behaviour is exercised elsewhere
        pass


@pytest.fixture
def _train_trainer_patch(monkeypatch: pytest.MonkeyPatch) -> Dict[str, object]:
    captured: Dict[str, object] = {}

    def _factory(cfg):
        captured["config"] = cfg
        return _StubTrainer(cfg)

    monkeypatch.setattr(training_module, "Trainer", _factory)
    return captured


def test_train_cli_applies_struct_feature_flags(
    _train_trainer_patch: Dict[str, object],
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "struct-cache"
    dot_bracket_path = tmp_path / "structures.fa"
    dot_bracket_path.write_text(
        ">seq0\nAC\n()\n",
        encoding="utf-8",
    )

    args = [
        "--struct-features",
        "sequence,msa,dot-bracket",
        "--struct-cache-root",
        str(cache_dir),
        "--strict-struct-features",
        "--struct-msa-consensus",
        "--struct-parallel-backend",
        "thread",
        "--struct-parallel-workers",
        "4",
        "--struct-dot-bracket-fasta",
        str(dot_bracket_path),
        "--struct-dot-bracket-source",
        "rnafold",
    ]

    exit_code = train_cli.main(args)
    assert exit_code == 0
    cfg = _train_trainer_patch["config"].runtime.struct_features
    assert cfg.enabled == ["sequence", "msa", "dot_bracket"]
    assert cfg.cache_root == str(cache_dir)
    assert cfg.strict_mode is True
    assert cfg.enable_msa_consensus is True
    assert cfg.parallel.backend == "thread"
    assert cfg.parallel.max_workers == 4
    assert cfg.dot_bracket.fasta == str(dot_bracket_path)
    assert cfg.dot_bracket.source == "rnafold"


def test_eval_cli_applies_struct_feature_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()
    ckpt_dir.mkdir()
    base_cfg = EvalRunConfig(data_dir=data_dir, checkpoint_dir=ckpt_dir, epoch=1)
    captured: Dict[str, object] = {}

    monkeypatch.setattr(eval_cli, "load_eval_config", lambda path: base_cfg)

    def _fake_run(cfg: EvalRunConfig) -> Path:
        captured["config"] = cfg
        return tmp_path

    monkeypatch.setattr(eval_cli, "run_from_config", _fake_run)

    cache_dir = tmp_path / "cache"
    args = [
        "--config",
        str(tmp_path / "eval.toml"),
        "--struct-features",
        "sequence",
        "--struct-cache-root",
        str(cache_dir),
        "--strict-struct-features",
        "--struct-msa-consensus",
        "--struct-parallel-backend",
        "thread",
        "--struct-parallel-workers",
        "3",
    ]

    exit_code = eval_cli.main(args)
    assert exit_code == 0
    struct_cfg = captured["config"].struct_features
    assert struct_cfg.enabled == ["sequence"]
    assert struct_cfg.cache_root == str(cache_dir)
    assert struct_cfg.strict_mode is True
    assert struct_cfg.enable_msa_consensus is True
    assert struct_cfg.parallel.backend == "thread"
    assert struct_cfg.parallel.max_workers == 3


def test_sample_cli_applies_struct_feature_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()
    ckpt_dir.mkdir()
    base_cfg = SampleRunConfig(data_dir=data_dir, checkpoint_dir=ckpt_dir, epoch=5)
    captured: Dict[str, object] = {}

    monkeypatch.setattr(sample_cli, "load_sample_config", lambda path: base_cfg)

    def _fake_run(cfg: SampleRunConfig) -> Path:
        captured["config"] = cfg
        return tmp_path

    monkeypatch.setattr(sample_cli, "run_from_config", _fake_run)

    cache_dir = tmp_path / "cache"
    args = [
        "--config",
        str(tmp_path / "sample.toml"),
        "--struct-features",
        "sequence,per-base",
        "--struct-cache-root",
        str(cache_dir),
        "--strict-struct-features",
        "--struct-msa-consensus",
        "--struct-parallel-backend",
        "thread",
        "--struct-parallel-workers",
        "2",
    ]

    exit_code = sample_cli.main(args)
    assert exit_code == 0
    struct_cfg = captured["config"].struct_features
    assert struct_cfg.enabled == ["sequence", "per_base"]
    assert struct_cfg.cache_root == str(cache_dir)
    assert struct_cfg.strict_mode is True
    assert struct_cfg.enable_msa_consensus is True
    assert struct_cfg.parallel.backend == "thread"
    assert struct_cfg.parallel.max_workers == 2
