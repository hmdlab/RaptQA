from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest

from selex_rbm.cli import eval as eval_cli
from selex_rbm.cli import sample as sample_cli
from selex_rbm.cli import qubo as qubo_cli
from selex_rbm.cli import train as train_cli
from selex_rbm.config import TrainingConfig
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.eval import EvalRunConfig
from selex_rbm.sampling import SampleRunConfig

from tests.fixtures.struct_feature_stubs import (
    MockDataset,
    StubPipeline,
    canonical_enabled,
    expected_visible_dim,
)


@pytest.fixture
def _stub_split_result() -> SplitLoadResult:
    return SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )


@pytest.fixture(autouse=True)
def _clear_stub_pipeline_instances():
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, expected_visible_dim([])),
        (["sequence"], "sequence", expected_visible_dim(["sequence"])),
        (
            ["sequence", "per-base", "msa"],
            "sequence,per-base,msa",
            expected_visible_dim(["sequence", "per-base", "msa"]),
        ),
    ],
    ids=["off", "sequence", "all"],
)
def test_train_cli_struct_features(
    enabled: List[str],
    cli_flag: str | None,
    expected_visible_dim: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _stub_split_result: SplitLoadResult,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig()
    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False
    cfg.runtime.struct_features.enabled = []
    cfg.runtime.struct_features.strict_mode = False
    cfg.runtime.struct_features.cache_root = None
    cfg.data.data_dir = str(data_dir)
    cfg.data.split_file = str(data_dir / "split.json")
    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0
    cfg.main.epochs = 1
    cfg.main.batch_size = 2
    cfg.main.use_gpu_sampling = False

    monkeypatch.setattr(train_cli, "load_training_config", lambda path: cfg)
    monkeypatch.setenv("SELEX_RBM_TRAINER_SERVICES", "1")
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.DatasetService._load_dataset",
        lambda self, data_dir_arg: MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *args, **kwargs: _stub_split_result,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.sampler.SamplerService.prepare",
        lambda self, context, artifacts: SimpleNamespace(use_gpu_sampling=False),
    )

    captured: Dict[str, object] = {}

    def _run_main_loop(self, run_context, dataset_artifacts, sampler_artifacts):
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)
        captured["struct_summary"] = dataset_artifacts.struct_feature_summary
        if dataset_artifacts.feature_layout:
            captured["layout"] = dataset_artifacts.feature_layout.to_dict()
        summary = {
            "epochs_requested": int(self.config.main.epochs),
            "epochs_completed": 0,
        }
        if dataset_artifacts.struct_feature_summary:
            summary["struct_features"] = dict(dataset_artifacts.struct_feature_summary)
        self.diagnostics.finish_run(summary)
        return summary

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.MainLoopService.run",
        _run_main_loop,
    )

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "train.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path), "--no-config-copy"]
    if cli_flag:
        args.extend(["--struct-features", cli_flag])

    baseline_dirs = set(Path(cfg.data.data_dir).glob("Result_*"))
    exit_code = train_cli.main(args)
    assert exit_code == 0

    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.runtime.struct_features.enabled == canonical_enabled(expected_enabled)

    new_dirs = set(Path(cfg.data.data_dir).glob("Result_*")) - baseline_dirs
    assert len(new_dirs) == 1
    result_dir = new_dirs.pop()

    struct_summary = captured.get("struct_summary")
    if expected_enabled:
        assert StubPipeline.instances
        assert struct_summary is not None
        assert struct_summary["visible_dim"] == expected_visible_dim
        expected_blocks = [
            block
            for block in ["sequence", "per_base", "msa"]
            if block in canonical_enabled(expected_enabled)
        ]
        assert struct_summary["enabled_blocks"] == expected_blocks
        assert struct_summary["include_base_one_hot"] is True
        summary_payload = json.loads(
            (result_dir / "reports" / "summary.json").read_text(encoding="utf-8")
        )
        assert summary_payload["struct_features"]["visible_dim"] == expected_visible_dim
        logger_payload = json.loads(
            (result_dir / "struct_features" / "struct_features.json").read_text(encoding="utf-8")
        )
        assert logger_payload["enabled_blocks"] == expected_blocks
        assert logger_payload["include_base_one_hot"] is True
    else:
        assert not StubPipeline.instances
        assert struct_summary is None
        summary_payload = json.loads(
            (result_dir / "reports" / "summary.json").read_text(encoding="utf-8")
        )
        assert "struct_features" not in summary_payload


def test_train_cli_struct_features_drop_base(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _stub_split_result: SplitLoadResult,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig()
    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False
    cfg.runtime.struct_features.enabled = []
    cfg.runtime.struct_features.strict_mode = False
    cfg.runtime.struct_features.cache_root = None
    cfg.data.data_dir = str(data_dir)
    cfg.data.split_file = str(data_dir / "split.json")
    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0
    cfg.main.epochs = 1
    cfg.main.batch_size = 2
    cfg.main.use_gpu_sampling = False

    monkeypatch.setattr(train_cli, "load_training_config", lambda path: cfg)
    monkeypatch.setenv("SELEX_RBM_TRAINER_SERVICES", "1")
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.DatasetService._load_dataset",
        lambda self, data_dir_arg: MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *args, **kwargs: _stub_split_result,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.sampler.SamplerService.prepare",
        lambda self, context, artifacts: SimpleNamespace(use_gpu_sampling=False),
    )

    captured: Dict[str, object] = {}

    def _run_main_loop(self, run_context, dataset_artifacts, sampler_artifacts):
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)
        captured["struct_summary"] = dataset_artifacts.struct_feature_summary
        summary = {
            "epochs_requested": int(self.config.main.epochs),
            "epochs_completed": 0,
        }
        if dataset_artifacts.struct_feature_summary:
            summary["struct_features"] = dict(dataset_artifacts.struct_feature_summary)
        self.diagnostics.finish_run(summary)
        return summary

    monkeypatch.setattr(
        "selex_rbm.training.services.main_loop.MainLoopService.run",
        _run_main_loop,
    )

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "train.toml"
    config_path.write_text("", encoding="utf-8")

    args = [
        "--config",
        str(config_path),
        "--no-config-copy",
        "--struct-features",
        "sequence",
        "--struct-drop-base",
    ]

    exit_code = train_cli.main(args)
    assert exit_code == 0
    assert cfg.runtime.struct_features.enabled == ["sequence"]
    assert cfg.runtime.struct_features.include_base_one_hot is False

    struct_summary = captured.get("struct_summary")
    assert struct_summary is not None
    expected_dim = expected_visible_dim(["sequence"], include_base=False)
    assert struct_summary["visible_dim"] == expected_dim
    assert struct_summary["include_base_one_hot"] is False


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, expected_visible_dim([])),
        (["sequence"], "sequence", expected_visible_dim(["sequence"])),
        (
            ["sequence", "per-base", "msa"],
            "sequence,per-base,msa",
            expected_visible_dim(["sequence", "per-base", "msa"]),
        ),
    ],
    ids=["off", "sequence", "all"],
)
def test_eval_cli_struct_features(
    enabled: List[str],
    cli_flag: str | None,
    expected_visible_dim: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()
    ckpt_dir.mkdir()

    base_cfg = EvalRunConfig(data_dir=data_dir, checkpoint_dir=ckpt_dir, epoch=1)
    base_cfg.struct_features.enabled = []
    base_cfg.struct_features.strict_mode = False

    monkeypatch.setattr(eval_cli, "load_eval_config", lambda path: copy.deepcopy(base_cfg))

    captured: Dict[str, object] = {}

    def _run(cfg: EvalRunConfig) -> Path:
        captured["config"] = cfg
        out_dir = tmp_path / "eval_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.struct_features.enabled:
            canonical = [
                block
                for block in ["sequence", "per_base", "msa"]
                if block in canonical_enabled(cfg.struct_features.enabled)
            ]
            payload = {
                "struct_features": {
                    "visible_dim": expected_visible_dim,
                    "enabled_blocks": canonical,
                }
            }
        else:
            payload = {}
        (out_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        captured["output_dir"] = out_dir
        return out_dir

    monkeypatch.setattr(eval_cli, "run_from_config", _run)

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "eval.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path)]
    if cli_flag:
        args.extend(["--struct-features", cli_flag])

    exit_code = eval_cli.main(args)
    assert exit_code == 0

    cfg = captured["config"]
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.struct_features.enabled == canonical_enabled(expected_enabled)

    payload = json.loads((captured["output_dir"] / "summary.json").read_text(encoding="utf-8"))
    if expected_enabled:
        canonical = [
            block
            for block in ["sequence", "per_base", "msa"]
            if block in canonical_enabled(expected_enabled)
        ]
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == canonical
    else:
        assert "struct_features" not in payload


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, expected_visible_dim([])),
        (["sequence"], "sequence", expected_visible_dim(["sequence"])),
        (
            ["sequence", "per-base", "msa"],
            "sequence,per-base,msa",
            expected_visible_dim(["sequence", "per-base", "msa"]),
        ),
    ],
    ids=["off", "sequence", "all"],
)
def test_qubo_cli_struct_features(
    enabled: List[str],
    cli_flag: str | None,
    expected_visible_dim: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    out_dir = tmp_path / "qubo"
    data_dir.mkdir()
    ckpt_dir.mkdir()

    base_cfg = qubo_cli.QuboRunConfig(
        data_dir=data_dir,
        checkpoint_dir=ckpt_dir,
        epoch=1,
    )
    base_cfg.struct_features.enabled = []
    base_cfg.struct_features.strict_mode = False

    monkeypatch.setattr(qubo_cli, "load_qubo_config", lambda path: copy.deepcopy(base_cfg))

    captured: Dict[str, object] = {}

    def _run(cfg: qubo_cli.QuboRunConfig) -> Path:
        captured["config"] = cfg
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.struct_features.enabled:
            canonical = [
                block
                for block in ["sequence", "per_base", "msa"]
                if block in canonical_enabled(cfg.struct_features.enabled)
            ]
            payload = {
                "struct_features": {
                    "visible_dim": expected_visible_dim,
                    "enabled_blocks": canonical,
                }
            }
        else:
            payload = {}
        (out_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        return out_dir

    monkeypatch.setattr(qubo_cli, "run_from_config", _run)

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "qubo.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path)]
    if cli_flag:
        args.extend(["--struct-features", cli_flag])
    args.extend(
        [
            "--data-dir",
            str(data_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--epoch",
            "1",
            "--token",
            "dummy",
        ]
    )

    exit_code = qubo_cli.main(args)
    assert exit_code == 0

    cfg = captured["config"]
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.struct_features.enabled == canonical_enabled(expected_enabled)

    payload = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    if expected_enabled:
        canonical = [
            block
            for block in ["sequence", "per_base", "msa"]
            if block in canonical_enabled(expected_enabled)
        ]
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == canonical
    else:
        assert "struct_features" not in payload


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, expected_visible_dim([])),
        (["sequence"], "sequence", expected_visible_dim(["sequence"])),
        (
            ["sequence", "per-base", "msa"],
            "sequence,per-base,msa",
            expected_visible_dim(["sequence", "per-base", "msa"]),
        ),
    ],
    ids=["off", "sequence", "all"],
)
def test_sample_cli_struct_features(
    enabled: List[str],
    cli_flag: str | None,
    expected_visible_dim: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    data_dir.mkdir()
    ckpt_dir.mkdir()

    base_cfg = SampleRunConfig(data_dir=data_dir, checkpoint_dir=ckpt_dir, epoch=1)
    base_cfg.struct_features.enabled = []
    base_cfg.struct_features.strict_mode = False

    monkeypatch.setattr(sample_cli, "load_sample_config", lambda path: copy.deepcopy(base_cfg))

    captured: Dict[str, object] = {}

    def _run(cfg: SampleRunConfig) -> Path:
        captured["config"] = cfg
        out_dir = tmp_path / "sample_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        if cfg.struct_features.enabled:
            canonical = [
                block
                for block in ["sequence", "per_base", "msa"]
                if block in canonical_enabled(cfg.struct_features.enabled)
            ]
            payload = {
                "struct_features": {
                    "visible_dim": expected_visible_dim,
                    "enabled_blocks": canonical,
                }
            }
        else:
            payload = {}
        (out_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
        captured["output_dir"] = out_dir
        return out_dir

    monkeypatch.setattr(sample_cli, "run_from_config", _run)

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "sample.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path)]
    if cli_flag:
        args.extend(["--struct-features", cli_flag])

    exit_code = sample_cli.main(args)
    assert exit_code == 0

    cfg = captured["config"]
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.struct_features.enabled == canonical_enabled(expected_enabled)

    payload = json.loads((captured["output_dir"] / "summary.json").read_text(encoding="utf-8"))
    if expected_enabled:
        canonical = [
            block
            for block in ["sequence", "per_base", "msa"]
            if block in canonical_enabled(expected_enabled)
        ]
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == canonical
    else:
        assert "struct_features" not in payload
