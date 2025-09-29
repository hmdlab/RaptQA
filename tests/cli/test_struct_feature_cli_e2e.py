from __future__ import annotations

import json
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence

import pytest
import torch

from selex_rbm.cli import train as train_cli
from selex_rbm.cli import eval as eval_cli
from selex_rbm.cli import sample as sample_cli
from selex_rbm.config import TrainingConfig
from selex_rbm.eval import EvalRunConfig
from selex_rbm.sampling import SampleRunConfig
from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.data.struct_features import CacheManifest, FeatureRecord
from selex_rbm.preprocess.struct_features.pipeline import StructPipelineResult


_BASE_SEQUENCE_LENGTH = 2
_BASE_Q = 4


def _canonical_enabled(enabled: Sequence[str]) -> List[str]:
    return [block.replace("-", "_") for block in enabled]


def _expected_visible_dim(enabled: Sequence[str]) -> int:
    canonical = set(_canonical_enabled(enabled))
    base_dim = _BASE_SEQUENCE_LENGTH * _BASE_Q
    seq_attr = 2 if "sequence" in canonical else 0
    per_base = (_BASE_SEQUENCE_LENGTH * 4) if "per_base" in canonical else 0
    msa = (_BASE_SEQUENCE_LENGTH * 3) if "msa" in canonical else 0
    return base_dim + seq_attr + per_base + msa


class _MockDataset:
    def __init__(self, sequence_length: int = 2) -> None:
        self.num_seqs = 2
        self.sequence_length = sequence_length
        self.data_dir = "mock"
        self._records = {
            0: (
                torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32),
                0,
                1.0,
                0,
            ),
            1: (
                torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32),
                0,
                1.0,
                1,
            ),
        }
        self._seqs = {0: "SEQ0", 1: "SEQ1"}

    def get_full_record(self, idx: int):
        try:
            return self._records[idx]
        except KeyError as exc:  # pragma: no cover - defensive fallback
            raise IndexError(idx) from exc

    def get_mode_length(self) -> int:
        return self.sequence_length

    def get_num_betas(self) -> int:
        return 1

    def get_rounds_sorted(self) -> List[int]:
        return [0]

    def id_to_sequence(self, seq_id: int) -> str:
        return self._seqs[seq_id]

    def get_source_files(self) -> List[str]:
        return ["counts.csv"]

    def __len__(self) -> int:
        return len(self._records)


class _StubPipeline:
    instances: List["_StubPipeline"] = []

    def __init__(self, *, config, builders, cache, result_factory=None, command_runner=None):
        self.config = config
        self.builders = builders
        self.cache = cache
        self.result_factory = result_factory
        self.command_runner = command_runner
        _StubPipeline.instances.append(self)

    def run(
        self,
        seq_ids: Sequence[int],
        *,
        base_dim: int,
        sequence_length: int,
        tool_versions: Dict[str, str],
        input_files: Sequence[str] | None = None,
    ) -> StructPipelineResult:
        canonical_enabled = _canonical_enabled(self.config.enabled)
        enabled_blocks = [block for block in ["sequence", "per_base", "msa"] if block in canonical_enabled]

        seq_attr_dim = 2 if "sequence" in canonical_enabled else 0
        per_base_states = 4 if "per_base" in canonical_enabled else 0
        msa_tokens = 3 if "msa" in canonical_enabled else 0

        manifest = CacheManifest.build(
            toggles=list(self.config.enabled),
            tool_versions=dict(tool_versions),
            input_files=list(input_files) if input_files is not None else [],
        )
        cache_dir = self.cache.cache_root / manifest.cache_key
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / "manifest.json"
        artifact_path = cache_dir / "features.pt"

        records: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            sequence_attrs = (
                torch.tensor([0.1 * (seq_id + 1), 0.2 * (seq_id + 1)], dtype=torch.float32)
                if seq_attr_dim
                else None
            )
            per_base_tensor = (
                torch.full((sequence_length, per_base_states), 0.5, dtype=torch.float32)
                if per_base_states
                else None
            )
            per_base_mask = (
                torch.zeros(sequence_length, dtype=torch.float32)
                if per_base_states
                else None
            )
            msa_tensor = (
                torch.full((sequence_length, msa_tokens), 0.25, dtype=torch.float32)
                if msa_tokens
                else None
            )
            msa_mask = (
                torch.zeros(sequence_length, dtype=torch.float32)
                if msa_tokens
                else None
            )
            records[int(seq_id)] = FeatureRecord(
                sequence_attrs=sequence_attrs,
                per_base=per_base_tensor,
                per_base_mask=per_base_mask,
                msa=msa_tensor,
                msa_mask=msa_mask,
            )

        payload = {
            "layout": {
                "base_dim": base_dim,
                "sequence_length": sequence_length,
                "sequence_attr_dim": seq_attr_dim,
                "per_base_states": per_base_states,
                "msa_tokens": msa_tokens,
                "mask_channels": 0,
                "enabled_blocks": enabled_blocks,
            },
            "records": records,
            "tool_versions": dict(tool_versions) or {"rnafold": "2.7.0"},
            "enabled_blocks": list(self.config.enabled),
            "sequence_length": sequence_length,
            "base_dim": base_dim,
            "input_files": list(input_files) if input_files is not None else [],
        }
        torch.save(payload, artifact_path)
        manifest.write(manifest_path)
        return StructPipelineResult(manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=False)


@pytest.fixture
def _stub_split_result() -> SplitLoadResult:
    return SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )


@pytest.fixture(autouse=True)
def clean_stub_pipeline_instances():
    _StubPipeline.instances.clear()
    yield
    _StubPipeline.instances.clear()


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, _expected_visible_dim([])),
        (["sequence"], "sequence", _expected_visible_dim(["sequence"])),
        (["sequence", "per-base", "msa"], "sequence,per-base,msa", _expected_visible_dim(["sequence", "per-base", "msa"])),
    ],
    ids=["off", "sequence", "all"],
)
def test_train_cli_struct_features_e2e(
    enabled: List[str],
    cli_flag: str | None,
    expected_visible_dim: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _stub_split_result: SplitLoadResult,
) -> None:
    data_dir = tmp_path / "data" / "toy"
    data_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainingConfig()
    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False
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
        lambda self, data_dir_arg: _MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        _StubPipeline,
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

    def _stub_run(self, run_context, dataset_artifacts, sampler_artifacts):
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)
        captured["struct_summary"] = dataset_artifacts.struct_feature_summary
        if dataset_artifacts.feature_layout is not None:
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
        _stub_run,
    )

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "config.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path), "--no-config-copy"]
    if cli_flag is not None:
        args.extend(["--struct-features", cli_flag])

    baseline_dirs = set(Path(cfg.data.data_dir).glob("Result_*"))
    exit_code = train_cli.main(args)
    assert exit_code == 0
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.runtime.struct_features.enabled == expected_enabled

    new_dirs = set(Path(cfg.data.data_dir).glob("Result_*")) - baseline_dirs
    assert len(new_dirs) == 1, "Expected one new Result directory"
    result_dir = new_dirs.pop()

    struct_summary = captured.get("struct_summary")
    if expected_enabled:
        assert _StubPipeline.instances, "Pipeline should be instantiated when features are enabled"
        assert struct_summary is not None
        assert struct_summary["visible_dim"] == expected_visible_dim
        expected_blocks = [
            block for block in ["sequence", "per_base", "msa"] if block in _canonical_enabled(expected_enabled)
        ]
        assert struct_summary["enabled_blocks"] == expected_blocks
        summary_path = result_dir / "reports" / "summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        assert "struct_features" in payload
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == expected_blocks
        logger_path = result_dir / "struct_features" / "struct_features.json"
        assert logger_path.exists()
        logger_payload = json.loads(logger_path.read_text(encoding="utf-8"))
        assert logger_payload["visible_dim"] == expected_visible_dim
        assert logger_payload["enabled_blocks"] == expected_blocks
    else:
        assert not _StubPipeline.instances, "Pipeline should not be instantiated when disabled"
        assert struct_summary is None
        summary_path = result_dir / "reports" / "summary.json"
        assert summary_path.exists()
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        assert "struct_features" not in payload
        logger_path = result_dir / "struct_features" / "struct_features.json"
        assert not logger_path.exists()

    if expected_visible_dim == 8:
        # Base dim only; layout should be absent.
        assert captured.get("layout") is None
    else:
        layout = captured.get("layout")
        assert layout is not None
        per_base_dim = layout["per_base_states"] * layout["sequence_length"]
        msa_dim = layout["msa_tokens"] * layout["sequence_length"]
        total_dim = layout["base_dim"] + layout["sequence_attr_dim"] + per_base_dim + msa_dim
        assert total_dim == expected_visible_dim


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, _expected_visible_dim([])),
        (["sequence"], "sequence", _expected_visible_dim(["sequence"])),
        (["sequence", "per-base", "msa"], "sequence,per-base,msa", _expected_visible_dim(["sequence", "per-base", "msa"])),
    ],
    ids=["off", "sequence", "all"],
)
def test_eval_cli_struct_features_e2e(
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
    base_cfg.struct_features.strict_mode = False

    monkeypatch.setattr(
        eval_cli, "load_eval_config", lambda path: copy.deepcopy(base_cfg)
    )

    captured: Dict[str, object] = {}

    def _run(cfg: EvalRunConfig) -> Path:
        captured["config"] = cfg
        out_dir = tmp_path / f"eval_result_{'_'.join(enabled) or 'off'}"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        current_enabled = cfg.struct_features.enabled
        if current_enabled:
            canonical_blocks = [
                block for block in ["sequence", "per_base", "msa"] if block in _canonical_enabled(current_enabled)
            ]
            assert _expected_visible_dim(current_enabled) == expected_visible_dim
            payload = {
                "struct_features": {
                    "visible_dim": expected_visible_dim,
                    "enabled_blocks": canonical_blocks,
                }
            }
        else:
            payload = {}
        summary_path.write_text(json.dumps(payload), encoding="utf-8")
        captured["output_dir"] = out_dir
        return out_dir

    monkeypatch.setattr(eval_cli, "run_from_config", _run)

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "eval.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path)]
    if cli_flag is not None:
        args.extend(["--struct-features", cli_flag])

    exit_code = eval_cli.main(args)
    assert exit_code == 0
    cfg = captured["config"]
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.struct_features.enabled == expected_enabled

    summary_path = captured["output_dir"] / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if expected_enabled:
        canonical_blocks = [
            block for block in ["sequence", "per_base", "msa"] if block in _canonical_enabled(expected_enabled)
        ]
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == canonical_blocks
    else:
        assert "struct_features" not in payload


@pytest.mark.parametrize(
    ("enabled", "cli_flag", "expected_visible_dim"),
    [
        ([], None, _expected_visible_dim([])),
        (["sequence"], "sequence", _expected_visible_dim(["sequence"])),
        (["sequence", "per-base", "msa"], "sequence,per-base,msa", _expected_visible_dim(["sequence", "per-base", "msa"])),
    ],
    ids=["off", "sequence", "all"],
)
def test_sample_cli_struct_features_e2e(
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
    base_cfg.struct_features.strict_mode = False

    monkeypatch.setattr(
        sample_cli, "load_sample_config", lambda path: copy.deepcopy(base_cfg)
    )

    captured: Dict[str, object] = {}

    def _run(cfg: SampleRunConfig) -> Path:
        captured["config"] = cfg
        out_dir = tmp_path / f"sample_result_{'_'.join(enabled) or 'off'}"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        current_enabled = cfg.struct_features.enabled
        if current_enabled:
            canonical_blocks = [
                block for block in ["sequence", "per_base", "msa"] if block in _canonical_enabled(current_enabled)
            ]
            assert _expected_visible_dim(current_enabled) == expected_visible_dim
            payload = {
                "struct_features": {
                    "visible_dim": expected_visible_dim,
                    "enabled_blocks": canonical_blocks,
                }
            }
        else:
            payload = {}
        summary_path.write_text(json.dumps(payload), encoding="utf-8")
        captured["output_dir"] = out_dir
        return out_dir

    monkeypatch.setattr(sample_cli, "run_from_config", _run)

    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "sample.toml"
    config_path.write_text("", encoding="utf-8")

    args = ["--config", str(config_path)]
    if cli_flag is not None:
        args.extend(["--struct-features", cli_flag])

    exit_code = sample_cli.main(args)
    assert exit_code == 0
    cfg = captured["config"]
    expected_enabled = list(enabled) if cli_flag else []
    assert cfg.struct_features.enabled == expected_enabled

    summary_path = captured["output_dir"] / "summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if expected_enabled:
        canonical_blocks = [
            block for block in ["sequence", "per_base", "msa"] if block in _canonical_enabled(expected_enabled)
        ]
        assert payload["struct_features"]["visible_dim"] == expected_visible_dim
        assert payload["struct_features"]["enabled_blocks"] == canonical_blocks
    else:
        assert "struct_features" not in payload
