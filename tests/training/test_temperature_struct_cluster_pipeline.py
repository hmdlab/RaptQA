from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selex_rbm.data.shared import SplitLoadResult, ValidationReport
from selex_rbm.eval import EvalRunConfig, run_from_config as run_eval_from_config
from selex_rbm.eval.engine import EvaluationResult
from selex_rbm.qubo.config import QuboRunConfig, SolverConfig
from selex_rbm.qubo.engine import QuboEngine
from selex_rbm.sampling import SampleRunConfig, run_from_config as run_sample_from_config
from selex_rbm.sampling.engine import SamplingResult
from selex_rbm.training.config import load_training_config
from selex_rbm.training.services import run_trainer_with_services

from tests.fixtures.struct_feature_stubs import MockDataset, StubPipeline, expected_visible_dim


@pytest.fixture(autouse=True)
def _clear_stub_pipeline() -> None:
    StubPipeline.instances.clear()
    yield
    StubPipeline.instances.clear()


@pytest.fixture
def _stub_split() -> SplitLoadResult:
    return SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )


def test_temperature_struct_cluster_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, _stub_split: SplitLoadResult) -> None:
    cfg = load_training_config("config/reference/rapt3_struct_clusters.toml")

    cfg.runtime.use_trainer_services = True
    cfg.runtime.device = "cpu"
    cfg.runtime.save_config_copy = False

    struct_cfg = cfg.runtime.struct_features
    struct_cfg.cache_root = str(tmp_path / "cache")
    struct_cfg.include_base_one_hot = False
    struct_cfg.msa_tools.manifest = str(tmp_path / "manifests" / "struct_clusters_manifest.json")

    manifest_path = Path(struct_cfg.msa_tools.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "sequence_length": 2,
        "include_base_one_hot": False,
        "clusters": [
            {"cluster_id": "0001", "seq_ids": [0, 1], "alignment_path": "alignment.aln"}
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    split_path = data_dir / "split.json"
    split_path.write_text("{}", encoding="utf-8")

    cfg.data.data_dir = str(data_dir)
    cfg.data.split_file = str(split_path)
    cfg.pretrain.enable_E = False
    cfg.pretrain.enable_G = False
    cfg.pretrain.epochs_E = 0
    cfg.pretrain.epochs_G = 0
    cfg.main.epochs = 1
    cfg.main.batch_size = 2
    cfg.main.use_gpu_sampling = False

    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.DatasetService._load_dataset",
        lambda self, data_path: MockDataset(),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        StubPipeline,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *_, **__: _stub_split,
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.sampler.SamplerService.prepare",
        lambda self, context, artifacts: SimpleNamespace(use_gpu_sampling=False),
    )

    def _run_main_loop(self, run_context, dataset_artifacts, sampler_artifacts):
        self.diagnostics.start_run(run_context, dataset_artifacts, sampler_artifacts)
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

    result_dir = tmp_path / "Result_temperature_struct"
    summary = run_trainer_with_services(cfg, output_dir=result_dir)

    assert len(StubPipeline.instances) == 1
    assert "struct_features" in summary
    struct_summary = summary["struct_features"]
    assert struct_summary["include_base_one_hot"] is False
    assert struct_summary["enabled_blocks"] == ["sequence", "per_base", "msa"]
    expected_dim = expected_visible_dim(struct_cfg.enabled, include_base=False)
    assert struct_summary["visible_dim"] == expected_dim

    struct_log = result_dir / "struct_features" / "struct_features.json"
    assert struct_log.exists()
    log_payload = json.loads(struct_log.read_text(encoding="utf-8"))
    assert log_payload["include_base_one_hot"] is False

    eval_struct_cfg = copy.deepcopy(struct_cfg)
    eval_output = tmp_path / "evaluation"
    eval_output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = tmp_path / "ckpt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    single_ckpt = checkpoint_dir / "checkpoint_epoch_0.pth"
    single_ckpt.write_text("stub", encoding="utf-8")

    class RecordingEvalEngine:
        records: list[EvalRunConfig] = []
        base_dir: Path = eval_output

        def __init__(self, config: EvalRunConfig) -> None:
            self.config = config

        def run(self) -> EvaluationResult:
            RecordingEvalEngine.records.append(self.config)
            assert self.config.struct_features.include_base_one_hot is False
            assert set(self.config.struct_features.enabled) == {"sequence", "per_base", "msa"}
            output_dir = RecordingEvalEngine.base_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            summary_path = self.config.summary_path or (output_dir / "evaluation_summary.txt")
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps({"visible_dim": expected_dim}), encoding="utf-8")
            return EvaluationResult(output_dir=output_dir, summary_path=summary_path)

    monkeypatch.setattr(
        "selex_rbm.eval.engine.EvaluationEngine",
        RecordingEvalEngine,
    )
    monkeypatch.setattr(
        "selex_rbm.eval.EvaluationEngine",
        RecordingEvalEngine,
    )

    eval_cfg = EvalRunConfig(
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        epoch=0,
        single_checkpoint=single_ckpt,
        split_json=split_path,
        output_dir=eval_output,
        summary_path=eval_output / "evaluation_summary.txt",
        struct_features=eval_struct_cfg,
        compute_ais=False,
        weighted_stats=False,
        unweighted_stats=False,
    )

    eval_dir = run_eval_from_config(eval_cfg)
    assert eval_dir == eval_output
    assert (eval_output / "evaluation_summary.txt").exists()
    assert RecordingEvalEngine.records

    sample_struct_cfg = copy.deepcopy(struct_cfg)
    sample_output = tmp_path / "artifacts" / "struct_cache" / "rapt3" / "samples" / "20251004"

    class RecordingSamplingEngine:
        records: list[SampleRunConfig] = []
        default_dir: Path = sample_output

        def __init__(self, config: SampleRunConfig) -> None:
            self.config = config

        def run(self) -> SamplingResult:
            RecordingSamplingEngine.records.append(self.config)
            assert self.config.struct_features.include_base_one_hot is False
            assert set(self.config.struct_features.enabled) == {"sequence", "per_base", "msa"}
            output_dir = self.config.output_dir or RecordingSamplingEngine.default_dir
            output_dir.mkdir(parents=True, exist_ok=True)
            csv_path = output_dir / "samples.csv"
            csv_path.write_text("sequence,count\nAA,1\n", encoding="utf-8")
            metadata_path = output_dir / "metadata.json"
            metadata_path.write_text(json.dumps({"visible_dim": expected_dim}), encoding="utf-8")
            summary_path = output_dir / "summary.json"
            summary_path.write_text(json.dumps({"include_base_one_hot": False}), encoding="utf-8")
            return SamplingResult(
                output_dir=output_dir,
                csv_path=csv_path,
                metadata_path=metadata_path,
                summary_path=summary_path,
            )

    monkeypatch.setattr(
        "selex_rbm.sampling.engine.SamplingEngine",
        RecordingSamplingEngine,
    )
    monkeypatch.setattr(
        "selex_rbm.sampling.SamplingEngine",
        RecordingSamplingEngine,
    )

    sample_cfg = SampleRunConfig(
        data_dir=data_dir,
        checkpoint_dir=checkpoint_dir,
        epoch=0,
        num_samples=8,
        top_x=2,
        top_y=2,
        burn_in=5,
        output_dir=sample_output,
        struct_features=sample_struct_cfg,
        sampler_mode="gibbs",
    )

    sample_dir = run_sample_from_config(sample_cfg)
    assert sample_dir == sample_output
    assert (sample_output / "samples.csv").exists()
    assert RecordingSamplingEngine.records


@pytest.mark.parametrize(
    "mode, env_var",
    [
        ("sqbm", "AMPLIFY_TOKEN_SQBM"),
        ("fixstars", "AMPLIFY_TOKEN_FIXSTARS"),
        ("fujitsu-da4", "AMPLIFY_TOKEN_FUJITSU_DA"),
    ],
)
def test_qubo_solver_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, env_var: str) -> None:
    for var in (
        "AMPLIFY_TOKEN",
        "AMPLIFY_TOKEN_SQBM",
        "AMPLIFY_TOKEN_FIXSTARS",
        "AMPLIFY_TOKEN_FUJITSU_DA",
        "AMPLIFY_TOKEN_DA",
    ):
        monkeypatch.delenv(var, raising=False)

    token_value = f"integration-token-{mode}"
    monkeypatch.setenv(env_var, token_value)

    cfg = QuboRunConfig(
        data_dir=tmp_path,
        checkpoint_dir=tmp_path,
        epoch=0,
        solver=SolverConfig(mode=mode, token=None),
    )

    engine = QuboEngine(cfg)
    resolved = engine._resolve_config()

    assert resolved.solver.token == token_value
    assert resolved.solver.token_source == f"env:{env_var}"
    assert resolved.output_dir is not None
    assert resolved.output_dir.exists()
