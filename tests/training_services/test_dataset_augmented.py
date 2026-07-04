from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.utils.data import DataLoader

from selex_rbm.config import TrainingConfig
from selex_rbm.data.shared import CountsTensorBundle, SplitLoadResult, ValidationReport
from selex_rbm.data.struct_features import CacheManifest, FeatureRecord
from selex_rbm.preprocess.struct_features.pipeline import StructPipelineResult
from selex_rbm.training.services.context import TrainingRunContext, TrainingServicesContext
from selex_rbm.training.services.dataset import DatasetArtifacts, DatasetService
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.resource_guard import VRAMDecision
from tests.fixtures.struct_feature_stubs import expected_visible_dim


class _MockDataset:
    def __init__(self) -> None:
        self.num_seqs = 2
        self.data_list = [(0, 0, 1.0), (1, 0, 1.0)]
        self.onehot_cpu = torch.eye(8, dtype=torch.float32)
        self.seq_id_cpu = torch.tensor([0, 1])
        self.bidx_cpu = torch.tensor([0, 0])
        self.weights_cpu = torch.tensor([1.0, 1.0])
        self._seqs = {0: "SEQ0", 1: "SEQ1"}

    def get_full_record(self, idx):
        return self.onehot_cpu[idx], 0, 1.0, idx

    def get_mode_length(self):
        return 2

    def get_num_betas(self):
        return 1

    def get_rounds_sorted(self):
        return [0]

    def to_gpu_tensors(self, device):
        return self.onehot_cpu, self.bidx_cpu, self.seq_id_cpu

    def id_to_sequence(self, seq_id: int) -> str:
        return self._seqs[seq_id]

    def get_source_files(self):
        return ["counts.csv"]

    def __len__(self) -> int:
        return len(self.data_list)


class _StubPipeline:
    instances: list["_StubPipeline"] = []

    def __init__(self, *, config, builders, cache, result_factory):
        self.config = config
        self.builders = builders
        self.cache = cache
        self.result_factory = result_factory
        self.calls = 0
        self.last_kwargs = {}
        _StubPipeline.instances.append(self)

    def run(
        self,
        seq_ids,
        *,
        base_dim,
        sequence_length,
        tool_versions,
        input_files=None,
    ):
        self.calls += 1
        self.last_kwargs = {
            "seq_ids": list(seq_ids),
            "base_dim": base_dim,
            "sequence_length": sequence_length,
            "tool_versions": dict(tool_versions),
            "input_files": list(input_files) if input_files is not None else None,
        }

        canon = {block.replace("-", "_") for block in self.config.enabled}
        enabled_blocks = [block for block in ["sequence", "per_base", "msa"] if block in canon]
        sequence_attr_dim = 2 if "sequence" in canon else 0
        per_base_states = 4 if "per_base" in canon else 0
        msa_tokens = 3 if "msa" in canon else 0
        records = {}
        consensus_map: dict[int, dict[str, float]] = {}
        for seq_id in range(len(seq_ids)):
            seq_attrs = (
                torch.tensor([0.1 * (seq_id + 1), 0.2 * (seq_id + 1)], dtype=torch.float32)
                if sequence_attr_dim
                else None
            )
            consensus = (
                {"structure": "((..))", "delta_g": -5.4, "sci": 0.92} if seq_id == 0 else None
            )
            if consensus is not None:
                consensus_map[seq_id] = consensus
            per_base_tensor = (
                torch.full((sequence_length, per_base_states), 0.5, dtype=torch.float32)
                if per_base_states
                else None
            )
            per_base_mask = (
                torch.zeros(sequence_length, dtype=torch.float32) if per_base_states else None
            )
            msa_tensor = (
                torch.full((sequence_length, msa_tokens), 0.25, dtype=torch.float32)
                if msa_tokens
                else None
            )
            msa_mask = (
                torch.zeros(sequence_length, dtype=torch.float32)
                if msa_tensor is not None
                else None
            )
            records[seq_id] = FeatureRecord(
                sequence_attrs=seq_attrs,
                per_base=per_base_tensor,
                per_base_mask=per_base_mask,
                msa=msa_tensor,
                msa_mask=msa_mask,
                consensus=consensus,
            )
        payload = {
            "layout": {
                "base_dim": base_dim,
                "sequence_length": sequence_length,
                "sequence_attr_dim": sequence_attr_dim,
                "per_base_states": per_base_states,
                "msa_tokens": msa_tokens,
                "mask_channels": 0,
                "enabled_blocks": enabled_blocks,
            },
            "records": records,
            "tool_versions": dict(tool_versions),
            "enabled_blocks": enabled_blocks,
            "sequence_length": sequence_length,
            "base_dim": base_dim,
            "input_files": list(input_files) if input_files is not None else [],
            "consensus": consensus_map,
            "metadata": {
                "sequence_attrs": {
                    "composition_dim": 0,
                    "cluster_dim": sequence_attr_dim,
                    "numeric_dim": 0,
                }
            },
            "include_base_one_hot": self.config.include_base_one_hot,
        }

        manifest = CacheManifest.build(
            toggles=list(self.config.enabled),
            tool_versions=dict(tool_versions),
            input_files=list(input_files) if input_files is not None else [],
            include_base_one_hot=self.config.include_base_one_hot,
        )
        cache_dir = self.cache.cache_root
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / "manifest.json"
        artifact_path = cache_dir / "features.pt"
        torch.save(payload, artifact_path)
        manifest.write(manifest_path)
        return StructPipelineResult(
            manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=False
        )


def _prepare_dataset_artifacts(
    monkeypatch,
    tmp_path: Path,
    *,
    include_base: bool = True,
    enabled: tuple[str, ...] = ("sequence",),
) -> tuple[TrainingConfig, TrainingServicesContext, DatasetArtifacts]:
    cfg = TrainingConfig()
    cfg.data.data_dir = "dummy"
    cfg.runtime.struct_features.enabled = list(enabled)
    cfg.runtime.struct_features.cache_root = None
    cfg.runtime.struct_features.include_base_one_hot = include_base

    service = DatasetService(cfg)

    monkeypatch.setattr(DatasetService, "_load_dataset", lambda self, data_dir: _MockDataset())
    _StubPipeline.instances.clear()
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.StructFeaturePipeline",
        _StubPipeline,
    )
    dummy_split = SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )
    monkeypatch.setattr(
        "selex_rbm.training.services.dataset.shared_utils.load_or_prepare_split",
        lambda *args, **kwargs: dummy_split,
    )

    context = TrainingServicesContext(config=cfg, device=torch.device("cpu"))
    context.metadata["artifact_dir"] = str(tmp_path / "artifacts")
    context.metadata["struct_feature_tool_versions"] = {"rnafold": "2.6.0"}

    artifacts: DatasetArtifacts = service.build(context)
    return cfg, context, artifacts


def test_dataset_service_invokes_struct_feature_pipeline(monkeypatch, tmp_path: Path):
    cfg, context, artifacts = _prepare_dataset_artifacts(monkeypatch, tmp_path)
    _ = cfg  # unused but kept for clarity

    assert _StubPipeline.instances, "StructFeaturePipeline should have been instantiated"
    stub = _StubPipeline.instances[0]
    assert stub.calls == 1
    assert artifacts.dataset.get_mode_length() == 2
    assert artifacts.visible_dim == 10
    assert artifacts.feature_layout.sequence_attr_dim == 2
    assert artifacts.struct_feature_summary["enabled_blocks"] == ["sequence"]
    assert artifacts.struct_feature_summary["visible_dim"] == 10
    assert artifacts.struct_feature_summary["include_base_one_hot"] is True
    summary_path = tmp_path / "artifacts" / "struct_features" / "struct_features.json"
    assert summary_path.exists()
    assert context.metadata["struct_feature_manifest"].endswith("manifest.json")
    assert context.metadata["struct_feature_cache_hit"] is False
    assert context.metadata["struct_feature_consensus"][0]["sci"] == 0.92
    assert artifacts.struct_feature_summary["consensus"][0]["structure"] == "((..))"

    metadata = artifacts.struct_feature_metadata
    assert metadata is not None
    seq_meta = metadata.get("sequence_attrs")
    assert seq_meta is not None
    assert seq_meta["composition_dim"] == 0
    assert seq_meta["cluster_dim"] == artifacts.feature_layout.sequence_attr_dim
    assert seq_meta["numeric_dim"] == 0


def test_dataset_service_drop_base_one_hot(monkeypatch, tmp_path: Path):
    cfg, context, artifacts = _prepare_dataset_artifacts(monkeypatch, tmp_path, include_base=False)

    assert artifacts.feature_layout.base_dim == 0
    assert artifacts.struct_feature_summary["include_base_one_hot"] is False
    assert artifacts.struct_feature_summary["visible_dim"] == expected_visible_dim(
        ["sequence"], include_base=False
    )

    payload = json.loads(
        (tmp_path / "artifacts" / "struct_features" / "struct_features.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["include_base_one_hot"] is False
    assert payload["visible_dim"] == expected_visible_dim(["sequence"], include_base=False)


def test_dataset_service_manifest_includes_msa_without_base(monkeypatch, tmp_path: Path) -> None:
    cfg, context, artifacts = _prepare_dataset_artifacts(
        monkeypatch,
        tmp_path,
        include_base=False,
        enabled=("sequence", "msa"),
    )

    _ = cfg  # config kept for parity with other tests

    assert artifacts.feature_layout.base_dim == 0
    assert artifacts.feature_layout.msa_tokens == 3

    summary = artifacts.struct_feature_summary
    assert summary["include_base_one_hot"] is False
    expected_dim = expected_visible_dim(["sequence", "msa"], include_base=False)
    assert summary["visible_dim"] == expected_dim
    assert artifacts.visible_dim == expected_dim

    manifest_path = context.metadata["struct_feature_manifest"]
    assert isinstance(manifest_path, str) and manifest_path.endswith("manifest.json")
    assert context.metadata["struct_feature_metadata"]["include_base_one_hot"] is False


def test_main_loop_writes_struct_feature_summary(monkeypatch, tmp_path: Path):
    cfg, context, artifacts = _prepare_dataset_artifacts(monkeypatch, tmp_path)

    cfg.main.epochs = 1
    cfg.main.batch_size = 2

    dummy_resources = SimpleNamespace(
        train_loader=None,
        test_loader=None,
        train_weights=torch.ones(1),
        test_weights=torch.ones(1),
        fallback_reason=None,
        gpu=None,
    )
    sampler_artifacts = SimpleNamespace(
        sampling_resources=dummy_resources,
        use_gpu_sampling=False,
        train_loader=None,
        test_loader=None,
        train_eval_loader=DataLoader([0], batch_size=1),
        test_eval_loader=DataLoader([0], batch_size=1),
        train_weights=torch.ones(1),
        test_weights=torch.ones(1),
        gpu_sampling=None,
        all_onehot=None,
        all_bidx=None,
        train_idx_tensor=None,
        test_idx_tensor=None,
        subset_recycling=False,
    )

    class _DummyGuard:
        def __init__(self) -> None:
            self.config = SimpleNamespace(chunk_candidates=None)

        def evaluate(self, **_: Any) -> VRAMDecision:
            return VRAMDecision(
                status="ok",
                chunk_size=None,
                reason="test",
                telemetry={},
            )

    class _DummyChunkBuilder:
        def build(self, indices, decision):
            _ = (indices, decision)
            return CountsTensorBundle(
                counts=torch.zeros(1),
                index_map={},
                metadata={"decision": decision.status},
            )

    reports_dir = tmp_path / "Result_mock" / "reports"
    diagnostics = DiagnosticsService(output_dir=reports_dir)
    main_loop = MainLoopService(
        config=cfg,
        diagnostics=diagnostics,
        vram_guard=_DummyGuard(),
        chunk_builder=_DummyChunkBuilder(),
        max_epochs=1,
    )

    dummy_split = SplitLoadResult(
        train_indices=[0],
        test_indices=[1],
        metadata=None,
        report=ValidationReport(passed=True, warnings=[], summary={}),
    )
    run_context = TrainingRunContext(
        device=torch.device("cpu"),
        dataset_ref=artifacts.dataset,
        split=dummy_split,
        vram_guard=_DummyGuard(),
        temperature_schedule=None,
    )

    summary = main_loop.run(run_context, artifacts, sampler_artifacts)  # type: ignore[arg-type]

    assert "struct_features" in summary
    summary_path = reports_dir / "summary.json"
    assert summary_path.exists()
    written = json.loads(summary_path.read_text(encoding="utf-8"))
    assert (
        written["struct_features"]["visible_dim"] == artifacts.struct_feature_summary["visible_dim"]
    )
