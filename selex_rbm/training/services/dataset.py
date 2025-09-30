"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import logging

import torch

from selex_rbm.config import TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data import shared as shared_utils
from selex_rbm.data.shared import SplitLoadResult
from selex_rbm.data.struct_features import StructFeatureLayout, StructuralFeatureStore
from selex_rbm.data.augmented_dataset import FeatureAwareDataset
from selex_rbm.logging.struct_features import StructFeatureLogger
from selex_rbm.preprocess.struct_features import (
    CompositionSequenceBuilder,
    FeatureCache,
    ExternalPerBaseBuilder,
    LocarnaMsaBuilder,
    StructFeaturePipeline,
)
from selex_rbm.training.services.context import TrainingServicesContext


@dataclass
class DatasetArtifacts:
    """Dataset-related artefacts made available to other services."""

    dataset: RnaSeqBetaDataset
    train_indices: List[int]
    test_indices: List[int]
    train_sequences: Set[str]
    test_sequences: Set[str]
    D: int
    Q: int
    num_betas: int
    round_list: Sequence[int]
    split_metadata: Optional[shared_utils.SplitMetadata] = None
    split_report: Optional[shared_utils.ValidationReport] = None
    visible_dim: int | None = None
    feature_layout: Optional[StructFeatureLayout] = None
    struct_feature_summary: Optional[Dict[str, object]] = None
    struct_features: Optional[StructuralFeatureStore] = None


class DatasetService:
    """Prepare dataset resources for the service-based trainer path."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def build(self, context: TrainingServicesContext) -> DatasetArtifacts:
        cfg = self.config
        data_cfg = cfg.data

        dataset = self._load_dataset(data_cfg.data_dir)
        D = dataset.get_mode_length()
        Q = 4
        num_betas = dataset.get_num_betas()
        round_list = dataset.get_rounds_sorted()
        print(f"[INFO] round_list={round_list}, num_betas={num_betas}")

        split_result: SplitLoadResult = shared_utils.load_or_prepare_split(
            dataset,
            data_cfg.split_file,
            test_fraction=data_cfg.test_fraction,
            random_seed=data_cfg.split_seed,
        )
        split_metadata = split_result.metadata
        if split_metadata:
            print(
                f"[INFO] Split metadata -> seed={split_metadata.seed}, created_at={split_metadata.created_at}, "
                f"files={len(split_metadata.dataset_files)}"
            )
        if split_result.report.warnings:
            for warning in split_result.report.warnings:
                print(f"[WARN] shared-split: {warning}")

        train_indices = split_result.train_indices
        test_indices = split_result.test_indices

        def _indices_to_sequences(indices: Sequence[int]) -> Set[str]:
            seqs: Set[str] = set()
            for idx in indices:
                _, _, _, seq_id = dataset.get_full_record(idx)
                seqs.add(dataset.id_to_sequence(seq_id))
            return seqs

        train_sequences = _indices_to_sequences(train_indices)
        test_sequences = _indices_to_sequences(test_indices)

        struct_store = self._load_struct_features(context, dataset)
        feature_layout: Optional[StructFeatureLayout] = None
        struct_summary: Optional[Dict[str, object]] = None

        if struct_store is not None:
            base_dim = D * Q
            feature_layout = struct_store.get_layout()
            visible_dim = feature_layout.total_dim
            enabled_blocks = feature_layout.enabled_blocks
            cache_hit = bool(context.metadata.get("struct_feature_cache_hit")) if context.metadata else False
            struct_summary = {
                "enabled_blocks": enabled_blocks,
                "sequence_length": feature_layout.sequence_length,
                "per_base_states": feature_layout.per_base_states,
                "msa_tokens": feature_layout.msa_tokens,
                "visible_dim": visible_dim,
                "cache_hit": cache_hit,
                "parallel_backend": self.config.runtime.struct_features.parallel.backend,
                "parallel_workers": self.config.runtime.struct_features.parallel.max_workers,
            }
            payload_consensus = (context.metadata.get("struct_feature_consensus") if context.metadata else None)
            if payload_consensus:
                struct_summary["consensus"] = payload_consensus
            artifact_dir = context.metadata.get("artifact_dir") if context.metadata else None
            if artifact_dir:
                manifest_path = None
                if context.metadata and context.metadata.get("struct_feature_manifest"):
                    manifest_path = Path(context.metadata["struct_feature_manifest"])
                logger = StructFeatureLogger(
                    output_dir=Path(artifact_dir) / "struct_features",
                    enabled_blocks=enabled_blocks,
                    tool_versions=context.metadata.get("struct_feature_tool_versions") if context.metadata else None,
                    cache_manifest_path=manifest_path,
                    extra={
                        "input_files": context.metadata.get("struct_feature_input_files")
                        if context.metadata
                        else None,
                    },
                )
                struct_summary = logger.log(feature_layout, visible_dim=visible_dim, cache_hit=cache_hit)
                if payload_consensus:
                    struct_summary["consensus"] = payload_consensus
            dataset = FeatureAwareDataset(dataset, struct_store)
        else:
            visible_dim = D * Q

        return DatasetArtifacts(
            dataset=dataset,
            train_indices=train_indices,
            test_indices=test_indices,
            train_sequences=train_sequences,
            test_sequences=test_sequences,
            D=D,
            Q=Q,
            num_betas=num_betas,
            round_list=round_list,
            split_metadata=split_metadata,
            split_report=split_result.report,
            visible_dim=visible_dim,
            feature_layout=feature_layout,
            struct_feature_summary=struct_summary,
            struct_features=struct_store,
        )

    def _load_dataset(self, data_dir: str) -> RnaSeqBetaDataset:
        return RnaSeqBetaDataset(data_dir)

    def _load_struct_features(
        self,
        context: TrainingServicesContext,
        dataset: RnaSeqBetaDataset,
    ) -> Optional[StructuralFeatureStore]:
        struct_cfg = getattr(self.config.runtime, "struct_features", None)
        if struct_cfg is None or not struct_cfg.enabled:
            return None

        sequence_length = dataset.get_mode_length()
        base_dim = sequence_length * 4
        seq_ids = list(range(getattr(dataset, "num_seqs", len(dataset))))
        tool_versions = dict((context.metadata or {}).get("struct_feature_tool_versions", {}))
        input_files: Optional[List[str]] = None
        if hasattr(dataset, "get_source_files"):
            try:
                input_files = list(dataset.get_source_files())  # type: ignore[call-arg]
            except Exception:
                input_files = None

        cache_root = struct_cfg.cache_root or (context.metadata.get("struct_cache_root") if context.metadata else None)
        if cache_root is None:
            cache_root = Path("artifacts") / "struct_cache"
        cache_root_path = Path(cache_root).expanduser()

        builders: Mapping[str, Any]
        if context.metadata and "struct_feature_builders" in context.metadata:
            builders = context.metadata["struct_feature_builders"]
        else:
            builders = self._default_struct_feature_builders(dataset, struct_cfg, cache_root_path)
            if context.metadata is not None:
                context.metadata.setdefault("struct_feature_builders", builders)

        result_factory = None
        if context.metadata and "struct_feature_result_factory" in context.metadata:
            result_factory = context.metadata["struct_feature_result_factory"]

        pipeline = StructFeaturePipeline(
            config=struct_cfg,
            builders=builders,
            cache=FeatureCache(cache_root_path),
            result_factory=result_factory,
        )

        pipeline_result = pipeline.run(
            seq_ids,
            base_dim=base_dim,
            sequence_length=sequence_length,
            tool_versions=tool_versions,
            input_files=input_files,
        )

        payload = torch.load(pipeline_result.artifact_path, weights_only=False)
        payload_records = payload.get("records", {})
        payload_tool_versions = payload.get("tool_versions", tool_versions)
        payload_base_dim = int(payload.get("base_dim", base_dim))
        payload_seq_len = int(payload.get("sequence_length", sequence_length))
        payload_consensus = payload.get("consensus")

        struct_store = StructuralFeatureStore.from_records(
            base_dim=payload_base_dim,
            sequence_length=payload_seq_len,
            records=payload_records,
        )

        if context.metadata is not None:
            context.metadata["struct_feature_manifest"] = str(pipeline_result.manifest_path)
            context.metadata["struct_feature_cache_hit"] = bool(pipeline_result.cache_hit)
            context.metadata["struct_feature_tool_versions"] = dict(payload_tool_versions)
            context.metadata.setdefault("struct_feature_input_files", input_files or [])
            context.metadata.setdefault("struct_feature_enabled", list(struct_cfg.enabled))
            if payload_consensus:
                context.metadata["struct_feature_consensus"] = payload_consensus

        return struct_store

    def _default_struct_feature_builders(
        self,
        dataset: RnaSeqBetaDataset,
        struct_cfg,
        cache_root: Path,
    ) -> Mapping[str, Any]:
        """Instantiate default builders when tests or callers did not inject stubs."""

        canonical = {feature.replace("-", "_") for feature in struct_cfg.enabled}
        builders: Dict[str, Any] = {}

        if "sequence" in canonical:
            seq_builder = CompositionSequenceBuilder(dataset)
            builders["sequence"] = seq_builder
            builders["sequence_attributes"] = seq_builder

        if "per_base" in canonical:
            per_tools = struct_cfg.per_base_tools
            work_root = cache_root / "per_base_work"
            work_root.mkdir(parents=True, exist_ok=True)
            per_base_builder = ExternalPerBaseBuilder(
                dataset,
                cache_root=work_root,
                capr_cmd=per_tools.capr,
                rnafold_cmd=per_tools.rnafold,
                capr_args=per_tools.capr_args,
            )
            builders["per_base"] = per_base_builder

        if "msa" in canonical:
            msa_tools = struct_cfg.msa_tools
            env = msa_tools.build_env()
            mlocarna_cmd = msa_tools.mlocarna
            rnaalifold_cmd = msa_tools.rnaalifold
            rnafold_cmd = msa_tools.rnafold
            manifest_path = Path(msa_tools.manifest).expanduser() if msa_tools.manifest else None
            if msa_tools.bin_dir:
                bin_path = Path(msa_tools.bin_dir)
                if mlocarna_cmd == "mlocarna":
                    mlocarna_cmd = str(bin_path / "mlocarna")
                if rnaalifold_cmd == "RNAalifold":
                    rnaalifold_cmd = str(bin_path / "RNAalifold")
                if rnafold_cmd == "RNAfold":
                    rnafold_cmd = str(bin_path / "RNAfold")

            msa_builder = LocarnaMsaBuilder(
                dataset,
                cache_root=cache_root,
                mlocarna_cmd=mlocarna_cmd,
                rnaalifold_cmd=rnaalifold_cmd,
                rnafold_cmd=rnafold_cmd,
                threads=msa_tools.threads,
                mlocarna_args=msa_tools.mlocarna_args,
                env=env,
                manifest_path=manifest_path,
            )
            builders["msa"] = msa_builder

        return builders
logger = logging.getLogger(__name__)
