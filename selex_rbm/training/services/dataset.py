"""Dataset service for the modular trainer."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, cast

import logging

import torch

from selex_rbm.config import StructFeatureConfig, TrainingConfig
from selex_rbm.data import RnaSeqBetaDataset, SplitMetadata
from selex_rbm.data import shared as shared_utils
from selex_rbm.data.shared import CountsTensorBundle, SplitLoadResult
from selex_rbm.data.struct_features import (
    FeatureRecord,
    StructFeatureLayout,
    StructuralFeatureStore,
    load_feature_payload,
)
from selex_rbm.data.struct_metrics import compute_dot_bracket_metrics
from selex_rbm.data.augmented_dataset import FeatureAwareDataset
from selex_rbm.logging.struct_features import StructFeatureLogger
from selex_rbm.preprocess.struct_features import (
    CompositionSequenceBuilder,
    FeatureCache,
    SequenceAttributeBuilder,
    ExternalPerBaseBuilder,
    LocarnaMsaBuilder,
    StructFeaturePipeline,
)
from selex_rbm.preprocess.struct_features.dot_bracket import (
    DotBracketAlphabet,
    DotBracketFeatureBuilder,
    RNAfoldDotBracketBuilder,
)
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.training.services.context import TrainingServicesContext
from selex_rbm.training.services.resource_guard import VRAMDecision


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
    split_metadata: Optional[SplitMetadata] = None
    split_report: Optional[shared_utils.ValidationReport] = None
    visible_dim: int | None = None
    feature_layout: Optional[StructFeatureLayout] = None
    struct_feature_summary: Optional[Dict[str, object]] = None
    struct_features: Optional[StructuralFeatureStore] = None
    struct_feature_metadata: Optional[Dict[str, object]] = None
    counts_bundle: Optional[CountsTensorBundle] = None
    counts_decision: Optional[VRAMDecision] = None
    train_counts_map: Optional[torch.Tensor] = None
    test_counts_map: Optional[torch.Tensor] = None
    round_weight_train: Optional[List[float]] = None
    round_weight_test: Optional[List[float]] = None


class _CombinedSequenceBuilder:
    """Compose composition-based and metadata-based sequence features."""

    def __init__(
        self,
        dataset: RnaSeqBetaDataset,
        metadata: Dict[int, Dict[str, object]],
        optional_metrics: Sequence[str],
    ) -> None:
        self._composition = CompositionSequenceBuilder(dataset)
        required_metrics = ["cluster_id"]
        self._attributes = SequenceAttributeBuilder(
            metadata=metadata,
            required_metrics=required_metrics,
            optional_metrics=optional_metrics,
        )

    def build(
        self,
        seq_ids: Sequence[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        composition = self._composition.build(seq_ids, context=context)
        attributes = self._attributes.build(seq_ids, context=context)
        results: Dict[int, FeatureRecord] = {}

        comp_dim: int = 0
        for seq_id in seq_ids:
            seq_id_int = int(seq_id)
            comp_record = composition.get(seq_id_int)
            attr_record = attributes.get(seq_id_int)
            parts = []
            if comp_record and comp_record.sequence_attrs is not None:
                parts.append(comp_record.sequence_attrs)
                if comp_dim == 0:
                    comp_dim = int(comp_record.sequence_attrs.numel())
            if attr_record and attr_record.sequence_attrs is not None:
                parts.append(attr_record.sequence_attrs)
            if not parts:
                continue
            vector = torch.cat(parts) if len(parts) > 1 else parts[0]
            results[seq_id_int] = FeatureRecord(sequence_attrs=vector)

        if context is not None:
            meta = context.metadata.setdefault("sequence_attrs", {})
            meta.setdefault("composition_dim", comp_dim)
            meta.setdefault("cluster_dim", self._attributes.cluster_dim)
            meta.setdefault("numeric_dim", self._attributes.total_numeric_dim)

        return results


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
            cast(str, data_cfg.split_file),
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

        counts_bundle: Optional[CountsTensorBundle] = None
        counts_decision: Optional[VRAMDecision] = None
        train_counts_map: Optional[torch.Tensor] = None
        test_counts_map: Optional[torch.Tensor] = None
        round_weight_train: List[float] = [0.0] * num_betas
        round_weight_test: List[float] = [0.0] * num_betas

        try:
            counts_bundle = shared_utils.counts_tensor(
                dataset,
                indices=list(range(len(dataset))),
                device=context.device,
            )
            counts_decision = VRAMDecision(
                status="cpu" if context.device.type != "cuda" else "ok",
                chunk_size=None,
                reason="dataset_service",
                telemetry={"device": str(context.device), "requested_mib": 0},
            )
            train_counts_map = torch.zeros_like(counts_bundle.counts)
            test_counts_map = torch.zeros_like(counts_bundle.counts)
            for idx in train_indices:
                _, bidx, rc, seq_id = dataset.get_full_record(idx)
                train_counts_map[int(bidx), int(seq_id)] += float(rc)
                round_weight_train[int(bidx)] += float(rc)
            for idx in test_indices:
                _, bidx, rc, seq_id = dataset.get_full_record(idx)
                test_counts_map[int(bidx), int(seq_id)] += float(rc)
                round_weight_test[int(bidx)] += float(rc)
        except Exception:
            counts_bundle = None
            counts_decision = None
            train_counts_map = None
            test_counts_map = None
            round_weight_train = [0.0] * num_betas
            round_weight_test = [0.0] * num_betas

        struct_store, struct_metadata = self._load_struct_features(context, dataset)
        feature_layout: Optional[StructFeatureLayout] = None
        struct_summary: Optional[Dict[str, object]] = None

        if struct_store is not None:
            feature_layout = struct_store.get_layout()
            visible_dim = feature_layout.total_dim
            enabled_blocks = feature_layout.enabled_blocks
            cache_hit = (
                bool(context.metadata.get("struct_feature_cache_hit"))
                if context.metadata
                else False
            )
            include_base_flag = bool(
                (struct_metadata or {}).get(
                    "include_base_one_hot",
                    getattr(self.config.runtime.struct_features, "include_base_one_hot", True),
                )
            )
            struct_summary = {
                "enabled_blocks": enabled_blocks,
                "sequence_length": feature_layout.sequence_length,
                "per_base_states": feature_layout.per_base_states,
                "msa_tokens": feature_layout.msa_tokens,
                "dot_bracket_tokens": feature_layout.dot_bracket_tokens,
                "mask_channels": feature_layout.mask_channels,
                "visible_dim": visible_dim,
                "cache_hit": cache_hit,
                "include_base_one_hot": include_base_flag,
                "parallel_backend": self.config.runtime.struct_features.parallel.backend,
                "parallel_workers": self.config.runtime.struct_features.parallel.max_workers,
            }
            seq_total_attr = getattr(dataset, "num_seqs", None)
            if seq_total_attr is not None:
                seq_total = int(seq_total_attr)
            else:
                try:
                    seq_total = len(dataset)
                except TypeError:
                    seq_total = feature_layout.sequence_length
            dot_metrics = compute_dot_bracket_metrics(
                struct_store,
                sequence_ids=range(max(0, seq_total)),
            )
            struct_summary["dot_bracket_consistency"] = dot_metrics
            if struct_metadata and struct_metadata.get("sequence_attrs"):
                struct_summary["sequence_attrs"] = struct_metadata["sequence_attrs"]
            payload_consensus = (
                context.metadata.get("struct_feature_consensus") if context.metadata else None
            )
            if payload_consensus:
                struct_summary["consensus"] = payload_consensus
            dot_meta_context = None
            if context.metadata:
                dot_meta_context = (context.metadata.get("struct_feature_metadata") or {}).get(
                    "dot_bracket"
                )
            if dot_meta_context:
                struct_summary["dot_bracket"] = {
                    "source": dot_meta_context.get("source", "unknown"),
                    "fasta_path": dot_meta_context.get("fasta_path"),
                }
            artifact_dir = context.metadata.get("artifact_dir") if context.metadata else None
            if artifact_dir:
                manifest_path = None
                if context.metadata and context.metadata.get("struct_feature_manifest"):
                    manifest_path = Path(context.metadata["struct_feature_manifest"])
                logger = StructFeatureLogger(
                    output_dir=Path(artifact_dir) / "struct_features",
                    enabled_blocks=enabled_blocks,
                    tool_versions=(
                        context.metadata.get("struct_feature_tool_versions")
                        if context.metadata
                        else None
                    ),
                    cache_manifest_path=manifest_path,
                    extra={
                        "input_files": (
                            context.metadata.get("struct_feature_input_files")
                            if context.metadata
                            else None
                        ),
                        "include_base_one_hot": include_base_flag,
                    },
                )
                struct_summary = logger.log(
                    feature_layout, visible_dim=visible_dim, cache_hit=cache_hit
                )
                if payload_consensus:
                    struct_summary["consensus"] = payload_consensus
                if dot_meta_context:
                    struct_summary["dot_bracket"] = {
                        "source": dot_meta_context.get("source", "unknown"),
                        "fasta_path": dot_meta_context.get("fasta_path"),
                    }
                struct_summary["dot_bracket_consistency"] = dot_metrics
            dataset = cast(RnaSeqBetaDataset, FeatureAwareDataset(dataset, struct_store))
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
            struct_feature_metadata=(struct_metadata or {}) if struct_store is not None else None,
            counts_bundle=counts_bundle,
            counts_decision=counts_decision,
            train_counts_map=train_counts_map,
            test_counts_map=test_counts_map,
            round_weight_train=round_weight_train,
            round_weight_test=round_weight_test,
        )

    def _load_dataset(self, data_dir: str) -> RnaSeqBetaDataset:
        return RnaSeqBetaDataset(data_dir)

    def _load_struct_features(
        self,
        context: TrainingServicesContext,
        dataset: RnaSeqBetaDataset,
    ) -> Tuple[Optional[StructuralFeatureStore], Optional[Dict[str, Any]]]:
        struct_cfg = getattr(self.config.runtime, "struct_features", None)
        if struct_cfg is None or not struct_cfg.enabled:
            return None, None

        sequence_length = dataset.get_mode_length()
        include_base = getattr(struct_cfg, "include_base_one_hot", True)
        base_dim = sequence_length * 4 if include_base else 0
        seq_ids = list(range(getattr(dataset, "num_seqs", len(dataset))))
        tool_versions = dict((context.metadata or {}).get("struct_feature_tool_versions", {}))
        input_files: Optional[List[str]] = None
        if hasattr(dataset, "get_source_files"):
            try:
                input_files = list(dataset.get_source_files())
            except Exception:
                input_files = None

        canonical_features = {feature.replace("-", "_") for feature in struct_cfg.enabled}

        # Guard: avoid duplicating base one-hot in visible units.
        # If the global flag already includes base one-hot, and the dot-bracket
        # block is configured to concatenate base one-hot inside its own tensor,
        # the base signal would be injected twice. Treat this as a configuration
        # error so callers can fix configs early.
        if include_base and "dot_bracket" in canonical_features:
            try:
                concat_in_dot = bool(struct_cfg.dot_bracket.concat_base_one_hot)
            except Exception:
                concat_in_dot = False
            if concat_in_dot:
                raise ValueError(
                    "Invalid struct feature configuration: include_base_one_hot=true and "
                    "dot_bracket.concat_base_one_hot=true would duplicate base one-hot in the visible units. "
                    "Set exactly one of them to true."
                )
        dot_bracket_paths: List[str] = []
        dot_bracket_source = None
        if "dot_bracket" in canonical_features:
            dot_bracket_source = struct_cfg.dot_bracket.source or "aptamer_runner"
            tool_versions.setdefault("dot_bracket_source", dot_bracket_source)
            if struct_cfg.dot_bracket.fasta:
                dot_path = Path(struct_cfg.dot_bracket.fasta).expanduser()
                dot_bracket_paths.append(str(dot_path))

        cache_root = struct_cfg.cache_root or (
            context.metadata.get("struct_cache_root") if context.metadata else None
        )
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

        combined_inputs: Optional[List[str]]
        if input_files is None:
            combined_inputs = dot_bracket_paths if dot_bracket_paths else None
        else:
            combined_inputs = list(input_files)
            combined_inputs.extend(dot_bracket_paths)

        pipeline_result = pipeline.run(
            seq_ids,
            base_dim=base_dim,
            sequence_length=sequence_length,
            tool_versions=tool_versions,
            input_files=combined_inputs,
        )

        payload = load_feature_payload(pipeline_result.artifact_path)
        payload_records = payload.get("records", {})
        payload_tool_versions = payload.get("tool_versions", tool_versions)
        payload_base_dim = int(payload.get("base_dim", base_dim))
        payload_seq_len = int(payload.get("sequence_length", sequence_length))
        payload_include_base = bool(payload.get("include_base_one_hot", include_base))
        payload_consensus = payload.get("consensus")
        payload_metadata = payload.get("metadata")
        if payload_metadata is None:
            payload_metadata = {}
        else:
            payload_metadata = dict(payload_metadata)
        seq_meta = payload_metadata.setdefault("sequence_attrs", {})
        seq_meta.setdefault("composition_dim", 0)
        seq_meta.setdefault("cluster_dim", 0)
        seq_meta.setdefault("numeric_dim", 0)
        payload_metadata["include_base_one_hot"] = payload_include_base

        struct_store = StructuralFeatureStore.from_records(
            base_dim=payload_base_dim,
            sequence_length=payload_seq_len,
            records=payload_records,
        )

        if context.metadata is not None:
            context.metadata["struct_feature_manifest"] = str(pipeline_result.manifest_path)
            context.metadata["struct_feature_cache_hit"] = bool(pipeline_result.cache_hit)
            context.metadata["struct_feature_tool_versions"] = dict(payload_tool_versions)
            context.metadata.setdefault("struct_feature_input_files", combined_inputs or [])
            context.metadata.setdefault("struct_feature_enabled", list(struct_cfg.enabled))
            context.metadata["struct_feature_include_base"] = payload_include_base
            if payload_consensus:
                context.metadata["struct_feature_consensus"] = payload_consensus
            if payload_metadata:
                context.metadata["struct_feature_metadata"] = payload_metadata
                if dot_bracket_source is not None:
                    dot_meta = context.metadata["struct_feature_metadata"].setdefault(
                        "dot_bracket", {}
                    )
                    dot_meta.setdefault("source", dot_bracket_source)
                    if dot_bracket_paths:
                        dot_meta.setdefault("fasta_path", dot_bracket_paths[0])

        return struct_store, payload_metadata

    def _load_sequence_metadata(
        self,
        dataset: RnaSeqBetaDataset,
        struct_cfg: StructFeatureConfig,
        cache_root: Path,
    ) -> Dict[int, Dict[str, object]]:
        num_seqs = getattr(dataset, "num_seqs", len(dataset))
        metadata: Dict[int, Dict[str, object]] = {
            seq_id: {"cluster_id": "unknown"} for seq_id in range(num_seqs)
        }

        manifest_path = getattr(struct_cfg.msa_tools, "manifest", None)
        if manifest_path:
            path = Path(manifest_path).expanduser()
            if not path.exists():
                path = (cache_root / manifest_path).expanduser()
            if path.exists():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    payload = {}
                for cluster in payload.get("clusters", []):
                    cluster_id = str(cluster.get("cluster_id", "unknown"))
                    for seq_idx in cluster.get("seq_ids", []) or []:
                        try:
                            seq_id = int(seq_idx)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= seq_id < num_seqs:
                            metadata.setdefault(seq_id, {"cluster_id": "unknown"})[
                                "cluster_id"
                            ] = cluster_id
        optional_keys = [key for key in struct_cfg.optional_metrics if key != "cluster_id"]
        if optional_keys:
            for record in metadata.values():
                for key in optional_keys:
                    record.setdefault(key, 0.0)
        return metadata

    def _load_dot_bracket_mapping(
        self,
        dataset: RnaSeqBetaDataset,
        struct_cfg: StructFeatureConfig,
    ) -> Tuple[Dict[int, str], DotBracketAlphabet]:
        cfg = struct_cfg.dot_bracket
        if not cfg.fasta:
            raise ValueError("Dot-bracket fasta must be provided when dot_bracket block is enabled")
        fasta_path = Path(cfg.fasta).expanduser()
        if not fasta_path.is_file():
            raise ValueError(f"Dot-bracket fasta {fasta_path} is not a file")

        seq_to_structure: Dict[str, str] = {}
        alphabet_chars: set[str] = set()
        with fasta_path.open("r", encoding="utf-8") as handle:
            sequence: Optional[str] = None
            structure: Optional[str] = None
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if sequence is not None and structure is not None:
                        seq_to_structure[sequence] = structure
                        alphabet_chars.update(structure)
                    sequence = None
                    structure = None
                    continue
                if sequence is None:
                    sequence = line.upper().replace("T", "U")
                elif structure is None:
                    structure = line.strip()
                if sequence is not None and structure is not None:
                    seq_to_structure[sequence] = structure
                    alphabet_chars.update(structure)
                    sequence = None
                    structure = None
            if sequence is not None and structure is not None:
                seq_to_structure[sequence] = structure
                alphabet_chars.update(structure)

        if not seq_to_structure:
            raise ValueError("Dot-bracket fasta did not yield any structures")

        mapping: Dict[int, str] = {}
        num_sequences = getattr(dataset, "num_seqs", len(dataset))
        for seq_id in range(num_sequences):
            seq_raw = dataset.id_to_sequence(seq_id)
            seq_norm = str(seq_raw).strip().upper().replace("T", "U")
            structure = seq_to_structure.get(seq_norm)
            if structure is None:
                raise KeyError(f"Dot-bracket structure missing for sequence {seq_raw}")
            mapping[seq_id] = structure

        if cfg.alphabet:
            tokens: List[str] = []
            seen: set[str] = set()
            for token in cfg.alphabet:
                if token not in seen:
                    seen.add(token)
                    tokens.append(token)
            alphabet = DotBracketAlphabet(tokens=tokens)
        else:
            alphabet = DotBracketAlphabet(tokens=sorted(alphabet_chars))
        return mapping, alphabet

    def _default_struct_feature_builders(
        self,
        dataset: RnaSeqBetaDataset,
        struct_cfg: StructFeatureConfig,
        cache_root: Path,
    ) -> Mapping[str, Any]:
        """Instantiate default builders when tests or callers did not inject stubs."""

        canonical = {feature.replace("-", "_") for feature in struct_cfg.enabled}
        builders: Dict[str, Any] = {}

        if "sequence" in canonical:
            metadata = self._load_sequence_metadata(dataset, struct_cfg, cache_root)
            seq_builder = _CombinedSequenceBuilder(dataset, metadata, struct_cfg.optional_metrics)
            builders["sequence"] = seq_builder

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
                prefix=getattr(struct_cfg.sequence_context, "prefix", None),
                suffix=getattr(struct_cfg.sequence_context, "suffix", None),
            )
            builders["msa"] = msa_builder

        if "dot_bracket" in canonical:
            dot_source = struct_cfg.dot_bracket.source or "aptamer_runner"
            concat_base = bool(struct_cfg.dot_bracket.concat_base_one_hot)
            sequence_fetcher = dataset.id_to_sequence if concat_base else None
            if dot_source == "rnafold":
                rnafold_cmd = struct_cfg.per_base_tools.rnafold
                builders["dot_bracket"] = RNAfoldDotBracketBuilder(
                    dataset,
                    sequence_length=dataset.get_mode_length(),
                    rnafold_cmd=rnafold_cmd,
                    concat_base_one_hot=concat_base,
                    prefix=getattr(struct_cfg.sequence_context, "prefix", None),
                    suffix=getattr(struct_cfg.sequence_context, "suffix", None),
                )
            else:
                mapping, alphabet = self._load_dot_bracket_mapping(dataset, struct_cfg)
                fasta_path = None
                if struct_cfg.dot_bracket.fasta:
                    fasta_path = str(Path(struct_cfg.dot_bracket.fasta).expanduser())
                builders["dot_bracket"] = DotBracketFeatureBuilder(
                    sequence_length=dataset.get_mode_length(),
                    seq_to_structure=mapping,
                    alphabet=alphabet,
                    source=dot_source,
                    fasta_path=fasta_path,
                    concat_base_one_hot=concat_base,
                    sequence_fetcher=sequence_fetcher,
                )

        return builders


logger = logging.getLogger(__name__)
