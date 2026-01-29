"""Pipeline for assembling structural features with caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data.struct_features import CacheManifest, FeatureRecord, StructuralFeatureStore
from selex_rbm.preprocess.struct_features.command_runner import StructFeatureCommandRunner
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext


@dataclass(frozen=True)
class StructPipelineResult:
    manifest_path: Path
    artifact_path: Path
    cache_hit: bool


class FeatureCache:
    """Resolve cache locations for structural feature artefacts."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = Path(cache_root)

    def resolve_paths(self, cache_key: str) -> tuple[Path, Path]:
        cache_dir = self.cache_root / cache_key
        manifest_path = cache_dir / "manifest.json"
        artifact_path = cache_dir / "features.pt"
        return manifest_path, artifact_path

    def has(self, cache_key: str) -> bool:
        manifest_path, artifact_path = self.resolve_paths(cache_key)
        if not artifact_path.exists():
            return False
        return CacheManifest.validate(manifest_path, expected_key=cache_key)


class StructFeaturePipeline:
    """Run structural feature builders and persist cached outputs."""

    def __init__(
        self,
        *,
        config: StructFeatureConfig,
        builders: Mapping[str, Any],
        cache: FeatureCache,
        result_factory: Any = None,
        command_runner: Optional[StructFeatureCommandRunner] = None,
    ) -> None:
        self.config = config
        self.builders = dict(builders)
        self.cache = cache
        self.result_factory = result_factory
        self.command_runner = command_runner or StructFeatureCommandRunner(
            default_timeout=getattr(config, "command_timeout_seconds", None)
        )

    def _canonical_enabled(self) -> list[str]:
        return [name.replace("-", "_") for name in self.config.enabled]

    def _merge_record(self, base: FeatureRecord | None, update: FeatureRecord) -> FeatureRecord:
        if base is None:
            return update

        def _choose(current, new, label: str):
            if current is not None and new is not None:
                raise ValueError(f"Duplicate feature field '{label}' encountered")
            return new if new is not None else current

        return FeatureRecord(
            sequence_attrs=_choose(base.sequence_attrs, update.sequence_attrs, "sequence_attrs"),
            per_base=_choose(base.per_base, update.per_base, "per_base"),
            per_base_mask=_choose(base.per_base_mask, update.per_base_mask, "per_base_mask"),
            msa=_choose(base.msa, update.msa, "msa"),
            msa_mask=_choose(base.msa_mask, update.msa_mask, "msa_mask"),
            dot_bracket=_choose(base.dot_bracket, update.dot_bracket, "dot_bracket"),
            dot_bracket_mask=_choose(
                base.dot_bracket_mask, update.dot_bracket_mask, "dot_bracket_mask"
            ),
            consensus=_choose(base.consensus, update.consensus, "consensus"),
        )

    def run(
        self,
        seq_ids: Sequence[int],
        *,
        base_dim: int,
        sequence_length: int,
        tool_versions: Mapping[str, str],
        input_files: Sequence[str] | None = None,
    ) -> StructPipelineResult:
        canonical = self._canonical_enabled()
        manifest = CacheManifest.build(
            toggles=list(self.config.enabled),
            tool_versions=dict(tool_versions),
            input_files=list(input_files) if input_files is not None else [],
            include_base_one_hot=self.config.include_base_one_hot,
        )
        manifest_path, artifact_path = self.cache.resolve_paths(manifest.cache_key)

        if self.cache.has(manifest.cache_key):
            return StructPipelineResult(
                manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=True
            )

        context = StructFeatureBuildContext(
            config=self.config,
            command_runner=self.command_runner,
            cache_root=self.cache.cache_root,
            tool_versions=dict(tool_versions),
            sequence_length=int(sequence_length),
            num_sequences=len(seq_ids),
            input_files=list(input_files) if input_files is not None else None,
        )

        ordered_blocks = [
            block
            for block in ["sequence", "per_base", "msa", "dot_bracket"]
            if block in set(canonical)
        ]

        records: Dict[int, FeatureRecord] = {}
        for block in ordered_blocks:
            builder = self.builders.get(block)
            if builder is None:
                continue
            built = builder.build(seq_ids, context=context)
            for seq_id, record in built.items():
                records[int(seq_id)] = self._merge_record(records.get(int(seq_id)), record)

        store = StructuralFeatureStore.from_records(
            base_dim=int(base_dim),
            sequence_length=int(sequence_length),
            records=records,
        )
        layout = store.get_layout()

        enabled_blocks = layout.enabled_blocks
        if not enabled_blocks and canonical:
            enabled_blocks = ordered_blocks

        metadata = dict(context.metadata) if context.metadata else {}
        metadata.setdefault("include_base_one_hot", self.config.include_base_one_hot)

        payload: Dict[str, Any] = {
            "layout": layout.to_dict(),
            "records": records,
            "tool_versions": dict(tool_versions),
            "enabled_blocks": enabled_blocks,
            "sequence_length": int(sequence_length),
            "base_dim": int(base_dim),
            "input_files": list(input_files) if input_files is not None else [],
            "metadata": metadata,
            "include_base_one_hot": bool(self.config.include_base_one_hot),
        }

        consensus_map = {
            seq_id: record.consensus
            for seq_id, record in records.items()
            if record.consensus is not None
        }
        if consensus_map:
            payload["consensus"] = consensus_map

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, artifact_path)
        manifest.write(manifest_path)

        return StructPipelineResult(
            manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=False
        )


__all__ = ["FeatureCache", "StructFeaturePipeline", "StructPipelineResult"]
