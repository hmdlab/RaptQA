"""Shared stubs supporting structural feature CLI/smoke tests."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch

from selex_rbm.data.struct_features import CacheManifest, FeatureRecord
from selex_rbm.preprocess.struct_features.pipeline import StructPipelineResult


BASE_SEQUENCE_LENGTH = 2
BASE_Q = 4


def canonical_enabled(enabled: Sequence[str]) -> List[str]:
    """Return canonical block names (replace hyphenated aliases)."""

    return [block.replace("-", "_") for block in enabled]


def expected_visible_dim(
    enabled: Sequence[str],
    *,
    include_base: bool = True,
    base_dim: int | None = None,
) -> int:
    """Compute the visible dimension for the provided block set."""

    canon = set(canonical_enabled(enabled))
    if base_dim is None:
        base_dim = BASE_SEQUENCE_LENGTH * BASE_Q
    if not include_base:
        base_dim = 0
    sequence_attr = 2 if "sequence" in canon else 0
    per_base = BASE_SEQUENCE_LENGTH * 4 if "per_base" in canon else 0
    msa = BASE_SEQUENCE_LENGTH * 3 if "msa" in canon else 0
    dot_bracket = BASE_SEQUENCE_LENGTH * 3 if "dot_bracket" in canon else 0
    return base_dim + sequence_attr + per_base + msa + dot_bracket


class MockDataset:
    """Minimal dataset stub satisfying DatasetService expectations."""

    def __init__(self) -> None:
        self.num_seqs = 2
        self.sequence_length = BASE_SEQUENCE_LENGTH
        self.data_dir = "mock"
        one_hot = torch.eye(BASE_SEQUENCE_LENGTH * BASE_Q, dtype=torch.float32)
        self._records = {
            0: (one_hot[0], 0, 1.0, 0),
            1: (one_hot[1], 0, 1.0, 1),
        }
        self._seqs = {0: "SEQ0", 1: "SEQ1"}
        self.onehot_cpu = torch.stack([one_hot[0], one_hot[1]], dim=0)
        self.data_list = [self._records[idx] for idx in range(self.num_seqs)]

    def get_full_record(self, idx: int):
        return self._records[idx]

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


class StubPipeline:
    """Pipeline stub that synthesises structural feature payloads."""

    instances: List["StubPipeline"] = []

    def __init__(self, *, config, builders, cache, result_factory=None, command_runner=None):
        self.config = config
        self.builders = builders
        self.cache = cache
        self.result_factory = result_factory
        self.command_runner = command_runner
        StubPipeline.instances.append(self)

    def run(
        self,
        seq_ids: Sequence[int],
        *,
        base_dim: int,
        sequence_length: int,
        tool_versions: Mapping[str, str],
        input_files: Sequence[str] | None = None,
    ) -> StructPipelineResult:
        canon = canonical_enabled(self.config.enabled)
        enabled_blocks = [
            block for block in ["sequence", "per_base", "msa", "dot_bracket"] if block in canon
        ]

        sequence_attr_dim = 2 if "sequence" in canon else 0
        per_base_states = 4 if "per_base" in canon else 0
        msa_tokens = 3 if "msa" in canon else 0
        dot_bracket_tokens = 3 if "dot_bracket" in canon else 0
        mask_channels = int(per_base_states > 0) + int(msa_tokens > 0) + int(dot_bracket_tokens > 0)

        manifest = CacheManifest.build(
            toggles=list(self.config.enabled),
            tool_versions=dict(tool_versions),
            input_files=list(input_files) if input_files is not None else [],
            include_base_one_hot=self.config.include_base_one_hot,
        )
        cache_dir = self.cache.cache_root / manifest.cache_key
        cache_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cache_dir / "manifest.json"
        artifact_path = cache_dir / "features.pt"

        records: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            sequence_attrs = (
                torch.tensor([0.1 * (seq_id + 1), 0.2 * (seq_id + 1)], dtype=torch.float32)
                if sequence_attr_dim
                else None
            )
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
            dot_bracket_tensor = (
                torch.full((sequence_length, dot_bracket_tokens), 0.75, dtype=torch.float32)
                if dot_bracket_tokens
                else None
            )
            dot_bracket_mask = (
                torch.zeros(sequence_length, dtype=torch.float32)
                if dot_bracket_tensor is not None
                else None
            )
            records[int(seq_id)] = FeatureRecord(
                sequence_attrs=sequence_attrs,
                per_base=per_base_tensor,
                per_base_mask=per_base_mask,
                msa=msa_tensor,
                msa_mask=msa_mask,
                dot_bracket=dot_bracket_tensor,
                dot_bracket_mask=dot_bracket_mask,
            )

        dot_bracket_meta = None
        if dot_bracket_tokens:
            dot_bracket_meta = {
                "source": "stub",
                "fasta_path": str(cache_dir / "stub.fa"),
            }

        payload = {
            "layout": {
                "base_dim": base_dim,
                "sequence_length": sequence_length,
                "sequence_attr_dim": sequence_attr_dim,
                "per_base_states": per_base_states,
                "msa_tokens": msa_tokens,
                "dot_bracket_tokens": dot_bracket_tokens,
                "mask_channels": mask_channels,
                "enabled_blocks": enabled_blocks,
            },
            "records": records,
            "tool_versions": dict(tool_versions),
            "enabled_blocks": enabled_blocks,
            "sequence_length": sequence_length,
            "base_dim": base_dim,
            "input_files": list(input_files) if input_files is not None else [],
            "metadata": {
                "sequence_attrs": {
                    "composition_dim": 0,
                    "cluster_dim": sequence_attr_dim,
                    "numeric_dim": 0,
                },
                "include_base_one_hot": self.config.include_base_one_hot,
            },
            "include_base_one_hot": self.config.include_base_one_hot,
        }

        if dot_bracket_meta is not None:
            payload["metadata"]["dot_bracket"] = dot_bracket_meta
            payload.setdefault("tool_versions", {})["dot_bracket_source"] = dot_bracket_meta[
                "source"
            ]

        torch.save(payload, artifact_path)
        manifest.write(manifest_path)
        return StructPipelineResult(
            manifest_path=manifest_path, artifact_path=artifact_path, cache_hit=False
        )


__all__ = [
    "BASE_Q",
    "BASE_SEQUENCE_LENGTH",
    "MockDataset",
    "StubPipeline",
    "canonical_enabled",
    "expected_visible_dim",
]
