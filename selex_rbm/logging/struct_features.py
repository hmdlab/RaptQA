"""Logging helpers for structural feature pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from selex_rbm.data.struct_features import StructFeatureLayout


class StructFeatureLogger:
    """Persist structural feature metadata alongside training artefacts."""

    def __init__(
        self,
        *,
        output_dir: Path,
        enabled_blocks: Sequence[str],
        tool_versions: Optional[Dict[str, str]] = None,
        cache_manifest_path: Optional[Path] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.enabled_blocks = list(enabled_blocks)
        self.tool_versions = dict(tool_versions) if tool_versions else {}
        self.cache_manifest_path = Path(cache_manifest_path) if cache_manifest_path else None
        self.extra = dict(extra) if extra else {}

    def log(
        self,
        layout: StructFeatureLayout,
        *,
        visible_dim: Optional[int] = None,
        cache_hit: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "enabled_blocks": list(self.enabled_blocks),
            "sequence_length": layout.sequence_length,
            "per_base_states": layout.per_base_states,
            "msa_tokens": layout.msa_tokens,
            "dot_bracket_tokens": layout.dot_bracket_tokens,
            "mask_channels": layout.mask_channels,
            "visible_dim": int(visible_dim if visible_dim is not None else layout.total_dim),
            "cache_hit": bool(cache_hit),
        }
        if self.tool_versions:
            payload["tool_versions"] = dict(self.tool_versions)
        if self.cache_manifest_path is not None:
            payload["cache_manifest_path"] = str(self.cache_manifest_path)
        if self.extra:
            payload.update(self.extra)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / "struct_features.json"
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return payload


__all__ = ["StructFeatureLogger"]
