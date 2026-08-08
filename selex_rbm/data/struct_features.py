"""Structural feature data models for augmented SELEX datasets."""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from selex_rbm.serialization import load_tensor_payload


@dataclass(frozen=True)
class FeatureRecord:
    """Container for optional structural features associated with a sequence."""

    sequence_attrs: Optional[torch.Tensor] = None  # shape: (attr_dim,)
    per_base: Optional[torch.Tensor] = None  # shape: (sequence_length, per_base_states)
    per_base_mask: Optional[torch.Tensor] = None  # shape: (sequence_length,)
    msa: Optional[torch.Tensor] = None  # shape: (sequence_length, msa_tokens)
    msa_mask: Optional[torch.Tensor] = None  # shape: (sequence_length,)
    dot_bracket: Optional[torch.Tensor] = None  # shape: (sequence_length, dot_bracket_tokens)
    dot_bracket_mask: Optional[torch.Tensor] = None  # shape: (sequence_length,)
    consensus: Optional[Dict[str, Any]] = None


def load_feature_payload(path: str | Path) -> Dict[str, Any]:
    """Load a structural-feature artifact with ``FeatureRecord`` allowlisted."""

    with torch.serialization.safe_globals([FeatureRecord]):
        payload = load_tensor_payload(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"Structural-feature artifact must contain a mapping: {path}")
    return payload


@dataclass(frozen=True)
class StructFeatureLayout:
    base_dim: int
    sequence_length: int
    sequence_attr_dim: int
    per_base_states: int
    msa_tokens: int
    dot_bracket_tokens: int
    mask_channels: int

    @property
    def per_base_dim(self) -> int:
        return self.sequence_length * self.per_base_states

    @property
    def msa_dim(self) -> int:
        return self.sequence_length * self.msa_tokens

    @property
    def dot_bracket_dim(self) -> int:
        return self.sequence_length * self.dot_bracket_tokens

    @property
    def total_dim(self) -> int:
        return (
            self.base_dim
            + self.sequence_attr_dim
            + self.per_base_dim
            + self.msa_dim
            + self.dot_bracket_dim
        )

    @property
    def enabled_blocks(self) -> List[str]:
        blocks: List[str] = []
        if self.sequence_attr_dim:
            blocks.append("sequence")
        if self.per_base_states:
            blocks.append("per_base")
        if self.msa_tokens:
            blocks.append("msa")
        if self.dot_bracket_tokens:
            blocks.append("dot_bracket")
        return blocks

    def to_dict(self) -> Dict[str, Any]:
        return {
            "base_dim": self.base_dim,
            "sequence_length": self.sequence_length,
            "sequence_attr_dim": self.sequence_attr_dim,
            "per_base_states": self.per_base_states,
            "msa_tokens": self.msa_tokens,
            "dot_bracket_tokens": self.dot_bracket_tokens,
            "mask_channels": self.mask_channels,
            "enabled_blocks": self.enabled_blocks,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "StructFeatureLayout":
        return StructFeatureLayout(
            base_dim=int(payload.get("base_dim", 0)),
            sequence_length=int(payload.get("sequence_length", 0)),
            sequence_attr_dim=int(payload.get("sequence_attr_dim", 0)),
            per_base_states=int(payload.get("per_base_states", 0)),
            msa_tokens=int(payload.get("msa_tokens", 0)),
            dot_bracket_tokens=int(payload.get("dot_bracket_tokens", 0)),
            mask_channels=int(payload.get("mask_channels", 0)),
        )


class StructuralFeatureStore:
    """In-memory registry for structural feature tensors keyed by sequence id."""

    def __init__(self, base_dim: int, sequence_length: int) -> None:
        self.base_dim = base_dim
        self.sequence_length = sequence_length
        self._records: Dict[int, FeatureRecord] = {}
        self._layout: Optional[StructFeatureLayout] = None

    @classmethod
    def from_records(
        cls,
        *,
        base_dim: int,
        sequence_length: int,
        records: Mapping[int, FeatureRecord],
    ) -> "StructuralFeatureStore":
        store = cls(base_dim=base_dim, sequence_length=sequence_length)
        for seq_id, record in records.items():
            store.register_record(int(seq_id), record)
        return store

    def register_record(self, seq_id: int, record: FeatureRecord) -> None:
        """Register feature tensors for a sequence and validate shapes."""

        normalised = self._normalise_record(record)
        layout = self._layout
        if layout is None:
            layout = self._layout_from_record(normalised)
        else:
            layout = self._merge_layout(layout, normalised)
        self._layout = layout
        self._validate_against_layout(normalised, layout)
        self._records[seq_id] = normalised

    def get_layout(self) -> StructFeatureLayout:
        if self._layout is None:
            return StructFeatureLayout(
                base_dim=self.base_dim,
                sequence_length=self.sequence_length,
                sequence_attr_dim=0,
                per_base_states=0,
                msa_tokens=0,
                dot_bracket_tokens=0,
                mask_channels=0,
            )
        return self._layout

    @property
    def enabled_blocks(self) -> List[str]:
        return self.get_layout().enabled_blocks

    def record_ids(self) -> Sequence[int]:
        """Return the registered sequence ids in ascending order."""

        return tuple(sorted(self._records.keys()))

    def has_record(self, seq_id: int) -> bool:
        return seq_id in self._records

    def get_record(self, seq_id: int) -> FeatureRecord:
        try:
            return self._records[int(seq_id)]
        except KeyError as exc:
            raise KeyError(f"No structural features registered for sequence id {seq_id}") from exc

    def concat_visible(self, seq_id: int, base_one_hot: torch.Tensor) -> torch.Tensor:
        """Concatenate base one-hot vector with registered structural features."""

        if self.base_dim > 0 and base_one_hot.numel() != self.base_dim:
            raise ValueError(
                f"base tensor expected dim {self.base_dim}, got {base_one_hot.numel()}"
            )
        layout = self.get_layout()
        record = self._records.get(seq_id)

        segments: List[torch.Tensor] = []
        dtype = base_one_hot.dtype
        device = base_one_hot.device

        if self.base_dim > 0:
            segments.append(base_one_hot.reshape(-1))

        if layout.sequence_attr_dim:
            if record and record.sequence_attrs is not None:
                seq_attrs = record.sequence_attrs.to(device=device, dtype=dtype).reshape(-1)
            else:
                seq_attrs = torch.zeros(layout.sequence_attr_dim, dtype=dtype, device=device)
            segments.append(seq_attrs)

        if layout.per_base_states:
            length = self.sequence_length
            per_base_dim = layout.per_base_states
            if record and record.per_base is not None:
                per_base = record.per_base.to(device=device, dtype=dtype)
            else:
                per_base = torch.zeros((length, per_base_dim), dtype=dtype, device=device)
            segments.append(per_base.reshape(-1))

        if layout.msa_tokens:
            length = self.sequence_length
            msa_tokens = layout.msa_tokens
            if record and record.msa is not None:
                msa = record.msa.to(device=device, dtype=dtype)
            else:
                msa = torch.zeros((length, msa_tokens), dtype=dtype, device=device)
            segments.append(msa.reshape(-1))

        if layout.dot_bracket_tokens:
            length = self.sequence_length
            dot_tokens = layout.dot_bracket_tokens
            if record and record.dot_bracket is not None:
                dot_bracket = record.dot_bracket.to(device=device, dtype=dtype)
            else:
                dot_bracket = torch.zeros((length, dot_tokens), dtype=dtype, device=device)
            segments.append(dot_bracket.reshape(-1))

        if segments:
            return torch.cat(segments)
        return torch.empty(0, dtype=dtype, device=device)

    def collect_masks(self, seq_id: int) -> Dict[str, torch.Tensor]:
        layout = self.get_layout()
        record = self._records.get(seq_id)
        device = None
        dtype = None
        masks: Dict[str, torch.Tensor] = {}

        def _default_mask() -> torch.Tensor:
            nonlocal device, dtype
            if device is None or dtype is None:
                device = torch.device("cpu")
                dtype = torch.float32
            return torch.zeros(self.sequence_length, dtype=dtype, device=device)

        if layout.per_base_states:
            if record and record.per_base_mask is not None:
                tensor = record.per_base_mask
            else:
                tensor = _default_mask()
            device = tensor.device
            dtype = tensor.dtype
            masks["per_base"] = tensor

        if layout.msa_tokens:
            if record and record.msa_mask is not None:
                tensor = record.msa_mask
            else:
                tensor = _default_mask()
            masks["msa"] = tensor

        if layout.dot_bracket_tokens:
            if record and record.dot_bracket_mask is not None:
                tensor = record.dot_bracket_mask
            else:
                tensor = _default_mask()
            masks["dot_bracket"] = tensor

        return masks

    def _normalise_record(self, record: FeatureRecord) -> FeatureRecord:
        sequence_attrs = self._ensure_vector(record.sequence_attrs, "sequence_attrs")
        per_base = self._ensure_matrix(record.per_base, "per_base")
        per_base_mask = self._ensure_mask(record.per_base_mask, "per_base_mask")
        msa = self._ensure_matrix(record.msa, "msa")
        msa_mask = self._ensure_mask(record.msa_mask, "msa_mask")
        dot_bracket = self._ensure_matrix(record.dot_bracket, "dot_bracket")
        dot_bracket_mask = self._ensure_mask(record.dot_bracket_mask, "dot_bracket_mask")
        consensus = dict(record.consensus) if record.consensus is not None else None
        return FeatureRecord(
            sequence_attrs=sequence_attrs,
            per_base=per_base,
            per_base_mask=per_base_mask,
            msa=msa,
            msa_mask=msa_mask,
            dot_bracket=dot_bracket,
            dot_bracket_mask=dot_bracket_mask,
            consensus=consensus,
        )

    def _layout_from_record(self, record: FeatureRecord) -> StructFeatureLayout:
        sequence_attr_dim = (
            int(record.sequence_attrs.numel()) if record.sequence_attrs is not None else 0
        )
        per_base_states = self._infer_states(record.per_base)
        msa_tokens = self._infer_states(record.msa)
        dot_bracket_tokens = self._infer_states(record.dot_bracket)
        mask_channels = int(per_base_states > 0) + int(msa_tokens > 0) + int(dot_bracket_tokens > 0)
        return StructFeatureLayout(
            base_dim=self.base_dim,
            sequence_length=self.sequence_length,
            sequence_attr_dim=sequence_attr_dim,
            per_base_states=per_base_states,
            msa_tokens=msa_tokens,
            dot_bracket_tokens=dot_bracket_tokens,
            mask_channels=mask_channels,
        )

    def _merge_layout(
        self,
        layout: StructFeatureLayout,
        record: FeatureRecord,
    ) -> StructFeatureLayout:
        sequence_attr_dim = layout.sequence_attr_dim
        if record.sequence_attrs is not None:
            if sequence_attr_dim == 0:
                raise ValueError("sequence attributes not expected for current layout")
            if record.sequence_attrs.numel() != sequence_attr_dim:
                raise ValueError("sequence attribute dimension mismatch")

        per_base_states = layout.per_base_states
        inferred_per_base = self._infer_states(record.per_base)
        if inferred_per_base:
            if per_base_states and inferred_per_base != per_base_states:
                raise ValueError("per-base feature dimension mismatch")
            per_base_states = inferred_per_base

        msa_tokens = layout.msa_tokens
        inferred_msa = self._infer_states(record.msa)
        if inferred_msa:
            if msa_tokens and inferred_msa != msa_tokens:
                raise ValueError("msa feature dimension mismatch")
            msa_tokens = inferred_msa

        dot_bracket_tokens = layout.dot_bracket_tokens
        inferred_dot = self._infer_states(record.dot_bracket)
        if inferred_dot:
            if dot_bracket_tokens and inferred_dot != dot_bracket_tokens:
                raise ValueError("dot_bracket feature dimension mismatch")
            dot_bracket_tokens = inferred_dot

        mask_channels = int(per_base_states > 0) + int(msa_tokens > 0) + int(dot_bracket_tokens > 0)

        if (
            (per_base_states == 0 and record.per_base_mask is not None)
            or (msa_tokens == 0 and record.msa_mask is not None)
            or (dot_bracket_tokens == 0 and record.dot_bracket_mask is not None)
        ):
            raise ValueError("mask provided for disabled feature block")

        return StructFeatureLayout(
            base_dim=self.base_dim,
            sequence_length=self.sequence_length,
            sequence_attr_dim=sequence_attr_dim,
            per_base_states=per_base_states,
            msa_tokens=msa_tokens,
            dot_bracket_tokens=dot_bracket_tokens,
            mask_channels=mask_channels,
        )

    def _validate_against_layout(self, record: FeatureRecord, layout: StructFeatureLayout) -> None:
        if layout.sequence_attr_dim == 0 and record.sequence_attrs is not None:
            raise ValueError("sequence attributes not expected for current layout")
        if layout.sequence_attr_dim and record.sequence_attrs is not None:
            if record.sequence_attrs.numel() != layout.sequence_attr_dim:
                raise ValueError("sequence attribute dimension mismatch")

        self._validate_matrix(record.per_base, layout.per_base_states, "per_base")
        self._validate_matrix(record.msa, layout.msa_tokens, "msa")
        self._validate_matrix(record.dot_bracket, layout.dot_bracket_tokens, "dot_bracket")

        if layout.per_base_states == 0 and record.per_base_mask is not None:
            raise ValueError("per_base mask provided but per_base_states == 0")
        if layout.msa_tokens == 0 and record.msa_mask is not None:
            raise ValueError("msa mask provided but msa_tokens == 0")
        if layout.dot_bracket_tokens == 0 and record.dot_bracket_mask is not None:
            raise ValueError("dot_bracket mask provided but dot_bracket_tokens == 0")
        if (
            record.per_base_mask is not None
            and record.per_base_mask.numel() != self.sequence_length
        ):
            raise ValueError("per_base_mask length mismatch")
        if record.msa_mask is not None and record.msa_mask.numel() != self.sequence_length:
            raise ValueError("msa_mask length mismatch")
        if (
            record.dot_bracket_mask is not None
            and record.dot_bracket_mask.numel() != self.sequence_length
        ):
            raise ValueError("dot_bracket_mask length mismatch")

    def _ensure_vector(self, tensor: Optional[torch.Tensor], name: str) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        if tensor.dim() != 1:
            raise ValueError(f"{name} must be 1-D tensor")
        return tensor.clone().detach()

    def _ensure_matrix(self, tensor: Optional[torch.Tensor], name: str) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        if tensor.dim() != 2:
            raise ValueError(f"{name} must be a 2-D tensor")
        if tensor.shape[0] != self.sequence_length:
            raise ValueError(
                f"{name} expected sequence length {self.sequence_length}, got {tensor.shape[0]}"
            )
        return tensor.clone().detach()

    def _ensure_mask(self, tensor: Optional[torch.Tensor], name: str) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        if tensor.dim() != 1:
            raise ValueError(f"{name} must be 1-D tensor")
        if tensor.numel() != self.sequence_length:
            raise ValueError(
                f"{name} length mismatch: expected {self.sequence_length}, got {tensor.numel()}"
            )
        return tensor.clone().detach()

    def _validate_matrix(
        self, tensor: Optional[torch.Tensor], expected_states: int, name: str
    ) -> None:
        if expected_states == 0:
            if tensor is not None:
                raise ValueError(f"{name} provided but layout expects none")
            return
        if tensor is None:
            return
        states = tensor.shape[1]
        if states != expected_states:
            raise ValueError(
                f"{name} state count mismatch: expected {expected_states}, got {states}"
            )

    def _infer_states(self, tensor: Optional[torch.Tensor]) -> int:
        if tensor is None:
            return 0
        return tensor.shape[1]


def _dedup_preserve_order(values: Optional[Iterable[str]]) -> List[str]:
    seen = set()
    result: List[str] = []
    if values is None:
        return result
    for item in values:
        text = str(item)
        if text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


@dataclass
class CacheManifest:
    cache_key: str
    toggles: List[str]
    tool_versions: Dict[str, str]
    input_files: List[str]
    include_base_one_hot: bool

    @staticmethod
    def build(
        *,
        toggles: Optional[List[str]] = None,
        tool_versions: Optional[Dict[str, str]] = None,
        input_files: Optional[List[str]] = None,
        include_base_one_hot: bool = True,
    ) -> "CacheManifest":
        toggles_norm = _dedup_preserve_order(toggles)
        tool_versions_norm = dict(sorted((tool_versions or {}).items()))
        input_files_norm = _dedup_preserve_order(input_files)
        hasher = hashlib.sha256()
        hasher.update("struct".encode("utf-8"))
        for toggle in toggles_norm:
            hasher.update(toggle.encode("utf-8"))
        for name, version in tool_versions_norm.items():
            hasher.update(name.encode("utf-8"))
            hasher.update(str(version).encode("utf-8"))
        for path in input_files_norm:
            hasher.update(path.encode("utf-8"))
        hasher.update(b"include_base")
        hasher.update(b"1" if include_base_one_hot else b"0")
        cache_key = f"struct-{hasher.hexdigest()[:16]}"
        return CacheManifest(
            cache_key=cache_key,
            toggles=toggles_norm,
            tool_versions=tool_versions_norm,
            input_files=input_files_norm,
            include_base_one_hot=bool(include_base_one_hot),
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "cache_key": self.cache_key,
            "toggles": list(self.toggles),
            "tool_versions": dict(self.tool_versions),
            "input_files": list(self.input_files),
            "include_base_one_hot": bool(self.include_base_one_hot),
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)

    @staticmethod
    def read(path: Path) -> Optional["CacheManifest"]:
        try:
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        required_keys = {
            "cache_key",
            "toggles",
            "tool_versions",
            "input_files",
            "include_base_one_hot",
        }
        if not required_keys.issubset(payload):
            return None
        try:
            return CacheManifest(
                cache_key=str(payload["cache_key"]),
                toggles=list(payload.get("toggles", [])),
                tool_versions=dict(payload.get("tool_versions", {})),
                input_files=list(payload.get("input_files", [])),
                include_base_one_hot=bool(payload.get("include_base_one_hot", True)),
            )
        except Exception:
            return None

    @staticmethod
    def validate(path: Path, *, expected_key: str) -> bool:
        manifest = CacheManifest.read(path)
        if manifest is None:
            return False
        return manifest.cache_key == expected_key
