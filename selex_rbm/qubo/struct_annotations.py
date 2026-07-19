"""Helpers for enriching QUBO solutions with structural metadata."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, cast

import torch

from selex_rbm.config import StructFeatureConfig
from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.data.struct_features import FeatureRecord, StructFeatureLayout


_TOKENS_MSA = ("A", "C", "G", "U", "-")
_RNAFOLD_INSTALL_URL = "https://www.tbi.univie.ac.at/RNA/"


def _normalise_sequence(seq: str) -> str:
    return seq.strip().upper().replace("T", "U")


def _iter_struct_dirs(cache_root: Path) -> Iterator[Path]:
    """Yield candidate ``struct-*`` directories under ``cache_root``."""

    if cache_root.name.startswith("struct-") and cache_root.is_dir():
        yield cache_root
    for path in cache_root.rglob("struct-*"):
        if path.is_dir():
            yield path


def _load_manifest(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return cast(Dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return None


@dataclass(frozen=True)
class _FeatureBundle:
    layout: StructFeatureLayout
    records: Mapping[int, FeatureRecord]
    metadata: Mapping[str, object]
    consensus: Mapping[int, Mapping[str, object]]


def _load_feature_bundle(directory: Path) -> _FeatureBundle:
    from torch.serialization import add_safe_globals

    add_safe_globals([FeatureRecord])
    payload = torch.load(directory / "features.pt", weights_only=False)
    layout = StructFeatureLayout.from_dict(payload["layout"])
    records = payload.get("records", {})
    metadata = payload.get("metadata", {}) or {}
    consensus_raw = payload.get("consensus", {}) or {}
    consensus: Dict[int, Mapping[str, object]] = {}
    for key, value in consensus_raw.items():
        try:
            seq_id = int(key)
        except (TypeError, ValueError):
            seq_id = int(key) if isinstance(key, int) else None  # type: ignore[assignment]
        if seq_id is None:
            continue
        if isinstance(value, Mapping):
            consensus[int(seq_id)] = dict(value)
    return _FeatureBundle(layout=layout, records=records, metadata=metadata, consensus=consensus)


@dataclass(frozen=True)
class _ClusterAnnotation:
    cluster_id: str
    alignment_path: Path
    label: str
    consensus: Optional[Mapping[str, object]]


class StructuralAnnotationProvider:
    """Surface structural metadata (cluster, MSA, dot-bracket, consensus)."""

    def __init__(
        self,
        *,
        dataset: RnaSeqBetaDataset,
        struct_cfg: StructFeatureConfig,
        cache_root: Optional[Path] = None,
        rnafold_runner: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self._dataset = dataset
        self._config = struct_cfg
        self._cache_root = Path(cache_root) if cache_root else self._resolve_cache_root(struct_cfg)
        self._cluster_manifest_path = self._resolve_manifest_path(struct_cfg)

        self._seq_to_id = {_normalise_sequence(seq): idx for seq, idx in dataset.seq_to_id.items()}
        self._clusters = self._load_cluster_annotations()

        self._msa_bundle = self._discover_bundle(required_block="msa")
        self._dot_bundle = self._discover_bundle(required_block="dot_bracket")

        self._alignment_cache: Dict[Path, Dict[str, str]] = {}
        self._summary_cache: Dict[str, object] = {}
        self._fallback_cache: Dict[str, str] = {}
        self._rnafold_runner = rnafold_runner or self._rnafold_structure
        self._rnafold_available = (
            self._detect_rnafold_available() if rnafold_runner is None else True
        )

    @staticmethod
    def _resolve_cache_root(struct_cfg: StructFeatureConfig) -> Path:
        root = struct_cfg.cache_root or "artifacts/struct_cache"
        return Path(root).expanduser().resolve()

    @staticmethod
    def _resolve_manifest_path(struct_cfg: StructFeatureConfig) -> Optional[Path]:
        manifest = getattr(struct_cfg.msa_tools, "manifest", None)
        if not manifest:
            return None
        path = Path(manifest).expanduser()
        return path if path.exists() else None

    def _load_cluster_annotations(self) -> Dict[int, _ClusterAnnotation]:
        annotations: Dict[int, _ClusterAnnotation] = {}
        if not self._cluster_manifest_path:
            return annotations
        payload = _load_manifest(self._cluster_manifest_path)
        if not payload:
            return annotations
        base_dir = self._cluster_manifest_path.parent
        for cluster in payload.get("clusters", []) or []:
            cluster_id = str(cluster.get("cluster_id", "unknown"))
            alignment_raw = cluster.get("alignment_path")
            if not alignment_raw:
                continue
            alignment_path = Path(alignment_raw)
            if not alignment_path.is_absolute():
                alignment_path = (base_dir / alignment_path).resolve()
            consensus = cluster.get("consensus")
            labels = cluster.get("seq_labels") or []
            seq_ids = cluster.get("seq_ids") or []
            for label, seq_id in zip(labels, seq_ids):
                try:
                    idx = int(seq_id)
                except (TypeError, ValueError):
                    continue
                annotations[idx] = _ClusterAnnotation(
                    cluster_id=cluster_id,
                    alignment_path=alignment_path,
                    label=str(label),
                    consensus=consensus if isinstance(consensus, Mapping) else None,
                )
        return annotations

    def _discover_bundle(self, *, required_block: str) -> Optional[_FeatureBundle]:
        if required_block not in (block.lower() for block in self._config.enabled):
            return None

        cache_root = self._cache_root
        best_dir: Optional[Path] = None
        best_score: Optional[tuple[int, int]] = None
        for struct_dir in _iter_struct_dirs(cache_root):
            manifest_path = struct_dir / "manifest.json"
            manifest = _load_manifest(manifest_path)
            if not manifest:
                continue
            toggles = {token.replace("-", "_") for token in manifest.get("toggles", [])}
            if required_block not in toggles:
                continue
            extra = len(toggles)
            missing = 0 if required_block in toggles else 1
            score = (missing, extra)
            if best_score is None or score < best_score:
                best_dir = struct_dir
                best_score = score
        if best_dir is None:
            return None
        try:
            return _load_feature_bundle(best_dir)
        except OSError:
            return None

    def _load_alignment_map(self, path: Path) -> Mapping[str, str]:
        cached = self._alignment_cache.get(path)
        if cached is not None:
            return cached
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            self._alignment_cache[path] = {}
            return {}
        mapping: Dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("CLUSTAL") or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            mapping[parts[0]] = parts[1]
        self._alignment_cache[path] = mapping
        return mapping

    def _decode_msa(self, seq_id: int) -> tuple[Optional[str], Optional[str], Optional[str]]:
        if not self._msa_bundle:
            return None, None, None
        record = self._msa_bundle.records.get(seq_id)
        if record is None or record.msa is None:
            return None, None, None
        tensor = record.msa
        chars = []
        for row in tensor:
            if row.numel() == 0:
                chars.append("-")
                continue
            idx = int(row.argmax().item())
            if 0 <= idx < len(_TOKENS_MSA):
                chars.append(_TOKENS_MSA[idx])
            else:
                chars.append("?")
        alignment = "".join(chars)
        gapless = alignment.replace("-", "")
        mask_str = None
        if record.msa_mask is not None:
            mask_vals = ["1" if float(v) >= 0.5 else "0" for v in record.msa_mask]
            mask_str = "".join(mask_vals)
        return alignment, gapless, mask_str

    def _decode_dot_bracket(self, seq_id: int) -> Optional[str]:
        if not self._dot_bundle:
            return None
        record = self._dot_bundle.records.get(seq_id)
        if record is None or record.dot_bracket is None:
            return None
        tensor = record.dot_bracket
        alphabet_meta = (
            self._dot_bundle.metadata.get("dot_bracket", {})
            if isinstance(self._dot_bundle.metadata, Mapping)
            else {}
        )
        alphabet = (
            list(alphabet_meta.get("alphabet", [])) if isinstance(alphabet_meta, Mapping) else []
        )
        if not alphabet:
            alphabet = [".", "(", ")", "?"]
        chars = []
        for row in tensor:
            if row.numel() == 0:
                chars.append("?")
                continue
            idx = int(row.argmax().item())
            if 0 <= idx < len(alphabet):
                chars.append(str(alphabet[idx]))
            else:
                chars.append("?")
        return "".join(chars)

    def annotate(self, sequence: str) -> Dict[str, Optional[object]]:
        normalized = _normalise_sequence(sequence)
        seq_id = self._seq_to_id.get(normalized)
        cluster = None
        alignment_str = None
        recovered_seq = None
        mask = None
        dot_bracket = None
        consensus_payload: Optional[Mapping[str, object]] = None

        if seq_id is not None:
            cluster = self._clusters.get(seq_id)
            if cluster is not None:
                mapping = self._load_alignment_map(cluster.alignment_path)
                alignment_str = mapping.get(cluster.label)
                if alignment_str:
                    recovered_seq = alignment_str.replace("-", "")
            if alignment_str is None:
                alignment_str, recovered_seq, mask = self._decode_msa(seq_id)
            else:
                _, _, mask = self._decode_msa(seq_id)

            dot_bracket = self._decode_dot_bracket(seq_id)

            if cluster and cluster.consensus:
                consensus_payload = cluster.consensus
            elif self._msa_bundle and seq_id in self._msa_bundle.consensus:
                consensus_payload = self._msa_bundle.consensus[seq_id]

        delta_g = None
        sci = None
        structure = None
        if consensus_payload:
            structure = consensus_payload.get("structure")
            try:
                delta_g = float(cast(Any, consensus_payload.get("delta_g")))
            except (TypeError, ValueError):
                delta_g = None
            try:
                sci_value = consensus_payload.get("sci")
                sci = (
                    float(cast(Any, sci_value))
                    if sci_value is not None and not math.isnan(float(cast(Any, sci_value)))
                    else None
                )
            except (TypeError, ValueError):
                sci = None

        fallback_dot = None
        if dot_bracket is None:
            fallback_dot = self._fallback_dot_bracket(normalized)
            if fallback_dot is not None:
                dot_bracket = fallback_dot

        cluster_id: Optional[str]
        if cluster:
            cluster_id = cluster.cluster_id
        elif fallback_dot is not None:
            cluster_id = "unassigned"
        else:
            cluster_id = None

        return {
            "cluster_id": cluster_id,
            "cluster_alignment_path": str(cluster.alignment_path) if cluster else None,
            "cluster_alignment_label": cluster.label if cluster else None,
            "msa_alignment": alignment_str,
            "msa_recovered_sequence": (
                recovered_seq
                if recovered_seq is not None
                else (normalized if fallback_dot else None)
            ),
            "msa_low_conf_mask": mask,
            "dot_bracket": dot_bracket,
            "consensus_structure": structure,
            "consensus_delta_g": delta_g,
            "consensus_sci": sci,
        }

    def summary(self) -> Mapping[str, object]:
        if self._summary_cache:
            return dict(self._summary_cache)

        annotated = len(self._clusters) if self._clusters else 0
        summary: Dict[str, object] = {
            "cache_root": str(self._cache_root),
            "cluster_manifest": (
                str(self._cluster_manifest_path) if self._cluster_manifest_path else None
            ),
            "annotated_sequences": annotated,
        }
        if self._msa_bundle:
            summary["msa_layout"] = self._msa_bundle.layout.to_dict()
        if self._dot_bundle:
            summary["dot_bracket_layout"] = self._dot_bundle.layout.to_dict()
        if self._fallback_cache:
            summary["fallback_sequences"] = len(self._fallback_cache)
            summary["fallback_source"] = "rnafold"
        self._summary_cache.update(summary)
        return summary

    def _fallback_dot_bracket(self, sequence: str) -> Optional[str]:
        if not self._rnafold_available:
            raise RuntimeError(
                f"RNAfold executable not found; install ViennaRNA Toolkit ({_RNAFOLD_INSTALL_URL}) "
                "or update the configuration to disable structural fallback."
            )
        cached = self._fallback_cache.get(sequence)
        if cached is not None:
            return cached
        structure = self._rnafold_runner(sequence)
        if structure is None or len(structure) != len(sequence):
            return None
        self._fallback_cache[sequence] = structure
        self._summary_cache.clear()
        return structure

    def _detect_rnafold_available(self) -> bool:
        cmd = getattr(self._config.dot_bracket, "source", None)
        # source may not hold executable; fall back to default
        candidate = "RNAfold"
        if cmd and shutil.which(cmd):
            return True
        return shutil.which(candidate) is not None

    def _rnafold_structure(self, sequence: str) -> Optional[str]:
        executable = "RNAfold"
        cmd_candidate = getattr(self._config.dot_bracket, "source", None)
        if cmd_candidate and shutil.which(cmd_candidate):
            executable = cmd_candidate
        elif shutil.which("RNAfold") is None:
            return None

        try:
            proc = subprocess.run(
                [executable, "--noPS"],
                input=f">seq\n{sequence}\n",
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None

        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        if lines[0].startswith(">"):
            lines = lines[1:]
        if not lines:
            return None

        structure = None
        for candidate in lines:
            token = candidate.split()[0]
            if any(ch in token for ch in "()."):
                structure = token.strip()
                break
        if structure is None:
            return None
        if len(structure) != len(sequence):
            return None
        return structure


__all__ = ["StructuralAnnotationProvider"]
