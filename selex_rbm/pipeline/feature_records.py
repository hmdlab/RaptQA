"""Utilities to convert pipeline MSA outputs into FeatureRecord structures."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Optional, Sequence

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.pipeline.backends.base import StructureClusteringResult, StructureMSAResult

logger = logging.getLogger(__name__)

_TOKEN_ORDER = ["A", "C", "G", "U", "-"]
_TOKEN_INDEX = {token: idx for idx, token in enumerate(_TOKEN_ORDER)}
_TOKEN_INDEX["T"] = _TOKEN_INDEX["U"]


class MSAConversionError(RuntimeError):
    """Raised when MSA feature conversion fails."""


def structure_msa_to_feature_records(
    *,
    clustering: StructureClusteringResult,
    msa_result: StructureMSAResult,
    sequences: Mapping[str, str],
    id_mapping: Optional[Mapping[str, int]] = None,
    confidence_threshold: float = 1.0,
    strict: bool = False,
) -> Dict[int | str, FeatureRecord]:
    """Convert StructureMSAResult alignments into FeatureRecord mappings.

    Parameters
    ----------
    clustering:
        StructureClusteringResult containing cluster memberships.
    msa_result:
        Result object returning alignment file paths per cluster.
    sequences:
        Mapping from sequence identifier to raw sequence string (A/C/G/U/T).
    id_mapping:
        Optional mapping from sequence identifier to numeric ids used elsewhere.
    confidence_threshold:
        Threshold for marking low-confidence positions in the mask.
    strict:
        If True, raise on inconsistencies (missing alignments, length mismatch).
    """

    if not clustering.clusters:
        return {}

    records: Dict[int | str, FeatureRecord] = {}

    alignment_cache: MutableMapping[str, Dict[str, str]] = {}
    confidence_cache = _load_confidence_maps(msa_result)
    consensus_map = msa_result.consensus or {}

    for cluster_id, members in clustering.clusters.items():
        members_list = list(members)
        if not members_list:
            continue

        alignment_path = _resolve_alignment_path(cluster_id, msa_result)
        alignments = alignment_cache.get(str(alignment_path))
        if alignments is None:
            alignments = _parse_alignment(alignment_path)
            alignment_cache[str(alignment_path)] = alignments

        confidence = _resolve_confidence(confidence_cache, cluster_id, alignment_path)
        for member in members_list:
            sequence = sequences.get(member)
            if sequence is None:
                message = f"sequence '{member}' missing from provided sequence mapping"
                if strict:
                    raise MSAConversionError(message)
                logger.warning(message)
                continue

            alignment_entry = _select_alignment_entry(member, alignments, strict=strict)
            if alignment_entry is None:
                continue

            token_tensor, mask_tensor = _alignment_to_tensor(
                alignment_entry,
                sequence,
                confidence,
                confidence_threshold,
                strict=strict,
            )

            consensus_payload = _resolve_consensus(cluster_id, member, consensus_map)
            feature_record = FeatureRecord(
                msa=token_tensor, msa_mask=mask_tensor, consensus=consensus_payload
            )

            key: int | str
            if id_mapping and member in id_mapping:
                key = id_mapping[member]
            else:
                key = member
            records[key] = feature_record

    return records


def _resolve_alignment_path(cluster_id: str, msa_result: StructureMSAResult) -> Path:
    alignments = msa_result.alignments
    if cluster_id in alignments:
        return alignments[cluster_id]
    if len(alignments) == 1:
        return next(iter(alignments.values()))
    message = f"alignment path for cluster '{cluster_id}' not found"
    raise MSAConversionError(message)


def _parse_alignment(path: Path) -> Dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"alignment file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        lines = [line.rstrip() for line in handle]

    for line in lines:
        stripped = line.strip()
        if stripped:
            first = stripped
            break
    else:
        return {}

    if first.startswith(">"):
        return _parse_fasta_alignment(lines)
    if first.upper().startswith("# STOCKHOLM"):
        return _parse_stockholm_alignment(lines)
    return _parse_clustal_alignment(lines)


def _parse_fasta_alignment(lines: Sequence[str]) -> Dict[str, str]:
    alignment: Dict[str, str] = {}
    current_name: Optional[str] = None
    buffer: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            if current_name is not None:
                alignment[current_name] = "".join(buffer)
            current_name = stripped[1:].strip()
            buffer = []
        else:
            buffer.append(stripped.upper())
    if current_name is not None:
        alignment[current_name] = "".join(buffer)
    return alignment


def _parse_stockholm_alignment(lines: Sequence[str]) -> Dict[str, str]:
    alignment: Dict[str, list[str]] = {}
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped == "//":
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        name, fragment = parts[0], parts[1]
        alignment.setdefault(name, []).append(fragment.upper())
    return {name: "".join(frags) for name, frags in alignment.items()}


def _parse_clustal_alignment(lines: Sequence[str]) -> Dict[str, str]:
    alignment: Dict[str, list[str]] = {}
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.upper().startswith("CLUSTAL") or stripped.startswith("*"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        name, fragment = parts[0], parts[1]
        alignment.setdefault(name, []).append(fragment.upper())
    return {name: "".join(frags) for name, frags in alignment.items()}


def _select_alignment_entry(
    member: str,
    alignment_map: Mapping[str, str],
    *,
    strict: bool,
) -> Optional[str]:
    if member in alignment_map:
        return alignment_map[member]
    # support IDs with prefixes
    candidates = [member, member.replace("_", "")]  # small heuristics
    for candidate in candidates:
        if candidate in alignment_map:
            return alignment_map[candidate]
    if strict:
        raise MSAConversionError(f"alignment missing entry for sequence '{member}'")
    logger.warning("Alignment missing entry for sequence %s", member)
    return None


def _alignment_to_tensor(
    alignment: str,
    sequence: str,
    confidence: Sequence[float],
    threshold: float,
    *,
    strict: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    clean_sequence = sequence.strip().upper().replace("T", "U")
    seq_len = len(clean_sequence)
    tensor = torch.zeros((seq_len, len(_TOKEN_ORDER)), dtype=torch.float32)
    mask = torch.zeros(seq_len, dtype=torch.float32)

    pos = 0
    for idx, char in enumerate(alignment.strip().upper()):
        if char == "-":
            continue
        if pos >= seq_len:
            if strict:
                raise MSAConversionError("alignment longer than sequence length")
            break
        token_idx = _TOKEN_INDEX.get(char, _TOKEN_INDEX["-"])
        tensor[pos, token_idx] = 1.0
        conf = confidence[idx] if idx < len(confidence) else 1.0
        mask[pos] = 1.0 if conf < threshold else 0.0
        pos += 1

    if strict and pos != seq_len:
        raise MSAConversionError("alignment shorter than sequence length")
    if pos == 0:
        raise MSAConversionError("alignment produced zero ungapped positions")
    return tensor, mask


def _load_confidence_maps(msa_result: StructureMSAResult) -> Dict[str, Sequence[float]]:
    metrics = msa_result.metrics or {}
    candidates = (
        metrics.get("confidence_paths"),
        metrics.get("column_confidence"),
        metrics.get("confidence"),
    )
    for candidate in candidates:
        if isinstance(candidate, Mapping):
            mapping: Dict[str, Sequence[float]] = {}
            for key, payload in candidate.items():
                if isinstance(payload, (list, tuple)):
                    mapping[str(key)] = list(float(val) for val in payload)
                else:
                    try:
                        path = Path(payload)
                        if path.exists():
                            values = [
                                float(val.strip()) for val in path.read_text().split()
                            ]  # simple parser
                            mapping[str(path)] = values
                    except (TypeError, ValueError):
                        continue
            return mapping
    return {}


def _resolve_confidence(
    confidence_cache: Mapping[str, Sequence[float]],
    cluster_id: str,
    alignment_path: Path,
) -> Sequence[float]:
    if not confidence_cache:
        return []
    if cluster_id in confidence_cache:
        return confidence_cache[cluster_id]
    path_key = str(alignment_path)
    if path_key in confidence_cache:
        return confidence_cache[path_key]
    return []


def _resolve_consensus(
    cluster_id: str,
    member: str,
    consensus_map: Mapping[str, Mapping[str, object]] | Mapping[str, object],
) -> Optional[Dict[str, object]]:
    if not consensus_map:
        return None
    # consensus may be keyed by cluster id or by sequence id
    cluster_payload = consensus_map.get(cluster_id) if isinstance(consensus_map, Mapping) else None
    if isinstance(cluster_payload, Mapping):
        return dict(cluster_payload)
    member_payload = consensus_map.get(member) if isinstance(consensus_map, Mapping) else None
    if isinstance(member_payload, Mapping):
        return dict(member_payload)
    return None


__all__ = ["structure_msa_to_feature_records", "MSAConversionError"]
