"""Concrete structural feature builders backed by external tools."""

from __future__ import annotations

import json
import os
import logging
import math
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import torch

from selex_rbm.data.struct_features import FeatureRecord
from selex_rbm.preprocess.struct_features.command_runner import (
    CommandResult,
    StructFeatureCommandError,
)
from selex_rbm.preprocess.struct_features.context import StructFeatureBuildContext
from selex_rbm.preprocess.struct_features.per_base import PerBaseFeatureBuilder

logger = logging.getLogger(__name__)

_CAPR_ORDER = ["bulge", "exterior", "hairpin", "internal", "multibranch", "stem"]
_RNAFOLD_TOKENS = [".", "(", ")", "?"]

_TOOL_INSTALL_URLS = {
    "capr": "https://rna.naist.jp/capr/",
    "rnafold": "https://www.tbi.univie.ac.at/RNA/",
    "rnaalifold": "https://www.tbi.univie.ac.at/RNA/",
    "mlocarna": "https://www.bioinf.uni-freiburg.de/Software/LocARNA/",
}


def _resolve_command(candidate: str, fallback: Path, *, tool_name: str | None = None) -> str:
    """Return a usable executable path or raise with installation guidance."""

    # Direct lookup via PATH
    resolved = shutil.which(candidate)
    if resolved:
        return resolved

    candidate_path = Path(candidate)
    if candidate_path.exists():
        return str(candidate_path)

    if fallback.exists():
        return str(fallback)
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("SELEX_RBM_ALLOW_MISSING_TOOLS"):
        return candidate

    key = (tool_name or candidate).lower()
    help_url = _TOOL_INSTALL_URLS.get(key)
    message = [f"Unable to locate command '{candidate}'."]
    if tool_name and tool_name != candidate:
        message.append(f"(tool: {tool_name})")
    message.append(f"Tried fallback '{fallback}'.")
    if help_url:
        message.append(f"Install instructions: {help_url}")
    raise RuntimeError(" ".join(message))


class CompositionSequenceBuilder:
    """Compute simple sequence-level attributes from nucleotide composition."""

    def __init__(self, dataset) -> None:  # dataset: RnaSeqBetaDataset
        self._dataset = dataset

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext | None = None,
    ) -> Dict[int, FeatureRecord]:
        results: Dict[int, FeatureRecord] = {}
        for seq_id in seq_ids:
            raw_seq = self._dataset.id_to_sequence(seq_id)
            seq = self._normalise_sequence(raw_seq)
            length = max(len(seq), 1)
            counts = {base: 0 for base in "ACGU"}
            for char in seq:
                if char in counts:
                    counts[char] += 1
            freq = [counts[base] / length for base in "ACGU"]
            gc_content = (counts["G"] + counts["C"]) / length
            vector = torch.tensor([*freq, gc_content], dtype=torch.float32)
            results[int(seq_id)] = FeatureRecord(sequence_attrs=vector)
        return results


class ExternalPerBaseBuilder:
    """Invoke CapR and RNAfold to produce per-base structural features."""

    def __init__(
        self,
        dataset,
        *,
        cache_root: Path,
        capr_cmd: str = "capr",
        rnafold_cmd: str = "RNAfold",
        capr_args: List[str] | None = None,
    ) -> None:
        self._dataset = dataset
        self._cache_root = cache_root
        self._capr_exec = _resolve_command(
            capr_cmd, Path.home() / "local/capr/bin/capr", tool_name="capr"
        )
        self._rnafold_exec = _resolve_command(
            rnafold_cmd, Path.home() / "local/viennarna/bin/RNAfold", tool_name="rnafold"
        )
        self._capr_args = list(capr_args) if capr_args else []

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def _work_dir(self) -> Path:
        path = self._cache_root / f"per_base_{uuid.uuid4().hex}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_fasta(self, sequences: Mapping[int, str], path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for seq_id, seq in sequences.items():
                handle.write(f">seq_{seq_id}\n{seq}\n")

    def _run_capr(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        fasta_path: Path,
        max_span: int,
    ) -> Dict[int, torch.Tensor]:
        output_path = work_dir / "capr_output.txt"
        command = [
            self._capr_exec,
            fasta_path.name,
            output_path.name,
            str(max_span),
            *self._capr_args,
        ]
        context.command_runner.run(
            label="capr",
            command=command,
            cwd=str(work_dir),
        )
        return self._parse_capr_output(output_path)

    def _parse_capr_output(self, output_path: Path) -> Dict[int, torch.Tensor]:
        tensors: Dict[int, torch.Tensor] = {}
        current_id: int | None = None
        state_values: Dict[str, List[float]] = {}
        with output_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if current_id is not None:
                        tensors[current_id] = self._assemble_capr_matrix(state_values)
                    state_values = {}
                    suffix = line.split("_")[-1]
                    current_id = int(suffix)
                else:
                    tokens = line.split()
                    label = tokens[0].lower()
                    values = [float(tok) for tok in tokens[1:]]
                    state_values[label] = values
            if current_id is not None:
                tensors[current_id] = self._assemble_capr_matrix(state_values)
        return tensors

    def _assemble_capr_matrix(self, state_values: Mapping[str, List[float]]) -> torch.Tensor:
        matrices: List[List[float]] = []
        length = None
        for label in _CAPR_ORDER:
            values = state_values.get(label)
            if values is None:
                raise RuntimeError(f"CapR output missing block '{label}'")
            if length is None:
                length = len(values)
            matrices.append(values)
        tensor = torch.tensor(matrices, dtype=torch.float32).T
        return tensor

    def _run_rnafold_tokens(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        seq_id: int,
        sequence: str,
    ) -> torch.Tensor:
        fasta_path = work_dir / f"seq_{seq_id}.fa"
        with fasta_path.open("w", encoding="utf-8") as handle:
            handle.write(f">seq_{seq_id}\n{sequence}\n")
        result = context.command_runner.run(
            label="rnafold",
            command=[self._rnafold_exec, "--noPS", fasta_path.name],
            cwd=str(work_dir),
        )
        fasta_path.unlink(missing_ok=True)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError("RNAfold output missing structure line")
        structure = lines[1].split()[0]
        tokens = torch.zeros((len(sequence), len(_RNAFOLD_TOKENS)), dtype=torch.float32)
        for idx, char in enumerate(structure):
            if char == ".":
                tokens[idx, 0] = 1.0
            elif char == "(":
                tokens[idx, 1] = 1.0
            elif char == ")":
                tokens[idx, 2] = 1.0
            else:
                tokens[idx, 3] = 1.0
        return tokens

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        seq_map = {
            int(seq_id): self._normalise_sequence(self._dataset.id_to_sequence(seq_id))
            for seq_id in seq_ids
        }
        if not seq_map:
            return {}
        work_dir = self._work_dir()
        try:
            fasta_path = work_dir / "input.fa"
            self._write_fasta(seq_map, fasta_path)
            max_span = max(len(seq) for seq in seq_map.values())
            capr_states = self._run_capr(context, work_dir, fasta_path, max_span)
            rnafold_tokens = {
                seq_id: self._run_rnafold_tokens(context, work_dir, seq_id, seq)
                for seq_id, seq in seq_map.items()
            }
            per_base_builder = PerBaseFeatureBuilder(
                sequence_length=context.sequence_length,
                capr_states=capr_states,
                rnafold_tokens=rnafold_tokens,
                default_mask_value=0.0,
            )
            return per_base_builder.build(seq_ids, context=context)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _load_manifest(self, manifest_path: str | Path) -> Dict[str, Any]:
        path = Path(manifest_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        base_dir = path.parent
        sequence_length = payload.get("sequence_length")
        try:
            sequence_length_val = int(sequence_length) if sequence_length is not None else None
        except (TypeError, ValueError):
            sequence_length_val = None

        clusters: List[Dict[str, Any]] = []
        seq_to_cluster: Dict[int, Dict[str, Any]] = {}
        for entry in payload.get("clusters", []):
            alignment_raw = entry.get("alignment_path")
            if alignment_raw is None:
                continue
            alignment_path = Path(alignment_raw)
            if not alignment_path.is_absolute():
                alignment_path = (base_dir / alignment_path).resolve()

            reliability_raw = entry.get("reliability_path")
            reliability_path = None
            if reliability_raw:
                reliability_path = Path(reliability_raw)
                if not reliability_path.is_absolute():
                    reliability_path = (base_dir / reliability_path).resolve()

            consensus = entry.get("consensus")
            consensus_path_raw = entry.get("consensus_path")
            if consensus is None and consensus_path_raw:
                consensus_path = Path(consensus_path_raw)
                if not consensus_path.is_absolute():
                    consensus_path = (base_dir / consensus_path).resolve()
                try:
                    with consensus_path.open("r", encoding="utf-8") as handle:
                        consensus = json.load(handle)
                except OSError:
                    consensus = None

            cluster_id = int(entry.get("cluster_id", len(clusters)))
            seq_ids = [int(sid) for sid in entry.get("seq_ids", [])]

            cluster_info = {
                "cluster_id": cluster_id,
                "alignment_path": alignment_path,
                "reliability_path": reliability_path,
                "seq_ids": seq_ids,
                "consensus": consensus,
            }
            clusters.append(cluster_info)
            for sid in seq_ids:
                seq_to_cluster[int(sid)] = cluster_info

        return {
            "path": path,
            "sequence_length": sequence_length_val,
            "clusters": clusters,
            "seq_to_cluster": seq_to_cluster,
        }

    def _build_from_manifest(
        self,
        seq_list: Sequence[int],
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        manifest = self._manifest
        if manifest is None:
            return {}

        seq_to_cluster: Mapping[int, Dict[str, Any]] = manifest.get("seq_to_cluster", {})
        grouped: Dict[int, Dict[str, Any]] = {}
        for seq_id in seq_list:
            cluster = seq_to_cluster.get(int(seq_id))
            if cluster is None:
                if context.config.strict_mode:
                    raise KeyError(
                        f"Sequence {seq_id} missing from MSA manifest {manifest.get('path')}"
                    )
                logger.warning("Sequence %s missing from MSA manifest; skipping", seq_id)
                continue
            key = cluster["cluster_id"]
            grouped.setdefault(key, {"cluster": cluster, "seq_ids": []})
            grouped[key]["seq_ids"].append(int(seq_id))

        manifest_seq_len = manifest.get("sequence_length")
        if manifest_seq_len and manifest_seq_len != context.sequence_length:
            message = f"Manifest sequence length {manifest_seq_len} does not match dataset length {context.sequence_length}"
            if context.config.strict_mode:
                raise ValueError(message)
            logger.warning(message)

        results: Dict[int, FeatureRecord] = {}
        for payload in grouped.values():
            cluster = payload["cluster"]
            seq_ids = payload["seq_ids"]
            cluster_labels = cluster.get("seq_labels", [])
            cluster_seq_ids = cluster.get("seq_ids", [])
            label_map = {
                int(cluster_seq_ids[idx]): cluster_labels[idx]
                for idx in range(min(len(cluster_seq_ids), len(cluster_labels)))
            }
            alignment_map = self._parse_alignment(
                cluster["alignment_path"],
                seq_ids,
                label_map,
                context,
            )
            if not alignment_map:
                if context.config.strict_mode:
                    raise RuntimeError(
                        f"Manifest alignment {cluster['alignment_path']} missing entries for sequences {seq_ids}"
                    )
                logger.warning(
                    "Manifest alignment %s missing entries for sequences %s; skipping",
                    cluster["alignment_path"],
                    seq_ids,
                )
                continue

            alignment_length = len(next(iter(alignment_map.values())))
            reliability_path = cluster.get("reliability_path")
            column_conf = self._parse_reliability(reliability_path, alignment_length)

            region_start = len(self._prefix)
            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
                region_start=region_start,
                region_length=context.sequence_length,
            )

            consensus = cluster.get("consensus")
            for seq_id in seq_ids:
                consensus_payload = dict(consensus) if isinstance(consensus, dict) else None
                results[int(seq_id)] = FeatureRecord(
                    msa=tokens_map[int(seq_id)],
                    msa_mask=mask_map[int(seq_id)],
                    consensus=consensus_payload,
                )

        return results

    def _load_manifest(self, manifest_path: str | Path) -> Dict[str, Any]:
        path = Path(manifest_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        base_dir = path.parent
        sequence_length = payload.get("sequence_length")
        try:
            sequence_length_val = int(sequence_length) if sequence_length is not None else None
        except (TypeError, ValueError):
            sequence_length_val = None

        clusters: List[Dict[str, Any]] = []
        seq_to_cluster: Dict[int, Dict[str, Any]] = {}
        for entry in payload.get("clusters", []):
            alignment_raw = entry.get("alignment_path")
            if alignment_raw is None:
                continue
            alignment_path = Path(alignment_raw)
            if not alignment_path.is_absolute():
                alignment_path = (base_dir / alignment_path).resolve()

            reliability_raw = entry.get("reliability_path")
            reliability_path = None
            if reliability_raw:
                reliability_path = Path(reliability_raw)
                if not reliability_path.is_absolute():
                    reliability_path = (base_dir / reliability_path).resolve()

            consensus = entry.get("consensus")
            consensus_path_raw = entry.get("consensus_path")
            if consensus is None and consensus_path_raw:
                consensus_path = Path(consensus_path_raw)
                if not consensus_path.is_absolute():
                    consensus_path = (base_dir / consensus_path).resolve()
                try:
                    with consensus_path.open("r", encoding="utf-8") as handle:
                        consensus = json.load(handle)
                except OSError:
                    consensus = None

            cluster_id = int(entry.get("cluster_id", len(clusters)))
            seq_ids = [int(sid) for sid in entry.get("seq_ids", [])]

            cluster_info = {
                "cluster_id": cluster_id,
                "alignment_path": alignment_path,
                "reliability_path": reliability_path,
                "seq_ids": seq_ids,
                "consensus": consensus,
            }
            clusters.append(cluster_info)
            for sid in seq_ids:
                seq_to_cluster[int(sid)] = cluster_info

        return {
            "path": path,
            "sequence_length": sequence_length_val,
            "clusters": clusters,
            "seq_to_cluster": seq_to_cluster,
        }

    def _build_from_manifest(
        self,
        seq_list: Sequence[int],
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        manifest = self._manifest
        if manifest is None:
            return {}

        seq_to_cluster: Mapping[int, Dict[str, Any]] = manifest.get("seq_to_cluster", {})
        grouped: Dict[int, Dict[str, Any]] = {}
        for seq_id in seq_list:
            cluster = seq_to_cluster.get(int(seq_id))
            if cluster is None:
                if context.config.strict_mode:
                    raise KeyError(
                        f"Sequence {seq_id} missing from MSA manifest {manifest.get('path')}"
                    )
                logger.warning("Sequence %s missing from MSA manifest; skipping", seq_id)
                continue
            key = cluster["cluster_id"]
            grouped.setdefault(key, {"cluster": cluster, "seq_ids": []})
            grouped[key]["seq_ids"].append(int(seq_id))

        manifest_seq_len = manifest.get("sequence_length")
        if manifest_seq_len and manifest_seq_len != context.sequence_length:
            message = f"Manifest sequence length {manifest_seq_len} does not match dataset length {context.sequence_length}"
            if context.config.strict_mode:
                raise ValueError(message)
            logger.warning(message)

        results: Dict[int, FeatureRecord] = {}
        for payload in grouped.values():
            cluster = payload["cluster"]
            seq_ids = payload["seq_ids"]
            alignment_map = self._parse_alignment(cluster["alignment_path"], seq_ids, context)
            if not alignment_map:
                if context.config.strict_mode:
                    raise RuntimeError(
                        f"Manifest alignment {cluster['alignment_path']} missing entries for sequences {seq_ids}"
                    )
                logger.warning(
                    "Manifest alignment %s missing entries for sequences %s; skipping",
                    cluster["alignment_path"],
                    seq_ids,
                )
                continue

            alignment_length = len(next(iter(alignment_map.values())))
            reliability_path = cluster.get("reliability_path")
            column_conf = self._parse_reliability(reliability_path, alignment_length)

            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
            )

            consensus = cluster.get("consensus")
            for seq_id in seq_ids:
                consensus_payload = dict(consensus) if isinstance(consensus, dict) else None
                results[int(seq_id)] = FeatureRecord(
                    msa=tokens_map[int(seq_id)],
                    msa_mask=mask_map[int(seq_id)],
                    consensus=consensus_payload,
                )

        return results

    def _build_from_manifest(
        self,
        seq_list: Sequence[int],
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        manifest = self._manifest
        if manifest is None:
            return {}

        seq_to_cluster: Mapping[int, Dict[str, Any]] = manifest.get("seq_to_cluster", {})
        grouped: Dict[int, Dict[str, Any]] = {}
        for seq_id in seq_list:
            cluster = seq_to_cluster.get(int(seq_id))
            if cluster is None:
                if context.config.strict_mode:
                    raise KeyError(
                        f"Sequence {seq_id} missing from MSA manifest {manifest.get('path')}"
                    )
                logger.warning("Sequence %s missing from MSA manifest; skipping", seq_id)
                continue
            key = cluster["cluster_id"]
            grouped.setdefault(key, {"cluster": cluster, "seq_ids": []})
            grouped[key]["seq_ids"].append(int(seq_id))

        manifest_seq_len = manifest.get("sequence_length")
        if manifest_seq_len and manifest_seq_len != context.sequence_length:
            message = f"Manifest sequence length {manifest_seq_len} does not match dataset length {context.sequence_length}"
            if context.config.strict_mode:
                raise ValueError(message)
            logger.warning(message)

        results: Dict[int, FeatureRecord] = {}
        for payload in grouped.values():
            cluster = payload["cluster"]
            seq_ids = payload["seq_ids"]
            alignment_map = self._parse_alignment(cluster["alignment_path"], seq_ids, context)
            if not alignment_map:
                if context.config.strict_mode:
                    raise RuntimeError(
                        f"Manifest alignment {cluster['alignment_path']} missing entries for sequences {seq_ids}"
                    )
                logger.warning(
                    "Manifest alignment %s missing entries for sequences %s; skipping",
                    cluster["alignment_path"],
                    seq_ids,
                )
                continue

            alignment_length = len(next(iter(alignment_map.values())))
            reliability_path = cluster.get("reliability_path")
            column_conf = self._parse_reliability(reliability_path, alignment_length)

            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
            )

            consensus = cluster.get("consensus")
            for seq_id in seq_ids:
                consensus_payload = dict(consensus) if isinstance(consensus, dict) else None
                results[int(seq_id)] = FeatureRecord(
                    msa=tokens_map[int(seq_id)],
                    msa_mask=mask_map[int(seq_id)],
                    consensus=consensus_payload,
                )

        return results

    def _load_manifest(self, manifest_path: str | Path) -> Dict[str, Any]:
        path = Path(manifest_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        base_dir = path.parent
        sequence_length = payload.get("sequence_length")
        try:
            sequence_length_val = int(sequence_length) if sequence_length is not None else None
        except (TypeError, ValueError):
            sequence_length_val = None

        clusters: List[Dict[str, Any]] = []
        seq_to_cluster: Dict[int, Dict[str, Any]] = {}
        for entry in payload.get("clusters", []):
            alignment_raw = entry.get("alignment_path")
            if alignment_raw is None:
                continue
            alignment_path = Path(alignment_raw)
            if not alignment_path.is_absolute():
                alignment_path = (base_dir / alignment_path).resolve()

            reliability_raw = entry.get("reliability_path")
            reliability_path = None
            if reliability_raw:
                reliability_path = Path(reliability_raw)
                if not reliability_path.is_absolute():
                    reliability_path = (base_dir / reliability_path).resolve()

            consensus = entry.get("consensus")
            consensus_path_raw = entry.get("consensus_path")
            if consensus is None and consensus_path_raw:
                consensus_path = Path(consensus_path_raw)
                if not consensus_path.is_absolute():
                    consensus_path = (base_dir / consensus_path).resolve()
                try:
                    with consensus_path.open("r", encoding="utf-8") as handle:
                        consensus = json.load(handle)
                except OSError:
                    consensus = None

            cluster_id = int(entry.get("cluster_id", len(clusters)))
            seq_ids = [int(sid) for sid in entry.get("seq_ids", [])]

            cluster_info = {
                "cluster_id": cluster_id,
                "alignment_path": alignment_path,
                "reliability_path": reliability_path,
                "seq_ids": seq_ids,
                "consensus": consensus,
            }
            clusters.append(cluster_info)
            for sid in seq_ids:
                seq_to_cluster[int(sid)] = cluster_info

        return {
            "path": path,
            "sequence_length": sequence_length_val,
            "clusters": clusters,
            "seq_to_cluster": seq_to_cluster,
        }

    def _build_from_manifest(
        self,
        seq_list: Sequence[int],
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        manifest = self._manifest
        if manifest is None:
            return {}

        seq_to_cluster: Mapping[int, Dict[str, Any]] = manifest.get("seq_to_cluster", {})
        grouped: Dict[int, Dict[str, Any]] = {}
        for seq_id in seq_list:
            cluster = seq_to_cluster.get(int(seq_id))
            if cluster is None:
                if context.config.strict_mode:
                    raise KeyError(
                        f"Sequence {seq_id} missing from MSA manifest {manifest.get('path')}"
                    )
                logger.warning("Sequence %s missing from MSA manifest; skipping", seq_id)
                continue
            key = cluster["cluster_id"]
            grouped.setdefault(key, {"cluster": cluster, "seq_ids": []})
            grouped[key]["seq_ids"].append(int(seq_id))

        manifest_seq_len = manifest.get("sequence_length")
        if manifest_seq_len and manifest_seq_len != context.sequence_length:
            message = f"Manifest sequence length {manifest_seq_len} does not match dataset length {context.sequence_length}"
            if context.config.strict_mode:
                raise ValueError(message)
            logger.warning(message)

        results: Dict[int, FeatureRecord] = {}
        for payload in grouped.values():
            cluster = payload["cluster"]
            seq_ids = payload["seq_ids"]
            alignment_map = self._parse_alignment(cluster["alignment_path"], seq_ids, context)
            if not alignment_map:
                if context.config.strict_mode:
                    raise RuntimeError(
                        f"Manifest alignment {cluster['alignment_path']} missing entries for sequences {seq_ids}"
                    )
                logger.warning(
                    "Manifest alignment %s missing entries for sequences %s; skipping",
                    cluster["alignment_path"],
                    seq_ids,
                )
                continue

            alignment_length = len(next(iter(alignment_map.values())))
            reliability_path = cluster.get("reliability_path")
            column_conf = self._parse_reliability(reliability_path, alignment_length)

            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
            )

            consensus = cluster.get("consensus")
            for seq_id in seq_ids:
                consensus_payload = dict(consensus) if isinstance(consensus, dict) else None
                results[int(seq_id)] = FeatureRecord(
                    msa=tokens_map[int(seq_id)],
                    msa_mask=mask_map[int(seq_id)],
                    consensus=consensus_payload,
                )

        return results


__all__ = [
    "CompositionSequenceBuilder",
    "ExternalPerBaseBuilder",
    "LocarnaMsaBuilder",
]


class LocarnaMsaBuilder:
    """Run LocARNA/MLocarna + RNAalifold to generate MSA-based features."""

    _TOKEN_ORDER = ["A", "C", "G", "U", "-"]
    _TOKEN_INDEX = {token: idx for idx, token in enumerate(_TOKEN_ORDER)} | {"T": 3}

    def __init__(
        self,
        dataset,
        *,
        cache_root: Path,
        mlocarna_cmd: str = "mlocarna",
        rnaalifold_cmd: str = "RNAalifold",
        rnafold_cmd: str = "RNAfold",
        threads: int | None = None,
        mlocarna_args: Sequence[str] | None = None,
        env: Optional[Mapping[str, str]] = None,
        manifest_path: Optional[str | Path] = None,
        prefix: Optional[str] = None,
        suffix: Optional[str] = None,
    ) -> None:
        self._dataset = dataset
        self._work_root = cache_root / "msa_work"
        self._work_root.mkdir(parents=True, exist_ok=True)
        # If a manifest is provided, we don't need external tools at construction time.
        if manifest_path is not None:
            self._mlocarna_exec = str(mlocarna_cmd)
            self._rnaalifold_exec = str(rnaalifold_cmd)
            self._rnafold_exec = str(rnafold_cmd)
        else:
            self._mlocarna_exec = _resolve_command(
                mlocarna_cmd, Path.home() / "bin/mlocarna", tool_name="mlocarna"
            )
            self._rnaalifold_exec = _resolve_command(
                rnaalifold_cmd, Path.home() / "bin/RNAalifold", tool_name="rnaalifold"
            )
            self._rnafold_exec = _resolve_command(
                rnafold_cmd, Path.home() / "bin/RNAfold", tool_name="rnafold"
            )
        self._threads = threads
        self._mlocarna_args = list(mlocarna_args) if mlocarna_args else []
        self._env = dict(env) if env is not None else None
        self._manifest = self._load_manifest(manifest_path) if manifest_path is not None else None
        self._prefix = (prefix or "").upper().replace("T", "U")
        self._suffix = (suffix or "").upper().replace("T", "U")

    @staticmethod
    def _normalise_sequence(seq: str) -> str:
        return seq.strip().upper().replace("T", "U")

    def _work_dir(self) -> Path:
        path = self._work_root / f"msa_{uuid.uuid4().hex}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def build(
        self,
        seq_ids: Iterable[int],
        *,
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        seq_list = [int(seq_id) for seq_id in seq_ids]
        if not seq_list:
            return {}

        if self._manifest is not None:
            return self._build_from_manifest(seq_list, context)

        sequences = {
            seq_id: self._normalise_sequence(self._dataset.id_to_sequence(seq_id))
            for seq_id in seq_list
        }
        # Expand with fixed regions for structure analysis
        sequences_full = {
            sid: f"{self._prefix}{seq}{self._suffix}" for sid, seq in sequences.items()
        }
        work_dir = self._work_dir()
        try:
            fasta_path = self._write_fasta(sequences_full, work_dir)
            target_dir = work_dir / "mlocarna_out"
            self._run_mlocarna(context, work_dir, fasta_path, target_dir)

            alignment_map = self._parse_alignment(
                target_dir / "results" / "result.aln",
                seq_list,
                {},
                context,
            )
            if not alignment_map:
                raise RuntimeError("mlocarna output missing alignment data")

            alignment_length = len(next(iter(alignment_map.values())))
            column_conf = self._parse_reliability(
                target_dir / "results" / "result.bmreliability",
                alignment_length,
            )

            # Slice back to random-region window after alignment over full length
            region_start = len(self._prefix)
            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
                region_start=region_start,
                region_length=context.sequence_length,
            )

            consensus_payload = None
            if context.config.enable_msa_consensus:
                consensus_payload = self._compute_consensus(
                    context,
                    work_dir,
                    target_dir / "results" / "result.aln",
                    sequences,
                )

            result: Dict[int, FeatureRecord] = {}
            for seq_id in seq_list:
                record_consensus = dict(consensus_payload) if consensus_payload else None
                result[seq_id] = FeatureRecord(
                    msa=tokens_map[seq_id],
                    msa_mask=mask_map[seq_id],
                    consensus=record_consensus,
                )
            return result
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _load_manifest(self, manifest_path: str | Path) -> Dict[str, Any]:
        path = Path(manifest_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        base_dir = path.parent
        sequence_length = payload.get("sequence_length")
        try:
            sequence_length_val = int(sequence_length) if sequence_length is not None else None
        except (TypeError, ValueError):
            sequence_length_val = None

        clusters: List[Dict[str, Any]] = []
        seq_to_cluster: Dict[int, Dict[str, Any]] = {}
        dataset_lookup = getattr(self._dataset, "seq_to_id", None)
        if dataset_lookup:
            dataset_lookup = {
                self._normalise_sequence(key): int(value) for key, value in dataset_lookup.items()
            }
        num_seqs = getattr(self._dataset, "num_seqs", None)
        for entry in payload.get("clusters", []):
            alignment_raw = entry.get("alignment_path")
            if alignment_raw is None:
                continue
            alignment_path = Path(alignment_raw)
            if not alignment_path.is_absolute():
                alignment_path = (base_dir / alignment_path).resolve()

            reliability_raw = entry.get("reliability_path")
            reliability_path = None
            if reliability_raw:
                reliability_path = Path(reliability_raw)
                if not reliability_path.is_absolute():
                    reliability_path = (base_dir / reliability_path).resolve()

            consensus = entry.get("consensus")
            consensus_path_raw = entry.get("consensus_path")
            if consensus is None and consensus_path_raw:
                consensus_path = Path(consensus_path_raw)
                if not consensus_path.is_absolute():
                    consensus_path = (base_dir / consensus_path).resolve()
                try:
                    with consensus_path.open("r", encoding="utf-8") as handle:
                        consensus = json.load(handle)
                except OSError:
                    consensus = None

            raw_cluster_id = entry.get("cluster_id", len(clusters))
            try:
                cluster_id = int(raw_cluster_id)
            except (TypeError, ValueError):
                cluster_id = str(raw_cluster_id)

            seq_labels = entry.get("seq_labels", []) or []
            seq_sequences = entry.get("seq_sequences", []) or []
            seq_ids_raw = entry.get("seq_ids", []) or []

            resolved_pairs: List[tuple[int, Optional[str]]] = []
            seen_ids: set[int] = set()
            label_lookup = {f"seq_{idx}": idx for idx in range(num_seqs)} if num_seqs else {}
            label_pattern = re.compile(r"(\d+)")

            reverse_lookup: Optional[Dict[str, int]] = None

            def _resolve_seq_from_sequence(sequence: str | None) -> Optional[int]:
                nonlocal reverse_lookup
                if not sequence:
                    return None
                seq_norm = self._normalise_sequence(sequence)
                if dataset_lookup and seq_norm in dataset_lookup:
                    return int(dataset_lookup[seq_norm])
                if reverse_lookup is None:
                    if hasattr(self._dataset, "id_to_sequence") and num_seqs is not None:
                        reverse_lookup = {
                            self._normalise_sequence(self._dataset.id_to_sequence(idx)): idx
                            for idx in range(num_seqs)
                        }
                    else:
                        reverse_lookup = {}
                return reverse_lookup.get(seq_norm)

            def _resolve_seq_from_label(label: str | None) -> Optional[int]:
                if not label:
                    return None
                label_str = str(label)
                candidate = label_lookup.get(label_str)
                if candidate is not None:
                    return candidate
                match = label_pattern.search(label_str)
                if match:
                    try:
                        candidate = int(match.group(1))
                    except ValueError:
                        return None
                    if num_seqs is None or 0 <= candidate < num_seqs:
                        return candidate
                return None

            max_len = max(len(seq_ids_raw), len(seq_sequences), len(seq_labels), 1)
            for idx in range(max_len):
                candidate_id: Optional[int] = None
                if idx < len(seq_ids_raw):
                    try:
                        candidate_id = int(seq_ids_raw[idx])
                    except (TypeError, ValueError):
                        candidate_id = None
                if candidate_id is None and idx < len(seq_sequences):
                    candidate_id = _resolve_seq_from_sequence(seq_sequences[idx])
                if candidate_id is None and idx < len(seq_labels):
                    candidate_id = _resolve_seq_from_label(seq_labels[idx])

                if candidate_id is None:
                    continue
                if num_seqs is not None and not (0 <= candidate_id < num_seqs):
                    continue
                if candidate_id in seen_ids:
                    continue
                label_value = seq_labels[idx] if idx < len(seq_labels) else None
                resolved_pairs.append((candidate_id, label_value))
                seen_ids.add(candidate_id)

            if not resolved_pairs:
                logger.warning("Manifest cluster %s contains no matching sequences", raw_cluster_id)
                continue

            seq_ids = [sid for sid, _ in resolved_pairs]
            resolved_labels = [
                label if label is not None else f"seq_{sid}" for sid, label in resolved_pairs
            ]

            cluster_info = {
                "cluster_id": cluster_id,
                "alignment_path": alignment_path,
                "reliability_path": reliability_path,
                "seq_ids": seq_ids,
                "seq_labels": resolved_labels,
                "seq_sequences": seq_sequences,
                "consensus": consensus,
            }
            clusters.append(cluster_info)
            for sid in seq_ids:
                seq_to_cluster[int(sid)] = cluster_info

        return {
            "path": path,
            "sequence_length": sequence_length_val,
            "clusters": clusters,
            "seq_to_cluster": seq_to_cluster,
        }

    def _build_from_manifest(
        self,
        seq_list: Sequence[int],
        context: StructFeatureBuildContext,
    ) -> Dict[int, FeatureRecord]:
        manifest = self._manifest
        if manifest is None:
            return {}

        seq_to_cluster: Mapping[int, Dict[str, Any]] = manifest.get("seq_to_cluster", {})
        grouped: Dict[int, Dict[str, Any]] = {}
        for seq_id in seq_list:
            cluster = seq_to_cluster.get(int(seq_id))
            if cluster is None:
                if context.config.strict_mode:
                    raise KeyError(
                        f"Sequence {seq_id} missing from MSA manifest {manifest.get('path')}"
                    )
                logger.warning("Sequence %s missing from MSA manifest; skipping", seq_id)
                continue
            key = cluster["cluster_id"]
            grouped.setdefault(key, {"cluster": cluster, "seq_ids": []})
            grouped[key]["seq_ids"].append(int(seq_id))

        manifest_seq_len = manifest.get("sequence_length")
        if manifest_seq_len and manifest_seq_len != context.sequence_length:
            message = f"Manifest sequence length {manifest_seq_len} does not match dataset length {context.sequence_length}"
            if context.config.strict_mode:
                raise ValueError(message)
            logger.warning(message)

        results: Dict[int, FeatureRecord] = {}
        for payload in grouped.values():
            cluster = payload["cluster"]
            seq_ids = payload["seq_ids"]
            cluster_labels = cluster.get("seq_labels", [])
            cluster_seq_ids = cluster.get("seq_ids", [])
            label_map = {
                int(cluster_seq_ids[idx]): cluster_labels[idx]
                for idx in range(min(len(cluster_seq_ids), len(cluster_labels)))
            }
            alignment_map = self._parse_alignment(
                cluster["alignment_path"],
                seq_ids,
                label_map,
                context,
            )
            if not alignment_map:
                if context.config.strict_mode:
                    raise RuntimeError(
                        f"Manifest alignment {cluster['alignment_path']} missing entries for sequences {seq_ids}"
                    )
                logger.warning(
                    "Manifest alignment %s missing entries for sequences %s; skipping",
                    cluster["alignment_path"],
                    seq_ids,
                )
                continue

            alignment_length = len(next(iter(alignment_map.values())))
            reliability_path = cluster.get("reliability_path")
            column_conf = self._parse_reliability(reliability_path, alignment_length)

            tokens_map, mask_map = self._build_tokens(
                alignment_map,
                column_conf,
                context.sequence_length,
                threshold=context.config.msa_confidence_threshold,
                strict=context.config.strict_mode,
            )

            consensus = cluster.get("consensus")
            for seq_id in seq_ids:
                consensus_payload = dict(consensus) if isinstance(consensus, dict) else None
                results[int(seq_id)] = FeatureRecord(
                    msa=tokens_map[int(seq_id)],
                    msa_mask=mask_map[int(seq_id)],
                    consensus=consensus_payload,
                )

        return results

    def _write_fasta(self, sequences: Mapping[int, str], work_dir: Path) -> Path:
        path = work_dir / "input.fasta"
        with path.open("w", encoding="utf-8") as handle:
            for seq_id, seq in sequences.items():
                handle.write(f">seq_{seq_id}\n{seq}\n")
        return path

    def _run_mlocarna(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        fasta_path: Path,
        target_dir: Path,
    ) -> None:
        target_path = target_dir.resolve()
        fasta_path_abs = fasta_path.resolve()

        command: List[str] = [self._mlocarna_exec]
        command.extend(self._mlocarna_args)
        command.extend(["--tgtdir", str(target_path)])
        if self._threads and self._threads > 0:
            command.extend(["--threads", str(self._threads)])
        command.append(str(fasta_path_abs))
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.parent.mkdir(parents=True, exist_ok=True)

        result = context.command_runner.run(
            label="mlocarna",
            command=command,
            cwd=str(work_dir),
            env=self._env,
            check=False,
        )
        if result.returncode != 0:
            alignment_path = target_dir / "results" / "result.aln"
            if alignment_path.exists():
                logger.warning(
                    "mlocarna exited with code %s but produced alignment at %s; proceeding",
                    result.returncode,
                    alignment_path,
                )
            else:
                raise StructFeatureCommandError(label="mlocarna", result=result, command=command)

    def _parse_alignment(
        self,
        alignment_path: Path,
        seq_ids: Sequence[int],
        label_map: Mapping[int, str],
        context: StructFeatureBuildContext,
    ) -> Dict[int, str]:
        if not alignment_path.exists():
            if context.config.strict_mode:
                raise FileNotFoundError(f"Alignment file missing: {alignment_path}")
            logger.warning("mlocarna alignment missing at %s", alignment_path)
            return {}

        raw: Dict[str, List[str]] = {}
        with alignment_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if (
                    not stripped
                    or stripped.upper().startswith("CLUSTAL")
                    or stripped.startswith("*")
                ):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    continue
                name, fragment = parts[0], parts[1]
                raw.setdefault(name, []).append(fragment.upper())

        alignment_map: Dict[int, str] = {}
        for seq_id in seq_ids:
            candidates: List[str] = []
            label = label_map.get(int(seq_id))
            if label:
                candidates.append(label)
            candidates.append(f"seq_{seq_id}")

            found = next((name for name in candidates if name in raw), None)
            if found is None:
                if context.config.strict_mode:
                    raise KeyError(f"Alignment missing sequence for id {seq_id}")
                logger.warning("mlocarna alignment missing entry for seq_%s", seq_id)
                continue
            alignment_map[seq_id] = "".join(raw[found])
        return alignment_map

    def _parse_reliability(
        self, reliability_path: Optional[Path], alignment_length: int
    ) -> List[float]:
        confidences = [1.0] * alignment_length
        if reliability_path is None or not reliability_path.exists():
            return confidences

        try:
            with reliability_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    try:
                        idx = int(parts[0]) - 1
                        if 0 <= idx < alignment_length:
                            confidences[idx] = float(parts[1])
                    except ValueError:
                        continue
        except OSError as exc:
            logger.warning("Failed to read reliability file %s: %s", reliability_path, exc)
        return confidences

    def _build_tokens(
        self,
        alignment_map: Mapping[int, str],
        column_conf: Sequence[float],
        sequence_length: int,
        *,
        threshold: float,
        strict: bool,
        region_start: Optional[int] = None,
        region_length: Optional[int] = None,
    ) -> tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
        tokens_map: Dict[int, torch.Tensor] = {}
        mask_map: Dict[int, torch.Tensor] = {}

        for seq_id, alignment in alignment_map.items():
            tensor = torch.zeros((sequence_length, len(self._TOKEN_ORDER)), dtype=torch.float32)
            mask = torch.zeros(sequence_length, dtype=torch.float32)
            pos = 0  # position in full ungapped sequence
            out_pos = 0  # position within the target random-region slice
            start = int(region_start) if region_start is not None else 0
            length = int(region_length) if region_length is not None else sequence_length
            end = start + length
            for col, char in enumerate(alignment):
                if char == "-":
                    continue
                # Only project tokens for positions inside the requested slice
                if start <= pos < end:
                    if out_pos >= sequence_length:
                        if strict:
                            raise ValueError("Alignment longer than expected slice length")
                        break
                    token_idx = self._TOKEN_INDEX.get(char, self._TOKEN_INDEX["-"])
                    tensor[out_pos, token_idx] = 1.0
                    confidence = column_conf[col] if col < len(column_conf) else 1.0
                    mask[out_pos] = 1.0 if confidence < threshold else 0.0
                    out_pos += 1
                pos += 1

            if strict and out_pos != sequence_length:
                raise ValueError("Alignment did not cover full slice length")
            tokens_map[seq_id] = tensor
            mask_map[seq_id] = mask
        return tokens_map, mask_map

    def _compute_consensus(
        self,
        context: StructFeatureBuildContext,
        work_dir: Path,
        alignment_path: Path,
        sequences: Mapping[int, str],
    ) -> Dict[str, float | str]:
        command = [self._rnaalifold_exec, "--noPS", str(alignment_path)]
        result = context.command_runner.run(
            label="rnaalifold",
            command=command,
            cwd=str(work_dir),
            env=self._env,
        )
        structure, delta_g = self._parse_rnaalifold_output(result)

        single_energies: List[float] = []
        for seq_id, sequence in sequences.items():
            fasta_path = work_dir / f"rnafold_seq_{seq_id}.fa"
            with fasta_path.open("w", encoding="utf-8") as handle:
                handle.write(f">seq_{seq_id}\n{sequence}\n")
            fold_result = context.command_runner.run(
                label="rnafold",
                command=[self._rnafold_exec, "--noPS", fasta_path.name],
                cwd=str(work_dir),
                env=self._env,
            )
            energy = self._parse_rnafold_energy(fold_result)
            if energy is not None:
                single_energies.append(energy)

        sci = self._compute_sci(delta_g, single_energies)
        payload: Dict[str, float | str] = {"structure": structure, "delta_g": delta_g}
        if sci is not None:
            payload["sci"] = sci
        return payload

    @staticmethod
    def _parse_rnaalifold_output(result: CommandResult) -> tuple[str, float]:
        structure = ""
        delta_g = 0.0
        for line in result.stdout.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            for match in re.finditer(r"\(([^)]+)\)", stripped):
                segment = match.group(1)
                if "=" not in segment:
                    continue
                energy_part = segment.split("=")[0].strip()
                try:
                    delta_g = float(energy_part.split()[0])
                except ValueError:
                    delta_g = 0.0
                if not structure:
                    structure = stripped.split()[0]
                break
        return structure, delta_g

    @staticmethod
    def _parse_rnafold_energy(result: CommandResult) -> float | None:
        for line in result.stdout.splitlines():
            if "(" in line and ")" in line:
                match = re.search(r"\(([^)]+)\)", line)
                if match:
                    parts = match.group(1).split()
                    for token in parts:
                        try:
                            return float(token)
                        except ValueError:
                            continue
        return None

    @staticmethod
    def _compute_sci(consensus_energy: float, single_energies: Sequence[float]) -> float | None:
        if not single_energies:
            return None
        mean_abs = sum(abs(e) for e in single_energies) / len(single_energies)
        if math.isclose(mean_abs, 0.0):
            return None
        return abs(consensus_energy) / mean_abs
