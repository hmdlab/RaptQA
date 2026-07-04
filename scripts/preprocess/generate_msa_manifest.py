#!/usr/bin/env python3
"""Generate an MSA manifest JSON from a directory of alignment outputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass
class AlignmentSequence:
    label: str
    sequence: str
    seq_id: Optional[int]


@dataclass
class ClusterEntry:
    cluster_id: str
    alignment_path: Path
    reliability_path: Optional[Path]
    consensus_path: Optional[Path]
    sequences: List[AlignmentSequence]


_NAME_PATTERN = re.compile(r"seq_(\d+)")


def parse_alignment(alignment_path: Path) -> List[AlignmentSequence]:
    segments: Dict[str, List[str]] = {}
    id_map: Dict[str, Optional[int]] = {}
    with alignment_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.upper().startswith("CLUSTAL") or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            label = parts[0]
            segment = parts[1].replace("-", "").replace(".", "")
            segments.setdefault(label, []).append(segment)
            match = _NAME_PATTERN.match(label)
            id_map[label] = int(match.group(1)) if match else None

    sequences: List[AlignmentSequence] = []
    for label, chunks in segments.items():
        sequence = "".join(chunks)
        sequences.append(
            AlignmentSequence(
                label=label,
                sequence=sequence,
                seq_id=id_map.get(label),
            )
        )
    return sequences


def _cluster_key_from_path(path: Path) -> str:
    stem = path.stem
    match = re.search(r"(\d+)", stem)
    if match:
        return match.group(1).zfill(4)
    return stem


def _normalize_cluster_id(value: object) -> str:
    if isinstance(value, int):
        return f"{value:04d}"
    text = str(value)
    match = re.search(r"(\d+)", text)
    if match:
        return match.group(1).zfill(4)
    return text


def _load_raptranker_metadata(
    manifest_path: Path,
) -> tuple[Dict[str, Dict[str, object]], Optional[str]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    stage = payload.get("stage")
    clusters_meta: Dict[str, Dict[str, object]] = {}
    for cluster in payload.get("clusters", []):
        cluster_id_raw = cluster.get("cluster_id")
        if cluster_id_raw is None:
            continue
        key = _normalize_cluster_id(cluster_id_raw)
        meta: Dict[str, object] = {"cluster_id": cluster_id_raw}
        if "size" in cluster:
            meta["size"] = cluster["size"]
        if "sum_value" in cluster:
            meta["sum_value"] = cluster["sum_value"]
        seq_ids: List[int] = []
        for item in cluster.get("seq_ids", []):
            try:
                seq_ids.append(int(item))
            except (TypeError, ValueError):
                continue
        if seq_ids:
            meta["seq_ids"] = seq_ids
        headers = cluster.get("headers")
        if isinstance(headers, list) and headers:
            meta["headers"] = [str(h) for h in headers]
        sequences = cluster.get("sequences")
        if isinstance(sequences, list) and sequences:
            meta["sequences"] = [str(s) for s in sequences]
        if stage is not None:
            meta["stage"] = stage
        clusters_meta[key] = meta
    return clusters_meta, stage


def discover_clusters(root: Path) -> Iterable[ClusterEntry]:
    candidates: Dict[str, ClusterEntry] = {}
    for aln_path in sorted(root.rglob("*.aln")):
        if aln_path.name == "result.aln":
            try:
                parent_dir = aln_path.parent
                grandparent = parent_dir.parent
            except IndexError:  # pragma: no cover - defensive
                grandparent = None
            if grandparent == root:
                # Skip global result alignment at the root level
                continue
            cluster_dir = aln_path.parent
            if cluster_dir.name == "results":
                cluster_dir = cluster_dir.parent
            cluster_key = _cluster_key_from_path(Path(cluster_dir.name))
            search_root = cluster_dir / "results"
        else:
            cluster_dir = aln_path.parent
            cluster_key = _cluster_key_from_path(aln_path)
            search_root = cluster_dir

        reliability = search_root / "result.bmreliability"
        if not reliability.exists():
            reliability = None
        consensus = None
        for name in ("consensus.json", "result.consensus.json"):
            candidate = search_root / name
            if candidate.exists():
                consensus = candidate
                break

        sequences = parse_alignment(aln_path)
        if not sequences:
            continue

        candidates[cluster_key] = ClusterEntry(
            cluster_id=cluster_key,
            alignment_path=aln_path.resolve(),
            reliability_path=reliability.resolve() if reliability else None,
            consensus_path=consensus.resolve() if consensus else None,
            sequences=sequences,
        )

    return candidates.values()


def build_manifest(
    entries: Sequence[ClusterEntry],
    sequence_length: Optional[int],
    dataset_lookup: Optional[Dict[str, int]] = None,
    *,
    raptranker_meta: Optional[Dict[str, Dict[str, object]]] = None,
    raptranker_stage: Optional[str] = None,
    raptranker_manifest_path: Optional[Path] = None,
) -> Dict[str, object]:
    clusters = []
    for entry in entries:
        seq_id_set: set[int] = set()
        for seq in entry.sequences:
            sequence_norm = seq.sequence.upper().replace("T", "U")
            if dataset_lookup and sequence_norm in dataset_lookup:
                seq_id_set.add(int(dataset_lookup[sequence_norm]))
            elif seq.seq_id is not None:
                seq_id_set.add(int(seq.seq_id))
        cluster_payload: Dict[str, object] = {
            "cluster_id": entry.cluster_id,
            "alignment_path": str(entry.alignment_path),
            "seq_labels": [seq.label for seq in entry.sequences],
            "seq_sequences": [seq.sequence for seq in entry.sequences],
        }
        raptranker_payload: Dict[str, object] = {}
        if raptranker_meta:
            meta = raptranker_meta.get(entry.cluster_id)
            if meta:
                meta_seq_ids = meta.get("seq_ids")
                if isinstance(meta_seq_ids, list):
                    for item in meta_seq_ids:
                        try:
                            seq_id_set.add(int(item))
                        except (TypeError, ValueError):
                            continue
                for key in ("cluster_id", "size", "sum_value", "stage"):
                    if key in meta and meta[key] is not None:
                        raptranker_payload[key] = meta[key]
                headers = meta.get("headers")
                if isinstance(headers, list) and headers:
                    raptranker_payload["headers"] = headers
                sequences_meta = meta.get("sequences")
                if isinstance(sequences_meta, list) and sequences_meta:
                    raptranker_payload["sequences"] = sequences_meta
        cluster_payload["seq_ids"] = sorted(seq_id_set)
        if entry.reliability_path is not None:
            cluster_payload["reliability_path"] = str(entry.reliability_path)
        if entry.consensus_path is not None:
            cluster_payload["consensus_path"] = str(entry.consensus_path)
        if raptranker_payload:
            cluster_payload["raptranker"] = raptranker_payload
        clusters.append(cluster_payload)
    manifest: Dict[str, object] = {"clusters": clusters}
    if sequence_length is not None:
        manifest["sequence_length"] = int(sequence_length)
    if raptranker_stage is not None:
        manifest["raptranker_stage"] = raptranker_stage
    if raptranker_manifest_path is not None:
        manifest["raptranker_manifest"] = str(raptranker_manifest_path)
    return manifest


def write_cluster_fastas(entries: Sequence[ClusterEntry], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        fasta_path = output_dir / f"cluster_{entry.cluster_id}.fasta"
        with fasta_path.open("w", encoding="utf-8") as handle:
            for seq in entry.sequences:
                handle.write(f">{seq.label}\n{seq.sequence}\n")


def write_cluster_metadata(entries: Sequence[ClusterEntry], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "cluster_id",
        "alignment_path",
        "reliability_path",
        "consensus_path",
        "num_sequences",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "cluster_id": entry.cluster_id,
                    "alignment_path": str(entry.alignment_path),
                    "reliability_path": (
                        str(entry.reliability_path) if entry.reliability_path else ""
                    ),
                    "consensus_path": str(entry.consensus_path) if entry.consensus_path else "",
                    "num_sequences": len(entry.sequences),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manifest for LocARNA-based MSA caches")
    parser.add_argument(
        "alignment_root", type=Path, help="Directory containing cluster alignment outputs"
    )
    parser.add_argument("--output", type=Path, required=True, help="Path to output manifest JSON")
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Optional expected sequence length for validation",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional path to the dataset directory; if provided, sequences will be mapped to dataset IDs.",
    )
    parser.add_argument(
        "--raptranker-manifest",
        type=Path,
        default=None,
        help="Optional RaptRanker cluster_manifest.json to merge metadata",
    )
    parser.add_argument(
        "--cluster-fasta-dir",
        type=Path,
        default=None,
        help="Optional directory to write per-cluster FASTA files",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=None,
        help="Optional CSV path for cluster metadata summary",
    )
    if hasattr(argparse, "BooleanOptionalAction"):
        bool_action = argparse.BooleanOptionalAction  # type: ignore[attr-defined]
    else:  # pragma: no cover - compatibility guard

        class bool_action(argparse.Action):  # type: ignore[misc]
            def __init__(self, option_strings, dest, default=None, **kwargs):
                opts = []
                for opt in option_strings:
                    if not opt.startswith("--no-"):
                        opts.append(opt)
                        opts.append("--no-" + opt.lstrip("-"))
                super().__init__(option_strings=opts, dest=dest, nargs=0, default=default, **kwargs)

            def __call__(self, parser, namespace, values, option_string=None):
                setattr(namespace, self.dest, not option_string.startswith("--no-"))

    parser.add_argument(
        "--include-base-one-hot",
        action=bool_action,  # type: ignore[arg-type]
        default=True,
        help="Whether manifests should record that base one-hot features are enabled",
    )
    args = parser.parse_args()

    alignment_root: Path = args.alignment_root.expanduser().resolve()
    if not alignment_root.is_dir():
        raise SystemExit(f"Alignment root {alignment_root} is not a directory")

    dataset_lookup: Optional[Dict[str, int]] = None
    if args.dataset_dir is not None:
        try:
            from selex_rbm.data import RnaSeqBetaDataset

            dataset = RnaSeqBetaDataset(str(args.dataset_dir))
            dataset_lookup = dataset.seq_to_id
        except Exception as exc:  # pragma: no cover - CLI guard
            raise SystemExit(f"Failed to load dataset from {args.dataset_dir}: {exc}") from exc

    raptranker_meta: Optional[Dict[str, Dict[str, object]]] = None
    raptranker_stage: Optional[str] = None
    raptranker_manifest_path: Optional[Path] = None
    if args.raptranker_manifest is not None:
        raptranker_manifest_path = args.raptranker_manifest.expanduser().resolve()
        if not raptranker_manifest_path.is_file():
            raise SystemExit(f"RaptRanker manifest {raptranker_manifest_path} is not a file")
        raptranker_meta, raptranker_stage = _load_raptranker_metadata(raptranker_manifest_path)

    entries = list(discover_clusters(alignment_root))
    manifest = build_manifest(
        entries,
        args.sequence_length,
        dataset_lookup,
        raptranker_meta=raptranker_meta,
        raptranker_stage=raptranker_stage,
        raptranker_manifest_path=raptranker_manifest_path,
    )
    manifest["include_base_one_hot"] = bool(args.include_base_one_hot)
    manifest["alignment_root"] = str(alignment_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if args.cluster_fasta_dir is not None:
        write_cluster_fastas(entries, args.cluster_fasta_dir.expanduser().resolve())
    if args.metadata_csv is not None:
        write_cluster_metadata(entries, args.metadata_csv.expanduser().resolve())


if __name__ == "__main__":
    main()
