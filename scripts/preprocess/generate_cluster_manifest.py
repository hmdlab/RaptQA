#!/usr/bin/env python3
"""Build structural-feature cluster manifest with relation metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocess.generate_msa_manifest import (  # noqa: E402
    build_manifest,
    discover_clusters,
    write_cluster_fastas,
    write_cluster_metadata,
    _load_raptranker_metadata,
)


def _load_relation(path: Optional[Path]) -> Dict[str, dict]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return {str(key): value for key, value in payload.items() if isinstance(value, dict)}
    raise ValueError("Relation JSON must be an object mapping cluster_id to payload")


def _boolean_optional_action() -> type[argparse.Action]:
    if hasattr(argparse, "BooleanOptionalAction"):
        return argparse.BooleanOptionalAction  # type: ignore[attr-defined]

    class _CompatAction(argparse.Action):  # pragma: no cover - compatibility guard
        def __init__(self, option_strings, dest, default=None, **kwargs):
            opts = []
            for opt in option_strings:
                if not opt.startswith("--no-"):
                    opts.append(opt)
                    opts.append("--no-" + opt.lstrip("-"))
            super().__init__(option_strings=opts, dest=dest, nargs=0, default=default, **kwargs)

        def __call__(self, parser, namespace, values, option_string=None):
            setattr(namespace, self.dest, not option_string.startswith("--no-"))

    return _CompatAction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "msa_root", type=Path, help="Directory containing per-cluster MAFFT outputs"
    )
    parser.add_argument(
        "--relation-json", type=Path, help="Optional relation JSON mapping cluster IDs to members"
    )
    parser.add_argument("--output", type=Path, required=True, help="Manifest JSON output path")
    parser.add_argument(
        "--sequence-length", type=int, help="Optional target sequence length for validation"
    )
    parser.add_argument(
        "--dataset-dir", type=Path, help="Optional dataset directory for sequence ID lookup"
    )
    parser.add_argument(
        "--raptranker-manifest", type=Path, help="Optional RaptRanker cluster_manifest.json"
    )
    parser.add_argument(
        "--cluster-fasta-dir", type=Path, help="Optional directory to write cluster FASTA files"
    )
    parser.add_argument("--metadata-csv", type=Path, help="Optional CSV summary output path")
    parser.add_argument(
        "--include-base-one-hot",
        action=_boolean_optional_action(),
        default=True,
        help="Whether base one-hot channels remain enabled when using this manifest",
    )
    return parser


def generate_manifest(
    *,
    msa_root: Path,
    relation_json: Optional[Path],
    output_path: Path,
    sequence_length: Optional[int],
    dataset_dir: Optional[Path],
    raptranker_manifest: Optional[Path],
    include_base_one_hot: bool,
    cluster_fasta_dir: Optional[Path],
    metadata_csv: Optional[Path],
) -> Dict[str, object]:
    if not msa_root.is_dir():
        raise SystemExit(f"MSA root {msa_root} is not a directory")

    dataset_lookup: Optional[Dict[str, int]] = None
    if dataset_dir is not None:
        try:
            from selex_rbm.data import RnaSeqBetaDataset

            dataset = RnaSeqBetaDataset(str(dataset_dir))
            dataset_lookup = dataset.seq_to_id
        except Exception as exc:  # pragma: no cover - CLI guard
            raise SystemExit(f"Failed to load dataset from {dataset_dir}: {exc}") from exc

    raptranker_meta: Optional[Dict[str, Dict[str, object]]] = None
    raptranker_stage: Optional[str] = None
    raptranker_manifest_path: Optional[Path] = None
    if raptranker_manifest is not None:
        raptranker_manifest_path = raptranker_manifest.expanduser().resolve()
        if not raptranker_manifest_path.is_file():
            raise SystemExit(f"RaptRanker manifest {raptranker_manifest_path} is not a file")
        raptranker_meta, raptranker_stage = _load_raptranker_metadata(raptranker_manifest_path)

    entries = list(discover_clusters(msa_root))
    manifest = build_manifest(
        entries,
        sequence_length,
        dataset_lookup,
        raptranker_meta=raptranker_meta,
        raptranker_stage=raptranker_stage,
        raptranker_manifest_path=raptranker_manifest_path,
    )
    manifest["include_base_one_hot"] = bool(include_base_one_hot)
    manifest["alignment_root"] = str(msa_root)
    relation_payload = _load_relation(relation_json)
    if relation_payload:
        manifest["relation_json"] = str(relation_json.resolve())
        relation_map = {
            key: value for key, value in relation_payload.items() if isinstance(value, dict)
        }
        for cluster in manifest["clusters"]:
            cid = str(cluster["cluster_id"]).zfill(4)
            relation_entry = relation_map.get(cid) or relation_map.get(str(int(cid)))
            if relation_entry:
                cluster["relation"] = relation_entry

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    if cluster_fasta_dir is not None:
        write_cluster_fastas(entries, cluster_fasta_dir.expanduser().resolve())
    if metadata_csv is not None:
        write_cluster_metadata(entries, metadata_csv.expanduser().resolve())
    return manifest


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    manifest = generate_manifest(
        msa_root=args.msa_root.expanduser().resolve(),
        relation_json=args.relation_json.expanduser().resolve() if args.relation_json else None,
        output_path=args.output.expanduser().resolve(),
        sequence_length=args.sequence_length,
        dataset_dir=args.dataset_dir.expanduser().resolve() if args.dataset_dir else None,
        raptranker_manifest=(
            args.raptranker_manifest.expanduser().resolve() if args.raptranker_manifest else None
        ),
        include_base_one_hot=bool(args.include_base_one_hot),
        cluster_fasta_dir=(
            args.cluster_fasta_dir.expanduser().resolve() if args.cluster_fasta_dir else None
        ),
        metadata_csv=args.metadata_csv.expanduser().resolve() if args.metadata_csv else None,
    )
    # Provide minimal CLI feedback
    print(f"Wrote manifest with {len(manifest.get('clusters', []))} clusters to {args.output}")


if __name__ == "__main__":
    main()
