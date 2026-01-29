#!/usr/bin/env python3
"""Generate per-cluster FASTA from relation metadata and run MAFFT alignments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.preprocess import run_mafft_on_clusters as mafft_runner
from scripts.preprocess import generate_cluster_manifest


def _load_relation(path: Path) -> Dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("relation JSON must be an object")
    return data


def _write_cluster_fastas(
    relation: Dict[str, dict],
    output_dir: Path,
    assignment: str,
    *,
    min_size: int,
) -> Path:
    assignment_dir = output_dir / assignment
    assignment_dir.mkdir(parents=True, exist_ok=True)
    for cluster_id, payload in relation.items():
        members: Iterable[dict] = payload.get("members", [])  # type: ignore[assignment]
        members_list = [m for m in members if m.get("sequence")]
        if len(members_list) < min_size:
            continue
        fasta_path = assignment_dir / f"cluster_{cluster_id}.fasta"
        with fasta_path.open("w", encoding="utf-8") as handle:
            for member in members_list:
                header = (
                    member.get("header")
                    or member.get("leaf_name")
                    or member.get("representative")
                    or "seq"
                )
                seq = "".join(member.get("sequence", "").split())
                if not seq:
                    continue
                handle.write(f">{header}\n")
                handle.write(f"{seq}\n")
    return assignment_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relation-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mafft-bin", default="mafft")
    parser.add_argument("--mafft-args", default="--xinsi")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--min-size", type=int, default=1)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--assignment-name", default="relation")
    parser.add_argument(
        "--dataset-dir", type=Path, help="Optional dataset directory for manifest generation"
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="Optional manifest JSON to emit via generate_cluster_manifest",
    )
    parser.add_argument(
        "--manifest-sequence-length",
        type=int,
        help="Optional sequence length hint for manifest validation",
    )
    parser.add_argument(
        "--manifest-include-base-one-hot",
        action=(
            argparse.BooleanOptionalAction
            if hasattr(argparse, "BooleanOptionalAction")
            else generate_cluster_manifest._boolean_optional_action()
        ),
        default=True,
        help="Flag recorded in manifest to indicate base one-hot availability",
    )
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    relation = _load_relation(args.relation_json)

    cluster_fasta_root = _write_cluster_fastas(
        relation,
        args.output_root / "cluster_fastas",
        args.assignment_name,
        min_size=args.min_size,
    )

    mafft_args = [
        "--input-root",
        str(args.output_root / "cluster_fastas"),
        "--output-root",
        str(args.output_root / "msa"),
        "--mafft-bin",
        args.mafft_bin,
        f"--mafft-args={args.mafft_args}",
        "--threads",
        str(args.threads),
        "--max-workers",
        str(args.max_workers),
        "--timeout",
        str(args.timeout),
    ]
    if args.metadata_root is not None:
        mafft_args.extend(["--metadata-root", str(args.metadata_root)])
    if args.summary is not None:
        mafft_args.extend(["--summary", str(args.summary)])
    if args.skip_existing:
        mafft_args.append("--skip-existing")

    exit_code = mafft_runner.main(mafft_args)
    if exit_code != 0:
        return exit_code

    if args.manifest_output is not None:
        manifest_output = args.manifest_output.expanduser().resolve()
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        msa_root = (args.output_root / "msa" / args.assignment_name).expanduser().resolve()
        relation_path = args.relation_json.expanduser().resolve() if args.relation_json else None
        generate_cluster_manifest.generate_manifest(
            msa_root=msa_root,
            relation_json=relation_path,
            output_path=manifest_output,
            sequence_length=args.manifest_sequence_length,
            dataset_dir=args.dataset_dir.expanduser().resolve() if args.dataset_dir else None,
            raptranker_manifest=(
                args.raptranker_manifest.expanduser().resolve()
                if args.raptranker_manifest
                else None
            ),
            include_base_one_hot=bool(args.manifest_include_base_one_hot),
            cluster_fasta_dir=None,
            metadata_csv=None,
        )

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
