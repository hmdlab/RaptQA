#!/usr/bin/env python3
"""Evaluate clustering stability across multiple partition assignments."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score


def parse_assignment(arg: str) -> Tuple[str, Path]:
    if "=" not in arg:
        raise argparse.ArgumentTypeError("--assignment requires the form NAME=path.tsv")
    name, path = arg.split("=", 1)
    return name, Path(path)


def parse_summary(arg: str) -> Tuple[str, Path]:
    if "=" not in arg:
        raise argparse.ArgumentTypeError("--summary requires the form NAME=path.json")
    name, path = arg.split("=", 1)
    return name, Path(path)


def load_assignments(path: Path) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    for line in lines[1:]:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 3:
            continue
        node_id, _label, cluster = parts
        mapping[node_id] = int(cluster)
    if not mapping:
        raise ValueError(f"No assignments found in {path}")
    return mapping


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assignment",
        action="append",
        default=[],
        help="Partition assignment TSV in the form NAME=path.tsv (repeatable)",
    )
    parser.add_argument(
        "--summary",
        action="append",
        default=[],
        help="Optional summary JSON in the form NAME=path.json (repeatable)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")

    args = parser.parse_args(argv)

    if len(args.assignment) < 2:
        raise SystemExit("At least two --assignment entries are required")

    assignments_paths = dict(parse_assignment(entry) for entry in args.assignment)
    summaries_paths = dict(parse_summary(entry) for entry in args.summary)

    assignments = {name: load_assignments(path) for name, path in assignments_paths.items()}

    # Ensure consistent node set
    node_sets = {name: set(mapping.keys()) for name, mapping in assignments.items()}
    reference_nodes = None
    for name, nodes in node_sets.items():
        if reference_nodes is None:
            reference_nodes = nodes
        elif nodes != reference_nodes:
            missing = reference_nodes.symmetric_difference(nodes)
            raise ValueError(f"Node sets differ for assignment {name}: diff={sorted(missing)[:5]}")

    modularity = {}
    for name, summary_path in summaries_paths.items():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        modularity[name] = data.get("modularity")

    pairwise = []
    for (name_a, assign_a), (name_b, assign_b) in combinations(assignments.items(), 2):
        labels_a = [assign_a[node] for node in sorted(reference_nodes)]
        labels_b = [assign_b[node] for node in sorted(reference_nodes)]
        ari = adjusted_rand_score(labels_a, labels_b)
        ami = adjusted_mutual_info_score(labels_a, labels_b, average_method="arithmetic")
        pairwise.append({"a": name_a, "b": name_b, "ari": ari, "ami": ami})

    summary = {
        "assignments": {
            name: {
                "num_clusters": len(set(mapping.values())),
                "cluster_counts": {
                    str(cid): count for cid, count in sorted(Counter(mapping.values()).items())
                },
                "modularity": modularity.get(name),
                "source": str(assignments_paths[name]),
            }
            for name, mapping in assignments.items()
        },
        "pairwise_ari": pairwise,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
