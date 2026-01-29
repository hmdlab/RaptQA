#!/usr/bin/env python3
"""Partition AptamerRunner XGMML graphs using Louvain/Leiden."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from xml.etree import ElementTree

import networkx as nx

try:  # pragma: no cover - optional dependency
    import community as community_louvain
except ImportError as exc:  # pragma: no cover - validated in tests
    raise SystemExit("python-louvain is required: pip install python-louvain") from exc

try:  # pragma: no cover - optional dependency
    import igraph as ig
    import leidenalg
except ImportError:  # pragma: no cover - handled dynamically
    ig = None
    leidenalg = None


@dataclass
class PartitionResult:
    assignments: Dict[str, int]
    algorithm: str
    resolution: float
    seed: Optional[int]
    weight_attr: Optional[str]
    modularity: Optional[float]


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def load_xgmml_graph(path: Path, weight_attr: Optional[str] = None) -> nx.Graph:
    graph = nx.Graph()
    context = ElementTree.iterparse(str(path), events=("end",))
    for _event, element in context:
        tag = _local_name(element.tag)
        if tag == "node":
            node_id = element.attrib.get("id")
            label = element.attrib.get("label", node_id)
            if node_id is None:
                raise ValueError("Node without id encountered")
            attrs = {"label": label}
            for child in element:
                if _local_name(child.tag) != "att":
                    continue
                name = child.attrib.get("name")
                value = child.attrib.get("value")
                if name and value is not None:
                    attrs[name] = value
            graph.add_node(node_id, **attrs)
            element.clear()
        elif tag == "edge":
            source = element.attrib.get("source")
            target = element.attrib.get("target")
            if not source or not target:
                raise ValueError("Edge missing source/target")
            attrs = {}
            for child in element:
                if _local_name(child.tag) != "att":
                    continue
                name = child.attrib.get("name")
                value = child.attrib.get("value")
                if name and value is not None:
                    try:
                        attrs[name] = float(value)
                    except ValueError:
                        attrs[name] = value
            if weight_attr is not None:
                try:
                    weight_value = float(attrs.get(weight_attr, 1.0))
                except (TypeError, ValueError):
                    weight_value = 1.0
            else:
                weight_value = 1.0
            attrs.setdefault("weight", weight_value)
            graph.add_edge(source, target, **attrs)
            element.clear()
        else:
            continue
    return graph


def run_louvain(
    graph: nx.Graph, resolution: float, seed: Optional[int], weight_attr: Optional[str]
) -> PartitionResult:
    partition = community_louvain.best_partition(
        graph, resolution=resolution, weight="weight", random_state=seed
    )
    modularity = community_louvain.modularity(partition, graph, weight="weight")
    return PartitionResult(partition, "louvain", resolution, seed, weight_attr, modularity)


def run_leiden(
    graph: nx.Graph, resolution: float, seed: Optional[int], weight_attr: Optional[str]
) -> PartitionResult:
    if ig is None or leidenalg is None:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "leidenalg is not installed; install python-igraph and leidenalg to use this algorithm"
        )

    mapping = {node: idx for idx, node in enumerate(graph.nodes())}
    inv_mapping = {idx: node for node, idx in mapping.items()}
    ig_graph = ig.Graph()
    ig_graph.add_vertices(len(mapping))
    if weight_attr:
        weights = []
    weights = []
    for u, v, attrs in graph.edges(data=True):
        ig_graph.add_edge(mapping[u], mapping[v])
        weights.append(float(attrs.get("weight", 1.0)))
    ig_graph.es["weight"] = weights
    partition = leidenalg.find_partition(
        ig_graph,
        leidenalg.CPMVertexPartition,
        resolution_parameter=resolution,
        weights=ig_graph.es["weight"],
        seed=seed,
    )
    assignments = {inv_mapping[idx]: int(cid) for idx, cid in enumerate(partition.membership)}
    modularity = partition.modularity
    return PartitionResult(assignments, "leiden", resolution, seed, weight_attr, modularity)


def apply_min_cluster_size(assignments: Dict[str, int], min_size: int) -> Dict[str, int]:
    if min_size <= 1:
        return assignments
    counts = Counter(assignments.values())
    remapped = {}
    for node, cid in assignments.items():
        remapped[node] = cid if counts[cid] >= min_size else -1
    return remapped


def write_assignments(assignments: Dict[str, int], graph: nx.Graph, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["node_id", "label", "cluster_id"])
        for node, cluster in sorted(assignments.items(), key=lambda x: (x[1], x[0])):
            label = graph.nodes[node].get("label", node)
            writer.writerow([node, label, cluster])


def write_summary(
    result: PartitionResult,
    assignments: Dict[str, int],
    graph: nx.Graph,
    summary_path: Optional[Path],
) -> None:
    if summary_path is None:
        return
    clusters = Counter(assignments.values())
    if -1 in clusters:
        clusters.pop(-1)
    payload = {
        "algorithm": result.algorithm,
        "resolution": result.resolution,
        "seed": result.seed,
        "weight_attr": result.weight_attr,
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "num_clusters": len(clusters),
        "cluster_sizes": dict(sorted(clusters.items())),
        "modularity": result.modularity,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xgmml", type=Path, required=True, help="Path to XGMML graph")
    parser.add_argument(
        "--output", type=Path, required=True, help="Output TSV (node_id,label,cluster_id)"
    )
    parser.add_argument("--algorithm", choices=["louvain", "leiden"], default="louvain")
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--weight-attr", help="Edge attribute to use as weight")
    parser.add_argument(
        "--min-cluster-size", type=int, default=1, help="Clusters smaller than this are assigned -1"
    )
    parser.add_argument("--summary", type=Path, help="Optional JSON summary output")

    args = parser.parse_args(argv)

    graph = load_xgmml_graph(args.xgmml, weight_attr=args.weight_attr)

    if args.algorithm == "louvain":
        result = run_louvain(graph, args.resolution, args.seed, args.weight_attr)
    else:
        result = run_leiden(graph, args.resolution, args.seed, args.weight_attr)

    assignments = apply_min_cluster_size(result.assignments, args.min_cluster_size)
    write_assignments(assignments, graph, args.output)
    write_summary(result, assignments, graph, args.summary)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
