#!/usr/bin/env python3
"""Utilities for validating AptamerRunner XGMML graph outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Set
from xml.etree import ElementTree

__all__ = [
    "DEFAULT_NODE_ATTRIBUTES",
    "DEFAULT_EDGE_ATTRIBUTES",
    "GraphStats",
    "validate_xgmml",
]

DEFAULT_NODE_ATTRIBUTES: Set[str] = {"structure", "sequence"}
DEFAULT_EDGE_ATTRIBUTES: Set[str] = {"editDistance", "treeDistance"}


@dataclass(frozen=True)
class GraphStats:
    """Summary information extracted from an XGMML graph."""

    node_count: int
    edge_count: int
    node_attributes: Set[str]
    edge_attributes: Set[str]


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def validate_xgmml(
    xgmml_path: Path,
    *,
    required_node_attrs: Optional[Sequence[str]] = None,
    required_edge_attrs: Optional[Sequence[str]] = None,
) -> GraphStats:
    """Validate that the XGMML graph contains required metadata.

    Args:
        xgmml_path: Path to the XGMML file.
        required_node_attrs: Iterable of attribute names that every node must expose.
        required_edge_attrs: Iterable of attribute names that every edge must expose.

    Returns:
        GraphStats describing the parsed graph.

    Raises:
        ValueError: If any required node/edge attribute or essential identifier is missing.
    """

    path = Path(xgmml_path)
    if not path.exists():
        raise ValueError(f"XGMML file not found: {path}")

    node_requirements: Set[str] = set(required_node_attrs or DEFAULT_NODE_ATTRIBUTES)
    edge_requirements: Set[str] = set(required_edge_attrs or DEFAULT_EDGE_ATTRIBUTES)

    node_count = 0
    edge_count = 0
    node_attr_union: Set[str] = set()
    edge_attr_union: Set[str] = set()

    missing_node_details = []
    missing_edge_details = []

    context = ElementTree.iterparse(str(path), events=("end",))
    for _event, element in context:
        tag = _local_name(element.tag)
        if tag == "node":
            node_count += 1
            node_id = element.attrib.get("id", "")
            if not node_id:
                missing_node_details.append(("<unknown>", {"id"}))
            attr_names = set()
            for child in element:
                if _local_name(child.tag) != "att":
                    continue
                name = child.attrib.get("name")
                if name:
                    attr_names.add(name)
                    node_attr_union.add(name)
            missing = node_requirements - attr_names
            if missing:
                missing_node_details.append((node_id or "<unknown>", missing))
            element.clear()
        elif tag == "edge":
            edge_count += 1
            source = element.attrib.get("source")
            target = element.attrib.get("target")
            missing_attr = set()
            if not source:
                missing_attr.add("source")
            if not target:
                missing_attr.add("target")
            attr_names = set()
            for child in element:
                if _local_name(child.tag) != "att":
                    continue
                name = child.attrib.get("name")
                if name:
                    attr_names.add(name)
                    edge_attr_union.add(name)
            missing = (edge_requirements - attr_names) | missing_attr
            if missing:
                label = element.attrib.get("label") or f"{source or '?'}->{target or '?'}"
                missing_edge_details.append((label, missing))
            element.clear()
        else:
            continue

    if node_count == 0:
        raise ValueError(f"No nodes found in XGMML graph: {path}")
    if edge_count == 0:
        raise ValueError(f"No edges found in XGMML graph: {path}")

    if missing_node_details or missing_edge_details:
        messages = []
        if missing_node_details:
            formatted = ", ".join(
                f"{node_id}: missing {sorted(list(missing))}"
                for node_id, missing in missing_node_details
            )
            messages.append(f"node attributes missing -> {formatted}")
        if missing_edge_details:
            formatted = ", ".join(
                f"{label}: missing {sorted(list(missing))}"
                for label, missing in missing_edge_details
            )
            messages.append(f"edge attributes missing -> {formatted}")
        raise ValueError("; ".join(messages))

    return GraphStats(
        node_count=node_count,
        edge_count=edge_count,
        node_attributes=node_attr_union,
        edge_attributes=edge_attr_union,
    )
