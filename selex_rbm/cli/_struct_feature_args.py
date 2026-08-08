"""Shared helpers for structural feature CLI overrides."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Dict

from selex_rbm.config import StructFeatureConfig


def add_struct_feature_args(parser: ArgumentParser) -> None:
    """Register structural feature flags on a CLI parser."""

    parser.add_argument(
        "--struct-features",
        type=str,
        help=(
            "Comma-separated list of structural feature blocks to enable. "
            "Model commands support 'sequence', 'msa', and 'dot-bracket'; "
            "per-base descriptors are preprocessing-only."
        ),
    )
    parser.add_argument(
        "--struct-cache-root",
        type=Path,
        help="Directory used to store or read structural feature cache artefacts.",
    )
    parser.add_argument(
        "--strict-struct-features",
        action="store_true",
        help="Fail immediately when structural feature extraction encounters an error.",
    )
    parser.add_argument(
        "--struct-msa-consensus",
        action="store_true",
        help="Enable consensus structure extraction (RNAalifold) for MSA features.",
    )
    parser.add_argument(
        "--struct-parallel-backend",
        type=str,
        choices=["none", "thread", "process"],
        help="Parallel execution backend for structural feature extraction.",
    )
    parser.add_argument(
        "--struct-parallel-workers",
        type=int,
        help="Maximum workers to use for structural feature parallel execution.",
    )
    parser.add_argument(
        "--struct-drop-base",
        action="store_true",
        help="Exclude raw sequence one-hot vectors when structural features are enabled.",
    )
    parser.add_argument(
        "--struct-include-base",
        action="store_true",
        help="Force inclusion of raw sequence one-hot vectors even if disabled in config.",
    )
    parser.add_argument(
        "--struct-dot-bracket-fasta",
        type=Path,
        help=(
            "Structure file containing repeated >id, RNA-sequence, and "
            "dot-bracket-structure records."
        ),
    )
    parser.add_argument(
        "--struct-dot-bracket-source",
        type=str,
        choices=["aptamer_runner", "rnafold", "external"],
        help=(
            "Provenance label for metadata and caching. 'aptamer_runner' denotes "
            "AptamerRunner output; the label does not change file parsing."
        ),
    )


def struct_feature_overrides_from_args(args: Namespace) -> Dict[str, Any]:
    """Extract struct feature overrides from parsed CLI arguments."""

    overrides: Dict[str, Any] = {}
    raw_enabled = getattr(args, "struct_features", None)
    if raw_enabled is not None:
        enabled = [part.strip() for part in str(raw_enabled).split(",") if part.strip()]
        overrides["enabled"] = enabled
    cache_root = getattr(args, "struct_cache_root", None)
    if cache_root is not None:
        overrides["cache_root"] = Path(cache_root)
    if getattr(args, "strict_struct_features", False):
        overrides["strict_mode"] = True
    if getattr(args, "struct_msa_consensus", False):
        overrides["enable_msa_consensus"] = True
    backend = getattr(args, "struct_parallel_backend", None)
    if backend is not None:
        overrides["parallel_backend"] = backend
    workers = getattr(args, "struct_parallel_workers", None)
    if workers is not None:
        overrides["parallel_workers"] = workers
    if getattr(args, "struct_drop_base", False):
        overrides["include_base_one_hot"] = False
    elif getattr(args, "struct_include_base", False):
        overrides["include_base_one_hot"] = True
    dot_bracket_fasta = getattr(args, "struct_dot_bracket_fasta", None)
    if dot_bracket_fasta is not None:
        overrides.setdefault("dot_bracket", {})["fasta"] = str(Path(dot_bracket_fasta).expanduser())
    dot_bracket_source = getattr(args, "struct_dot_bracket_source", None)
    if dot_bracket_source is not None:
        overrides.setdefault("dot_bracket", {})["source"] = dot_bracket_source
    return overrides


def apply_struct_overrides_to_config(
    target: StructFeatureConfig, overrides: Dict[str, Any]
) -> StructFeatureConfig:
    """Apply CLI-derived overrides to the provided struct feature config."""

    if not overrides:
        return target
    target.apply_overrides(
        enabled=overrides.get("enabled"),
        cache_root=overrides.get("cache_root"),
        strict_mode=overrides.get("strict_mode"),
        enable_msa_consensus=overrides.get("enable_msa_consensus"),
        include_base_one_hot=overrides.get("include_base_one_hot"),
        parallel_backend=overrides.get("parallel_backend"),
        parallel_workers=overrides.get("parallel_workers"),
        dot_bracket=overrides.get("dot_bracket"),
    )
    return target


__all__ = [
    "add_struct_feature_args",
    "struct_feature_overrides_from_args",
    "apply_struct_overrides_to_config",
]
