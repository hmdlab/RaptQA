#!/usr/bin/env python3
"""Summarise dot vs MSA training/evaluation metrics for the RAPT3 short runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_logo_summary(summary_path: Path) -> Optional[Dict[str, Any]]:
    logo_path = summary_path.parent / "logos" / "logo_summary.json"
    if logo_path.is_file():
        return load_json(logo_path)
    return None


def _final_loss(summary: Dict[str, Any]) -> float:
    metrics = summary.get("epoch_metrics") or []
    if not metrics:
        return float("nan")
    return float(metrics[-1].get("loss_estimate", "nan"))


def _epochs_completed(summary: Dict[str, Any]) -> int:
    return int(summary.get("epochs_completed", len(summary.get("epoch_metrics") or [])))


def _visible_dim(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("visible_dim", 0))


def _fallback_sequences(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("fallback_sequences", 0))


def build_summary(dot_summary: Path, msa_summary: Path, compare_json: Path) -> Dict[str, Any]:
    dot_payload = load_json(dot_summary)
    msa_payload = load_json(msa_summary)
    compare_payload = load_json(compare_json)

    dot_section = {
        "summary_path": str(dot_summary),
        "epochs_completed": _epochs_completed(dot_payload),
        "visible_dim": _visible_dim(dot_payload),
        "fallback_sequences": _fallback_sequences(dot_payload),
        "final_loss": _final_loss(dot_payload),
        "dot_bracket_consistency": dot_payload.get("struct_features", {}).get(
            "dot_bracket_consistency"
        ),
        "logo_summary": _load_logo_summary(dot_summary),
    }
    msa_section = {
        "summary_path": str(msa_summary),
        "epochs_completed": _epochs_completed(msa_payload),
        "visible_dim": _visible_dim(msa_payload),
        "fallback_sequences": _fallback_sequences(msa_payload),
        "final_loss": _final_loss(msa_payload),
        "dot_bracket_consistency": msa_payload.get("struct_features", {}).get(
            "dot_bracket_consistency"
        ),
        "logo_summary": _load_logo_summary(msa_summary),
    }

    samples = compare_payload.get("samples", {})
    comparison_section = {
        "compare_json": str(compare_json),
        "final_loss_delta": float(compare_payload.get("final_loss_delta", 0.0)),
        "visible_dim_delta": int(compare_payload.get("visible_dim_delta", 0)),
        "kl": {
            "dot_to_msa": float(samples.get("kl_divergence", {}).get("dot_vs_msa", float("nan"))),
            "msa_to_dot": float(samples.get("kl_divergence", {}).get("msa_vs_dot", float("nan"))),
            "symmetric": float(samples.get("kl_divergence", {}).get("symmetric", float("nan"))),
        },
        "top_sequences": {
            "top_n": int(samples.get("top_sequences", {}).get("top_n", 0)),
            "overlap_count": int(samples.get("top_sequences", {}).get("overlap_count", 0)),
            "overlap_ratio": float(samples.get("top_sequences", {}).get("overlap_ratio", 0.0)),
        },
        "sample_totals": {
            "dot": int(samples.get("dot", {}).get("total_count", 0)),
            "msa": int(samples.get("msa", {}).get("total_count", 0)),
            "dot_unique": int(samples.get("dot", {}).get("unique_sequences", 0)),
            "msa_unique": int(samples.get("msa", {}).get("unique_sequences", 0)),
        },
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dot": dot_section,
        "msa": msa_section,
        "comparison": comparison_section,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dot-summary", type=Path, required=True)
    parser.add_argument("--msa-summary", type=Path, required=True)
    parser.add_argument("--compare-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = build_summary(args.dot_summary, args.msa_summary, args.compare_json)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote summary to {args.output}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
