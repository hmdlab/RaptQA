"""Compare dot-bracket and MSA training summaries (loss + sampling metrics)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

KL_EPSILON = 1e-9
DEFAULT_TOP_N = 10


def load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _loss_curve(summary: Dict[str, Any]) -> List[float]:
    metrics = summary.get("epoch_metrics") or []
    return [float(entry.get("loss_estimate", 0.0)) for entry in metrics]


def _visible_dim(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("visible_dim", 0))


def _fallback_count(summary: Dict[str, Any]) -> int:
    struct = summary.get("struct_features") or {}
    return int(struct.get("fallback_sequences", 0))


def load_sample_counts(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if (
            not reader.fieldnames
            or "sequence" not in reader.fieldnames
            or "count" not in reader.fieldnames
        ):
            raise ValueError("sample CSV must include 'sequence' and 'count' columns")
        counts: Dict[str, int] = {}
        for row in reader:
            seq = str(row.get("sequence", ""))
            seq = seq.strip().upper().replace("T", "U")
            if not seq:
                continue
            raw_count = row.get("count")
            try:
                value = int(float(raw_count))
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            counts[seq] = counts.get(seq, 0) + value
    if not counts:
        raise ValueError("sample CSV did not yield any usable counts")
    return counts


def _normalise_counts(
    counts: Mapping[str, float], *, support: Sequence[str], smoothing: float = KL_EPSILON
) -> Dict[str, float]:
    total = sum(counts.get(key, 0.0) for key in support) + smoothing * len(support)
    if total <= 0:
        raise ValueError("counts must sum to a positive value")
    return {key: (counts.get(key, 0.0) + smoothing) / total for key in support}


def _kl_divergence(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    kl_value = 0.0
    for key, p_value in p.items():
        if p_value <= 0:
            continue
        q_value = q.get(key, KL_EPSILON)
        kl_value += p_value * (math.log(p_value) - math.log(q_value))
    return float(kl_value)


def _top_sequences(counts: Mapping[str, int], top_n: int) -> List[str]:
    entries = [(seq, count) for seq, count in counts.items() if count > 0]
    entries.sort(key=lambda item: (-item[1], item[0]))
    return [seq for seq, _ in entries[:top_n]]


def _summarise_samples(
    *,
    dot_counts: Mapping[str, int],
    msa_counts: Mapping[str, int],
    top_n: int,
    smoothing: float,
) -> Dict[str, Any]:
    if not dot_counts or not msa_counts:
        raise ValueError("dot_counts and msa_counts must be non-empty")

    support = sorted({*dot_counts.keys(), *msa_counts.keys()})
    intersection = set(dot_counts.keys()) & set(msa_counts.keys())

    dot_probs = _normalise_counts(dot_counts, support=support, smoothing=smoothing)
    msa_probs = _normalise_counts(msa_counts, support=support, smoothing=smoothing)

    kl_dot_vs_msa = _kl_divergence(dot_probs, msa_probs)
    kl_msa_vs_dot = _kl_divergence(msa_probs, dot_probs)

    dot_top = _top_sequences(dot_counts, top_n)
    msa_top = _top_sequences(msa_counts, top_n)
    overlap = [seq for seq in dot_top if seq in set(msa_top)]
    top_overlap_ratio = len(overlap) / max(1, min(len(dot_top), len(msa_top)))

    dot_section: MutableMapping[str, Any] = {
        "total_count": int(sum(dot_counts.values())),
        "unique_sequences": len(dot_counts),
        "top_sequences": dot_top,
    }
    msa_section: MutableMapping[str, Any] = {
        "total_count": int(sum(msa_counts.values())),
        "unique_sequences": len(msa_counts),
        "top_sequences": msa_top,
    }

    return {
        "dot": dot_section,
        "msa": msa_section,
        "support_size": len(support),
        "shared_sequence_count": len(intersection),
        "shared_sequence_ratio": len(intersection) / max(1, len(support)),
        "kl_divergence": {
            "dot_vs_msa": kl_dot_vs_msa,
            "msa_vs_dot": kl_msa_vs_dot,
            "symmetric": 0.5 * (kl_dot_vs_msa + kl_msa_vs_dot),
        },
        "top_sequences": {
            "top_n": top_n,
            "overlap": overlap,
            "overlap_count": len(overlap),
            "overlap_ratio": top_overlap_ratio,
        },
    }


def compare_struct_modes(
    dot_summary: Dict[str, Any],
    msa_summary: Dict[str, Any],
    *,
    dot_sample_counts: Mapping[str, int] | None = None,
    msa_sample_counts: Mapping[str, int] | None = None,
    sample_top_n: int = DEFAULT_TOP_N,
    sample_smoothing: float = KL_EPSILON,
) -> Dict[str, Any]:
    dot_loss = _loss_curve(dot_summary)
    msa_loss = _loss_curve(msa_summary)
    epochs = min(len(dot_loss), len(msa_loss))
    dot_visible = _visible_dim(dot_summary)
    msa_visible = _visible_dim(msa_summary)
    result: Dict[str, Any] = {
        "epochs_compared": epochs,
        "dot": {
            "loss": dot_loss,
            "visible_dim": dot_visible,
            "fallback_sequences": _fallback_count(dot_summary),
        },
        "msa": {
            "loss": msa_loss,
            "visible_dim": msa_visible,
        },
    }
    if epochs:
        result["final_loss_delta"] = dot_loss[epochs - 1] - msa_loss[epochs - 1]
    else:
        result["final_loss_delta"] = 0.0
    result["visible_dim_delta"] = dot_visible - msa_visible
    if (dot_sample_counts is None) != (msa_sample_counts is None):
        raise ValueError("dot_sample_counts and msa_sample_counts must be provided together")
    if dot_sample_counts is not None and msa_sample_counts is not None:
        result["samples"] = _summarise_samples(
            dot_counts=dot_sample_counts,
            msa_counts=msa_sample_counts,
            top_n=sample_top_n,
            smoothing=sample_smoothing,
        )
    return result


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dot_summary", type=Path, help="Path to dot-bracket summary.json")
    parser.add_argument("msa_summary", type=Path, help="Path to MSA summary.json")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON path for comparison report.",
    )
    parser.add_argument(
        "--dot-samples",
        type=Path,
        help="Optional RBM sampling CSV (sequence,count) for the dot-bracket experiment.",
    )
    parser.add_argument(
        "--msa-samples",
        type=Path,
        help="Optional RBM sampling CSV (sequence,count) for the MSA experiment.",
    )
    parser.add_argument(
        "--sample-top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help="How many top sequences to track when comparing sampling outputs (default: %(default)s).",
    )
    parser.add_argument(
        "--sample-smoothing",
        type=float,
        default=KL_EPSILON,
        help="Smoothing constant applied when normalising sampling counts (default: %(default)s).",
    )
    return parser.parse_args(argv)


def _main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    dot_data = load_summary(args.dot_summary)
    msa_data = load_summary(args.msa_summary)
    dot_samples = None
    msa_samples = None
    if args.dot_samples or args.msa_samples:
        if not args.dot_samples or not args.msa_samples:
            raise SystemExit("--dot-samples and --msa-samples must be provided together")
        dot_samples = load_sample_counts(args.dot_samples)
        msa_samples = load_sample_counts(args.msa_samples)
    report = compare_struct_modes(
        dot_data,
        msa_data,
        dot_sample_counts=dot_samples,
        msa_sample_counts=msa_samples,
        sample_top_n=args.sample_top_n,
        sample_smoothing=args.sample_smoothing,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
