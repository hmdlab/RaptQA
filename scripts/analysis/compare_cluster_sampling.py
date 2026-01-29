"""Compare RBM sampling outputs against reference cluster distributions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

KL_EPSILON = 1e-9
UNMAPPED_KEY = "__unmapped__"


@dataclass(frozen=True)
class ClusterSamplingMetrics:
    """Aggregated statistics for comparing sampled sequences to cluster distributions."""

    reference_total: float
    sample_total: int
    matched_sample_total: int
    unmapped_sample_total: int
    reference_clusters: int
    sample_clusters: int
    matched_clusters: int
    coverage_ratio: float
    kl_divergence: Optional[float]
    l1_distance: float
    top_n: int
    top_reference: Sequence[str]
    top_sample: Sequence[str]
    top_overlap_count: int
    top_overlap_ratio: float
    novel_clusters: Sequence[str]
    novel_cluster_count: int
    cluster_reference_probabilities: Mapping[str, float]
    cluster_sample_probabilities: Mapping[str, float]
    cluster_reference_counts: Mapping[str, float]
    cluster_sample_counts: Mapping[str, int]

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        # Convert sequences to lists for stable JSON
        payload["top_reference"] = list(self.top_reference)
        payload["top_sample"] = list(self.top_sample)
        payload["novel_clusters"] = list(self.novel_clusters)
        payload["cluster_reference_probabilities"] = dict(self.cluster_reference_probabilities)
        payload["cluster_sample_probabilities"] = dict(self.cluster_sample_probabilities)
        payload["cluster_reference_counts"] = dict(self.cluster_reference_counts)
        payload["cluster_sample_counts"] = dict(self.cluster_sample_counts)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _load_cluster_metadata(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if not reader.fieldnames:
            raise ValueError("cluster metadata CSV is empty")
        candidates = [
            "num_sequences",
            "read_count",
            "read_counts",
            "count",
            "frequency",
        ]
        count_field = next((field for field in candidates if field in reader.fieldnames), None)
        if count_field is None:
            raise ValueError("cluster metadata CSV must include one of: " + ", ".join(candidates))
        cluster_field = "cluster_id" if "cluster_id" in reader.fieldnames else reader.fieldnames[0]
        counts: Dict[str, float] = {}
        for row in reader:
            cluster = str(row[cluster_field]).strip()
            if not cluster:
                continue
            try:
                value = float(row[count_field])
            except (TypeError, ValueError):
                continue
            counts[cluster] = counts.get(cluster, 0.0) + value
    if not counts:
        raise ValueError("cluster metadata CSV did not yield any counts")
    return counts


def _load_sequence_cluster_map(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if (
            not reader.fieldnames
            or "sequence" not in reader.fieldnames
            or "cluster_id" not in reader.fieldnames
        ):
            raise ValueError(
                "sequence-cluster map must include 'sequence' and 'cluster_id' columns"
            )
        mapping: Dict[str, str] = {}
        for row in reader:
            seq = str(row["sequence"]).upper().replace("T", "U").strip()
            cluster = str(row["cluster_id"]).strip()
            if seq and cluster:
                mapping[seq] = cluster
    if not mapping:
        raise ValueError("sequence-cluster map is empty")
    return mapping


def _load_sample_counts(path: Path) -> Dict[str, int]:
    with path.open("r", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if (
            not reader.fieldnames
            or "sequence" not in reader.fieldnames
            or "count" not in reader.fieldnames
        ):
            raise ValueError("sample CSV must include 'sequence' and 'count' columns")
        counts: Dict[str, int] = {}
        for row in reader:
            seq = str(row["sequence"]).upper().replace("T", "U").strip()
            if not seq:
                continue
            try:
                value = int(float(row["count"]))
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            counts[seq] = counts.get(seq, 0) + value
    if not counts:
        raise ValueError("sample CSV did not yield any counts")
    return counts


def _top_keys(mapping: Mapping[str, float], n: int, *, exclude: Sequence[str] = ()) -> List[str]:
    banned = set(exclude)
    items = [(key, value) for key, value in mapping.items() if key not in banned]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return [key for key, _ in items[:n]]


def _normalise(
    counts: Mapping[str, float], *, smoothing: float, support: Iterable[str]
) -> Dict[str, float]:
    support_list = list(support)
    total = sum(counts.get(key, 0.0) for key in support_list) + smoothing * len(support_list)
    return {
        key: (counts.get(key, 0.0) + smoothing) / total if total > 0 else 0.0
        for key in support_list
    }


def compute_metrics(
    *,
    reference_counts: Mapping[str, float],
    sample_counts: Mapping[str, int],
    top_n: int,
    smoothing: float = KL_EPSILON,
) -> ClusterSamplingMetrics:
    if not reference_counts:
        raise ValueError("reference_counts must not be empty")
    if not sample_counts:
        raise ValueError("sample_counts must not be empty")

    sample_total = sum(sample_counts.values())
    reference_total = float(sum(reference_counts.values()))
    matched_sample_total = sum(sample_counts.get(cluster, 0) for cluster in reference_counts)
    unmapped_sample_total = sample_counts.get(UNMAPPED_KEY, 0)

    union_keys = set(reference_counts) | set(sample_counts)
    if UNMAPPED_KEY not in union_keys and unmapped_sample_total:
        union_keys.add(UNMAPPED_KEY)

    ref_probs = _normalise(reference_counts, smoothing=smoothing, support=union_keys)
    sample_probs = _normalise(sample_counts, smoothing=smoothing, support=union_keys)

    kl_value = 0.0
    for key in union_keys:
        p = ref_probs[key]
        q = sample_probs[key]
        if p <= 0:
            continue
        kl_value += p * (math.log(p) - math.log(q))
    kl_value = float(kl_value)

    l1_distance = float(sum(abs(ref_probs[key] - sample_probs[key]) for key in union_keys))

    matched_clusters = sum(1 for cluster in reference_counts if sample_counts.get(cluster, 0) > 0)
    sample_clusters = sum(
        1 for cluster, count in sample_counts.items() if cluster != UNMAPPED_KEY and count > 0
    )
    coverage_ratio = matched_clusters / max(1, len(reference_counts))

    top_reference = _top_keys(reference_counts, top_n, exclude=(UNMAPPED_KEY,))
    top_sample = _top_keys(sample_counts, top_n, exclude=(UNMAPPED_KEY,))
    overlap = len(set(top_reference) & set(top_sample))
    top_overlap_ratio = overlap / max(1, top_n)

    novel_clusters = sorted(
        cluster
        for cluster in sample_counts
        if cluster not in reference_counts and cluster != UNMAPPED_KEY
    )

    return ClusterSamplingMetrics(
        reference_total=reference_total,
        sample_total=sample_total,
        matched_sample_total=matched_sample_total,
        unmapped_sample_total=unmapped_sample_total,
        reference_clusters=len(reference_counts),
        sample_clusters=sample_clusters,
        matched_clusters=matched_clusters,
        coverage_ratio=coverage_ratio,
        kl_divergence=kl_value,
        l1_distance=l1_distance,
        top_n=top_n,
        top_reference=top_reference,
        top_sample=top_sample,
        top_overlap_count=overlap,
        top_overlap_ratio=top_overlap_ratio,
        novel_clusters=novel_clusters,
        novel_cluster_count=len(novel_clusters),
        cluster_reference_probabilities=ref_probs,
        cluster_sample_probabilities=sample_probs,
        cluster_reference_counts=dict(reference_counts),
        cluster_sample_counts=dict(sample_counts),
    )


def compare_cluster_sampling(
    *,
    sample_csv: Path,
    cluster_metadata_csv: Path,
    sequence_cluster_map_csv: Path,
    top_n: int,
) -> ClusterSamplingMetrics:
    reference_counts = _load_cluster_metadata(cluster_metadata_csv)
    seq_map = _load_sequence_cluster_map(sequence_cluster_map_csv)
    raw_samples = _load_sample_counts(sample_csv)

    cluster_counts: MutableMapping[str, int] = {}
    for seq, count in raw_samples.items():
        cluster = seq_map.get(seq)
        if cluster is None:
            cluster_counts[UNMAPPED_KEY] = cluster_counts.get(UNMAPPED_KEY, 0) + count
            continue
        cluster_counts[cluster] = cluster_counts.get(cluster, 0) + count

    return compute_metrics(
        reference_counts=reference_counts,
        sample_counts=cluster_counts,
        top_n=top_n,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="compare_cluster_sampling",
        description="Compare sampled sequences against structural cluster distributions.",
    )
    parser.add_argument(
        "--sample-csv", type=Path, required=True, help="Sampling output CSV (sequence,count)."
    )
    parser.add_argument(
        "--cluster-metadata",
        type=Path,
        required=True,
        help="Cluster metadata CSV containing cluster_id and count columns.",
    )
    parser.add_argument(
        "--sequence-cluster-map",
        type=Path,
        required=True,
        help="CSV mapping sequences to cluster IDs (columns: sequence, cluster_id).",
    )
    parser.add_argument(
        "--top-n", type=int, default=10, help="Top-N clusters to evaluate for overlap metrics."
    )
    parser.add_argument("--output-json", type=Path, help="Optional path to write metrics JSON.")
    parser.add_argument(
        "--output-markdown", type=Path, help="Optional path to write a markdown summary."
    )
    return parser.parse_args(argv)


def _render_markdown(metrics: ClusterSamplingMetrics) -> str:
    kl_text = "n/a" if metrics.kl_divergence is None else f"{metrics.kl_divergence:.6f}"
    lines = [
        "# Cluster Sampling Comparison",
        "",
        f"* Reference clusters: {metrics.reference_clusters}",
        f"* Sample clusters: {metrics.sample_clusters}",
        f"* Coverage ratio: {metrics.coverage_ratio:.3f}",
        f"* KL divergence: {kl_text}",
        f"* L1 distance: {metrics.l1_distance:.6f}",
        f"* Unmapped sample sequences: {metrics.unmapped_sample_total}",
        "",
        "| rank | reference_cluster | sample_cluster |",
        "| ---: | ----------------- | -------------- |",
    ]
    rows = max(len(metrics.top_reference), len(metrics.top_sample))
    for idx in range(rows):
        ref_cluster = metrics.top_reference[idx] if idx < len(metrics.top_reference) else ""
        sample_cluster = metrics.top_sample[idx] if idx < len(metrics.top_sample) else ""
        lines.append(f"| {idx + 1} | {ref_cluster} | {sample_cluster} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    metrics = compare_cluster_sampling(
        sample_csv=args.sample_csv,
        cluster_metadata_csv=args.cluster_metadata,
        sequence_cluster_map_csv=args.sequence_cluster_map,
        top_n=max(1, args.top_n),
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(metrics.to_json(), encoding="utf-8")
    else:
        print(metrics.to_json())

    if args.output_markdown:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(_render_markdown(metrics), encoding="utf-8")

    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(main())
