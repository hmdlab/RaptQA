"""Merge fair-protocol benchmark outputs with annealer backend results."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


FAIR_METHODS = ("neal", "ptemcee")
DEFAULT_SQBM_BASE_SOLVES = 1000
DEFAULT_SQBM_EXTRA_SOLVES = (10, 100, 10000)
DEFAULT_FIXSTARS_EXTRA_SOLVES = (1, 10, 100)
FIXSTARS_MODE_CHOICES = ("qubo", "pubo", "constraint")
METHOD_COLORS = {
    "sqbm": "#111111",
    "neal": "#0072B2",
    "ptemcee": "#D55E00",
    "fujitsu-da": "#009E73",
    "fixstars": "#CC79A7",
}

NS_LINESTYLES: dict[int, str | tuple[int, tuple[float, ...]]] = {
    1: (0, (1.0, 1.0)),
    10: (0, (4.0, 2.0)),
    100: (0, (6.0, 2.0, 1.5, 2.0)),
    1000: "-",
}

NS_HATCHES: dict[int, str] = {
    1: "....",
    10: "////",
    100: "xx",
    1000: "",
}

NATURE_SINGLE_COL_IN = 89.0 / 25.4
NATURE_DOUBLE_COL_IN = 183.0 / 25.4
RASTER_DPI = 600

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 7.0,
        "figure.dpi": RASTER_DPI,
        "savefig.dpi": RASTER_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": False,
    }
)


def _parse_ns_from_method(method: str, prefix: str) -> Optional[int]:
    token = f"{prefix}ns"
    if token not in method:
        return None
    try:
        return int(method.split(token, 1)[1])
    except ValueError:
        return None


def _parse_trailing_ns(method: str) -> Optional[int]:
    match = re.search(r"-ns([0-9]+)$", method)
    if match is None:
        return None
    return int(match.group(1))


def _method_num_solves(
    method: str,
    *,
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]] = None,
) -> Optional[int]:
    if method == "sqbm":
        return int(sqbm_base_solves)
    if method.startswith("sqbm-ns"):
        return _parse_ns_from_method(method, "sqbm-")
    if method.startswith("fujitsu-da-ns"):
        return _parse_ns_from_method(method, "fujitsu-da-")
    if method.startswith("fixstars-"):
        parsed = _parse_ns_from_method(method, "fixstars-")
        if parsed is not None:
            return parsed
        trailing = _parse_trailing_ns(method)
        if trailing is not None:
            return trailing
    if method_base_solves and method in method_base_solves:
        return int(method_base_solves[method])
    return None


def _method_label(
    method: str,
    *,
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]] = None,
) -> str:
    ns_value = _method_num_solves(
        method,
        sqbm_base_solves=sqbm_base_solves,
        method_base_solves=method_base_solves,
    )
    if method == "sqbm":
        return f"SQBM ns={int(ns_value) if ns_value is not None else int(sqbm_base_solves)}"
    if method.startswith("sqbm-ns"):
        return f"SQBM ns={ns_value}" if ns_value is not None else method
    if method in FAIR_METHODS:
        return method
    if method.startswith("fujitsu-da-ns"):
        return f"Fujitsu DA ns={ns_value}" if ns_value is not None else "Fujitsu DA"
    if method == "fujitsu-da-local":
        return "Fujitsu DA"
    if method.startswith("fixstars-"):
        if ns_value is None:
            return "Fixstars"
        return f"Fixstars ns={ns_value}"
    return method


def _method_color(method: str) -> str:
    if method == "sqbm":
        return METHOD_COLORS["sqbm"]
    if method.startswith("sqbm-ns"):
        return METHOD_COLORS["sqbm"]
    if method in FAIR_METHODS:
        return METHOD_COLORS[method]
    if method.startswith("fujitsu-da-"):
        return METHOD_COLORS["fujitsu-da"]
    if method.startswith("fixstars-"):
        return METHOD_COLORS["fixstars"]
    return "#7F7F7F"


def _linestyle_for_ns(ns: Optional[int]) -> str | tuple[int, tuple[float, ...]]:
    if ns is None:
        return "-"
    return NS_LINESTYLES.get(int(ns), "-")


def _hatch_for_ns(ns: Optional[int]) -> str:
    if ns is None:
        return ""
    return NS_HATCHES.get(int(ns), "")


def _sqbm_extra_methods(sqbm_extra_solves: Sequence[int]) -> List[str]:
    return [f"sqbm-ns{int(ns)}" for ns in sqbm_extra_solves]


def _fixstars_extra_methods(
    fixstars_method: str, fixstars_extra_solves: Sequence[int]
) -> List[str]:
    return [f"{fixstars_method}-ns{int(ns)}" for ns in fixstars_extra_solves]


def _da_method_key(num_solves: int) -> str:
    return f"fujitsu-da-ns{int(num_solves)}"


def _ordered_da_methods(da_dirs_by_method: Mapping[str, Mapping[str, Path]]) -> List[str]:
    methods = list(da_dirs_by_method.keys())

    def _sort_key(method: str) -> tuple[int, str]:
        ns = _parse_ns_from_method(method, "fujitsu-da-")
        return (ns if ns is not None else 10**9, method)

    return sorted(methods, key=_sort_key)


def _sorted_methods_by_ns(
    methods: Sequence[str],
    *,
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]] = None,
) -> List[str]:
    def _key(method: str) -> tuple[int, str]:
        ns = _method_num_solves(
            method,
            sqbm_base_solves=sqbm_base_solves,
            method_base_solves=method_base_solves,
        )
        return (ns if ns is not None else 10**9, method)

    return sorted(methods, key=_key)


def _build_method_order(
    *,
    sqbm_methods: Sequence[str],
    da_methods: Sequence[str],
    fixstars_methods: Sequence[str],
) -> List[str]:
    # Keep classical baselines at the bottom of legends/plot ordering.
    return [*sqbm_methods, *da_methods, *fixstars_methods, *FAIR_METHODS]


def _load_fair_rank_stats(
    fair_dir: Path,
    dataset: str,
    *,
    rank_mode: str,
) -> pd.DataFrame:
    rank_path = fair_dir / dataset / "rank_energy_stats.csv"
    frame = pd.read_csv(rank_path)
    normalized = str(rank_mode).strip().lower()
    if normalized == "pooled":
        required = {"rank", "sqbm", "neal_pooled", "ptemcee_pooled"}
        missing = required.difference(frame.columns)
        if missing:
            raise KeyError(f"Missing columns in {rank_path}: {sorted(missing)}")
        return frame[["rank", "sqbm", "neal_pooled", "ptemcee_pooled"]].rename(
            columns={"neal_pooled": "neal", "ptemcee_pooled": "ptemcee"}
        )
    if normalized != "median":
        raise ValueError(f"Unsupported fair rank mode: {rank_mode}")

    required = {"rank", "sqbm", "neal_median", "ptemcee_median"}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"Missing columns in {rank_path}: {sorted(missing)}")
    return frame[["rank", "sqbm", "neal_median", "ptemcee_median"]].rename(
        columns={"neal_median": "neal", "ptemcee_median": "ptemcee"}
    )


def _load_single_method_energy_by_rank(path: Path, method: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "rank" not in frame.columns or method not in frame.columns:
        raise KeyError(f"{path} must contain columns 'rank' and '{method}'.")
    return frame[["rank", method]]


def _read_summary_with_num_solves(
    summary_path: Path,
) -> tuple[Optional[pd.DataFrame], Optional[int]]:
    if not summary_path.exists():
        return None, None
    try:
        summary = pd.read_csv(summary_path)
    except Exception:
        return None, None
    if summary.empty or "num_solves" not in summary.columns:
        return summary, None
    try:
        num_solves = int(float(summary.iloc[0]["num_solves"]))
    except Exception:
        num_solves = None
    return summary, num_solves


def _discover_da_dirs_by_solves(
    annealer_root: Path,
    datasets: Sequence[str],
    *,
    da_solves: Optional[Sequence[int]] = None,
    include_preview: bool = False,
) -> Dict[str, Dict[str, Path]]:
    allowed = {int(v) for v in da_solves} if da_solves else None
    resolved: Dict[str, Dict[str, Path]] = {}
    best_scores: Dict[str, Dict[str, float]] = {}

    candidates = sorted([p for p in annealer_root.glob("abciq_da_*") if p.is_dir()], reverse=True)
    for candidate in candidates:
        if not include_preview and "preview" in candidate.name:
            continue
        summary, num_solves = _read_summary_with_num_solves(candidate / "summary.csv")
        if summary is None or num_solves is None:
            continue
        if allowed is not None and int(num_solves) not in allowed:
            continue
        if "dataset" not in summary.columns:
            continue
        method = _da_method_key(int(num_solves))
        bucket = resolved.setdefault(method, {})
        score_bucket = best_scores.setdefault(method, {})
        for dataset in datasets:
            rows = summary[summary["dataset"] == dataset]
            if rows.empty:
                continue
            row = rows.iloc[0]
            score = float("inf")
            if "min_fujitsu-da-local" in rows.columns and "min_sqbm" in rows.columns:
                min_da = pd.to_numeric(row["min_fujitsu-da-local"], errors="coerce")
                min_sqbm = pd.to_numeric(row["min_sqbm"], errors="coerce")
                if np.isfinite(min_da) and np.isfinite(min_sqbm):
                    score = float(abs(float(min_da) - float(min_sqbm)))
            if dataset not in bucket:
                bucket[dataset] = candidate
                score_bucket[dataset] = score
                continue
            prev_score = score_bucket.get(dataset, float("inf"))
            if score < prev_score:
                bucket[dataset] = candidate
                score_bucket[dataset] = score
    return resolved


def _discover_da_dirs(
    annealer_root: Path,
    datasets: Sequence[str],
    *,
    num_solves: Optional[int] = None,
) -> Dict[str, Path]:
    mapping = _discover_da_dirs_by_solves(
        annealer_root,
        datasets,
        da_solves=[int(num_solves)] if num_solves is not None else None,
        include_preview=True,
    )
    if not mapping:
        return {}
    if num_solves is not None:
        return dict(mapping.get(_da_method_key(int(num_solves)), {}))
    first_method = _ordered_da_methods(mapping)[0]
    return dict(mapping.get(first_method, {}))


def _discover_sqbm_extra_dirs(
    annealer_root: Path,
    datasets: Sequence[str],
    *,
    sqbm_extra_solves: Sequence[int],
) -> Dict[str, Dict[str, Path]]:
    resolved: Dict[str, Dict[str, Path]] = {f"sqbm-ns{int(ns)}": {} for ns in sqbm_extra_solves}
    for ns in sqbm_extra_solves:
        method = f"sqbm-ns{int(ns)}"
        for dataset in datasets:
            patterns = [
                f"abciq_sqbm_numrun{int(ns)}_{dataset}_*",
                f"sqbm_numrun{int(ns)}_{dataset}_*",
                f"sqbm_ns{int(ns)}_{dataset}_*",
                f"*sqbm*numrun{int(ns)}*{dataset}*",
            ]
            candidates: List[Path] = []
            for pattern in patterns:
                candidates.extend([p for p in annealer_root.glob(pattern) if p.is_dir()])
            for candidate in sorted(set(candidates), reverse=True):
                summary_path = candidate / "summary.csv"
                if not summary_path.exists():
                    continue
                resolved[method][dataset] = candidate
                break
    return resolved


def _fixstars_run_dir_patterns(num_solves: int, mode_dir: str) -> List[str]:
    ns = int(num_solves)
    if ns == 1:
        return [
            f"fixstars_preview_ns1_*/{mode_dir}",
            "fixstars_preview_ns1_*",
        ]
    if ns in {10, 100, 1000}:
        return [
            f"fixstars_ns{ns}_*/{mode_dir}",
            f"fixstars_ns{ns}_*",
            f"fixstars_numrun{ns}_*/{mode_dir}",
            f"fixstars_numrun{ns}_*",
            f"fixstars_ns{ns}_resume_*/{mode_dir}",
            f"fixstars_ns{ns}_resume_*",
        ]
    return [
        f"fixstars_numrun{ns}_*/{mode_dir}",
        f"fixstars_numrun{ns}_*",
    ]


def _discover_fixstars_extra_dirs(
    annealer_root: Path,
    *,
    datasets: Sequence[str],
    fixstars_mode: str,
    fixstars_extra_solves: Sequence[int],
) -> Dict[str, Dict[str, Path]]:
    mode = fixstars_mode.strip().lower()
    if mode not in FIXSTARS_MODE_CHOICES:
        raise ValueError(
            f"fixstars_mode must be one of {FIXSTARS_MODE_CHOICES}, got {fixstars_mode}"
        )
    base_method = f"fixstars-{mode}"
    resolved: Dict[str, Dict[str, Path]] = {
        f"{base_method}-ns{int(ns)}": {} for ns in fixstars_extra_solves
    }
    for ns in fixstars_extra_solves:
        method = f"{base_method}-ns{int(ns)}"
        candidates: List[Path] = []
        for pattern in _fixstars_run_dir_patterns(int(ns), mode):
            candidates.extend([p for p in annealer_root.glob(pattern) if p.is_dir()])
        for candidate in sorted(set(candidates), reverse=True):
            summary_path = candidate / "summary.csv"
            if not summary_path.exists():
                continue
            try:
                summary = pd.read_csv(summary_path)
            except Exception:
                continue
            if summary.empty or "dataset" not in summary.columns:
                continue
            if "num_solves" in summary.columns:
                values = summary["num_solves"].dropna().astype(int).unique().tolist()
                if values and any(v != int(ns) for v in values):
                    continue
            available = set(summary["dataset"].astype(str).tolist())
            for dataset in datasets:
                if dataset in available:
                    resolved[method][dataset] = candidate
            if all(dataset in resolved[method] for dataset in datasets):
                break
    return resolved


def _summary_min_for_dataset(
    *,
    summary_paths: Sequence[Path],
    dataset: str,
    value_col: str,
) -> float:
    for summary_path in summary_paths:
        if not summary_path.exists():
            continue
        try:
            summary = pd.read_csv(summary_path)
        except Exception:
            continue
        if summary.empty or "dataset" not in summary.columns or value_col not in summary.columns:
            continue
        matched = summary[summary["dataset"] == dataset]
        if matched.empty:
            continue
        value = pd.to_numeric(matched.iloc[0][value_col], errors="coerce")
        if np.isfinite(value):
            return float(value)
    return float("nan")


def _merge_rank_series_from_candidates(
    *,
    frame: pd.DataFrame,
    rank_paths: Sequence[Path],
    source_col: str,
    target_col: str,
) -> pd.DataFrame:
    for rank_path in rank_paths:
        if not rank_path.exists():
            continue
        loaded = _load_single_method_energy_by_rank(rank_path, source_col)
        if target_col != source_col:
            loaded = loaded.rename(columns={source_col: target_col})
        return frame.merge(loaded, on="rank", how="left")
    frame[target_col] = np.nan
    return frame


def _infer_sqbm_base_solves(fair_dir: Path, datasets: Sequence[str]) -> int:
    run_meta_path = fair_dir / "run_metadata.json"
    if not run_meta_path.exists():
        return DEFAULT_SQBM_BASE_SOLVES
    try:
        payload = json.loads(run_meta_path.read_text(encoding="utf-8"))
    except Exception:
        return DEFAULT_SQBM_BASE_SOLVES
    details = payload.get("run_details", {})
    values: List[int] = []
    for dataset in datasets:
        try:
            ns = int(details[dataset]["sqbm_condition"]["num_solves"])
            values.append(ns)
        except Exception:
            continue
    if not values:
        return DEFAULT_SQBM_BASE_SOLVES
    return values[0] if len(set(values)) == 1 else max(values)


def _infer_fixstars_base_solves(fixstars_root: Path, fixstars_mode: str) -> Optional[int]:
    value_col = f"min_fixstars-{fixstars_mode}"
    for path in (fixstars_root / fixstars_mode / "summary.csv", fixstars_root / "summary.csv"):
        summary, num_solves = _read_summary_with_num_solves(path)
        if summary is None or summary.empty:
            continue
        if value_col in summary.columns and num_solves is not None:
            return int(num_solves)
    return None


def _build_minima_table(
    *,
    datasets: Sequence[str],
    fair_summary: pd.DataFrame,
    sqbm_extra_methods: Sequence[str],
    sqbm_extra_dirs: Mapping[str, Mapping[str, Path]],
    da_methods: Sequence[str],
    da_dirs_by_method: Mapping[str, Mapping[str, Path]],
    fixstars_method: str,
    fixstars_extra_methods: Sequence[str],
    fixstars_extra_dirs: Mapping[str, Mapping[str, Path]],
    fixstars_root: Path,
    method_order: Sequence[str],
) -> pd.DataFrame:
    records: List[Dict[str, object]] = []
    fixstars_mode = fixstars_method.replace("fixstars-", "")
    fixstars_value_col = f"min_{fixstars_method}"

    fair_idx = fair_summary.set_index(["dataset", "method"])
    for dataset in datasets:
        row: Dict[str, object] = {"dataset": dataset}

        sqbm = np.nan
        if (dataset, "neal") in fair_idx.index:
            sqbm = float(fair_idx.loc[(dataset, "neal"), "sqbm_min_energy"])
        elif (dataset, "ptemcee") in fair_idx.index:
            sqbm = float(fair_idx.loc[(dataset, "ptemcee"), "sqbm_min_energy"])
        row["sqbm"] = sqbm

        for method in FAIR_METHODS:
            if (dataset, method) in fair_idx.index:
                row[method] = float(fair_idx.loc[(dataset, method), "min_energy_mean"])
            else:
                row[method] = np.nan

        for method in da_methods:
            method_dirs = da_dirs_by_method.get(method, {})
            run_dir = method_dirs.get(dataset)
            if run_dir is None:
                row[method] = np.nan
                continue
            row[method] = _summary_min_for_dataset(
                summary_paths=[run_dir / "summary.csv"],
                dataset=dataset,
                value_col="min_fujitsu-da-local",
            )

        for method in sqbm_extra_methods:
            method_dirs = sqbm_extra_dirs.get(method, {})
            run_dir = method_dirs.get(dataset)
            if run_dir is None:
                row[method] = np.nan
                continue
            summary_path = run_dir / "summary.csv"
            if not summary_path.exists():
                row[method] = np.nan
                continue
            summary = pd.read_csv(summary_path)
            if summary.empty or "min_sqbm" not in summary.columns:
                row[method] = np.nan
            else:
                row[method] = float(summary.iloc[0]["min_sqbm"])

        row[fixstars_method] = _summary_min_for_dataset(
            summary_paths=[
                fixstars_root / fixstars_mode / "summary.csv",
                fixstars_root / "summary.csv",
            ],
            dataset=dataset,
            value_col=fixstars_value_col,
        )

        for method in fixstars_extra_methods:
            method_dirs = fixstars_extra_dirs.get(method, {})
            run_dir = method_dirs.get(dataset)
            if run_dir is None:
                row[method] = np.nan
                continue
            base_method = method.split("-ns", 1)[0]
            mode = base_method.replace("fixstars-", "")
            row[method] = _summary_min_for_dataset(
                summary_paths=[run_dir / "summary.csv", run_dir / mode / "summary.csv"],
                dataset=dataset,
                value_col=f"min_{base_method}",
            )

        records.append(row)

    table = pd.DataFrame(records).sort_values("dataset").reset_index(drop=True)
    for method in method_order:
        if method == "sqbm":
            continue
        if method not in table.columns:
            table[method] = np.nan
        table[f"gap_{method}"] = table[method] - table["sqbm"]
    return table


def _build_rank_table(
    *,
    dataset: str,
    fair_dir: Path,
    fair_rank_mode: str,
    sqbm_extra_methods: Sequence[str],
    sqbm_extra_dirs: Mapping[str, Mapping[str, Path]],
    da_methods: Sequence[str],
    da_dirs_by_method: Mapping[str, Mapping[str, Path]],
    fixstars_method: str,
    fixstars_extra_methods: Sequence[str],
    fixstars_extra_dirs: Mapping[str, Mapping[str, Path]],
    fixstars_root: Path,
) -> pd.DataFrame:
    merged = _load_fair_rank_stats(fair_dir, dataset, rank_mode=fair_rank_mode)
    fixstars_mode = fixstars_method.replace("fixstars-", "")

    for method in sqbm_extra_methods:
        method_dirs = sqbm_extra_dirs.get(method, {})
        run_dir = method_dirs.get(dataset)
        if run_dir is None:
            merged[method] = np.nan
            continue
        rank_path = run_dir / dataset / "energies_by_rank.csv"
        if not rank_path.exists():
            merged[method] = np.nan
            continue
        sqbm_rank = _load_single_method_energy_by_rank(rank_path, "sqbm").rename(
            columns={"sqbm": method}
        )
        merged = merged.merge(sqbm_rank, on="rank", how="left")

    for method in da_methods:
        method_dirs = da_dirs_by_method.get(method, {})
        run_dir = method_dirs.get(dataset)
        if run_dir is None:
            merged[method] = np.nan
            continue
        merged = _merge_rank_series_from_candidates(
            frame=merged,
            rank_paths=[run_dir / dataset / "energies_by_rank.csv"],
            source_col="fujitsu-da-local",
            target_col=method,
        )

    merged = _merge_rank_series_from_candidates(
        frame=merged,
        rank_paths=[
            fixstars_root / fixstars_mode / dataset / "energies_by_rank.csv",
            fixstars_root / dataset / "energies_by_rank.csv",
        ],
        source_col=fixstars_method,
        target_col=fixstars_method,
    )

    for method in fixstars_extra_methods:
        method_dirs = fixstars_extra_dirs.get(method, {})
        run_dir = method_dirs.get(dataset)
        if run_dir is None:
            merged[method] = np.nan
            continue
        base_method = method.split("-ns", 1)[0]
        mode = base_method.replace("fixstars-", "")
        merged = _merge_rank_series_from_candidates(
            frame=merged,
            rank_paths=[
                run_dir / dataset / "energies_by_rank.csv",
                run_dir / mode / dataset / "energies_by_rank.csv",
            ],
            source_col=base_method,
            target_col=method,
        )

    return merged.sort_values("rank").reset_index(drop=True)


def _available_minima_methods(minima: pd.DataFrame, methods_order: Sequence[str]) -> List[str]:
    return [
        method
        for method in methods_order
        if method != "sqbm"
        and method in minima.columns
        and np.isfinite(minima[method].to_numpy(dtype=float)).any()
    ]


def _available_gap_methods(minima: pd.DataFrame, methods_order: Sequence[str]) -> List[str]:
    return [
        method
        for method in methods_order
        if method != "sqbm"
        and f"gap_{method}" in minima.columns
        and np.isfinite(minima[f"gap_{method}"].to_numpy(dtype=float)).any()
    ]


def _style_axes(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", alpha=0.16, linewidth=0.55, color="#6E6E6E")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.8)


def _boxed_legend(
    ax: plt.Axes,
    *,
    ncol: int = 1,
    loc: str = "best",
    fontsize: float = 6.0,
    split_after_label: Optional[str] = None,
) -> None:
    handles, labels = ax.get_legend_handles_labels()
    uniq_handles: List[object] = []
    uniq_labels: List[str] = []
    seen: set[str] = set()
    for h, lbl in zip(handles, labels):
        if lbl in seen:
            continue
        seen.add(lbl)
        uniq_handles.append(h)
        uniq_labels.append(lbl)

    if split_after_label is not None and uniq_labels:
        split_idx = -1
        if split_after_label in uniq_labels:
            split_idx = uniq_labels.index(split_after_label)
        else:
            for i, label in enumerate(uniq_labels):
                if label.startswith("Fujitsu DA"):
                    split_idx = i
        if split_idx >= 0:
            # Matplotlib fills multi-column legends column-first.
            # Keep label order as-is, then pad blanks so that column-1 ends
            # exactly at the requested split label.
            desired_left = int(split_idx + 1)
            total = len(uniq_labels)
            natural_left = (total + 1) // 2
            if desired_left > natural_left:
                target_total = max(total, (2 * desired_left) - 1)
                pad = target_total - total
                blank = Line2D([], [], linestyle="none")
                for _ in range(pad):
                    uniq_handles.append(blank)
                    uniq_labels.append("")
            ncol = 2
            loc = "center right"

    legend = ax.legend(
        uniq_handles,
        uniq_labels,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        edgecolor="#333333",
        facecolor="white",
        ncol=ncol,
        loc=loc,
        borderpad=0.22,
        labelspacing=0.20,
        handlelength=1.9,
        handletextpad=0.45,
        columnspacing=0.65,
        fontsize=fontsize,
    )
    if legend is not None:
        legend.get_frame().set_linewidth(0.8)


def _plot_minima_grid(
    minima: pd.DataFrame,
    *,
    methods_order: Sequence[str],
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]],
    out_base: Path,
) -> None:
    methods = _available_minima_methods(minima, methods_order)
    if not methods:
        return
    x = np.arange(len(minima), dtype=float)
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 3.25))
    for idx, method in enumerate(methods):
        vals = minima[method].to_numpy(dtype=float)
        offs = (idx - (len(methods) - 1) / 2.0) * width
        ns = _method_num_solves(
            method,
            sqbm_base_solves=sqbm_base_solves,
            method_base_solves=method_base_solves,
        )
        ax.bar(
            x + offs,
            vals,
            width=width,
            color=_method_color(method),
            alpha=0.86,
            edgecolor="#4D4D4D",
            linewidth=0.4,
            hatch=_hatch_for_ns(ns),
            label=_method_label(
                method,
                sqbm_base_solves=sqbm_base_solves,
                method_base_solves=method_base_solves,
            ),
        )

    ax.plot(
        x,
        minima["sqbm"].to_numpy(dtype=float),
        color=_method_color("sqbm"),
        marker="o",
        markersize=3.2,
        linewidth=1.5,
        label=_method_label(
            "sqbm",
            sqbm_base_solves=sqbm_base_solves,
            method_base_solves=method_base_solves,
        ),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(minima["dataset"].tolist())
    ax.set_ylabel("Minimum energy")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune=None))
    _style_axes(ax)
    _boxed_legend(
        ax,
        ncol=3,
        loc="center right",
        fontsize=5.7,
        split_after_label="Fujitsu DA ns=1000",
    )
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=RASTER_DPI, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=RASTER_DPI, bbox_inches="tight")
    plt.close(fig)


def _plot_gap_grid(
    minima: pd.DataFrame,
    *,
    methods_order: Sequence[str],
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]],
    out_base: Path,
) -> None:
    methods = _available_gap_methods(minima, methods_order)
    if not methods:
        return
    x = np.arange(len(minima), dtype=float)
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(NATURE_DOUBLE_COL_IN, 3.25))
    for idx, method in enumerate(methods):
        vals = minima[f"gap_{method}"].to_numpy(dtype=float)
        offs = (idx - (len(methods) - 1) / 2.0) * width
        ns = _method_num_solves(
            method,
            sqbm_base_solves=sqbm_base_solves,
            method_base_solves=method_base_solves,
        )
        ax.bar(
            x + offs,
            vals,
            width=width,
            color=_method_color(method),
            alpha=0.86,
            edgecolor="#4D4D4D",
            linewidth=0.4,
            hatch=_hatch_for_ns(ns),
            label=_method_label(
                method,
                sqbm_base_solves=sqbm_base_solves,
                method_base_solves=method_base_solves,
            ),
        )
    ax.axhline(0.0, color="#111111", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(minima["dataset"].tolist())
    ax.set_ylabel("Gap to SQBM minimum")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, prune=None))
    _style_axes(ax)
    _boxed_legend(
        ax,
        ncol=3,
        loc="center right",
        fontsize=5.7,
        split_after_label="Fujitsu DA ns=1000",
    )
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=RASTER_DPI, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=RASTER_DPI, bbox_inches="tight")
    plt.close(fig)


def _plot_rank_grid(
    rank_by_dataset: Mapping[str, pd.DataFrame],
    *,
    methods_order: Sequence[str],
    sqbm_base_solves: int,
    method_base_solves: Optional[Mapping[str, int]],
    top_n: int,
    out_base: Path,
) -> None:
    datasets = sorted(rank_by_dataset.keys())
    panel_w = 5.2
    fig_width = max(panel_w, panel_w * len(datasets))
    fig, axes = plt.subplots(1, len(datasets), figsize=(fig_width, 3.4), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        frame = rank_by_dataset[dataset]
        sub = frame.iloc[: min(int(top_n), len(frame))]
        x = sub["rank"].to_numpy(dtype=int)
        y_min = float("inf")
        y_max = float("-inf")
        for method in methods_order:
            if method not in sub.columns:
                continue
            y = sub[method].to_numpy(dtype=float)
            if not np.isfinite(y).any():
                continue
            valid = y[np.isfinite(y)]
            if valid.size > 0:
                y_min = min(y_min, float(np.nanmin(valid)))
                y_max = max(y_max, float(np.nanmax(valid)))
            ns = _method_num_solves(
                method,
                sqbm_base_solves=sqbm_base_solves,
                method_base_solves=method_base_solves,
            )
            ax.plot(
                x,
                y,
                linewidth=1.28 if method != "sqbm" else 1.95,
                color=_method_color(method),
                linestyle=_linestyle_for_ns(ns),
                label=_method_label(
                    method,
                    sqbm_base_solves=sqbm_base_solves,
                    method_base_solves=method_base_solves,
                ),
            )
        ax.set_xlabel("Rank")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        if np.isfinite(y_min) and np.isfinite(y_max):
            span = max(0.02, y_max - y_min)
            ax.set_ylim(y_min - span * 0.06, y_max + span * 0.05)
        _style_axes(ax)
    axes[0].set_ylabel("Energy")
    _boxed_legend(
        axes[0],
        ncol=2,
        loc="center right",
        fontsize=5.6,
        split_after_label="Fujitsu DA ns=1000",
    )
    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=RASTER_DPI, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), dpi=RASTER_DPI, bbox_inches="tight")
    plt.close(fig)


def _slug_label(name: str) -> str:
    token = re.sub(r"[^0-9A-Za-z]+", "_", name.strip()).strip("_")
    return token.lower() if token else "dataset"


def _rank_plot_groups(datasets: Sequence[str]) -> List[tuple[str, List[str]]]:
    groups: List[tuple[str, List[str]]] = []
    if "RAPT3" in datasets:
        groups.append(("rapt3", ["RAPT3"]))
    if "RAPT4" in datasets:
        groups.append(("rapt4", ["RAPT4"]))

    handled = {"RAPT3", "RAPT4"}
    for dataset in datasets:
        if dataset in handled:
            continue
        groups.append((_slug_label(dataset), [dataset]))
    return groups


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge fair protocol and annealer comparison outputs into tables/figures.",
    )
    parser.add_argument(
        "--fair-dir",
        type=Path,
        default=Path("artifacts/sampling_compare_sqbm/20260220_fair_protocol_v2_nature"),
        help="Fair protocol result directory.",
    )
    parser.add_argument(
        "--annealer-root",
        type=Path,
        default=Path("artifacts/sampling_compare_annealers"),
        help="Root directory containing annealer runs.",
    )
    parser.add_argument(
        "--fixstars-run-dir",
        type=Path,
        required=True,
        help="Fixstars run directory (either mode subdir layout or single-run root).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/sampling_compare_sqbm/20260220_fair_protocol_v2_nature_with_annealers"
        ),
        help="Output directory for merged tables and figures.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="RAPT3,RAPT4",
        help="Comma-separated dataset list.",
    )
    parser.add_argument(
        "--plot-top-n",
        type=int,
        default=200,
        help="Top-N ranks to plot.",
    )
    parser.add_argument(
        "--fair-rank-mode",
        type=str,
        default="median",
        choices=("median", "pooled"),
        help="Classical (neal/ptemcee) rank aggregation from fair benchmark outputs.",
    )
    parser.add_argument(
        "--da-solves",
        type=str,
        default="auto",
        help="Comma-separated DA num_solves to overlay, or 'auto' to include all discovered runs.",
    )
    parser.add_argument(
        "--da-num-solves",
        type=int,
        default=None,
        help="Deprecated compatibility option. If set, same as --da-solves=<value>.",
    )
    parser.add_argument(
        "--fixstars-mode",
        type=str,
        default="constraint",
        choices=FIXSTARS_MODE_CHOICES,
        help="Fixstars mode to plot (QUBO/PUBO/CONSTRAINT equivalents).",
    )
    parser.add_argument(
        "--sqbm-extra-solves",
        type=str,
        default="1,10,100",
        help="Comma-separated SQBM num_solves runs to overlay (e.g. 1,10,100).",
    )
    parser.add_argument(
        "--fixstars-extra-solves",
        type=str,
        default="1,10,100",
        help="Comma-separated Fixstars num_solves runs to overlay (e.g. 1,10,100).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    fair_dir = args.fair_dir.expanduser().resolve()
    annealer_root = args.annealer_root.expanduser().resolve()
    fixstars_root = args.fixstars_run_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = [token.strip() for token in str(args.datasets).split(",") if token.strip()]
    if not datasets:
        raise ValueError("No datasets parsed from --datasets.")
    fixstars_mode = str(args.fixstars_mode).strip().lower()
    if fixstars_mode not in FIXSTARS_MODE_CHOICES:
        raise ValueError(f"--fixstars-mode must be one of {FIXSTARS_MODE_CHOICES}")
    fixstars_method = f"fixstars-{fixstars_mode}"

    sqbm_base_solves = _infer_sqbm_base_solves(fair_dir, datasets)
    sqbm_extra_solves = [
        int(token.strip()) for token in str(args.sqbm_extra_solves).split(",") if token.strip()
    ]
    sqbm_extra_methods = _sqbm_extra_methods(sqbm_extra_solves)

    fixstars_extra_solves = [
        int(token.strip()) for token in str(args.fixstars_extra_solves).split(",") if token.strip()
    ]
    fixstars_extra_methods = _fixstars_extra_methods(fixstars_method, fixstars_extra_solves)

    da_solves: Optional[List[int]]
    if args.da_num_solves is not None:
        da_solves = [int(args.da_num_solves)]
    elif str(args.da_solves).strip().lower() == "auto":
        da_solves = None
    else:
        da_solves = [
            int(token.strip()) for token in str(args.da_solves).split(",") if token.strip()
        ]
        if not da_solves:
            da_solves = None

    fair_summary = pd.read_csv(fair_dir / "method_summary.csv")
    sqbm_extra_dirs = _discover_sqbm_extra_dirs(
        annealer_root,
        datasets,
        sqbm_extra_solves=sqbm_extra_solves,
    )
    fixstars_extra_dirs = _discover_fixstars_extra_dirs(
        annealer_root,
        datasets=datasets,
        fixstars_mode=fixstars_mode,
        fixstars_extra_solves=fixstars_extra_solves,
    )
    da_dirs_by_method = _discover_da_dirs_by_solves(
        annealer_root,
        datasets,
        da_solves=da_solves,
        include_preview=False,
    )
    da_methods = _ordered_da_methods(da_dirs_by_method)

    method_base_solves: Dict[str, int] = {"sqbm": int(sqbm_base_solves)}
    fixstars_base_solves = _infer_fixstars_base_solves(fixstars_root, fixstars_mode)
    if fixstars_base_solves is not None:
        method_base_solves[fixstars_method] = int(fixstars_base_solves)

    sqbm_methods = _sorted_methods_by_ns(
        ["sqbm", *sqbm_extra_methods],
        sqbm_base_solves=sqbm_base_solves,
        method_base_solves=method_base_solves,
    )
    fixstars_methods = _sorted_methods_by_ns(
        [fixstars_method, *fixstars_extra_methods],
        sqbm_base_solves=sqbm_base_solves,
        method_base_solves=method_base_solves,
    )
    method_order = _build_method_order(
        sqbm_methods=sqbm_methods,
        da_methods=da_methods,
        fixstars_methods=fixstars_methods,
    )

    minima = _build_minima_table(
        datasets=datasets,
        fair_summary=fair_summary,
        sqbm_extra_methods=sqbm_extra_methods,
        sqbm_extra_dirs=sqbm_extra_dirs,
        da_methods=da_methods,
        da_dirs_by_method=da_dirs_by_method,
        fixstars_method=fixstars_method,
        fixstars_extra_methods=fixstars_extra_methods,
        fixstars_extra_dirs=fixstars_extra_dirs,
        fixstars_root=fixstars_root,
        method_order=method_order,
    )
    minima.to_csv(output_dir / "table_min_energy_by_dataset.csv", index=False, encoding="utf-8")

    long_rows: List[Dict[str, object]] = []
    for _, row in minima.iterrows():
        dataset = str(row["dataset"])
        for method in method_order:
            value = float(row.get(method, np.nan))
            gap = float(row.get(f"gap_{method}", 0.0)) if method != "sqbm" else 0.0
            long_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "min_energy": value,
                    "gap_to_sqbm": gap,
                }
            )
    pd.DataFrame(long_rows).to_csv(
        output_dir / "table_min_energy_long.csv", index=False, encoding="utf-8"
    )

    rank_tables: Dict[str, pd.DataFrame] = {}
    for dataset in datasets:
        rank_df = _build_rank_table(
            dataset=dataset,
            fair_dir=fair_dir,
            fair_rank_mode=str(args.fair_rank_mode),
            sqbm_extra_methods=sqbm_extra_methods,
            sqbm_extra_dirs=sqbm_extra_dirs,
            da_methods=da_methods,
            da_dirs_by_method=da_dirs_by_method,
            fixstars_method=fixstars_method,
            fixstars_extra_methods=fixstars_extra_methods,
            fixstars_extra_dirs=fixstars_extra_dirs,
            fixstars_root=fixstars_root,
        )
        rank_tables[dataset] = rank_df
        rank_df.to_csv(
            output_dir / f"{dataset}_rank_curve_merged.csv", index=False, encoding="utf-8"
        )

    _plot_minima_grid(
        minima,
        methods_order=method_order,
        sqbm_base_solves=sqbm_base_solves,
        method_base_solves=method_base_solves,
        out_base=output_dir / "fig_min_energy_all_methods",
    )
    _plot_gap_grid(
        minima,
        methods_order=method_order,
        sqbm_base_solves=sqbm_base_solves,
        method_base_solves=method_base_solves,
        out_base=output_dir / "fig_gap_to_sqbm_all_methods",
    )

    rank_plot_outputs: List[str] = []
    for group_name, group_datasets in _rank_plot_groups(datasets):
        panel_data = {ds: rank_tables[ds] for ds in group_datasets if ds in rank_tables}
        if not panel_data:
            continue
        out_base = output_dir / f"fig_rank_curve_{group_name}"
        _plot_rank_grid(
            panel_data,
            methods_order=method_order,
            sqbm_base_solves=sqbm_base_solves,
            method_base_solves=method_base_solves,
            top_n=int(args.plot_top_n),
            out_base=out_base,
        )
        rank_plot_outputs.extend(
            [str(out_base.with_suffix(".png")), str(out_base.with_suffix(".pdf"))]
        )

    stale_rank_bases = [
        output_dir / "fig_rank_curve_all_methods_grid",
        output_dir / "fig_rank_curve_rapt3_rapt4",
    ]
    for base in stale_rank_bases:
        for ext in (".png", ".pdf"):
            stale_path = base.with_suffix(ext)
            if stale_path.exists():
                stale_path.unlink()

    run_meta = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "fair_dir": str(fair_dir),
        "fair_rank_mode": str(args.fair_rank_mode),
        "annealer_root": str(annealer_root),
        "fixstars_run_dir": str(fixstars_root),
        "output_dir": str(output_dir),
        "datasets": datasets,
        "sqbm_base_solves": int(sqbm_base_solves),
        "method_order": list(method_order),
        "da_solves_filter": None if da_solves is None else [int(v) for v in da_solves],
        "da_methods": list(da_methods),
        "da_dirs_by_method": {
            method: {k: str(v) for k, v in ds_map.items()}
            for method, ds_map in da_dirs_by_method.items()
        },
        "sqbm_extra_solves": [int(ns) for ns in sqbm_extra_solves],
        "sqbm_extra_dirs": {
            method: {k: str(v) for k, v in ds_map.items()}
            for method, ds_map in sqbm_extra_dirs.items()
        },
        "fixstars_mode": fixstars_mode,
        "fixstars_method": fixstars_method,
        "fixstars_base_num_solves": fixstars_base_solves,
        "fixstars_extra_solves": [int(ns) for ns in fixstars_extra_solves],
        "fixstars_extra_dirs": {
            method: {k: str(v) for k, v in ds_map.items()}
            for method, ds_map in fixstars_extra_dirs.items()
        },
        "da_num_solves_filter": int(args.da_num_solves) if args.da_num_solves is not None else None,
        "plot_top_n": int(args.plot_top_n),
        "rank_plot_outputs": rank_plot_outputs,
        "fixstars_summary_present": {
            "mode_subdir_summary": (fixstars_root / fixstars_mode / "summary.csv").exists(),
            "root_summary": (fixstars_root / "summary.csv").exists(),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[INFO] wrote merged outputs to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
