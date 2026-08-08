"""Compare SQBM solution energies against neal and ptemcee sampling."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dimod

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.qubo.builder import RbmParameters, load_rbm_parameters

BASES = np.array(["A", "C", "G", "U"])
BASE_TO_INDEX = {"A": 0, "C": 1, "G": 2, "U": 3}


@dataclass(frozen=True)
class SamplerRanking:
    method: str
    ranked: Sequence[Tuple[str, float]]
    metadata: Mapping[str, object]
    sampled_energies: Sequence[float] = ()
    progress_trace: Sequence[Tuple[int, float, float]] = ()


def _downsample_progress_trace(
    trace: Sequence[Tuple[int, float, float]],
    *,
    max_points: Optional[int],
) -> Sequence[Tuple[int, float, float]]:
    if max_points is None:
        return trace
    limit = int(max_points)
    if limit <= 0:
        return ()
    if len(trace) <= limit:
        return trace
    selector = np.unique(np.linspace(0, len(trace) - 1, limit).round().astype(int))
    return tuple(trace[int(idx)] for idx in selector)


class _TopKUnique:
    def __init__(self, k: int) -> None:
        self._k = max(0, int(k))
        self._scores: Dict[str, float] = {}
        self._heap: List[Tuple[float, str]] = []

    def add(self, seq: str, energy: float) -> bool:
        if self._k <= 0:
            return False
        if seq in self._scores:
            return False
        score = float(energy)
        if len(self._scores) < self._k:
            self._scores[seq] = score
            heapq.heappush(self._heap, (-score, seq))
            return True
        worst_energy = -self._heap[0][0]
        if score >= float(worst_energy):
            return False
        _, worst_seq = heapq.heappop(self._heap)
        self._scores.pop(worst_seq, None)
        self._scores[seq] = score
        heapq.heappush(self._heap, (-score, seq))
        return True

    def ranked(self, *, top_k: int) -> List[Tuple[str, float]]:
        ordered = sorted(self._scores.items(), key=lambda item: (item[1], item[0]))
        return ordered[: int(top_k)]


def infer_datasets(model_data_dir: Path, datasets: Optional[str]) -> List[str]:
    if datasets:
        parsed = [token.strip() for token in datasets.split(",") if token.strip()]
        if not parsed:
            raise ValueError("No datasets were parsed from --datasets.")
        return sorted(parsed)

    sqbm_dir = model_data_dir / "sqbm_solutions"
    discovered = []
    pattern = re.compile(r"^([A-Za-z0-9]+)_qubo_solutions_.*\.csv$")
    for csv_path in sorted(sqbm_dir.glob("*_qubo_solutions_*.csv")):
        match = pattern.match(csv_path.name)
        if match:
            discovered.append(match.group(1))
    if not discovered:
        raise FileNotFoundError(f"No SQBM CSV files found under {sqbm_dir}")
    return sorted(set(discovered))


def _load_sqbm_sequences(model_data_dir: Path, dataset: str) -> Tuple[Path, List[str]]:
    sqbm_dir = model_data_dir / "sqbm_solutions"
    matches = sorted(sqbm_dir.glob(f"{dataset}_qubo_solutions_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No SQBM CSV found for dataset {dataset} in {sqbm_dir}")
    csv_path = matches[-1]
    frame = pd.read_csv(csv_path, index_col=0)
    if "sequence" not in frame.index:
        raise KeyError(f"'sequence' row missing in {csv_path}")
    raw = frame.loc["sequence"].dropna().astype(str).tolist()
    sequences = [
        seq.strip().upper().replace("T", "U") for seq in raw if isinstance(seq, str) and seq.strip()
    ]
    return csv_path, sequences


def _find_checkpoint(model_data_dir: Path, dataset: str) -> Path:
    base = model_data_dir / dataset
    candidates = [
        base / "multi_beta" / "checkpoint_epoch_19999.pth",
        base / "single_beta" / "single_beta_checkpoint_epoch_19999.pth",
    ]
    for path in candidates:
        if path.exists():
            return path
    matches = sorted(base.glob("**/*checkpoint*.pth"))
    if matches:
        return matches[-1]
    raise FileNotFoundError(f"No checkpoint found under {base}")


def _extract_wc_from_path(path_text: str) -> Optional[float]:
    match = re.search(r"/wc([0-9]+(?:\.[0-9]+)?)(?:/|$)", path_text)
    if not match:
        return None
    return float(match.group(1))


def _extract_ns_from_path(path_text: str) -> Optional[int]:
    match = re.search(r"_ns([0-9]+)(?:/|_)", path_text)
    if not match:
        return None
    return int(match.group(1))


def _extract_dataset_from_text(text: str) -> Optional[str]:
    by_slash = re.search(r"/(RAPT[0-9A-Za-z]+)/", text)
    if by_slash:
        return by_slash.group(1)
    by_underscore = re.search(r"_(RAPT[0-9A-Za-z]+)_", text)
    if by_underscore:
        return by_underscore.group(1)
    return None


def _load_sqbm_conditions(model_data_dir: Path) -> Dict[str, Dict[str, object]]:
    conditions: Dict[str, Dict[str, object]] = {}

    manifest_dir = model_data_dir / "postprocess_manifests"
    for manifest_path in sorted(manifest_dir.glob("*_manifest.json")):
        dataset = manifest_path.stem.replace("_manifest", "")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        sqbm_path = str(payload.get("sqbm_solutions", ""))
        entry = conditions.setdefault(dataset, {})
        wc = _extract_wc_from_path(sqbm_path)
        ns = _extract_ns_from_path(sqbm_path)
        if wc is not None:
            entry["weight_constraint"] = wc
        if ns is not None:
            entry["num_solves"] = ns
        entry.setdefault("source", f"manifest:{manifest_path.name}")

    provenance_path = model_data_dir / "PROVENANCE.md"
    if provenance_path.exists():
        current: Optional[str] = None
        for raw_line in provenance_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            heading = re.match(r"^(RAPT[A-Za-z0-9]+)$", line)
            if heading:
                current = heading.group(1)
                continue
            if not current:
                continue
            if "source:" not in line:
                continue
            entry = conditions.setdefault(current, {})
            wc = _extract_wc_from_path(line)
            ns = _extract_ns_from_path(line)
            if wc is not None and "weight_constraint" not in entry:
                entry["weight_constraint"] = wc
            if ns is not None and "num_solves" not in entry:
                entry["num_solves"] = ns
            entry.setdefault("source", "provenance")

    logs_dir = model_data_dir / "logs"
    for log_path in sorted(logs_dir.glob("*.log")):
        for raw_line in log_path.read_text(encoding="utf-8").splitlines():
            if "Command:" not in raw_line or "--solver-mode sqbm" not in raw_line:
                continue
            dataset = _extract_dataset_from_text(raw_line)
            if not dataset:
                continue
            entry = conditions.setdefault(dataset, {})
            wc_match = re.search(r"--weight-constraint\s+([0-9]+(?:\.[0-9]+)?)", raw_line)
            if wc_match:
                entry["weight_constraint"] = float(wc_match.group(1))
            ns_match = re.search(r"--num-solves\s+([0-9]+)", raw_line)
            if ns_match:
                entry["num_solves"] = int(ns_match.group(1))
            timeout_match = re.search(r"--timeout-ms\s+([0-9]+)", raw_line)
            if timeout_match:
                entry["timeout_ms"] = int(timeout_match.group(1))
            entry["source"] = f"log:{log_path.name}"

    # Historical SQBM jobs use CLI default timeout when omitted.
    for _, entry in conditions.items():
        if "num_solves" in entry and "timeout_ms" not in entry:
            entry["timeout_ms"] = 10_000
            entry["timeout_ms_inferred"] = True

    return conditions


def _sequence_to_indices(sequence: str, length: int) -> Optional[np.ndarray]:
    cleaned = sequence.strip().upper().replace("T", "U")
    if len(cleaned) != length:
        return None
    indices = np.empty((length,), dtype=np.int64)
    for pos, base in enumerate(cleaned):
        idx = BASE_TO_INDEX.get(base)
        if idx is None:
            return None
        indices[pos] = idx
    return indices


def _score_indices(params: RbmParameters, indices: np.ndarray) -> float:
    length = params.sequence_length
    if indices.shape[0] != length:
        raise ValueError("Sequence indices length mismatch.")

    visible_term = -params.visible_bias[np.arange(length), indices].sum()
    hidden_linear = params.hidden_bias.copy()
    for i in range(length):
        hidden_linear += params.weights[i, indices[i], :]
    objective = visible_term - np.maximum(hidden_linear, 0.0).sum()
    return float(objective)


def score_sequence(params: RbmParameters, sequence: str) -> float:
    indices = _sequence_to_indices(sequence, params.sequence_length)
    if indices is None:
        return float("inf")
    return _score_indices(params, indices)


def rank_sequences_by_energy(
    *,
    params: RbmParameters,
    sequences: Iterable[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    best: MutableMapping[str, float] = {}
    for sequence in sequences:
        normalized = sequence.strip().upper().replace("T", "U")
        energy = score_sequence(params, normalized)
        if not np.isfinite(energy):
            continue
        previous = best.get(normalized)
        if previous is None or energy < previous:
            best[normalized] = energy
    ordered = sorted(best.items(), key=lambda item: (item[1], item[0]))
    return ordered[:top_k]


def _penalty_weight(params: RbmParameters, weight_constraint: float) -> float:
    return float(weight_constraint) * max(
        float(np.abs(params.weights).max()),
        float(np.abs(params.visible_bias).max()),
        float(np.abs(params.hidden_bias).max()),
        1.0,
    )


def _v_name(i: int, k: int) -> str:
    return f"v_{i}_{k}"


def _h_name(j: int) -> str:
    return f"h_{j}"


def _build_neal_bqm(params: RbmParameters, weight_constraint: float) -> dimod.BinaryQuadraticModel:
    D, Q, H = params.weights.shape
    lam = _penalty_weight(params, weight_constraint)

    linear: Dict[str, float] = {}
    quadratic: Dict[Tuple[str, str], float] = {}

    for i in range(D):
        for k in range(Q):
            linear[_v_name(i, k)] = float(-params.visible_bias[i, k] - lam)

    for j in range(H):
        linear[_h_name(j)] = float(-params.hidden_bias[j])

    for i in range(D):
        for left in range(Q):
            for right in range(left + 1, Q):
                quadratic[(_v_name(i, left), _v_name(i, right))] = 2.0 * lam

    for i in range(D):
        for k in range(Q):
            v_name = _v_name(i, k)
            for j in range(H):
                quadratic[(v_name, _h_name(j))] = float(-params.weights[i, k, j])

    return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def _decode_neal_visible_sequence(
    sample: Mapping[str, int], sequence_length: int, alphabet_size: int
) -> Optional[str]:
    matrix = np.zeros((sequence_length, alphabet_size), dtype=np.int8)
    for i in range(sequence_length):
        for k in range(alphabet_size):
            matrix[i, k] = int(sample[_v_name(i, k)])
    if not np.all(matrix.sum(axis=1) == 1):
        return None
    indices = matrix.argmax(axis=1)
    return "".join(BASES[indices].tolist())


def run_neal_sampling(
    *,
    params: RbmParameters,
    weight_constraint: float,
    top_k: int,
    num_reads: int,
    num_sweeps: int,
    seed: int,
    max_time_sec: Optional[float] = None,
    batch_reads: int = 1000,
    record_energies: bool = True,
    trace_max_points: Optional[int] = None,
) -> SamplerRanking:
    import neal

    bqm = _build_neal_bqm(params, weight_constraint)
    sampler = neal.SimulatedAnnealingSampler()

    start = time.perf_counter()
    requested_reads = int(max(0, num_reads))
    reads_completed = 0
    batches_completed = 0
    top_keeper = _TopKUnique(int(top_k))
    sampled_energies: List[float] = [] if record_energies else []
    trace: List[Tuple[int, float, float]] = []
    best_so_far = float("inf")
    eval_idx = 0
    valid = 0
    total_raw_samples = 0
    batch_size = max(1, int(batch_reads))
    trace_period_sec: Optional[float]
    trace_stride: Optional[int]
    next_trace_time = 0.0
    next_trace_eval = 1
    if trace_max_points is None or int(trace_max_points) <= 0:
        trace_period_sec = None
        trace_stride = None
    elif max_time_sec is not None and float(max_time_sec) > 0.0:
        trace_period_sec = float(max_time_sec) / float(int(trace_max_points))
        trace_stride = None
    else:
        trace_period_sec = None
        trace_stride = max(1, int(math.ceil(float(requested_reads) / float(int(trace_max_points)))))

    while reads_completed < requested_reads:
        if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
            break
        remaining = requested_reads - reads_completed
        reads_now = min(batch_size, remaining)
        response = sampler.sample(
            bqm,
            num_reads=reads_now,
            num_sweeps=num_sweeps,
            seed=int(seed) + batches_completed,
        )
        total_raw_samples += int(len(response))
        batches_completed += 1
        reads_completed += reads_now

        for sample in response.samples():
            if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
                break
            decoded = _decode_neal_visible_sequence(
                sample=sample,
                sequence_length=params.sequence_length,
                alphabet_size=params.alphabet_size,
            )
            if decoded is None:
                continue
            valid += 1
            energy = score_sequence(params, decoded)
            eval_idx += 1
            if record_energies:
                sampled_energies.append(energy)
            if energy < best_so_far:
                best_so_far = float(energy)
            normalized = decoded.strip().upper().replace("T", "U")
            top_keeper.add(normalized, float(energy))
            elapsed = float(time.perf_counter() - start)
            if trace_period_sec is not None:
                if elapsed >= next_trace_time:
                    trace.append((int(eval_idx), float(best_so_far), float(elapsed)))
                    next_trace_time += float(trace_period_sec)
            elif trace_stride is not None:
                if eval_idx >= next_trace_eval:
                    trace.append((int(eval_idx), float(best_so_far), float(elapsed)))
                    next_trace_eval += int(trace_stride)

    if eval_idx > 0:
        if not trace or trace[-1][0] != int(eval_idx):
            trace.append((int(eval_idx), float(best_so_far), float(time.perf_counter() - start)))
    trace = list(_downsample_progress_trace(trace, max_points=trace_max_points))

    ranked = top_keeper.ranked(top_k=int(top_k))
    metadata = {
        "num_reads": int(requested_reads),
        "num_reads_completed": int(reads_completed),
        "batches_completed": int(batches_completed),
        "num_sweeps": int(num_sweeps),
        "total_samples": int(total_raw_samples),
        "valid_onehot_samples": int(valid),
        "unique_sequences": int(len(ranked)),
        "unique_sequences_kept": int(len(ranked)),
        "time_limit_sec": None if max_time_sec is None else float(max_time_sec),
        "elapsed_sec": float(time.perf_counter() - start),
        "trace_max_points": None if trace_max_points is None else int(trace_max_points),
        "trace_points": int(len(trace)),
    }
    return SamplerRanking(
        method="neal",
        ranked=ranked,
        metadata=metadata,
        sampled_energies=tuple(sampled_energies) if record_energies else (),
        progress_trace=tuple(trace),
    )


def _ensure_numpy_float_alias() -> None:
    if not hasattr(np, "float"):
        setattr(np, "float", float)


def _indices_to_sequence(indices: np.ndarray) -> str:
    return "".join(BASES[indices].tolist())


def run_ptemcee_sampling(
    *,
    params: RbmParameters,
    top_k: int,
    ntemps: int,
    nwalkers: Optional[int],
    burn_in: int,
    iterations: int,
    thin: int,
    tmax: float,
    seed: int,
    max_time_sec: Optional[float] = None,
    record_energies: bool = True,
    trace_max_points: Optional[int] = None,
) -> SamplerRanking:
    _ensure_numpy_float_alias()
    import ptemcee

    D = params.sequence_length
    Q = params.alphabet_size
    if nwalkers is None:
        resolved_walkers = (2 * D) + 2
    else:
        resolved_walkers = int(nwalkers)
    if resolved_walkers <= 2 * D:
        resolved_walkers = (2 * D) + 2
    if resolved_walkers % 2 != 0:
        resolved_walkers += 1

    rng = np.random.RandomState(seed)

    def _to_indices(vec: np.ndarray) -> np.ndarray:
        return np.clip(np.floor(vec), 0, Q - 1).astype(np.int64)

    def _log_likelihood(vec: np.ndarray) -> float:
        indices = _to_indices(vec)
        return -_score_indices(params, indices)

    def _log_prior(vec: np.ndarray) -> float:
        if np.all((vec >= 0.0) & (vec < float(Q))):
            return 0.0
        return -np.inf

    sampler = ptemcee.Sampler(
        nwalkers=resolved_walkers,
        dim=D,
        logl=_log_likelihood,
        logp=_log_prior,
        ntemps=ntemps,
        Tmax=float(tmax),
        random=rng,
    )

    state = rng.uniform(
        low=0.0,
        high=float(Q),
        size=(ntemps, resolved_walkers, D),
    )
    start = time.perf_counter()
    burn_in_executed = 0
    for burn_step, (state, _, _) in enumerate(
        sampler.sample(state, iterations=int(max(0, burn_in)), storechain=False),
        start=1,
    ):
        burn_in_executed = burn_step
        if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
            break

    top_keeper = _TopKUnique(int(top_k))
    sampled_energies: List[float] = [] if record_energies else []
    trace: List[Tuple[int, float, float]] = []
    best_so_far = float("inf")
    collected_samples = 0
    iterations_executed = 0
    trace_period_sec: Optional[float]
    trace_stride: Optional[int]
    next_trace_time = 0.0
    next_trace_eval = 1
    if trace_max_points is None or int(trace_max_points) <= 0:
        trace_period_sec = None
        trace_stride = None
    elif max_time_sec is not None and float(max_time_sec) > 0.0:
        trace_period_sec = float(max_time_sec) / float(int(trace_max_points))
        trace_stride = None
    else:
        trace_period_sec = None
        expected = max(1, int(iterations)) * max(1, int(resolved_walkers))
        trace_stride = max(1, int(math.ceil(float(expected) / float(int(trace_max_points)))))
    for step, (state, _, _) in enumerate(
        sampler.sample(state, iterations=iterations, storechain=False),
        start=1,
    ):
        iterations_executed = step
        if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
            break
        if thin > 1 and step % thin != 0:
            continue
        cold = state[0]
        indices = np.clip(np.floor(cold), 0, Q - 1).astype(np.int64)
        for row in indices:
            if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
                break
            seq = _indices_to_sequence(row)
            energy = _score_indices(params, row)
            collected_samples += 1
            if record_energies:
                sampled_energies.append(energy)
            if energy < best_so_far:
                best_so_far = float(energy)
            top_keeper.add(seq, float(energy))
            elapsed = float(time.perf_counter() - start)
            if trace_period_sec is not None:
                if elapsed >= next_trace_time:
                    trace.append((int(collected_samples), float(best_so_far), float(elapsed)))
                    next_trace_time += float(trace_period_sec)
            elif trace_stride is not None:
                if collected_samples >= next_trace_eval:
                    trace.append((int(collected_samples), float(best_so_far), float(elapsed)))
                    next_trace_eval += int(trace_stride)
        if max_time_sec is not None and (time.perf_counter() - start) >= float(max_time_sec):
            break

    if collected_samples > 0:
        if not trace or trace[-1][0] != int(collected_samples):
            trace.append(
                (
                    int(collected_samples),
                    float(best_so_far),
                    float(time.perf_counter() - start),
                )
            )
    trace = list(_downsample_progress_trace(trace, max_points=trace_max_points))
    ranked = top_keeper.ranked(top_k=int(top_k))
    metadata = {
        "ntemps": int(ntemps),
        "nwalkers": int(resolved_walkers),
        "burn_in": int(burn_in),
        "burn_in_executed": int(burn_in_executed),
        "iterations": int(iterations),
        "iterations_executed": int(iterations_executed),
        "thin": int(thin),
        "tmax": float(tmax),
        "collected_samples": int(collected_samples),
        "unique_sequences": int(len(ranked)),
        "unique_sequences_kept": int(len(ranked)),
        "time_limit_sec": None if max_time_sec is None else float(max_time_sec),
        "elapsed_sec": float(time.perf_counter() - start),
        "trace_max_points": None if trace_max_points is None else int(trace_max_points),
        "trace_points": int(len(trace)),
    }
    return SamplerRanking(
        method="ptemcee",
        ranked=ranked,
        metadata=metadata,
        sampled_energies=tuple(sampled_energies) if record_energies else (),
        progress_trace=tuple(trace),
    )


def build_rank_dataframe(
    rankings: Mapping[str, Sequence[Tuple[str, float]]],
    top_k: int,
) -> pd.DataFrame:
    frame = pd.DataFrame({"rank": np.arange(1, top_k + 1, dtype=int)})
    for method, ranked in rankings.items():
        values = [energy for _, energy in ranked[:top_k]]
        if len(values) < top_k:
            values += [np.nan] * (top_k - len(values))
        frame[method] = values
    return frame


def _write_top_sequences(path: Path, ranked: Sequence[Tuple[str, float]]) -> None:
    rows = [
        {"rank": idx + 1, "sequence": seq, "energy": energy}
        for idx, (seq, energy) in enumerate(ranked)
    ]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def _plot_rank_curve(frame: pd.DataFrame, *, dataset: str, top_n: int, output_path: Path) -> None:
    methods = [col for col in frame.columns if col != "rank"]
    plot_n = min(top_n, len(frame))
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in methods:
        subset = frame.loc[: plot_n - 1, ["rank", method]].dropna()
        if subset.empty:
            continue
        ax.plot(subset["rank"], subset[method], label=method, linewidth=1.5)
    ax.set_title(f"{dataset}: Energy by Rank")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Energy (lower is better)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_min_energy(minima: Mapping[str, float], *, dataset: str, output_path: Path) -> None:
    labels = list(minima.keys())
    values = [float(minima[key]) for key in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=["#1f77b4", "#ff7f0e", "#2ca02c"][: len(labels)])
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title(f"{dataset}: Minimum Energy")
    ax.set_ylabel("Energy")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_global_minima(summary: pd.DataFrame, output_path: Path) -> None:
    if summary.empty:
        return
    methods = ["sqbm", "neal", "ptemcee"]
    x = np.arange(len(summary))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, method in enumerate(methods):
        values = summary[f"min_{method}"].astype(float).to_numpy()
        ax.bar(x + (idx - 1) * width, values, width=width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["dataset"].tolist())
    ax.set_ylabel("Minimum Energy")
    ax.set_title("Minimum Energy Comparison Across Datasets")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare SQBM results with neal and ptemcee samplers.",
    )
    parser.add_argument(
        "--model-data-dir",
        type=Path,
        default=Path("../model-data"),
        help="Path to the model-data directory.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Comma-separated datasets (e.g. RAPT3,RAPT4). Default: infer from SQBM files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for metrics and plots.",
    )
    parser.add_argument("--top-k", type=int, default=1000, help="Top-K energies to compare.")
    parser.add_argument(
        "--plot-top-n",
        type=int,
        default=200,
        help="Number of top ranks to draw in rank curve plots.",
    )
    parser.add_argument(
        "--weight-constraint-default",
        type=float,
        default=1.0,
        help="Fallback one-hot penalty scale when provenance is missing.",
    )
    parser.add_argument("--neal-num-reads", type=int, default=10000, help="neal num_reads.")
    parser.add_argument("--neal-num-sweeps", type=int, default=500, help="neal num_sweeps.")
    parser.add_argument("--ptemcee-ntemps", type=int, default=6, help="ptemcee temperatures.")
    parser.add_argument(
        "--ptemcee-nwalkers",
        type=int,
        default=None,
        help="ptemcee walkers (auto when omitted).",
    )
    parser.add_argument("--ptemcee-burn-in", type=int, default=80, help="ptemcee burn-in.")
    parser.add_argument(
        "--ptemcee-iterations",
        type=int,
        default=320,
        help="ptemcee production iterations.",
    )
    parser.add_argument("--ptemcee-thin", type=int, default=2, help="ptemcee thinning interval.")
    parser.add_argument("--ptemcee-tmax", type=float, default=10.0, help="ptemcee Tmax.")
    parser.add_argument("--seed", type=int, default=1234, help="Base random seed.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    model_data_dir = args.model_data_dir.expanduser().resolve()
    datasets = infer_datasets(model_data_dir, args.datasets)
    sqbm_conditions = _load_sqbm_conditions(model_data_dir)

    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = (_PROJECT_ROOT / "artifacts" / "sampling_compare_sqbm" / timestamp).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []

    for dataset in datasets:
        print(f"[INFO] Processing {dataset}")
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)

        sqbm_csv_path, sqbm_sequences = _load_sqbm_sequences(model_data_dir, dataset)
        checkpoint_path = _find_checkpoint(model_data_dir, dataset)
        params = load_rbm_parameters(checkpoint_path)

        top_k = int(args.top_k)
        sqbm_ranked = rank_sequences_by_energy(
            params=params,
            sequences=sqbm_sequences,
            top_k=top_k,
        )

        condition = sqbm_conditions.get(dataset, {})
        weight_constraint = float(
            condition.get("weight_constraint", float(args.weight_constraint_default))
        )
        dataset_seed = int(args.seed) + sum(ord(ch) for ch in dataset)

        neal_result = run_neal_sampling(
            params=params,
            weight_constraint=weight_constraint,
            top_k=top_k,
            num_reads=int(args.neal_num_reads),
            num_sweeps=int(args.neal_num_sweeps),
            seed=dataset_seed + 1,
        )
        ptemcee_result = run_ptemcee_sampling(
            params=params,
            top_k=top_k,
            ntemps=int(args.ptemcee_ntemps),
            nwalkers=args.ptemcee_nwalkers,
            burn_in=int(args.ptemcee_burn_in),
            iterations=int(args.ptemcee_iterations),
            thin=max(1, int(args.ptemcee_thin)),
            tmax=float(args.ptemcee_tmax),
            seed=dataset_seed + 2,
        )

        rankings: Dict[str, Sequence[Tuple[str, float]]] = {
            "sqbm": sqbm_ranked,
            "neal": neal_result.ranked,
            "ptemcee": ptemcee_result.ranked,
        }
        rank_frame = build_rank_dataframe(rankings=rankings, top_k=top_k)
        rank_frame.to_csv(dataset_dir / "energies_by_rank.csv", index=False, encoding="utf-8")

        _write_top_sequences(dataset_dir / "top_sequences_sqbm.csv", sqbm_ranked)
        _write_top_sequences(dataset_dir / "top_sequences_neal.csv", neal_result.ranked)
        _write_top_sequences(dataset_dir / "top_sequences_ptemcee.csv", ptemcee_result.ranked)

        minima = {
            "sqbm": float(rank_frame["sqbm"].dropna().min()),
            "neal": float(rank_frame["neal"].dropna().min()),
            "ptemcee": float(rank_frame["ptemcee"].dropna().min()),
        }
        _plot_rank_curve(
            rank_frame,
            dataset=dataset,
            top_n=int(args.plot_top_n),
            output_path=dataset_dir / "energy_rank_curve.png",
        )
        _plot_min_energy(
            minima,
            dataset=dataset,
            output_path=dataset_dir / "min_energy_bar.png",
        )

        dataset_summary = {
            "dataset": dataset,
            "sqbm_csv": str(sqbm_csv_path),
            "checkpoint": str(checkpoint_path),
            "sqbm_run_condition": {
                "weight_constraint": weight_constraint,
                "num_solves": condition.get("num_solves"),
                "timeout_ms": condition.get("timeout_ms"),
                "timeout_ms_inferred": bool(condition.get("timeout_ms_inferred", False)),
                "source": condition.get("source"),
            },
            "top_k": top_k,
            "minima": minima,
            "counts": {
                "sqbm_unique_sequences": len(sqbm_ranked),
                "neal_unique_sequences": len(neal_result.ranked),
                "ptemcee_unique_sequences": len(ptemcee_result.ranked),
            },
            "samplers": {
                "neal": dict(neal_result.metadata),
                "ptemcee": dict(ptemcee_result.metadata),
            },
        }
        (dataset_dir / "summary.json").write_text(
            json.dumps(dataset_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        summary_rows.append(
            {
                "dataset": dataset,
                "weight_constraint": weight_constraint,
                "sqbm_num_solves": condition.get("num_solves"),
                "sqbm_timeout_ms": condition.get("timeout_ms"),
                "sqbm_timeout_inferred": bool(condition.get("timeout_ms_inferred", False)),
                "min_sqbm": minima["sqbm"],
                "min_neal": minima["neal"],
                "min_ptemcee": minima["ptemcee"],
                "sqbm_unique": len(sqbm_ranked),
                "neal_unique": len(neal_result.ranked),
                "ptemcee_unique": len(ptemcee_result.ranked),
            }
        )
        print(
            f"[INFO] {dataset} minima: "
            f"sqbm={minima['sqbm']:.4f}, neal={minima['neal']:.4f}, ptemcee={minima['ptemcee']:.4f}"
        )
        print(
            "[INFO] "
            f"{dataset} SQBM conditions: wc={weight_constraint}, "
            f"num_solves={condition.get('num_solves')}, timeout_ms={condition.get('timeout_ms')}"
            f"{' (inferred)' if condition.get('timeout_ms_inferred') else ''}"
        )

    summary = pd.DataFrame(summary_rows).sort_values("dataset").reset_index(drop=True)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    _plot_global_minima(summary, output_dir / "global_min_energy_comparison.png")

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_data_dir": str(model_data_dir),
        "datasets": datasets,
        "top_k": int(args.top_k),
        "plot_top_n": int(args.plot_top_n),
        "neal": {
            "num_reads": int(args.neal_num_reads),
            "num_sweeps": int(args.neal_num_sweeps),
        },
        "ptemcee": {
            "ntemps": int(args.ptemcee_ntemps),
            "nwalkers": args.ptemcee_nwalkers,
            "burn_in": int(args.ptemcee_burn_in),
            "iterations": int(args.ptemcee_iterations),
            "thin": int(args.ptemcee_thin),
            "tmax": float(args.ptemcee_tmax),
        },
        "seed": int(args.seed),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[INFO] Comparison outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
