"""Compare SQBM solution energies against annealer backends under matched settings."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from selex_rbm.qubo.builder import build_qubo_problem, load_rbm_parameters
from selex_rbm.qubo.config import SolverConfig
from selex_rbm.qubo.solvers import get_solver

_DA_LOCAL_MAX_NUM_RUN = 1024


@dataclass(frozen=True)
class DatasetInputs:
    dataset: str
    sqbm_csv: Path
    checkpoint: Path
    weight_constraint: float
    sqbm_ranked: Sequence[Tuple[str, float]]
    sqbm_sample_count: int
    num_solves: int
    top_k: int


@dataclass(frozen=True)
class SolverRunResult:
    method: str
    ranked: Sequence[Tuple[str, float]]
    metadata: Mapping[str, object]
    error: Optional[str] = None


def infer_datasets(model_data_dir: Path, datasets: Optional[str]) -> List[str]:
    if datasets:
        parsed = [token.strip() for token in datasets.split(",") if token.strip()]
        if not parsed:
            raise ValueError("No datasets were parsed from --datasets.")
        return sorted(parsed)

    sqbm_dir = model_data_dir / "sqbm_solutions"
    discovered: List[str] = []
    pattern = re.compile(r"^([A-Za-z0-9]+)_qubo_solutions_.*\.csv$")
    for csv_path in sorted(sqbm_dir.glob("*_qubo_solutions_*.csv")):
        match = pattern.match(csv_path.name)
        if match:
            discovered.append(match.group(1))
    if not discovered:
        raise FileNotFoundError(f"No SQBM CSV files found under {sqbm_dir}")
    return sorted(set(discovered))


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


def _load_weight_constraints(model_data_dir: Path) -> Dict[str, float]:
    path = model_data_dir / "PROVENANCE.md"
    if not path.exists():
        return {}

    constraints: Dict[str, float] = {}
    current: Optional[str] = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        heading = re.match(r"^(RAPT[A-Za-z0-9]+)$", line)
        if heading:
            current = heading.group(1)
            continue
        if not current or current in constraints:
            continue
        match = re.search(r"/wc([0-9]+(?:\.[0-9]+)?)/", line)
        if match:
            constraints[current] = float(match.group(1))
    return constraints


def _load_num_solves(model_data_dir: Path) -> Dict[str, int]:
    path = model_data_dir / "PROVENANCE.md"
    if not path.exists():
        return {}

    values: Dict[str, int] = {}
    current: Optional[str] = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        heading = re.match(r"^(RAPT[A-Za-z0-9]+)$", line)
        if heading:
            current = heading.group(1)
            continue
        if not current or current in values:
            continue
        match = re.search(r"_ns([0-9]+)", line)
        if match:
            values[current] = int(match.group(1))
    return values


def _load_sqbm_ranking(
    model_data_dir: Path, dataset: str
) -> Tuple[Path, List[Tuple[str, float]], int]:
    sqbm_dir = model_data_dir / "sqbm_solutions"
    matches = sorted(sqbm_dir.glob(f"{dataset}_qubo_solutions_*.csv"))
    if not matches:
        raise FileNotFoundError(f"No SQBM CSV found for dataset {dataset} in {sqbm_dir}")
    csv_path = matches[-1]
    frame = pd.read_csv(csv_path, index_col=0)
    if "sequence" not in frame.index or "objective" not in frame.index:
        raise KeyError(f"Both 'sequence' and 'objective' rows are required in {csv_path}")

    sequence_row = frame.loc["sequence"]
    objective_row = pd.to_numeric(frame.loc["objective"], errors="coerce")
    sample_count = int(objective_row.notna().sum())

    best: MutableMapping[str, float] = {}
    for col in frame.columns:
        seq_raw = sequence_row.get(col)
        score_raw = objective_row.get(col)
        if not isinstance(seq_raw, str):
            continue
        seq = seq_raw.strip().upper().replace("T", "U")
        if not seq or not np.isfinite(score_raw):
            continue
        score = float(score_raw)
        prev = best.get(seq)
        if prev is None or score < prev:
            best[seq] = score

    ranked = sorted(best.items(), key=lambda item: (item[1], item[0]))
    return csv_path, ranked, sample_count


def _run_solver(
    *,
    checkpoint_path: Path,
    mode: str,
    weight_constraint: float,
    top_k: int,
    num_solves: int,
    timeout_ms: int,
    seed: int,
) -> SolverRunResult:
    normalized = mode.strip().lower()
    fixstars_solver: Optional[str] = None
    if normalized in {"fixstars-qubo", "fixstars_ae_qubo"}:
        normalized = "fixstars"
        fixstars_solver = "QUBO"
    elif normalized in {"fixstars-pubo", "fixstars_ae_pubo"}:
        normalized = "fixstars"
        fixstars_solver = "PUBO"
    elif normalized in {"fixstars-constraint", "fixstars_ae_constraint"}:
        normalized = "fixstars"
        fixstars_solver = "CONSTRAINT"

    batches = _num_solves_batches(normalized, int(num_solves))

    try:
        token: Optional[str] = None
        if normalized == "sqbm":
            token = os.getenv("AMPLIFY_TOKEN_SQBM") or os.getenv("AMPLIFY_TOKEN")
        elif normalized == "fixstars":
            token = (
                os.getenv("AMPLIFY_TOKEN_FIXSTARS")
                or os.getenv("AMPLIFY_TOKEN_SQBM")
                or os.getenv("AMPLIFY_TOKEN")
            )
        elif normalized == "fujitsu-da4":
            token = (
                os.getenv("AMPLIFY_TOKEN_FUJITSU_DA")
                or os.getenv("AMPLIFY_TOKEN_DA")
                or os.getenv("AMPLIFY_TOKEN")
            )

        params = load_rbm_parameters(checkpoint_path)
        problem = build_qubo_problem(
            params,
            weight_constraint=weight_constraint,
            max_hiddens=0,
        )
        solver_cfg = SolverConfig(mode=normalized, fixstars_solver=fixstars_solver)
        if normalized in {"fujitsu-da-local", "fujitsu-da4"}:
            solver_cfg.fujitsu_one_way_one_hot = True
        solver = get_solver(normalized, solver_cfg)
        best: MutableMapping[str, float] = {}
        solved_total = 0
        for batch_idx, batch_solves in enumerate(batches):
            solved = solver.solve(
                problem,
                top_k=top_k,
                num_solves=batch_solves,
                timeout_ms=timeout_ms,
                token=token,
                seed=seed + batch_idx + 1,
                simulation_samples=2_000,
            )
            solved_total += len(solved)
            for item in solved:
                seq = item.sequence.strip().upper().replace("T", "U")
                if not seq:
                    continue
                score = float(item.objective)
                prev = best.get(seq)
                if prev is None or score < prev:
                    best[seq] = score
        ranked = sorted(best.items(), key=lambda pair: (pair[1], pair[0]))[:top_k]
        metadata: Dict[str, object] = {
            "mode_used": normalized,
            "fixstars_solver": fixstars_solver,
            "token_source": "environment" if token else "none",
            "solutions_returned": solved_total,
            "unique_sequences": len(best),
        }
        if len(batches) > 1:
            metadata["batched_num_solves"] = batches
            metadata["requested_num_solves"] = int(num_solves)
            metadata["max_num_solves_per_batch"] = _DA_LOCAL_MAX_NUM_RUN
        return SolverRunResult(
            method=mode,
            ranked=ranked,
            metadata=metadata,
            error=None,
        )
    except Exception as exc:
        return SolverRunResult(
            method=mode,
            ranked=[],
            metadata={
                "mode_used": normalized,
                "fixstars_solver": fixstars_solver,
                "token_source": "environment" if token else "none",
            },
            error=f"{exc.__class__.__name__}: {exc}",
        )


def _num_solves_batches(normalized_mode: str, num_solves: int) -> List[int]:
    value = int(num_solves)
    if value <= 0:
        raise ValueError(f"num_solves must be positive, got {num_solves}")
    if normalized_mode != "fujitsu-da-local" or value <= _DA_LOCAL_MAX_NUM_RUN:
        return [value]
    batches: List[int] = []
    remaining = value
    while remaining > 0:
        chunk = min(_DA_LOCAL_MAX_NUM_RUN, remaining)
        batches.append(chunk)
        remaining -= chunk
    return batches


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
    labels = [key for key, value in minima.items() if np.isfinite(value)]
    if not labels:
        return
    values = [float(minima[key]) for key in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = plt.get_cmap("tab10")
    bars = ax.bar(labels, values, color=[cmap(i % 10) for i in range(len(labels))])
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


def _plot_global_minima(summary: pd.DataFrame, methods: Sequence[str], output_path: Path) -> None:
    if summary.empty:
        return
    methods_available = [m for m in methods if f"min_{m}" in summary.columns]
    if not methods_available:
        return

    x = np.arange(len(summary))
    width = 0.8 / max(1, len(methods_available))

    fig, ax = plt.subplots(figsize=(11, 5))
    for idx, method in enumerate(methods_available):
        values = summary[f"min_{method}"].astype(float).to_numpy()
        offset = (idx - (len(methods_available) - 1) / 2.0) * width
        ax.bar(x + offset, values, width=width, label=method)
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
        description="Compare SQBM outputs with annealer backends under matched parameters.",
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
        "--solver-modes",
        type=str,
        default="fixstars-qubo,fixstars-pubo,fujitsu-da-local",
        help="Comma-separated annealer modes to compare against SQBM baseline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for metrics and plots.",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=10_000,
        help="Solver timeout in milliseconds (default: 10000).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override number of ranked solutions to compare. Default: match SQBM count.",
    )
    parser.add_argument(
        "--num-solves",
        type=int,
        default=None,
        help="Override solver num_solves. Default: match SQBM provenance.",
    )
    parser.add_argument(
        "--weight-constraint",
        type=float,
        default=None,
        help=(
            "Override weight_constraint used to build the QUBO for all datasets. "
            "Default: use PROVENANCE-derived dataset value."
        ),
    )
    parser.add_argument(
        "--plot-top-n",
        type=int,
        default=200,
        help="Number of top ranks to draw in rank curve plots.",
    )
    parser.add_argument("--seed", type=int, default=4321, help="Base random seed.")
    return parser


def _collect_inputs(
    *,
    model_data_dir: Path,
    dataset: str,
    constraints: Mapping[str, float],
    solves: Mapping[str, int],
    top_k_override: Optional[int],
    num_solves_override: Optional[int],
    weight_constraint_override: Optional[float],
) -> DatasetInputs:
    sqbm_csv, sqbm_ranked, sqbm_sample_count = _load_sqbm_ranking(model_data_dir, dataset)
    checkpoint = _find_checkpoint(model_data_dir, dataset)

    top_k = int(top_k_override) if top_k_override is not None else int(sqbm_sample_count)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive for dataset {dataset}")

    num_solves = (
        int(num_solves_override)
        if num_solves_override is not None
        else int(solves.get(dataset, sqbm_sample_count))
    )
    if num_solves <= 0:
        raise ValueError(f"num_solves must be positive for dataset {dataset}")

    if weight_constraint_override is not None:
        weight_constraint = float(weight_constraint_override)
    else:
        weight_constraint = float(constraints.get(dataset, 1.0))
    return DatasetInputs(
        dataset=dataset,
        sqbm_csv=sqbm_csv,
        checkpoint=checkpoint,
        weight_constraint=weight_constraint,
        sqbm_ranked=sqbm_ranked[:top_k],
        sqbm_sample_count=sqbm_sample_count,
        num_solves=num_solves,
        top_k=top_k,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    model_data_dir = args.model_data_dir.expanduser().resolve()
    datasets = infer_datasets(model_data_dir, args.datasets)
    constraints = _load_weight_constraints(model_data_dir)
    solves = _load_num_solves(model_data_dir)
    modes = [m.strip() for m in str(args.solver_modes).split(",") if m.strip()]

    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = (
            _PROJECT_ROOT / "artifacts" / "sampling_compare_annealers" / timestamp
        ).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    global_methods = ["sqbm", *modes]

    for dataset in datasets:
        print(f"[INFO] Processing {dataset}")
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)

        inputs = _collect_inputs(
            model_data_dir=model_data_dir,
            dataset=dataset,
            constraints=constraints,
            solves=solves,
            top_k_override=args.top_k,
            num_solves_override=args.num_solves,
            weight_constraint_override=args.weight_constraint,
        )
        dataset_seed = int(args.seed) + sum(ord(ch) for ch in dataset)

        rankings: Dict[str, Sequence[Tuple[str, float]]] = {"sqbm": inputs.sqbm_ranked}
        mode_metadata: Dict[str, Dict[str, object]] = {}
        for idx, mode in enumerate(modes):
            result = _run_solver(
                checkpoint_path=inputs.checkpoint,
                mode=mode,
                weight_constraint=inputs.weight_constraint,
                top_k=inputs.top_k,
                num_solves=inputs.num_solves,
                timeout_ms=int(args.timeout_ms),
                seed=dataset_seed + idx + 1,
            )
            rankings[mode] = result.ranked
            mode_metadata[mode] = dict(result.metadata)
            if result.error:
                mode_metadata[mode]["error"] = result.error
                print(f"[WARN] {dataset}/{mode} failed: {result.error}")
            else:
                print(
                    f"[INFO] {dataset}/{mode} completed: " f"{len(result.ranked)} unique sequences"
                )

        rank_frame = build_rank_dataframe(rankings=rankings, top_k=inputs.top_k)
        rank_frame.to_csv(dataset_dir / "energies_by_rank.csv", index=False, encoding="utf-8")
        for method, ranked in rankings.items():
            _write_top_sequences(dataset_dir / f"top_sequences_{method}.csv", ranked)

        minima: Dict[str, float] = {}
        for method in [col for col in rank_frame.columns if col != "rank"]:
            series = rank_frame[method].dropna()
            minima[method] = float(series.min()) if not series.empty else float("nan")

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

        summary_payload = {
            "dataset": dataset,
            "sqbm_csv": str(inputs.sqbm_csv),
            "checkpoint": str(inputs.checkpoint),
            "weight_constraint": inputs.weight_constraint,
            "top_k": inputs.top_k,
            "num_solves": inputs.num_solves,
            "timeout_ms": int(args.timeout_ms),
            "minima": minima,
            "mode_metadata": mode_metadata,
        }
        (dataset_dir / "summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        row: Dict[str, object] = {
            "dataset": dataset,
            "weight_constraint": inputs.weight_constraint,
            "top_k": inputs.top_k,
            "num_solves": inputs.num_solves,
        }
        for method in global_methods:
            row[f"min_{method}"] = minima.get(method, float("nan"))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("dataset").reset_index(drop=True)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    _plot_global_minima(
        summary,
        methods=global_methods,
        output_path=output_dir / "global_min_energy_comparison.png",
    )

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_data_dir": str(model_data_dir),
        "datasets": datasets,
        "solver_modes": modes,
        "timeout_ms": int(args.timeout_ms),
        "top_k_override": args.top_k,
        "num_solves_override": args.num_solves,
        "plot_top_n": int(args.plot_top_n),
        "seed": int(args.seed),
        "weight_constraint_override": (
            None if args.weight_constraint is None else float(args.weight_constraint)
        ),
        "weight_constraints_from_provenance": constraints,
        "num_solves_from_provenance": solves,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"[INFO] Comparison outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
