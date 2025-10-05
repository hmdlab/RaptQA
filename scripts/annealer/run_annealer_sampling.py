#!/usr/bin/env python3
"""Run QUBO sampling across annealer backends using environment-sourced tokens."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Iterable, Sequence

from selex_rbm.qubo import QuboRunConfig, load_qubo_config, run_from_config


def _parse_solver_modes(raw: str | None) -> Sequence[str]:
    if not raw:
        return ("sqbm",)
    return tuple(mode.strip() for mode in raw.split(",") if mode.strip())


def _apply_override(
    cfg: QuboRunConfig,
    *,
    top_k: int | None,
    num_solves: int | None,
    timeout_ms: int | None,
) -> None:
    if top_k is not None:
        cfg.top_k = top_k
    if num_solves is not None:
        cfg.num_solves = num_solves
    if timeout_ms is not None:
        cfg.timeout_ms = timeout_ms


def _run_for_modes(
    cfg: QuboRunConfig,
    modes: Iterable[str],
    output_root: Path,
    *,
    top_k: int | None,
    num_solves: int | None,
    timeout_ms: int | None,
) -> None:
    for mode in modes:
        mode = mode.lower()
        resolved = copy.deepcopy(cfg)
        resolved.solver.mode = mode
        _apply_override(resolved, top_k=top_k, num_solves=num_solves, timeout_ms=timeout_ms)
        resolved.output_dir = output_root / f"annealer_{mode}"
        resolved.output_dir.mkdir(parents=True, exist_ok=True)

        out_dir = run_from_config(resolved)
        print(f"[annealer] {mode} run completed: {out_dir}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True, help="Base QUBO TOML configuration.")
    parser.add_argument(
        "--solver-modes",
        type=str,
        default="sqbm,fujitsu-da4",
        help="Comma-separated solver modes to execute (default: sqbm,fujitsu-da4).",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="artifacts/struct_feature_experiments/rapt3_full",
        help="Directory to store solver outputs.",
    )
    parser.add_argument("--top-k", type=int, help="Override top_k in the configuration.")
    parser.add_argument("--num-solves", type=int, help="Override num_solves in the configuration.")
    parser.add_argument("--timeout-ms", type=int, help="Override timeout_ms in the configuration.")

    args = parser.parse_args(argv)

    cfg = load_qubo_config(args.config)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    modes = _parse_solver_modes(args.solver_modes)
    _run_for_modes(
        cfg,
        modes,
        output_root,
        top_k=args.top_k,
        num_solves=args.num_solves,
        timeout_ms=args.timeout_ms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
