#!/usr/bin/env python3
"""Run QUBO sampling across annealer backends using environment-sourced tokens."""

from __future__ import annotations

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Sequence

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


def _write_summary(output_root: Path, results: List[dict[str, object]]) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "runs": results,
    }
    summary_path = output_root / "annealer_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _run_for_modes(
    cfg: QuboRunConfig,
    modes: Iterable[str],
    output_root: Path,
    *,
    top_k: int | None,
    num_solves: int | None,
    timeout_ms: int | None,
) -> List[dict[str, object]]:
    results: List[dict[str, object]] = []
    for mode in modes:
        mode = mode.lower()
        resolved = copy.deepcopy(cfg)
        resolved.solver.mode = mode
        _apply_override(resolved, top_k=top_k, num_solves=num_solves, timeout_ms=timeout_ms)
        resolved.output_dir = output_root / f"annealer_{mode}"
        resolved.output_dir.mkdir(parents=True, exist_ok=True)

        try:
            out_dir = run_from_config(resolved)
        except Exception as exc:  # pragma: no cover - exercised via unit test
            message = f"{exc.__class__.__name__}: {exc}"
            print(f"[annealer] {mode} run failed: {message}")
            results.append(
                {
                    "mode": mode,
                    "status": "error",
                    "error": message,
                }
            )
            continue

        print(f"[annealer] {mode} run completed: {out_dir}")
        results.append(
            {
                "mode": mode,
                "status": "success",
                "output_dir": str(out_dir),
            }
        )

    _write_summary(output_root, results)
    return results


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
    parser.add_argument(
        "--ignore-failures",
        action="store_true",
        help="Return success even if some solver modes fail (results still logged).",
    )

    args = parser.parse_args(argv)

    cfg = load_qubo_config(args.config)
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    modes = _parse_solver_modes(args.solver_modes)
    results = _run_for_modes(
        cfg,
        modes,
        output_root,
        top_k=args.top_k,
        num_solves=args.num_solves,
        timeout_ms=args.timeout_ms,
    )
    if args.ignore_failures or all(entry.get("status") == "success" for entry in results):
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
