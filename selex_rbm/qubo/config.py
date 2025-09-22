"""Configuration helpers for running QUBO submission pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

import tomllib


@dataclass
class SolverConfig:
    mode: str = "sqbm"
    token: Optional[str] = None
    simulation_samples: int = 2_000


@dataclass
class QuboRunConfig:
    data_dir: Path
    checkpoint_dir: Path
    epoch: int

    weight_constraint: float = 0.1
    top_k: int = 3_000
    near_k: int = 10
    timeout_ms: int = 10_000
    max_hiddens: int = 0
    num_solves: int = 10_000
    beta_index: int = -1
    csv_encoding: str = "utf-8-sig"
    seed: int = 1234
    output_dir: Optional[Path] = None
    solver: SolverConfig = field(default_factory=SolverConfig)


def _ensure_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    return Path(value)


def load_qubo_config(path: str | Path) -> QuboRunConfig:
    cfg_path = Path(path)
    with cfg_path.open("rb") as fh:
        payload = tomllib.load(fh)

    def _require(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required configuration key: {key}")
        return Path(payload[key])

    solver_section = payload.get("solver", {})
    solver_cfg = SolverConfig(
        mode=str(solver_section.get("mode", "sqbm")),
        token=solver_section.get("token"),
        simulation_samples=int(solver_section.get("simulation_samples", 2_000)),
    )

    return QuboRunConfig(
        data_dir=_require("data_dir"),
        checkpoint_dir=_require("checkpoint_dir"),
        epoch=int(payload.get("epoch", 0)),
        weight_constraint=float(payload.get("weight_constraint", 0.1)),
        top_k=int(payload.get("top_k", 3_000)),
        near_k=int(payload.get("near_k", 10)),
        timeout_ms=int(payload.get("timeout_ms", 10_000)),
        max_hiddens=int(payload.get("max_hiddens", 0)),
        num_solves=int(payload.get("num_solves", 10_000)),
        beta_index=int(payload.get("beta_index", -1)),
        csv_encoding=str(payload.get("csv_encoding", "utf-8-sig")),
        seed=int(payload.get("seed", 1234)),
        output_dir=_ensure_path(payload.get("output_dir")),
        solver=solver_cfg,
    )


def serialise_qubo_config(cfg: QuboRunConfig) -> Dict[str, Any]:
    def _maybe_str(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        return value

    result = {
        "data_dir": _maybe_str(cfg.data_dir),
        "checkpoint_dir": _maybe_str(cfg.checkpoint_dir),
        "epoch": cfg.epoch,
        "weight_constraint": cfg.weight_constraint,
        "top_k": cfg.top_k,
        "near_k": cfg.near_k,
        "timeout_ms": cfg.timeout_ms,
        "max_hiddens": cfg.max_hiddens,
        "num_solves": cfg.num_solves,
        "beta_index": cfg.beta_index,
        "csv_encoding": cfg.csv_encoding,
        "seed": cfg.seed,
        "output_dir": _maybe_str(cfg.output_dir) if cfg.output_dir else None,
        "solver": {
            "mode": cfg.solver.mode,
            "token": cfg.solver.token,
            "simulation_samples": cfg.solver.simulation_samples,
        },
    }
    return result


__all__ = ["SolverConfig", "QuboRunConfig", "load_qubo_config", "serialise_qubo_config"]
