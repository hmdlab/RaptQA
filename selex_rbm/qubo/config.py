"""Configuration helpers for running QUBO submission pipelines."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, cast

from selex_rbm.config import StructFeatureConfig


@dataclass
class SolverConfig:
    mode: str = "sqbm"
    token: Optional[str] = None
    simulation_samples: int = 2_000
    # When > 0, the simulated solver draws samples in batches to avoid GPU/CPU OOM.
    # This does not change the target total number of samples, only the memory footprint.
    simulation_batch_size: int = 0
    simulation_device: str = "auto"
    fixstars_solver: Optional[str] = None
    fixstars_num_gpus: Optional[int] = None
    fixstars_num_outputs: Optional[int] = None
    fujitsu_time_limit_sec: Optional[float] = None
    fujitsu_one_way_one_hot: Optional[bool] = None
    token_source: Optional[str] = None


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
    struct_features: StructFeatureConfig = field(default_factory=StructFeatureConfig)


def _ensure_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    return Path(value)


def _maybe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _maybe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _maybe_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    raise ValueError(f"Unsupported boolean value: {value!r}")


def load_qubo_config(path: str | Path) -> QuboRunConfig:
    cfg_path = Path(path)
    with cfg_path.open("rb") as fh:
        payload = tomllib.load(fh)

    def _require(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required configuration key: {key}")
        return Path(payload[key])

    solver_section = payload.get("solver", {})
    fixstars_section = solver_section.get("fixstars", {})
    fujitsu_section = solver_section.get("fujitsu", {})

    solver_cfg = SolverConfig(
        mode=str(solver_section.get("mode", "sqbm")),
        token=solver_section.get("token"),
        simulation_samples=int(solver_section.get("simulation_samples", 2_000)),
        simulation_batch_size=int(solver_section.get("simulation_batch_size", 0)),
        simulation_device=str(solver_section.get("simulation_device", "auto")),
        fixstars_solver=(
            str(fixstars_section.get("solver")).upper()
            if fixstars_section.get("solver") is not None
            else None
        ),
        fixstars_num_gpus=_maybe_int(fixstars_section.get("num_gpus")),
        fixstars_num_outputs=_maybe_int(fixstars_section.get("num_outputs")),
        fujitsu_time_limit_sec=_maybe_float(fujitsu_section.get("time_limit_sec")),
        fujitsu_one_way_one_hot=_maybe_bool(fujitsu_section.get("one_way_one_hot_groups")),
    )
    if solver_cfg.token:
        solver_cfg.token_source = "config"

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
        struct_features=StructFeatureConfig.from_mapping(payload.get("struct_features")),
    )


def serialise_qubo_config(cfg: QuboRunConfig) -> Dict[str, Any]:
    def _maybe_str(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        return value

    def _compact(mapping: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in mapping.items() if value is not None}

    token_repr: str | None
    if cfg.solver.token is None:
        token_repr = None
    elif cfg.solver.token_source == "config":
        token_repr = "<config:redacted>"
    elif cfg.solver.token_source:
        token_repr = f"<{cfg.solver.token_source}>"
    else:
        token_repr = "<redacted>"

    result: Dict[str, Any] = {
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
            "token": token_repr,
            "simulation_samples": cfg.solver.simulation_samples,
            "simulation_batch_size": cfg.solver.simulation_batch_size,
            "simulation_device": cfg.solver.simulation_device,
            "token_source": cfg.solver.token_source,
        },
        "struct_features": cfg.struct_features.to_mapping(),
    }
    solver_payload = cast(Dict[str, Any], result["solver"])
    if solver_payload.get("token_source") is None:
        solver_payload.pop("token_source")

    fixstars_payload = _compact(
        {
            "solver": cfg.solver.fixstars_solver,
            "num_gpus": cfg.solver.fixstars_num_gpus,
            "num_outputs": cfg.solver.fixstars_num_outputs,
        }
    )
    if fixstars_payload:
        solver_payload["fixstars"] = fixstars_payload

    fujitsu_payload = _compact(
        {
            "time_limit_sec": cfg.solver.fujitsu_time_limit_sec,
            "one_way_one_hot_groups": cfg.solver.fujitsu_one_way_one_hot,
        }
    )
    if fujitsu_payload:
        solver_payload["fujitsu"] = fujitsu_payload
    return result


__all__ = ["SolverConfig", "QuboRunConfig", "load_qubo_config", "serialise_qubo_config"]
