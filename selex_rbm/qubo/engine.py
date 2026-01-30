"""Co-ordinate RBM → QUBO conversion and solving."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from selex_rbm.config import write_toml_config
from selex_rbm.data import RnaSeqBetaDataset

from .builder import (
    build_qubo_problem,
    default_output_dir,
    load_rbm_parameters,
)
from .config import QuboRunConfig, serialise_qubo_config
from .postprocess import (
    ReferenceSequences,
    annotate_nearest_neighbours,
    load_reference_sequences,
    write_solutions_csv,
)
from .reporting import SummaryLogger, write_metadata
from .solvers import QuboSolution, SimulatedSolver, get_solver
from .struct_annotations import StructuralAnnotationProvider

_CANONICAL_SOLVER_MODE = {
    "sqbm": "sqbm",
    "fixstars": "fixstars",
    "fixstars-amplify": "fixstars",
    "amplify": "fixstars",
    "fujitsu": "fujitsu-da4",
    "fujitsu-da": "fujitsu-da4",
    "fujitsu-da4": "fujitsu-da4",
    "digital-annealer": "fujitsu-da4",
    "fujitsu-da-local": "fujitsu-da-local",
    "digital-annealer-local": "fujitsu-da-local",
    "da-local": "fujitsu-da-local",
}

_SOLVER_ENV_VARS = {
    "sqbm": ("AMPLIFY_TOKEN_SQBM", "AMPLIFY_TOKEN_FIXSTARS", "AMPLIFY_TOKEN"),
    "fixstars": ("AMPLIFY_TOKEN_FIXSTARS", "AMPLIFY_TOKEN_SQBM", "AMPLIFY_TOKEN"),
    "fujitsu-da4": ("AMPLIFY_TOKEN_FUJITSU_DA", "AMPLIFY_TOKEN_DA", "AMPLIFY_TOKEN"),
}

_CLIENT_URL_ENV_VARS = ("AMPLIFY_CLIENT_URL", "AMPLIFY_URL")


def _resolve_client_url() -> Optional[str]:
    for key in _CLIENT_URL_ENV_VARS:
        value = os.getenv(key)
        if value:
            return value.strip()
    return None


def _resolve_solver_token(
    mode: str,
    explicit_token: Optional[str],
    current_source: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    canonical = _CANONICAL_SOLVER_MODE.get(mode.lower(), mode.lower())
    if explicit_token:
        return explicit_token, current_source or "config"

    env_candidates = _SOLVER_ENV_VARS.get(canonical, ())
    for env_var in env_candidates:
        value = os.getenv(env_var)
        if value:
            return value.strip(), f"env:{env_var}"
    return None, current_source


@dataclass
class QuboResult:
    output_dir: Path
    csv_path: Path
    metadata_path: Path
    summary_path: Path


class QuboEngine:
    def __init__(self, config: QuboRunConfig) -> None:
        self.config = config

    def _resolve_config(self) -> QuboRunConfig:
        cfg = self.config
        output_dir = cfg.output_dir
        if output_dir is None:
            output_dir = default_output_dir(
                cfg.checkpoint_dir,
                epoch=cfg.epoch,
                top_k=cfg.top_k,
                timeout_ms=cfg.timeout_ms,
                weight_constraint=cfg.weight_constraint,
                max_hiddens=cfg.max_hiddens,
                num_solves=cfg.num_solves,
                solver_mode=cfg.solver.mode,
            )
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        cfg.output_dir = output_dir

        solver_mode = cfg.solver.mode.lower()
        resolved_token, token_source = _resolve_solver_token(
            solver_mode, cfg.solver.token, cfg.solver.token_source
        )
        cfg.solver.token = resolved_token
        cfg.solver.token_source = token_source

        canonical_mode = _CANONICAL_SOLVER_MODE.get(solver_mode, solver_mode)
        client_url = _resolve_client_url()
        if canonical_mode in {"sqbm", "fixstars", "fujitsu-da4"} and not cfg.solver.token:
            if not client_url:
                raise ValueError("Solver token is required for remote solver modes.")
        self.config = cfg
        return cfg

    def run(self) -> QuboResult:
        cfg = self._resolve_config()
        output_dir = cfg.output_dir
        assert output_dir is not None

        summary_path = output_dir / "qubo_summary.txt"
        logger = SummaryLogger(summary_path)
        if cfg.solver.token_source:
            if cfg.solver.token_source.startswith("env:"):
                env_var = cfg.solver.token_source.split(":", 1)[1]
                logger.log(f"[INFO] Solver token resolved from environment variable {env_var}.")
            elif cfg.solver.token_source == "config":
                logger.log("[INFO] Solver token supplied directly by configuration.")

        resolved_cfg_path = output_dir / "qubo_config_resolved.toml"
        write_toml_config(serialise_qubo_config(cfg), resolved_cfg_path)
        logger.log(f"[INFO] Wrote resolved config to {resolved_cfg_path}")

        checkpoint_path = cfg.checkpoint_dir / f"checkpoint_epoch_{cfg.epoch}.pth"
        params = load_rbm_parameters(checkpoint_path)
        problem = build_qubo_problem(
            params,
            weight_constraint=cfg.weight_constraint,
            max_hiddens=cfg.max_hiddens,
        )
        logger.log(
            f"[INFO] Loaded RBM parameters (D={params.sequence_length}, Q={params.alphabet_size}, H={params.hidden_units})."
        )

        solver = get_solver(cfg.solver.mode, cfg.solver)
        logger.log(f"[INFO] Using solver mode '{solver.mode}'.")
        if isinstance(solver, SimulatedSolver):
            logger.log(f"[INFO] Simulated solver running on device '{solver.device}'.")
        solutions: List[QuboSolution] = solver.solve(
            problem,
            top_k=cfg.top_k,
            num_solves=cfg.num_solves,
            timeout_ms=cfg.timeout_ms,
            token=cfg.solver.token,
            seed=cfg.seed,
            simulation_samples=cfg.solver.simulation_samples,
        )
        logger.log(f"[INFO] Obtained {len(solutions)} candidate solutions.")

        dataset = RnaSeqBetaDataset(str(cfg.data_dir))
        reference: ReferenceSequences = load_reference_sequences(
            dataset,
            target_length=params.sequence_length,
            beta_index=cfg.beta_index,
        )
        annotate_nearest_neighbours(solutions, reference, cfg.near_k)
        logger.log(f"[INFO] Annotated nearest neighbours using round index {cfg.beta_index}.")

        struct_provider: Optional[StructuralAnnotationProvider] = None
        if cfg.struct_features.enabled:
            try:
                struct_provider = StructuralAnnotationProvider(
                    dataset=dataset,
                    struct_cfg=cfg.struct_features,
                    cache_root=(
                        Path(cfg.struct_features.cache_root).expanduser()
                        if cfg.struct_features.cache_root
                        else None
                    ),
                )
                summary = struct_provider.summary()
                logger.log("[INFO] Structural annotations enabled for CSV output.")
                logger.extend(
                    [
                        f"[INFO] struct_cache_root={summary.get('cache_root')}",
                        f"[INFO] struct_manifest={summary.get('cluster_manifest')}",
                    ]
                )
            except Exception as exc:  # pragma: no cover - defensive guard
                logger.log(f"[WARN] Failed to initialise structural annotation provider: {exc}")
                struct_provider = None

        csv_path = write_solutions_csv(
            output_dir,
            solutions,
            near_k=cfg.near_k,
            encoding=cfg.csv_encoding,
            struct_provider=struct_provider,
        )
        logger.log(f"[INFO] Saved solutions CSV to {csv_path}")

        metadata_path = output_dir / "qubo_metadata.json"
        metadata_payload: Dict[str, object] = serialise_qubo_config(cfg)
        struct_summary = struct_provider.summary() if struct_provider is not None else None
        write_metadata(
            metadata_path,
            checkpoint_path=checkpoint_path,
            config_dict=metadata_payload,
            solutions=solutions,
            struct_summary=struct_summary,
        )
        logger.log(f"[INFO] Wrote metadata to {metadata_path}")

        logger.flush()

        return QuboResult(
            output_dir=output_dir,
            csv_path=csv_path,
            metadata_path=metadata_path,
            summary_path=summary_path,
        )


__all__ = ["QuboEngine", "QuboResult"]
