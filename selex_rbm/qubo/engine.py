"""Co-ordinate RBM → QUBO conversion and solving."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from selex_rbm.config import write_toml_config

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
        if (
            solver_mode
            in {
                "sqbm",
                "fixstars",
                "fixstars-amplify",
                "amplify",
                "fujitsu",
                "fujitsu-da",
                "fujitsu-da4",
                "digital-annealer",
            }
            and not cfg.solver.token
        ):
            raise ValueError("Solver token is required for remote solver modes.")
        self.config = cfg
        return cfg

    def run(self) -> QuboResult:
        cfg = self._resolve_config()
        output_dir = cfg.output_dir
        assert output_dir is not None

        summary_path = output_dir / "qubo_summary.txt"
        logger = SummaryLogger(summary_path)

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

        reference: ReferenceSequences = load_reference_sequences(
            cfg.data_dir,
            target_length=params.sequence_length,
            beta_index=cfg.beta_index,
        )
        annotate_nearest_neighbours(solutions, reference, cfg.near_k)
        logger.log(f"[INFO] Annotated nearest neighbours using round index {cfg.beta_index}.")

        csv_path = write_solutions_csv(
            output_dir,
            solutions,
            near_k=cfg.near_k,
            encoding=cfg.csv_encoding,
        )
        logger.log(f"[INFO] Saved solutions CSV to {csv_path}")

        metadata_path = output_dir / "qubo_metadata.json"
        metadata_payload: Dict[str, object] = serialise_qubo_config(cfg)
        write_metadata(
            metadata_path,
            checkpoint_path=checkpoint_path,
            config_dict=metadata_payload,
            solutions=solutions,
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
