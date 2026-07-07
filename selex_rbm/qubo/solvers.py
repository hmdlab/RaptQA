"""Solver implementations for RBM-derived QUBO problems."""

from __future__ import annotations

from datetime import timedelta
from dataclasses import dataclass, field
import heapq
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import numpy as np
import numpy.typing as npt
import torch

from selex_rbm.models import SingleTemperatureRBM, onehot_to_rna_seq, sample_from_single_rbm
from selex_rbm.utils import strip_gap_characters

from .builder import QuboProblem, RbmParameters, initialise_single_rbm
from .config import SolverConfig


FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

_CLIENT_URL_ENV_VARS = ("AMPLIFY_CLIENT_URL", "AMPLIFY_URL")


def _apply_client_url(client: Any) -> Optional[str]:
    for key in _CLIENT_URL_ENV_VARS:
        value = os.getenv(key)
        if value:
            url = value.strip()
            if hasattr(client, "url"):
                client.url = url
            return url
    return None


@dataclass
class QuboSolution:
    sequence: str
    objective: float
    h_bits: IntArray
    contributions: FloatArray
    nearest: List[Dict[str, object]] = field(default_factory=list)

    @property
    def h_on(self) -> int:
        return int(self.h_bits.sum())


class BaseSolver:
    mode: str

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        self.config = config or SolverConfig()

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:  # pragma: no cover - interface
        raise NotImplementedError


def _compute_hidden_activation(params: RbmParameters, v_matrix: FloatArray) -> FloatArray:
    D, Q, H = params.weights.shape
    v_flat = v_matrix.reshape(D * Q)
    W_flat = params.weights.reshape(D * Q, H)
    hidden_linear = W_flat.T @ v_flat + params.hidden_bias
    return hidden_linear


def _project_hidden_bits(hidden_linear: FloatArray) -> IntArray:
    return (hidden_linear > 0.0).astype(int)


def _score_solution(
    params: RbmParameters, v_matrix: FloatArray, h_bits: IntArray
) -> Tuple[float, FloatArray, FloatArray]:
    hidden_linear = _compute_hidden_activation(params, v_matrix)
    weight_term = -(hidden_linear - params.hidden_bias)
    bias_term = -params.hidden_bias
    contributions = (weight_term + bias_term) * h_bits

    visible_term = -(params.visible_bias * v_matrix).sum()
    hidden_bias_term = -(params.hidden_bias * h_bits).sum()
    interaction_term = np.dot(weight_term, h_bits)
    objective = float(visible_term + hidden_bias_term + interaction_term)
    return objective, contributions, hidden_linear


def _build_amplify_formulation(problem: QuboProblem) -> Tuple[Any, Any, Any, Any]:
    from amplify import Poly, VariableGenerator, less_equal, one_hot

    params = problem.rbm
    D, Q, H = params.weights.shape

    gen = VariableGenerator()
    v_var = gen.array("Binary", shape=(D, Q))
    h_var = gen.array("Binary", shape=(H,))

    objective: Poly = (-params.visible_bias * v_var).sum(axis=(0, 1))
    objective += (-params.hidden_bias * h_var).sum(axis=(0,))
    for i in range(D):
        for k in range(Q):
            for j in range(H):
                objective += -params.weights[i, k, j] * v_var[i, k] * h_var[j]

    lam = problem.weight_constraint * max(
        np.abs(params.weights).max(),
        np.abs(params.visible_bias).max(),
        np.abs(params.hidden_bias).max(),
        1.0,
    )

    if problem.max_hiddens > 0:
        objective += less_equal(h_var.sum(axis=(0,)), problem.max_hiddens) * lam

    objective += lam * one_hot(v_var, axis=1)
    return params, objective, v_var, h_var


def _to_id_value_map(values: Any) -> Dict[int, float]:
    items = getattr(values, "items", None)
    if items is None:
        return {}
    mapping: Dict[int, float] = {}
    for raw_key, raw_val in items():
        if hasattr(raw_key, "id"):
            idx = getattr(raw_key, "id", None)
        else:
            try:
                idx = int(raw_key)
            except (TypeError, ValueError):
                continue
        if idx is None:
            continue
        mapping[int(idx)] = float(raw_val)
    return mapping


def _extract_id_value_maps(result: Any) -> List[Dict[int, float]]:
    id_maps: List[Dict[int, float]] = []
    solutions = getattr(result, "solutions", None)
    if solutions:
        for sol in solutions:
            values = getattr(sol, "values", None)
            if values is None:
                continue
            mapping = _to_id_value_map(values)
            if mapping:
                id_maps.append(mapping)
    if id_maps:
        return id_maps

    client_result = getattr(result, "client_result", None)
    qubo_solution = (
        getattr(client_result, "qubo_solution", None) if client_result is not None else None
    )
    raw_solutions = getattr(qubo_solution, "solutions", None) if qubo_solution is not None else None
    if raw_solutions:
        for raw in raw_solutions:
            config = getattr(raw, "configuration", None)
            if config is None:
                continue
            mapping = _to_id_value_map(config)
            if mapping:
                id_maps.append(mapping)
    return id_maps


def _decode_amplify_solutions(
    params: RbmParameters,
    v_var: Any,
    h_var: Any,
    result: Any,
    *,
    top_k: int,
    max_hiddens: int = 0,
) -> List[QuboSolution]:
    sequences: List[QuboSolution] = []
    seen: Set[str] = set()
    base_map = np.array(["A", "C", "G", "U"])
    D, Q, H = params.weights.shape

    id_maps = _extract_id_value_maps(result)
    for id_map in id_maps:
        v_matrix = np.zeros((D, Q), dtype=np.float64)
        for i in range(D):
            for k in range(Q):
                poly = v_var[i, k]
                idx = getattr(poly, "id", None)
                if idx is None:
                    continue
                value = id_map.get(int(idx), 0.0)
                v_matrix[i, k] = 1.0 if value >= 0.5 else 0.0

        h_bits = np.zeros((H,), dtype=int)
        for j in range(H):
            poly = h_var[j]
            idx = getattr(poly, "id", None)
            if idx is None:
                continue
            value = id_map.get(int(idx), 0.0)
            h_bits[j] = 1 if value >= 0.5 else 0

        if v_matrix.size == 0:
            continue
        if not np.all(v_matrix.sum(axis=1) == 1.0):
            continue
        if max_hiddens > 0 and int(h_bits.sum()) > int(max_hiddens):
            continue

        seq = "".join(base_map[v_matrix[i].argmax()] for i in range(D))
        seq = strip_gap_characters(seq)
        if seq in seen:
            continue

        objective_value, contributions, _ = _score_solution(params, v_matrix, h_bits)

        sequences.append(
            QuboSolution(
                sequence=seq,
                objective=objective_value,
                h_bits=h_bits,
                contributions=contributions,
            )
        )
        seen.add(seq)
        if len(sequences) >= top_k:
            break

    return sequences


class SQBMSolver(BaseSolver):
    mode = "sqbm"

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:
        from datetime import timedelta

        from amplify import ToshibaSQBM2Client, solve

        params, objective, v_var, h_var = _build_amplify_formulation(problem)

        client = cast(Any, ToshibaSQBM2Client())
        client_url = _apply_client_url(client)
        if not token and not client_url:
            raise ValueError("Amplify token is required for SQBM solver mode.")
        if token:
            client.token = token
        client.parameters.timeout = timedelta(milliseconds=timeout_ms)
        client.parameters.maxout = 1_000_000
        client.parameters.maxwait = timedelta(seconds=100_000)

        result = solve(objective, client, filter_solution=True, num_solves=num_solves)
        return _decode_amplify_solutions(
            params,
            v_var,
            h_var,
            result,
            top_k=top_k,
            max_hiddens=problem.max_hiddens,
        )


class FixstarsSolver(BaseSolver):
    mode = "fixstars"

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:
        import amplify
        from amplify import solve

        params, objective, v_var, h_var = _build_amplify_formulation(problem)

        if hasattr(amplify, "AmplifyAEClient"):
            client = cast(Any, amplify.AmplifyAEClient())
        else:
            client = cast(Any, amplify.FixstarsClient())
        client_url = _apply_client_url(client)
        if not token and not client_url:
            raise ValueError("Amplify token is required for Fixstars solver mode.")
        if token:
            client.token = token

        fixstars_solver = (self.config.fixstars_solver or "").strip().upper()
        if fixstars_solver:
            if fixstars_solver not in {"QUBO", "PUBO", "CONSTRAINT"}:
                raise ValueError(
                    f"Unsupported Fixstars solver mode '{self.config.fixstars_solver}'. "
                    "Use 'QUBO', 'PUBO', or 'CONSTRAINT'."
                )
            if hasattr(client, "solver"):
                client.solver = fixstars_solver
            elif fixstars_solver != "QUBO":
                raise ValueError(
                    "Fixstars PUBO/CONSTRAINT mode requires amplify.AmplifyAEClient support."
                )

        if hasattr(client.parameters, "timeout"):
            client.parameters.timeout = timedelta(milliseconds=timeout_ms)
        if hasattr(client.parameters, "time_limit_ms"):
            client.parameters.time_limit_ms = int(max(timeout_ms, 0))
        if hasattr(client.parameters, "duplicate_solutions"):
            client.parameters.duplicate_solutions = True
        if self.config.fixstars_num_gpus is not None and hasattr(client.parameters, "num_gpus"):
            client.parameters.num_gpus = self.config.fixstars_num_gpus
        outputs = getattr(client.parameters, "outputs", None)
        if outputs is not None:
            if hasattr(outputs, "duplicate"):
                outputs.duplicate = True
            if self.config.fixstars_num_outputs is not None:
                outputs.num_outputs = self.config.fixstars_num_outputs
            else:
                outputs.num_outputs = 0

        result = solve(objective, client, filter_solution=True, num_solves=num_solves)
        return _decode_amplify_solutions(
            params,
            v_var,
            h_var,
            result,
            top_k=top_k,
            max_hiddens=problem.max_hiddens,
        )


class FujitsuDASolver(BaseSolver):
    mode = "fujitsu-da4"

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:
        from amplify import FujitsuDA4Client, solve

        params, objective, v_var, h_var = _build_amplify_formulation(problem)

        client = FujitsuDA4Client()
        client_url = _apply_client_url(client)
        if not token and not client_url:
            raise ValueError("Amplify token is required for Fujitsu Digital Annealer mode.")
        if token:
            client.token = token

        if self.config.fujitsu_time_limit_sec is not None:
            client.parameters.time_limit_sec = timedelta(
                seconds=float(self.config.fujitsu_time_limit_sec)
            )
        else:
            client.parameters.time_limit_sec = timedelta(milliseconds=max(timeout_ms, 0))

        max_outputs = max(1, min(top_k, num_solves))
        if hasattr(client.parameters, "num_output_solution"):
            client.parameters.num_output_solution = max_outputs
        if hasattr(client.parameters, "num_run"):
            client.parameters.num_run = max(1, int(num_solves))

        if self.config.fujitsu_one_way_one_hot is not None and hasattr(
            client, "set_one_way_one_hot_groups"
        ):
            client.set_one_way_one_hot_groups = self.config.fujitsu_one_way_one_hot

        result = solve(objective, client, filter_solution=True, num_solves=num_solves)
        return _decode_amplify_solutions(
            params,
            v_var,
            h_var,
            result,
            top_k=top_k,
            max_hiddens=problem.max_hiddens,
        )


def _penalty_weight(params: RbmParameters, weight_constraint: float) -> float:
    return float(weight_constraint) * max(
        float(np.abs(params.weights).max()),
        float(np.abs(params.visible_bias).max()),
        float(np.abs(params.hidden_bias).max()),
        1.0,
    )


def _add_one_hot_penalties(pbp: Any, *, start_idx: int, alphabet: int, lam: float) -> None:
    for k in range(alphabet):
        pbp.add_term(-lam, i=start_idx + k)
    for left in range(alphabet):
        for right in range(left + 1, alphabet):
            pbp.add_term(2.0 * lam, i=start_idx + left, j=start_idx + right)


def _coerce_bits(config: Any, bit_count: int) -> Optional[List[int]]:
    if config is None:
        return None
    if isinstance(config, str):
        bits = [1 if ch == "1" else 0 for ch in config.strip()]
    elif isinstance(config, (list, tuple, np.ndarray)):
        bits = [int(x) for x in config]
    elif isinstance(config, dict):
        bits = [0] * bit_count
        for key, value in config.items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < bit_count:
                bits[idx] = 1 if bool(value) else 0
    else:
        return None
    if len(bits) != bit_count:
        return None
    return bits


def _decode_local_da_solutions(
    solutions: Sequence[Any],
    *,
    params: RbmParameters,
    top_k: int,
    max_hiddens: int = 0,
) -> List[QuboSolution]:
    D, Q, H = params.weights.shape
    bit_count = D * Q + H
    decoded: List[QuboSolution] = []
    seen: Set[str] = set()

    for entry in solutions:
        if not isinstance(entry, dict):
            continue
        config = (
            entry.get("config")
            or entry.get("configuration")
            or entry.get("state")
            or entry.get("bits")
        )
        bits = _coerce_bits(config, bit_count)
        if bits is None:
            continue
        v_bits = np.array(bits[: D * Q], dtype=np.float64)
        v_matrix = v_bits.reshape(D, Q)
        h_bits = np.array(bits[D * Q :], dtype=int)
        if not np.all(v_matrix.sum(axis=1) == 1.0):
            continue
        if max_hiddens > 0 and int(h_bits.sum()) > int(max_hiddens):
            continue
        seq = "".join(np.array(["A", "C", "G", "U"])[v_matrix[i].argmax()] for i in range(D))
        if seq in seen:
            continue
        objective, contributions, _ = _score_solution(params, v_matrix, h_bits)
        decoded.append(
            QuboSolution(
                sequence=seq,
                objective=objective,
                h_bits=h_bits,
                contributions=contributions,
            )
        )
        seen.add(seq)
        if len(decoded) >= top_k:
            break
    return decoded


class FujitsuDALocalSolver(BaseSolver):
    mode = "fujitsu-da-local"

    def __init__(self, config: Optional[SolverConfig] = None) -> None:
        super().__init__(config)

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:
        del token, simulation_samples
        from Pyfjsvda import Pyfjsvda

        np.random.seed(seed)
        params = problem.rbm
        D, Q, H = params.weights.shape
        bit_count = D * Q + H

        da_instance = Pyfjsvda()
        bp = da_instance.create_poly(bit_count)
        pbp = da_instance.create_poly(bit_count)

        # Base RBM energy (no constraints).
        for i in range(D):
            for k in range(Q):
                idx = i * Q + k
                coeff = float(-params.visible_bias[i, k])
                if coeff != 0.0:
                    bp.add_term(coeff, i=idx)
        for j in range(H):
            idx = D * Q + j
            coeff = float(-params.hidden_bias[j])
            if coeff != 0.0:
                bp.add_term(coeff, i=idx)
        for i in range(D):
            for k in range(Q):
                v_idx = i * Q + k
                for j in range(H):
                    coeff = float(-params.weights[i, k, j])
                    if coeff != 0.0:
                        bp.add_term(coeff, i=v_idx, j=D * Q + j)

        lam = _penalty_weight(params, problem.weight_constraint)
        for i in range(D):
            _add_one_hot_penalties(pbp, start_idx=i * Q, alphabet=Q, lam=lam)

        inequalities = None
        if problem.max_hiddens > 0:
            ineq = da_instance.create_inequalities(bit_count)
            coeffs = [0] * bit_count
            for j in range(H):
                coeffs[D * Q + j] = 1
            penalty = max(1, int(round(lam)))
            ineq.append_inequality(coeffs, int(problem.max_hiddens), penalty=penalty)
            inequalities = ineq

        solver_kwargs: Dict[str, Any] = {}
        if self.config.fujitsu_time_limit_sec is not None:
            time_limit = float(self.config.fujitsu_time_limit_sec)
        else:
            time_limit = max(timeout_ms, 0) / 1000.0
        solver_kwargs["time_limit_sec"] = max(1, int(math.ceil(time_limit)))

        max_outputs = max(1, min(top_k, num_solves))
        solver_kwargs["num_output_solution"] = max_outputs
        solver_kwargs["num_run"] = max(1, int(num_solves))
        if self.config.fujitsu_one_way_one_hot is not False:
            solver_kwargs["one_way_one_hot_groups"] = {"numbers": [Q] * D}

        try:
            da_instance.solver(**solver_kwargs)
        except TypeError:
            fallback_kwargs = dict(solver_kwargs)
            fallback_kwargs.pop("one_way_one_hot_groups", None)
            try:
                da_instance.solver(**fallback_kwargs)
            except TypeError:
                fallback_kwargs.pop("num_output_solution", None)
                da_instance.solver(**fallback_kwargs)

        da_instance.minimize(
            bp,
            penalty_poly=pbp,
            inequalities=inequalities,
            show_progress=False,
        )

        raw_solutions = da_instance.get_solution_list() or []
        if not isinstance(raw_solutions, list):
            raw_solutions = [raw_solutions]

        decoded = _decode_local_da_solutions(
            raw_solutions,
            params=params,
            top_k=top_k,
            max_hiddens=problem.max_hiddens,
        )
        if decoded:
            return decoded

        fallback = da_instance.get_min_feasible_solution() or []
        if not isinstance(fallback, list):
            fallback = [fallback]
        return _decode_local_da_solutions(
            fallback,
            params=params,
            top_k=top_k,
            max_hiddens=problem.max_hiddens,
        )


class SimulatedSolver(BaseSolver):
    mode = "simulated"

    def __init__(
        self,
        config: Optional[SolverConfig] = None,
        *,
        burn_in: int = 50,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__(config)
        self.burn_in = burn_in

        if device is None:
            cfg_device = (self.config.simulation_device or "auto").strip()
            if cfg_device.lower() == "auto":
                device = torch.device("cpu")
                if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                    try:
                        candidate = torch.device("cuda:0")
                        # Eagerly verify device visibility to avoid late failures when transferring weights.
                        idx = candidate.index if candidate.index is not None else 0
                        _ = torch.cuda.get_device_name(idx)
                        device = candidate
                    except Exception:  # pragma: no cover - defensive fallback
                        device = torch.device("cpu")
            else:
                try:
                    device = torch.device(cfg_device)
                except (TypeError, RuntimeError) as exc:  # pragma: no cover - defensive
                    raise ValueError(
                        f"Unsupported simulation device '{cfg_device}' for simulated solver"
                    ) from exc
        self.device = device

    def solve(
        self,
        problem: QuboProblem,
        *,
        top_k: int,
        num_solves: int,
        timeout_ms: int,
        token: Optional[str],
        seed: int,
        simulation_samples: int,
    ) -> List[QuboSolution]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        rbm = initialise_single_rbm(problem.rbm)
        rbm = cast(SingleTemperatureRBM, rbm.to(self.device))
        num_samples = max(simulation_samples, top_k * 10, 100)

        params = problem.rbm
        seq_scores: Dict[str, Tuple[float, IntArray, FloatArray]] = {}
        worst_heap: list[tuple[float, str]] = []

        def _clean_worst() -> Optional[tuple[float, str]]:
            while worst_heap:
                neg_obj, seq = worst_heap[0]
                obj = -neg_obj
                cur = seq_scores.get(seq)
                if cur is None or cur[0] != obj:
                    heapq.heappop(worst_heap)
                    continue
                return (obj, seq)
            return None

        def _maybe_add(
            seq: str, objective: float, h_bits: IntArray, contributions: FloatArray
        ) -> None:
            existing = seq_scores.get(seq)
            if existing is not None:
                if objective < existing[0]:
                    seq_scores[seq] = (objective, h_bits, contributions)
                    heapq.heappush(worst_heap, (-objective, seq))
                return

            if len(seq_scores) < top_k:
                seq_scores[seq] = (objective, h_bits, contributions)
                heapq.heappush(worst_heap, (-objective, seq))
                return

            worst = _clean_worst()
            worst_obj = worst[0] if worst is not None else float("inf")
            if objective >= worst_obj:
                return

            seq_scores[seq] = (objective, h_bits, contributions)
            heapq.heappush(worst_heap, (-objective, seq))

            while len(seq_scores) > top_k:
                popped = _clean_worst()
                if popped is None:
                    break
                _, worst_seq = popped
                heapq.heappop(worst_heap)
                seq_scores.pop(worst_seq, None)

        batch_size = int(getattr(self.config, "simulation_batch_size", 0) or 0)
        if batch_size <= 0 or batch_size >= num_samples:
            vis = sample_from_single_rbm(
                rbm,
                num_samples=num_samples,
                burn_in=self.burn_in,
                device=self.device,
            )
            sequences = [onehot_to_rna_seq(vis[i].cpu()) for i in range(vis.size(0))]

            for seq in sequences:
                if seq in seq_scores:
                    continue
                v_matrix = _seq_to_matrix(seq, params.sequence_length, params.alphabet_size)
                hidden_linear = _compute_hidden_activation(params, v_matrix)
                h_bits = _project_hidden_bits(hidden_linear)
                objective, contributions, _ = _score_solution(params, v_matrix, h_bits)
                _maybe_add(seq, objective, h_bits, contributions)
        else:
            remaining = int(num_samples)
            while remaining > 0:
                cur = min(batch_size, remaining)
                vis = sample_from_single_rbm(
                    rbm,
                    num_samples=cur,
                    burn_in=self.burn_in,
                    device=self.device,
                )
                vis_cpu = vis.cpu()
                for i in range(vis_cpu.size(0)):
                    seq = onehot_to_rna_seq(vis_cpu[i])
                    if seq in seq_scores:
                        continue
                    v_matrix = _seq_to_matrix(seq, params.sequence_length, params.alphabet_size)
                    hidden_linear = _compute_hidden_activation(params, v_matrix)
                    h_bits = _project_hidden_bits(hidden_linear)
                    objective, contributions, _ = _score_solution(params, v_matrix, h_bits)
                    _maybe_add(seq, objective, h_bits, contributions)
                remaining -= cur

        ordered = sorted(seq_scores.items(), key=lambda item: item[1][0])[:top_k]
        solutions = [
            QuboSolution(
                sequence=seq,
                objective=float(obj),
                h_bits=h_bits,
                contributions=contri,
            )
            for seq, (obj, h_bits, contri) in ordered
        ]
        return solutions


def _seq_to_matrix(seq: str, length: int, alphabet: int) -> FloatArray:
    matrix: FloatArray = np.zeros((length, alphabet), dtype=np.float64)
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    for idx, base in enumerate(seq.upper()[:length]):
        if base in mapping:
            matrix[idx, mapping[base]] = 1.0
    return matrix


def get_solver(mode: str, solver_config: Optional[SolverConfig] = None) -> BaseSolver:
    normalized = (mode or "sqbm").lower()
    config = solver_config or SolverConfig(mode=normalized)
    config.mode = normalized
    if normalized == "sqbm":
        return SQBMSolver(config)
    if normalized in {"fixstars", "fixstars-amplify", "amplify"}:
        return FixstarsSolver(config)
    if normalized in {"fujitsu", "fujitsu-da", "fujitsu-da4", "digital-annealer"}:
        return FujitsuDASolver(config)
    if normalized in {"fujitsu-da-local", "digital-annealer-local", "da-local"}:
        return FujitsuDALocalSolver(config)
    if normalized in {"sim", "simulate", "simulation", "simulated"}:
        return SimulatedSolver(config)
    raise ValueError(f"Unknown solver mode: {mode}")


__all__ = [
    "QuboSolution",
    "BaseSolver",
    "SQBMSolver",
    "FixstarsSolver",
    "FujitsuDASolver",
    "FujitsuDALocalSolver",
    "SimulatedSolver",
    "get_solver",
]
