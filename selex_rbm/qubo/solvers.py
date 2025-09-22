"""Solver implementations for RBM-derived QUBO problems."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

import numpy as np
import torch

from selex_rbm.models import SingleBetaRBM, onehot_to_rna_seq, sample_from_single_rbm

from .builder import QuboProblem, initialise_single_rbm


@dataclass
class QuboSolution:
    sequence: str
    objective: float
    h_bits: np.ndarray
    contributions: np.ndarray
    nearest: List[dict] = field(default_factory=list)

    @property
    def h_on(self) -> int:
        return int(self.h_bits.sum())


class BaseSolver:
    mode: str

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


def _compute_hidden_activation(params, v_matrix: np.ndarray) -> np.ndarray:
    D, Q, H = params.weights.shape
    v_flat = v_matrix.reshape(D * Q)
    W_flat = params.weights.reshape(D * Q, H)
    hidden_linear = W_flat.T @ v_flat + params.hidden_bias
    return hidden_linear


def _project_hidden_bits(hidden_linear: np.ndarray) -> np.ndarray:
    return (hidden_linear > 0.0).astype(int)


def _score_solution(
    params, v_matrix: np.ndarray, h_bits: np.ndarray
) -> (float, np.ndarray, np.ndarray):
    hidden_linear = _compute_hidden_activation(params, v_matrix)
    weight_term = -(hidden_linear - params.hidden_bias)
    bias_term = -params.hidden_bias
    contributions = (weight_term + bias_term) * h_bits

    visible_term = -(params.visible_bias * v_matrix).sum()
    hidden_bias_term = -(params.hidden_bias * h_bits).sum()
    interaction_term = np.dot(weight_term, h_bits)
    objective = float(visible_term + hidden_bias_term + interaction_term)
    return objective, contributions, hidden_linear


class SQBMSolver(BaseSolver):
    mode = "sqbm"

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
        if not token:
            raise ValueError("Amplify token is required for SQBM solver mode.")

        from amplify import (
            AmplifyClient,
            Poly,
            ToshibaSQBM2Client,
            VariableGenerator,
            one_hot,
            solve,
        )
        from datetime import timedelta

        params = problem.rbm
        D, Q, H = params.weights.shape

        gen = VariableGenerator()
        v_var = gen.array("Binary", shape=(D, Q))
        h_var = gen.array("Binary", shape=(H,))

        objective: Poly = (-params.visible_bias * v_var).sum() + (
            -params.hidden_bias * h_var
        ).sum()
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

        from amplify import less_equal

        if problem.max_hiddens > 0:
            objective += less_equal(h_var.sum(), problem.max_hiddens) * lam

        objective += lam * one_hot(v_var, axis=1)

        client: AmplifyClient = ToshibaSQBM2Client()
        client.token = token
        client.parameters.timeout = timedelta(milliseconds=timeout_ms)
        client.parameters.maxout = 1_000_000
        client.parameters.maxwait = timedelta(seconds=100_000)

        result = solve(objective, client, filter_solution=True, num_solves=num_solves)

        sequences = []
        seen = set()
        base_map = np.array(["A", "C", "G", "U"])

        for solution in result.solutions:
            v_matrix = v_var.decode(solution.values)
            if v_matrix.ndim != 2:
                v_matrix = np.array(v_matrix, dtype=int)
            seq = "".join(base_map[v_matrix.argmax(axis=1)])
            if seq in seen:
                continue

            hidden_linear = _compute_hidden_activation(params, v_matrix)
            h_bits = h_var.decode(solution.values).astype(int)
            weight_term = -(params.weights.reshape(D * Q, H).T @ v_matrix.reshape(D * Q))
            bias_term = -params.hidden_bias
            contributions = (weight_term + bias_term) * h_bits

            visible_term = -(params.visible_bias * v_matrix).sum()
            hidden_bias_term = -(params.hidden_bias * h_bits).sum()
            interaction_term = np.dot(weight_term, h_bits)
            objective_value = float(visible_term + hidden_bias_term + interaction_term)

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


class SimulatedSolver(BaseSolver):
    mode = "simulated"

    def __init__(self, burn_in: int = 50, device: Optional[torch.device] = None) -> None:
        self.burn_in = burn_in
        self.device = device or torch.device("cpu")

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

        rbm: SingleBetaRBM = initialise_single_rbm(problem.rbm).to(self.device)
        num_samples = max(simulation_samples, top_k * 10, 100)
        vis = sample_from_single_rbm(
            rbm,
            num_samples=num_samples,
            burn_in=self.burn_in,
            device=self.device,
        )
        sequences = [onehot_to_rna_seq(vis[i].cpu()) for i in range(vis.size(0))]

        params = problem.rbm
        seq_scores = {}
        for seq in sequences:
            if seq in seq_scores:
                continue
            v_matrix = _seq_to_matrix(seq, params.sequence_length, params.alphabet_size)
            hidden_linear = _compute_hidden_activation(params, v_matrix)
            h_bits = _project_hidden_bits(hidden_linear)
            objective, contributions, _ = _score_solution(params, v_matrix, h_bits)
            seq_scores[seq] = (objective, h_bits, contributions)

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


def _seq_to_matrix(seq: str, length: int, alphabet: int) -> np.ndarray:
    matrix = np.zeros((length, alphabet), dtype=np.float64)
    mapping = {"A": 0, "C": 1, "G": 2, "U": 3}
    for idx, base in enumerate(seq.upper()[:length]):
        if base in mapping:
            matrix[idx, mapping[base]] = 1.0
    return matrix


def get_solver(mode: str) -> BaseSolver:
    mode = (mode or "sqbm").lower()
    if mode == "sqbm":
        return SQBMSolver()
    if mode in {"sim", "simulate", "simulation", "simulated"}:
        return SimulatedSolver()
    raise ValueError(f"Unknown solver mode: {mode}")


__all__ = [
    "QuboSolution",
    "BaseSolver",
    "SQBMSolver",
    "SimulatedSolver",
    "get_solver",
]
