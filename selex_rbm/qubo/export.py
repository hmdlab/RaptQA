"""Deterministic, solver-independent export of RBM-derived QUBO inputs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np
import numpy.typing as npt

from .builder import QuboProblem


FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]


@dataclass(frozen=True)
class QuboCoefficients:
    """Upper-triangle QUBO coefficients in ``x.T @ Q @ x + offset`` form."""

    linear: FloatArray
    quadratic_rows: IntArray
    quadratic_columns: IntArray
    quadratic_values: FloatArray
    offset: float
    penalty_scale: float
    sequence_length: int
    alphabet_size: int
    hidden_units: int

    @property
    def binary_variables(self) -> int:
        return int(self.linear.size)

    def evaluate(self, bits: npt.ArrayLike) -> float:
        """Evaluate the exported polynomial for one binary assignment."""

        x = np.asarray(bits, dtype=np.float64)
        if x.shape != (self.binary_variables,):
            raise ValueError(
                f"Expected {self.binary_variables} binary values, received shape {x.shape}."
            )
        if not np.all((x == 0.0) | (x == 1.0)):
            raise ValueError("QUBO assignments must contain only 0/1 values.")
        quadratic = np.sum(
            self.quadratic_values * x[self.quadratic_rows] * x[self.quadratic_columns]
        )
        return float(self.offset + np.dot(self.linear, x) + quadratic)


def _penalty_scale(problem: QuboProblem) -> float:
    params = problem.rbm
    return float(problem.weight_constraint) * max(
        float(np.abs(params.weights).max()),
        float(np.abs(params.visible_bias).max()),
        float(np.abs(params.hidden_bias).max()),
        1.0,
    )


def build_qubo_coefficients(problem: QuboProblem) -> QuboCoefficients:
    """Build the exact RBM energy plus one-hot penalty used for paper design.

    Variables are ordered as position-major visible variables followed by hidden
    variables.  Quadratic coefficients are recorded once in the upper triangle.
    Portable export supports the unconstrained hidden-unit setting
    (``max_hiddens = 0``); nonzero limits have backend-specific encodings.
    """

    if problem.max_hiddens != 0:
        raise ValueError(
            "Portable QUBO export currently supports max_hiddens=0 only; "
            "the paper configurations use this setting."
        )

    params = problem.rbm
    sequence_length, alphabet_size, hidden_units = params.weights.shape
    visible_variables = sequence_length * alphabet_size
    variable_count = visible_variables + hidden_units
    lam = _penalty_scale(problem)

    linear = np.zeros(variable_count, dtype=np.float64)
    linear[:visible_variables] = -params.visible_bias.reshape(-1) - lam
    linear[visible_variables:] = -params.hidden_bias

    quadratic: Dict[tuple[int, int], float] = {}
    for position in range(sequence_length):
        start = position * alphabet_size
        for left in range(alphabet_size):
            for right in range(left + 1, alphabet_size):
                quadratic[(start + left, start + right)] = 2.0 * lam

    for position in range(sequence_length):
        for base in range(alphabet_size):
            visible_index = position * alphabet_size + base
            for hidden in range(hidden_units):
                coefficient = float(-params.weights[position, base, hidden])
                if coefficient != 0.0:
                    quadratic[(visible_index, visible_variables + hidden)] = coefficient

    ordered = sorted(quadratic.items())
    rows = np.fromiter((indices[0] for indices, _ in ordered), dtype=np.int64)
    columns = np.fromiter((indices[1] for indices, _ in ordered), dtype=np.int64)
    values = np.fromiter((value for _, value in ordered), dtype=np.float64)

    return QuboCoefficients(
        linear=linear,
        quadratic_rows=rows,
        quadratic_columns=columns,
        quadratic_values=values,
        offset=float(sequence_length * lam),
        penalty_scale=lam,
        sequence_length=sequence_length,
        alphabet_size=alphabet_size,
        hidden_units=hidden_units,
    )


def _variable_names(coefficients: QuboCoefficients) -> list[str]:
    alphabet = ["A", "C", "G", "U"]
    if coefficients.alphabet_size > len(alphabet):
        alphabet.extend(
            f"state_{index + 1}" for index in range(len(alphabet), coefficients.alphabet_size)
        )
    visible = [
        f"v_{position + 1}_{alphabet[base]}"
        for position in range(coefficients.sequence_length)
        for base in range(coefficients.alphabet_size)
    ]
    hidden = [f"h_{index + 1}" for index in range(coefficients.hidden_units)]
    return visible + hidden


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_qubo_input_bundle(
    problem: QuboProblem,
    *,
    output_dir: Path,
    dataset: str,
    target: str,
    checkpoint_path: Path,
    source_config: str,
) -> dict[str, Path]:
    """Write portable coefficient, variable-map, and provenance files."""

    coefficients = build_qubo_coefficients(problem)
    output_dir.mkdir(parents=True, exist_ok=True)
    variable_names = _variable_names(coefficients)

    variables_path = output_dir / "variables.csv"
    with variables_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "name", "kind", "position_1based", "state", "hidden_1based"])
        visible_count = coefficients.sequence_length * coefficients.alphabet_size
        alphabet = ["A", "C", "G", "U"]
        for index, name in enumerate(variable_names):
            if index < visible_count:
                position, state_index = divmod(index, coefficients.alphabet_size)
                state = (
                    alphabet[state_index]
                    if state_index < len(alphabet)
                    else f"state_{state_index + 1}"
                )
                writer.writerow([index, name, "visible", position + 1, state, ""])
            else:
                writer.writerow([index, name, "hidden", "", "", index - visible_count + 1])

    coefficient_path = output_dir / "coefficients.csv"
    with coefficient_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "row_index",
                "column_index",
                "row_variable",
                "column_variable",
                "coefficient",
                "term_type",
            ]
        )
        for index, value in enumerate(coefficients.linear):
            if value != 0.0:
                writer.writerow(
                    [
                        index,
                        index,
                        variable_names[index],
                        variable_names[index],
                        repr(float(value)),
                        "linear",
                    ]
                )
        for row, column, value in zip(
            coefficients.quadratic_rows,
            coefficients.quadratic_columns,
            coefficients.quadratic_values,
            strict=True,
        ):
            writer.writerow(
                [
                    int(row),
                    int(column),
                    variable_names[int(row)],
                    variable_names[int(column)],
                    repr(float(value)),
                    "quadratic",
                ]
            )

    metadata_path = output_dir / "metadata.json"
    metadata = {
        "schema_version": 1,
        "dataset": dataset,
        "target": target,
        "source_config": source_config,
        "checkpoint": checkpoint_path.as_posix(),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "dimensions": {
            "sequence_length": coefficients.sequence_length,
            "alphabet_size": coefficients.alphabet_size,
            "hidden_units": coefficients.hidden_units,
            "binary_variables": coefficients.binary_variables,
        },
        "variable_order": "visible_position_major_ACGU_then_hidden",
        "energy_convention": "x^T Q x + offset; upper-triangle terms once",
        "offset": coefficients.offset,
        "weight_constraint_kappa": float(problem.weight_constraint),
        "penalty_scale_lambda": coefficients.penalty_scale,
        "max_hiddens": int(problem.max_hiddens),
        "files": {
            "coefficients": coefficient_path.name,
            "variables": variables_path.name,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "coefficients": coefficient_path,
        "variables": variables_path,
        "metadata": metadata_path,
    }


__all__ = ["QuboCoefficients", "build_qubo_coefficients", "write_qubo_input_bundle"]
