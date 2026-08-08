from __future__ import annotations

import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from selex_rbm.qubo.builder import QuboProblem, RbmParameters
from selex_rbm.qubo.export import build_qubo_coefficients, write_qubo_input_bundle


def _problem() -> QuboProblem:
    params = RbmParameters(
        weights=np.array(
            [
                [[0.5], [-0.25]],
                [[1.25], [0.75]],
            ],
            dtype=np.float64,
        ),
        visible_bias=np.array([[0.2, -0.1], [0.4, 0.3]], dtype=np.float64),
        hidden_bias=np.array([0.6], dtype=np.float64),
    )
    return QuboProblem(rbm=params, weight_constraint=2.0, max_hiddens=0)


def test_exported_qubo_matches_rbm_energy_plus_one_hot_penalty() -> None:
    problem = _problem()
    coefficients = build_qubo_coefficients(problem)

    # Variable order is vec(v) followed by h.  This is a valid one-hot state.
    bits = np.array([1, 0, 0, 1, 1], dtype=np.int8)
    v = bits[:4].reshape(2, 2)
    h = bits[4:]
    expected_rbm = -(
        (problem.rbm.visible_bias * v).sum()
        + (problem.rbm.hidden_bias * h).sum()
        + np.einsum("iqj,iq,j->", problem.rbm.weights, v, h)
    )
    assert coefficients.evaluate(bits) == pytest.approx(expected_rbm, abs=1e-12)

    invalid = np.array([1, 1, 0, 0, 1], dtype=np.int8)
    v_invalid = invalid[:4].reshape(2, 2)
    expected_invalid_rbm = -(
        (problem.rbm.visible_bias * v_invalid).sum()
        + (problem.rbm.hidden_bias * invalid[4:]).sum()
        + np.einsum("iqj,iq,j->", problem.rbm.weights, v_invalid, invalid[4:])
    )
    # max(|W|, |b_v|, |b_h|, 1) = 1.25; kappa=2 -> lambda=2.5.
    # Both positions violate one-hot by one, so the penalty is 2 * 2.5.
    assert coefficients.penalty_scale == 2.5
    assert coefficients.evaluate(invalid) == pytest.approx(expected_invalid_rbm + 5.0, abs=1e-12)


def test_exported_qubo_matches_direct_objective_for_every_binary_assignment() -> None:
    problem = _problem()
    coefficients = build_qubo_coefficients(problem)

    variable_count = coefficients.binary_variables
    visible_count = coefficients.sequence_length * coefficients.alphabet_size
    for assignment in product((0, 1), repeat=variable_count):
        bits = np.asarray(assignment, dtype=np.int8)
        visible = bits[:visible_count].reshape(
            coefficients.sequence_length, coefficients.alphabet_size
        )
        hidden = bits[visible_count:]
        rbm_energy = -(
            (problem.rbm.visible_bias * visible).sum()
            + (problem.rbm.hidden_bias * hidden).sum()
            + np.einsum("iqj,iq,j->", problem.rbm.weights, visible, hidden)
        )
        one_hot_penalty = coefficients.penalty_scale * np.square(visible.sum(axis=1) - 1).sum()

        assert coefficients.evaluate(bits) == pytest.approx(rbm_energy + one_hot_penalty, abs=1e-12)

    assert coefficients.offset == pytest.approx(
        coefficients.sequence_length * coefficients.penalty_scale, abs=1e-12
    )


def test_qubo_bundle_is_deterministic_and_self_describing(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint identity fixture")

    output = write_qubo_input_bundle(
        _problem(),
        output_dir=tmp_path / "bundle",
        dataset="TEST",
        target="test target",
        checkpoint_path=checkpoint,
        source_config="config/reference/qubo_test.toml",
    )

    assert set(output) == {"coefficients", "variables", "metadata"}
    with output["metadata"].open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["schema_version"] == 1
    assert metadata["variable_order"] == "visible_position_major_ACGU_then_hidden"
    assert metadata["energy_convention"] == "x^T Q x + offset; upper-triangle terms once"
    assert metadata["dimensions"] == {
        "sequence_length": 2,
        "alphabet_size": 2,
        "hidden_units": 1,
        "binary_variables": 5,
    }
    assert metadata["checkpoint_sha256"]

    with output["variables"].open(newline="", encoding="utf-8") as handle:
        variables = list(csv.DictReader(handle))
    assert [row["name"] for row in variables] == ["v_1_A", "v_1_C", "v_2_A", "v_2_C", "h_1"]

    with output["coefficients"].open(newline="", encoding="utf-8") as handle:
        rows_first = list(csv.DictReader(handle))
    write_qubo_input_bundle(
        _problem(),
        output_dir=tmp_path / "bundle",
        dataset="TEST",
        target="test target",
        checkpoint_path=checkpoint,
        source_config="config/reference/qubo_test.toml",
    )
    with output["coefficients"].open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == rows_first
