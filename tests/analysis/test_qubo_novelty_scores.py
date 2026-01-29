from __future__ import annotations

import random

import numpy as np
import pytest

from selex_rbm.analysis.qubo_metrics import _novelty_scores


def _novelty_scores_naive(generated: list[str], reference: list[str]) -> list[int]:
    # Replicates the original loop semantics for characterisation.
    from rapidfuzz.distance import Levenshtein

    if not generated:
        return []
    reference_set = list(dict.fromkeys(reference))
    scores: list[int] = []
    for seq in generated:
        seq_u = seq.upper().replace("T", "U")
        if not reference_set:
            scores.append(0)
            continue
        distances = (Levenshtein.distance(seq_u, ref) for ref in reference_set)
        scores.append(int(min(distances)))
    return scores


def test_novelty_scores_empty_reference_returns_zeros() -> None:
    generated = ["ACGU", "UUUU", "ACGT"]
    assert _novelty_scores(generated, []) == [0, 0, 0]


def test_novelty_scores_normalises_case_and_t_to_u() -> None:
    # "ACGT" should be treated as "ACGU" after normalisation.
    generated = ["acgu", "ACGT", "ACGA"]
    reference = ["ACGU", "ACGA"]
    out = _novelty_scores(generated, reference)
    assert out == [0, 0, 0]


@pytest.mark.parametrize("n_gen,n_ref", [(10, 12), (20, 15)])
def test_novelty_scores_matches_naive_small_random(n_gen: int, n_ref: int) -> None:
    rng = random.Random(0)
    alphabet = "ACGU"

    def make_seq(L: int = 8) -> str:
        # Include some "T" to exercise normalisation path.
        seq = "".join(rng.choices(alphabet + "T", k=L))
        return seq

    generated = [make_seq() for _ in range(n_gen)]
    reference = [make_seq() for _ in range(n_ref)]

    expect = _novelty_scores_naive(generated, reference)
    got = _novelty_scores(generated, reference)

    assert np.array_equal(np.asarray(got), np.asarray(expect))
