import numpy as np

from selex_rbm.qubo.postprocess import (
    ReferenceSequences,
    annotate_nearest_neighbours,
)
from selex_rbm.qubo.solvers import QuboSolution


def _make_solution(seq: str) -> QuboSolution:
    return QuboSolution(
        sequence=seq,
        objective=0.0,
        h_bits=np.array([0], dtype=int),
        contributions=np.array([0.0], dtype=float),
    )


def test_annotate_nearest_neighbours_returns_sorted_neighbours():
    solutions = [_make_solution("AAAA"), _make_solution("CCCC")]
    reference_sequences = ["AAAT", "AAAG", "GGGG", "CCCC", "CCCA"]
    rank_map = {seq: idx for idx, seq in enumerate(reference_sequences, start=1)}
    count_map = {seq: float(10 - idx) for idx, seq in enumerate(reference_sequences)}
    reference = ReferenceSequences(
        sequences=reference_sequences,
        rank_map=rank_map,
        count_map=count_map,
    )

    annotate_nearest_neighbours(solutions, reference, near_k=2)

    assert [n["seq"] for n in solutions[0].nearest] == ["AAAT", "AAAG"]
    assert [n["seq"] for n in solutions[1].nearest] == ["CCCC", "CCCA"]


def test_annotate_nearest_neighbours_chunks_cdist(monkeypatch):
    chunk_calls: list[int] = []

    def fake_cdist(queries, choices, **kwargs):
        chunk_calls.append(len(choices))
        distances = np.arange(len(choices), dtype=np.uint16)
        return distances.reshape(1, -1)

    monkeypatch.setenv("SELEX_RBM_QUBO_CDIST_CHUNK", "4")
    monkeypatch.setattr("selex_rbm.qubo.postprocess.cdist", fake_cdist)

    solutions = [_make_solution("AAAA")]
    reference_sequences = [f"SEQ{i:02d}" for i in range(10)]
    rank_map = {seq: idx for idx, seq in enumerate(reference_sequences, start=1)}
    count_map = {seq: 1.0 for seq in reference_sequences}
    reference = ReferenceSequences(
        sequences=reference_sequences,
        rank_map=rank_map,
        count_map=count_map,
    )

    annotate_nearest_neighbours(solutions, reference, near_k=1)

    assert chunk_calls, "cdist should be invoked"
    assert max(chunk_calls) <= 4
    assert solutions[0].nearest
