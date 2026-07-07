from __future__ import annotations

import pandas as pd

from selex_rbm.preprocess.filtering import (
    SequenceFilterConfig,
    filter_sequences,
)


def test_filter_sequences(tmp_path):
    data = {
        "solution_a": ["AAAU", 0.1, "AAA", 0, 1],
        "solution_b": ["UUUU", 0.2, "GGG", 3, 2],
        "solution_c": ["CCCU", 0.3, "CCC", 5, 3],
    }
    index = ["sequence", "objective", "nearest1_seq", "dist1", "orig_rank1"]
    df = pd.DataFrame(data, index=index)
    input_csv = tmp_path / "qubo.csv"
    df.to_csv(input_csv)

    cfg = SequenceFilterConfig(
        input_csv=input_csv,
        exclude_dist_zero=True,
        initial_sequence_index=1,
        distance_threshold=4,
        output_filename="filtered.csv",
        output_dir=tmp_path,
    )

    output_path = filter_sequences(cfg)
    result = pd.read_csv(output_path)

    assert len(result) >= 1
    assert {"Solution_ID", "Sequence"}.issubset(result.columns)
