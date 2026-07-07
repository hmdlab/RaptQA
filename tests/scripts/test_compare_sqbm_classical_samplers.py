from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Skip entire module if dimod is not available (optional dependency)
pytest.importorskip("dimod", reason="dimod required for classical sampler tests")

from scripts.analysis import compare_sqbm_classical_samplers as cscs
from selex_rbm.qubo.builder import RbmParameters


def test_infer_datasets_from_sqbm_directory(tmp_path: Path) -> None:
    sqbm_dir = tmp_path / "sqbm_solutions"
    sqbm_dir.mkdir(parents=True, exist_ok=True)
    (sqbm_dir / "RAPT3_qubo_solutions_20260101_000000.csv").write_text("", encoding="utf-8")
    (sqbm_dir / "RAPT1_qubo_solutions_20260101_000000.csv").write_text("", encoding="utf-8")
    (sqbm_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    datasets = cscs.infer_datasets(tmp_path, None)

    assert datasets == ["RAPT1", "RAPT3"]


def test_rank_sequences_by_energy_deduplicates_and_sorts() -> None:
    params = RbmParameters(
        weights=np.zeros((2, 4, 2), dtype=np.float64),
        visible_bias=np.array(
            [
                [3.0, 1.0, 0.0, 0.0],  # A,C,G,U
                [0.0, 2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        hidden_bias=np.array([-1.0, -1.0], dtype=np.float64),
    )

    ranked = cscs.rank_sequences_by_energy(
        params=params,
        sequences=["CG", "AC", "CG", "AG"],
        top_k=3,
    )

    assert [seq for seq, _ in ranked] == ["AC", "AG", "CG"]
    assert ranked[0][1] < ranked[1][1] < ranked[2][1]


def test_build_rank_dataframe_aligns_methods() -> None:
    rankings = {
        "sqbm": [("AAA", -3.0), ("AAC", -2.5)],
        "neal": [("AAA", -2.8)],
        "ptemcee": [("AAC", -2.7), ("AAA", -2.6), ("AAG", -2.2)],
    }

    frame = cscs.build_rank_dataframe(rankings=rankings, top_k=4)

    assert list(frame.columns) == ["rank", "sqbm", "neal", "ptemcee"]
    assert frame.loc[0, "rank"] == 1
    assert frame.loc[0, "sqbm"] == -3.0
    assert frame.loc[1, "sqbm"] == -2.5
    assert pd.isna(frame.loc[3, "sqbm"])
    assert pd.isna(frame.loc[1, "neal"])
