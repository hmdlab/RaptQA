from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Skip entire module if dimod is not available (optional dependency)
pytest.importorskip("dimod", reason="dimod required for annealer backend tests")

from scripts.analysis import compare_sqbm_annealer_backends as csab


def test_infer_datasets_from_sqbm_directory(tmp_path: Path) -> None:
    sqbm_dir = tmp_path / "sqbm_solutions"
    sqbm_dir.mkdir(parents=True, exist_ok=True)
    (sqbm_dir / "RAPT3_qubo_solutions_20260101_000000.csv").write_text("", encoding="utf-8")
    (sqbm_dir / "RAPT1_qubo_solutions_20260101_000000.csv").write_text("", encoding="utf-8")
    (sqbm_dir / "notes.txt").write_text("ignore", encoding="utf-8")

    datasets = csab.infer_datasets(tmp_path, None)

    assert datasets == ["RAPT1", "RAPT3"]


def test_parse_weight_constraints_and_num_solves(tmp_path: Path) -> None:
    provenance = tmp_path / "PROVENANCE.md"
    provenance.write_text(
        "\n".join(
            [
                "RAPT1",
                "  source: artifacts/..._ep19999_ns1000/wc2/qubo_solutions.csv",
                "RAPT3",
                "  source: artifacts/..._ep19999_ns200/wc1/qubo_solutions.csv",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    constraints = csab._load_weight_constraints(tmp_path)
    solves = csab._load_num_solves(tmp_path)

    assert constraints == {"RAPT1": 2.0, "RAPT3": 1.0}
    assert solves == {"RAPT1": 1000, "RAPT3": 200}


def test_load_sqbm_ranking_parses_and_deduplicates(tmp_path: Path) -> None:
    sqbm_dir = tmp_path / "sqbm_solutions"
    sqbm_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "1": {"objective": -2.0, "sequence": "ACGU"},
            "2": {"objective": -1.0, "sequence": "UGCA"},
            "3": {"objective": -2.5, "sequence": "ACGU"},
            "4": {"objective": "nan", "sequence": "AAAA"},
        }
    )
    csv_path = sqbm_dir / "RAPT3_qubo_solutions_20260101_000000.csv"
    frame.to_csv(csv_path, encoding="utf-8")

    found_path, ranked, sample_count = csab._load_sqbm_ranking(tmp_path, "RAPT3")

    assert found_path == csv_path
    assert sample_count == 3
    assert ranked == [("ACGU", -2.5), ("UGCA", -1.0)]


def test_build_rank_dataframe_aligns_methods() -> None:
    rankings = {
        "sqbm": [("AAA", -3.0), ("AAC", -2.5)],
        "fixstars": [("AAA", -2.8)],
        "fujitsu-da-local": [("AAC", -2.7), ("AAA", -2.6), ("AAG", -2.2)],
    }

    frame = csab.build_rank_dataframe(rankings=rankings, top_k=4)

    assert list(frame.columns) == ["rank", "sqbm", "fixstars", "fujitsu-da-local"]
    assert frame.loc[0, "rank"] == 1
    assert frame.loc[0, "sqbm"] == -3.0
    assert frame.loc[1, "sqbm"] == -2.5
    assert pd.isna(frame.loc[3, "sqbm"])
    assert pd.isna(frame.loc[1, "fixstars"])


def test_num_solves_batches_for_fujitsu_local() -> None:
    batches = csab._num_solves_batches("fujitsu-da-local", 10_000)
    assert batches == [1024] * 9 + [784]


def test_num_solves_batches_non_fujitsu_unchanged() -> None:
    assert csab._num_solves_batches("fixstars", 10_000) == [10_000]


def test_collect_inputs_weight_constraint_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    csv_path = tmp_path / "sqbm.csv"
    csv_path.write_text("dummy\n", encoding="utf-8")
    checkpoint_path = tmp_path / "checkpoint_epoch_19999.pth"
    checkpoint_path.write_text("dummy\n", encoding="utf-8")

    monkeypatch.setattr(
        csab,
        "_load_sqbm_ranking",
        lambda _model_data_dir, _dataset: (csv_path, [("ACGU", -1.23)], 10),
    )
    monkeypatch.setattr(csab, "_find_checkpoint", lambda _model_data_dir, _dataset: checkpoint_path)

    inputs = csab._collect_inputs(
        model_data_dir=tmp_path,
        dataset="RAPT1",
        constraints={"RAPT1": 2.0},
        solves={"RAPT1": 1000},
        top_k_override=5,
        num_solves_override=1,
        weight_constraint_override=0.75,
    )

    assert inputs.weight_constraint == 0.75
    assert inputs.top_k == 5
    assert inputs.num_solves == 1
