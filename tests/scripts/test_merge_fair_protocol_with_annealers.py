from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Skip entire module if dimod is not available (optional dependency)
pytest.importorskip("dimod", reason="dimod required for merge tests")

from scripts.analysis import merge_fair_protocol_with_annealers as merge


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def test_build_minima_and_rank_tables(tmp_path: Path) -> None:
    fair_dir = tmp_path / "fair"
    annealer_root = tmp_path / "annealers"
    fixstars_root = annealer_root / "fixstars_run"

    _write_csv(
        fair_dir / "method_summary.csv",
        [
            {
                "dataset": "RAPT1",
                "method": "neal",
                "n_seeds": 10,
                "min_energy_mean": -1.0,
                "min_energy_std": 0.1,
                "min_energy_median": -1.0,
                "gap_to_sqbm_mean": 0.5,
                "gap_to_sqbm_std": 0.1,
                "elapsed_sec_mean": 1.0,
                "elapsed_sec_std": 0.1,
                "elapsed_vs_sqbm_budget_mean": 0.001,
                "elapsed_vs_sqbm_budget_std": 0.0,
                "sqbm_min_energy": -1.5,
                "sqbm_nominal_sec": 10000.0,
            },
            {
                "dataset": "RAPT1",
                "method": "ptemcee",
                "n_seeds": 10,
                "min_energy_mean": -0.8,
                "min_energy_std": 0.2,
                "min_energy_median": -0.8,
                "gap_to_sqbm_mean": 0.7,
                "gap_to_sqbm_std": 0.2,
                "elapsed_sec_mean": 2.0,
                "elapsed_sec_std": 0.2,
                "elapsed_vs_sqbm_budget_mean": 0.002,
                "elapsed_vs_sqbm_budget_std": 0.0,
                "sqbm_min_energy": -1.5,
                "sqbm_nominal_sec": 10000.0,
            },
        ],
    )
    _write_csv(
        fair_dir / "RAPT1" / "rank_energy_stats.csv",
        [
            {
                "rank": 1,
                "sqbm": -1.5,
                "neal_median": -1.0,
                "neal_q25": -1.1,
                "neal_q75": -0.9,
                "neal_mean": -1.0,
                "neal_std": 0.1,
                "neal_n": 10,
                "ptemcee_median": -0.8,
                "ptemcee_q25": -0.9,
                "ptemcee_q75": -0.7,
                "ptemcee_mean": -0.8,
                "ptemcee_std": 0.2,
                "ptemcee_n": 10,
            },
            {
                "rank": 2,
                "sqbm": -1.4,
                "neal_median": -0.9,
                "neal_q25": -1.0,
                "neal_q75": -0.8,
                "neal_mean": -0.9,
                "neal_std": 0.1,
                "neal_n": 10,
                "ptemcee_median": -0.7,
                "ptemcee_q25": -0.8,
                "ptemcee_q75": -0.6,
                "ptemcee_mean": -0.7,
                "ptemcee_std": 0.2,
                "ptemcee_n": 10,
            },
        ],
    )

    da_dir = annealer_root / "abciq_da_numrun1000_RAPT1_20260220_000000"
    _write_csv(
        da_dir / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fujitsu-da-local": -2.2,
            }
        ],
    )
    _write_csv(
        da_dir / "RAPT1" / "energies_by_rank.csv",
        [
            {"rank": 1, "sqbm": -1.5, "fujitsu-da-local": -2.2},
            {"rank": 2, "sqbm": -1.4, "fujitsu-da-local": -2.1},
        ],
    )

    _write_csv(
        fixstars_root / "qubo" / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fixstars-qubo": -1.8,
            }
        ],
    )
    _write_csv(
        fixstars_root / "qubo" / "RAPT1" / "energies_by_rank.csv",
        [
            {"rank": 1, "sqbm": -1.5, "fixstars-qubo": -1.8},
            {"rank": 2, "sqbm": -1.4, "fixstars-qubo": -1.7},
        ],
    )

    _write_csv(
        fixstars_root / "pubo" / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fixstars-pubo": -1.9,
            }
        ],
    )
    _write_csv(
        fixstars_root / "pubo" / "RAPT1" / "energies_by_rank.csv",
        [
            {"rank": 1, "sqbm": -1.5, "fixstars-pubo": -1.9},
            {"rank": 2, "sqbm": -1.4, "fixstars-pubo": -1.8},
        ],
    )

    _write_csv(
        fixstars_root / "constraint" / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fixstars-constraint": -2.0,
            }
        ],
    )
    _write_csv(
        fixstars_root / "constraint" / "RAPT1" / "energies_by_rank.csv",
        [
            {"rank": 1, "sqbm": -1.5, "fixstars-constraint": -2.0},
            {"rank": 2, "sqbm": -1.4, "fixstars-constraint": -1.9},
        ],
    )

    for ns, pattern, values in [
        (
            1,
            "fixstars_preview_ns1_20260220_010000",
            {
                "constraint": -1.63,
            },
        ),
        (
            10,
            "fixstars_ns10_20260220_020000",
            {
                "constraint": -1.73,
            },
        ),
        (
            100,
            "fixstars_ns100_20260220_030000",
            {
                "constraint": -1.83,
            },
        ),
    ]:
        mode = "constraint"
        method = f"fixstars-{mode}"
        _write_csv(
            annealer_root / pattern / mode / "summary.csv",
            [
                {
                    "dataset": "RAPT1",
                    "weight_constraint": 2.0,
                    "top_k": 1000,
                    "num_solves": ns,
                    f"min_{method}": values[mode],
                }
            ],
        )
        _write_csv(
            annealer_root / pattern / mode / "RAPT1" / "energies_by_rank.csv",
            [
                {"rank": 1, method: values[mode]},
                {"rank": 2, method: values[mode] + 0.1},
            ],
        )

    sqbm_extra_methods = merge._sqbm_extra_methods([10, 100, 10000])
    da_dirs_by_method = merge._discover_da_dirs_by_solves(
        annealer_root,
        ["RAPT1"],
        da_solves=[1000],
    )
    da_methods = merge._ordered_da_methods(da_dirs_by_method)
    fixstars_method = "fixstars-constraint"
    fixstars_extra_methods = merge._fixstars_extra_methods(fixstars_method, [1, 10, 100])
    fixstars_extra_dirs = merge._discover_fixstars_extra_dirs(
        annealer_root,
        datasets=["RAPT1"],
        fixstars_mode="constraint",
        fixstars_extra_solves=[1, 10, 100],
    )
    method_base_solves = {"sqbm": 1000, fixstars_method: 1000}
    sqbm_methods = merge._sorted_methods_by_ns(
        ["sqbm", *sqbm_extra_methods],
        sqbm_base_solves=1000,
        method_base_solves=method_base_solves,
    )
    fixstars_methods = merge._sorted_methods_by_ns(
        [fixstars_method, *fixstars_extra_methods],
        sqbm_base_solves=1000,
        method_base_solves=method_base_solves,
    )
    method_order = merge._build_method_order(
        sqbm_methods=sqbm_methods,
        da_methods=da_methods,
        fixstars_methods=fixstars_methods,
    )
    minima = merge._build_minima_table(
        datasets=["RAPT1"],
        fair_summary=pd.read_csv(fair_dir / "method_summary.csv"),
        sqbm_extra_methods=sqbm_extra_methods,
        sqbm_extra_dirs={},
        da_methods=da_methods,
        da_dirs_by_method=da_dirs_by_method,
        fixstars_method=fixstars_method,
        fixstars_extra_methods=fixstars_extra_methods,
        fixstars_extra_dirs=fixstars_extra_dirs,
        fixstars_root=fixstars_root,
        method_order=method_order,
    )

    assert minima.loc[0, "sqbm"] == -1.5
    assert minima.loc[0, "neal"] == -1.0
    assert minima.loc[0, "ptemcee"] == -0.8
    assert minima.loc[0, "fujitsu-da-ns1000"] == -2.2
    assert minima.loc[0, "fixstars-constraint"] == -2.0
    assert minima.loc[0, "fixstars-constraint-ns1"] == -1.63
    assert minima.loc[0, "fixstars-constraint-ns10"] == -1.73
    assert minima.loc[0, "fixstars-constraint-ns100"] == -1.83

    rank = merge._build_rank_table(
        dataset="RAPT1",
        fair_dir=fair_dir,
        fair_rank_mode="median",
        sqbm_extra_methods=sqbm_extra_methods,
        sqbm_extra_dirs={},
        da_methods=da_methods,
        da_dirs_by_method=da_dirs_by_method,
        fixstars_method=fixstars_method,
        fixstars_extra_methods=fixstars_extra_methods,
        fixstars_extra_dirs=fixstars_extra_dirs,
        fixstars_root=fixstars_root,
    )
    assert list(rank.columns) == [
        "rank",
        "sqbm",
        "neal",
        "ptemcee",
        "sqbm-ns10",
        "sqbm-ns100",
        "sqbm-ns10000",
        "fujitsu-da-ns1000",
        "fixstars-constraint",
        "fixstars-constraint-ns1",
        "fixstars-constraint-ns10",
        "fixstars-constraint-ns100",
    ]
    assert rank.loc[0, "fixstars-constraint"] == -2.0
    assert rank.loc[0, "fixstars-constraint-ns1"] == -1.63
    assert rank.loc[1, "fixstars-constraint-ns100"] == -1.73
    assert pd.isna(rank.loc[0, "sqbm-ns10"])


def test_discover_da_dirs_filters_by_num_solves(tmp_path: Path) -> None:
    annealer_root = tmp_path / "annealers"
    full_dir = annealer_root / "abciq_da_numrun1000_RAPT1_20260220_101717"
    preview_dir = annealer_root / "abciq_da_numrun1000_RAPT1_preview_ns1_20260220_124942"

    _write_csv(
        full_dir / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fujitsu-da-local": -2.0,
            }
        ],
    )
    _write_csv(
        preview_dir / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 1,
                "min_sqbm": -1.5,
                "min_fujitsu-da-local": -1.6,
            }
        ],
    )

    selected_full = merge._discover_da_dirs(
        annealer_root,
        ["RAPT1"],
        num_solves=1000,
    )
    assert selected_full["RAPT1"] == full_dir

    selected_preview = merge._discover_da_dirs(
        annealer_root,
        ["RAPT1"],
        num_solves=1,
    )
    assert selected_preview["RAPT1"] == preview_dir


def test_discover_da_dirs_prefers_consistent_energy_scale(tmp_path: Path) -> None:
    annealer_root = tmp_path / "annealers"
    good_dir = annealer_root / "abciq_da_numrun1000_RAPT1_20260220_010000"
    bad_dir = annealer_root / "abciq_da_numrun1000_RAPT1_20260220_020000"

    _write_csv(
        good_dir / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fujitsu-da-local": -2.0,
            }
        ],
    )
    _write_csv(
        bad_dir / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 1000,
                "min_sqbm": -1.5,
                "min_fujitsu-da-local": -20.0,
            }
        ],
    )

    found = merge._discover_da_dirs_by_solves(
        annealer_root,
        ["RAPT1"],
        da_solves=[1000],
    )
    assert found["fujitsu-da-ns1000"]["RAPT1"] == good_dir


def test_discover_sqbm_extra_dirs(tmp_path: Path) -> None:
    annealer_root = tmp_path / "annealers"
    ns10 = annealer_root / "abciq_sqbm_numrun10_RAPT1_20260220_010000"
    ns100 = annealer_root / "abciq_sqbm_numrun100_RAPT1_20260220_010100"
    _write_csv(
        ns10 / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 10,
                "min_sqbm": -1.55,
            }
        ],
    )
    _write_csv(
        ns100 / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "weight_constraint": 2.0,
                "top_k": 1000,
                "num_solves": 100,
                "min_sqbm": -1.60,
            }
        ],
    )

    found = merge._discover_sqbm_extra_dirs(
        annealer_root,
        ["RAPT1"],
        sqbm_extra_solves=[10, 100, 10000],
    )
    assert found["sqbm-ns10"]["RAPT1"] == ns10
    assert found["sqbm-ns100"]["RAPT1"] == ns100
    assert "RAPT1" not in found["sqbm-ns10000"]


def test_discover_fixstars_extra_dirs(tmp_path: Path) -> None:
    annealer_root = tmp_path / "annealers"
    bad_ns10 = annealer_root / "fixstars_ns10_20260220_010000" / "qubo"
    good_ns10 = annealer_root / "fixstars_ns10_20260220_020000" / "qubo"
    good_ns1 = annealer_root / "fixstars_preview_ns1_20260220_030000" / "qubo"
    good_ns100_root = annealer_root / "fixstars_ns100_20260220_040000"

    _write_csv(
        bad_ns10 / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 1,
                "min_fixstars-qubo": -1.0,
            }
        ],
    )
    _write_csv(
        good_ns10 / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 10,
                "min_fixstars-qubo": -2.0,
            }
        ],
    )
    _write_csv(
        good_ns1 / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 1,
                "min_fixstars-qubo": -3.0,
            }
        ],
    )
    _write_csv(
        good_ns100_root / "summary.csv",
        [
            {
                "dataset": "RAPT1",
                "num_solves": 100,
                "min_fixstars-qubo": -4.0,
            }
        ],
    )

    found = merge._discover_fixstars_extra_dirs(
        annealer_root,
        datasets=["RAPT1"],
        fixstars_mode="qubo",
        fixstars_extra_solves=[1, 10, 100],
    )
    assert found["fixstars-qubo-ns10"]["RAPT1"] == good_ns10
    assert found["fixstars-qubo-ns1"]["RAPT1"] == good_ns1
    assert found["fixstars-qubo-ns100"]["RAPT1"] == good_ns100_root


def test_rank_plot_groups_split_rapt3_rapt4() -> None:
    groups = merge._rank_plot_groups(["RAPT3", "RAPT4"])
    assert groups == [
        ("rapt3", ["RAPT3"]),
        ("rapt4", ["RAPT4"]),
    ]


def test_rank_plot_groups_keeps_other_datasets() -> None:
    groups = merge._rank_plot_groups(["RAPT3", "RAPT2", "CUSTOM-A"])
    assert groups == [
        ("rapt3", ["RAPT3"]),
        ("rapt2", ["RAPT2"]),
        ("custom_a", ["CUSTOM-A"]),
    ]


def test_available_methods_skip_all_nan_columns() -> None:
    minima = pd.DataFrame(
        [
            {
                "dataset": "RAPT1",
                "sqbm": -1.0,
                "neal": -0.8,
                "ptemcee": -0.7,
                "fujitsu-da-ns1000": -1.2,
                "fixstars-constraint-ns1": -1.1,
                "fixstars-constraint-ns10": float("nan"),
                "gap_neal": 0.2,
                "gap_ptemcee": 0.3,
                "gap_fujitsu-da-ns1000": -0.2,
                "gap_fixstars-constraint-ns1": -0.1,
                "gap_fixstars-constraint-ns10": float("nan"),
            }
        ]
    )
    methods_order = [
        "sqbm",
        "neal",
        "ptemcee",
        "fujitsu-da-ns1000",
        "fixstars-constraint-ns1",
        "fixstars-constraint-ns10",
    ]

    minima_methods = merge._available_minima_methods(minima, methods_order)
    gap_methods = merge._available_gap_methods(minima, methods_order)

    assert "neal" in minima_methods
    assert "ptemcee" in minima_methods
    assert "fujitsu-da-ns1000" in minima_methods
    assert "fixstars-constraint-ns1" in minima_methods
    assert "fixstars-constraint-ns10" not in minima_methods

    assert "neal" in gap_methods
    assert "ptemcee" in gap_methods
    assert "fujitsu-da-ns1000" in gap_methods
    assert "fixstars-constraint-ns1" in gap_methods
    assert "fixstars-constraint-ns10" not in gap_methods


def test_method_label_includes_fixstars_ns() -> None:
    assert merge._method_label("fixstars-constraint-ns1", sqbm_base_solves=1000) == "Fixstars ns=1"
    assert (
        merge._method_label("fixstars-constraint-ns10", sqbm_base_solves=1000) == "Fixstars ns=10"
    )
    assert (
        merge._method_label("fixstars-constraint-ns100", sqbm_base_solves=1000) == "Fixstars ns=100"
    )


def test_sorted_methods_by_ns_orders_ascending() -> None:
    method_base_solves = {"sqbm": 1000, "fixstars-constraint": 1000}
    assert merge._sorted_methods_by_ns(
        ["sqbm", "sqbm-ns10", "sqbm-ns1", "sqbm-ns100"],
        sqbm_base_solves=1000,
        method_base_solves=method_base_solves,
    ) == ["sqbm-ns1", "sqbm-ns10", "sqbm-ns100", "sqbm"]
    assert merge._sorted_methods_by_ns(
        [
            "fixstars-constraint",
            "fixstars-constraint-ns100",
            "fixstars-constraint-ns1",
            "fixstars-constraint-ns10",
        ],
        sqbm_base_solves=1000,
        method_base_solves=method_base_solves,
    ) == [
        "fixstars-constraint-ns1",
        "fixstars-constraint-ns10",
        "fixstars-constraint-ns100",
        "fixstars-constraint",
    ]


def test_same_ns_uses_same_linestyle_across_solvers() -> None:
    method_base_solves = {"sqbm": 1000, "fixstars-constraint": 1000}
    by_ns = {
        1: ["sqbm-ns1", "fujitsu-da-ns1", "fixstars-constraint-ns1"],
        10: ["sqbm-ns10", "fujitsu-da-ns10", "fixstars-constraint-ns10"],
        100: ["sqbm-ns100", "fujitsu-da-ns100", "fixstars-constraint-ns100"],
        1000: ["sqbm", "fujitsu-da-ns1000", "fixstars-constraint"],
    }
    for ns, methods in by_ns.items():
        styles = set()
        for method in methods:
            parsed = merge._method_num_solves(
                method,
                sqbm_base_solves=1000,
                method_base_solves=method_base_solves,
            )
            assert parsed == ns
            styles.add(str(merge._linestyle_for_ns(parsed)))
        assert len(styles) == 1
