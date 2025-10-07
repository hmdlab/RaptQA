from __future__ import annotations

import json
from pathlib import Path

from scripts.analysis.summarize_rapt3_short import build_summary, main as summarize_main


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_summary_extracts_metrics(tmp_path: Path) -> None:
    dot_dir = tmp_path / "dot"
    msa_dir = tmp_path / "msa"
    dot_dir.mkdir()
    msa_dir.mkdir()
    dot_summary = dot_dir / "summary.json"
    msa_summary = msa_dir / "summary.json"
    compare_json = tmp_path / "compare.json"

    _write_json(
        dot_summary,
        {
            "epochs_completed": 10,
            "epoch_metrics": [{"loss_estimate": idx * 0.1} for idx in range(11)],
            "struct_features": {
                "visible_dim": 320,
                "fallback_sequences": 2,
                "dot_bracket_consistency": {
                    "total": 500,
                    "annotated": 480,
                    "unannotated": 20,
                    "match_ratio": 0.96,
                    "coverage_mean": 0.85,
                    "coverage_std": 0.05,
                    "coverage_samples": 480,
                },
            },
        },
    )
    _write_json(
        msa_summary,
        {
            "epochs_completed": 10,
            "epoch_metrics": [{"loss_estimate": idx * 0.2} for idx in range(6)],
            "struct_features": {"visible_dim": 426, "fallback_sequences": 0},
        },
    )
    (dot_summary.parent / "logos").mkdir(parents=True, exist_ok=True)
    _write_json(
        dot_summary.parent / "logos" / "logo_summary.json",
        {
            "sequence_count": 600,
            "matched_sequences": 580,
            "coverage_mean": 0.82,
            "coverage_std": 0.07,
        },
    )
    _write_json(
        compare_json,
        {
            "final_loss_delta": -0.5,
            "visible_dim_delta": -106,
            "samples": {
                "kl_divergence": {
                    "dot_vs_msa": 1.23,
                    "msa_vs_dot": 4.56,
                    "symmetric": 2.895,
                },
                "top_sequences": {
                    "top_n": 50,
                    "overlap_count": 5,
                    "overlap_ratio": 0.1,
                },
                "dot": {"total_count": 500, "unique_sequences": 450},
                "msa": {"total_count": 480, "unique_sequences": 400},
            },
        },
    )

    summary = build_summary(dot_summary, msa_summary, compare_json)
    assert summary["dot"]["visible_dim"] == 320
    assert summary["dot"]["final_loss"] == 1.0
    assert summary["dot"]["dot_bracket_consistency"]["match_ratio"] == 0.96
    assert summary["dot"]["logo_summary"]["matched_sequences"] == 580
    assert summary["msa"]["final_loss"] == 1.0
    assert summary["msa"]["logo_summary"] is None
    assert summary["comparison"]["kl"]["symmetric"] == 2.895
    assert summary["comparison"]["top_sequences"]["overlap_ratio"] == 0.1


def test_cli_writes_output(tmp_path: Path) -> None:
    dot_summary = tmp_path / "dot_summary.json"
    msa_summary = tmp_path / "msa_summary.json"
    compare_json = tmp_path / "compare.json"
    output = tmp_path / "out.json"

    _write_json(dot_summary, {"epoch_metrics": [{"loss_estimate": 0.1}], "struct_features": {}})
    _write_json(msa_summary, {"epoch_metrics": [{"loss_estimate": 0.2}], "struct_features": {}})
    _write_json(compare_json, {"samples": {"kl_divergence": {}, "top_sequences": {}}})

    rc = summarize_main(
        [
            "--dot-summary",
            str(dot_summary),
            "--msa-summary",
            str(msa_summary),
            "--compare-json",
            str(compare_json),
            "--output",
            str(output),
        ]
    )

    assert rc == 0
    assert output.exists()
