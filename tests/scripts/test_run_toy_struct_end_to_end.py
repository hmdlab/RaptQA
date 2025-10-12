from __future__ import annotations

from pathlib import Path

from scripts.pipeline.run_toy_struct_end_to_end import main as pipeline_main


def test_dry_run_produces_summary(tmp_path: Path) -> None:
    truth_csv = tmp_path / "truth.csv"
    truth_csv.write_text(
        "Aptamer_sequence,read_counts\n"
        "AAAAA,0.0\n"
        "AAAAC,0.0\n",
        encoding="utf-8",
    )

    rc = pipeline_main(
        [
            "--mode",
            "dot=config/tests/toy_struct_dot_bracket.toml",
            "--output-root",
            str(tmp_path / "out"),
            "--truth-round",
            str(truth_csv),
            "--dry-run",
            "--num-samples",
            "100",
            "--top-n",
            "5",
        ]
    )
    assert rc == 0
    summary = tmp_path / "out" / "summary.json"
    assert summary.exists()
