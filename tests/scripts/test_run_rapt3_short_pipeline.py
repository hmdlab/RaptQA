from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pipeline.run_rapt3_short_pipeline import main as pipeline_main


def test_pipeline_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    compare_output = tmp_path / "compare.json"
    args = [
        "--dot-summary",
        "dot_summary.json",
        "--msa-summary",
        "msa_summary.json",
        "--compare-output",
        str(compare_output),
        "--dot-samples",
        "dot_samples.csv",
        "--msa-samples",
        "msa_samples.csv",
        "--annealer-config",
        "annealer_config.toml",
        "--annealer-solver-modes",
        "simulated",
        "--annealer-output-root",
        str(tmp_path / "annealer"),
        "--annealer-top-k",
        "10",
        "--annealer-num-solves",
        "5",
        "--annealer-timeout-ms",
        "500",
        "--annealer-ignore-failures",
        "--dry-run",
    ]

    assert pipeline_main(args) == 0
    captured = capsys.readouterr().out
    assert "compare_struct_modes" in captured
    assert "run_annealer_sampling.py" in captured
    assert not compare_output.exists()


def test_pipeline_auto_paths(tmp_path: Path) -> None:
    dot_root = tmp_path / "dot"
    msa_root = tmp_path / "msa"
    for root in (dot_root, msa_root):
        (root / "reports").mkdir(parents=True)
        (root / "samples" / "20251006").mkdir(parents=True)
        (root / "reports" / "summary.json").write_text("{}", encoding="utf-8")
        (root / "samples" / "20251006" / "sample.csv").write_text("sequence,count\nAAAAA,1\n", encoding="utf-8")

    args = [
        "--auto-dot-root",
        str(dot_root),
        "--auto-msa-root",
        str(msa_root),
        "--auto-output-dir",
        str(tmp_path / "out"),
        "--auto-output-name",
        "auto_summary.json",
        "--dry-run",
    ]

    assert pipeline_main(args) == 0
    expect_output = tmp_path / "out" / "auto_summary.json"
    assert not expect_output.exists()
