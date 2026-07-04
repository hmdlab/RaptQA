from __future__ import annotations

import sys
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.pipeline.run_rapt3_short_pipeline as pipeline_module

pipeline_main = pipeline_module.main


def test_pipeline_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    compare_output = tmp_path / "compare.json"
    struct_dot = tmp_path / "struct_dot"
    struct_msa = tmp_path / "struct_msa"
    for directory in (struct_dot, struct_msa):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text("{}", encoding="utf-8")

    def _write_summary(path: Path, manifest: Path) -> None:
        payload = {
            "struct_features": {
                "visible_dim": 0,
                "fallback_sequences": 0,
                "sequence_length": 5,
                "cache_manifest": str(manifest),
                "input_files": [str(tmp_path / "data" / "counts.csv")],
            }
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    dot_summary = tmp_path / "dot_summary.json"
    msa_summary = tmp_path / "msa_summary.json"
    _write_summary(dot_summary, struct_dot / "manifest.json")
    _write_summary(msa_summary, struct_msa / "manifest.json")

    dot_samples = tmp_path / "dot_samples.csv"
    msa_samples = tmp_path / "msa_samples.csv"
    dot_samples.write_text("sequence,count\nA,1\n", encoding="utf-8")
    msa_samples.write_text("sequence,count\nA,1\n", encoding="utf-8")

    args = [
        "--dot-summary",
        str(dot_summary),
        "--msa-summary",
        str(msa_summary),
        "--compare-output",
        str(compare_output),
        "--dot-samples",
        str(dot_samples),
        "--msa-samples",
        str(msa_samples),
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
    assert "[logos:dot]" in captured
    assert "[logos:msa]" in captured
    assert not compare_output.exists()


def test_pipeline_auto_paths(tmp_path: Path) -> None:
    dot_root = tmp_path / "dot"
    msa_root = tmp_path / "msa"
    for root in (dot_root, msa_root):
        (root / "reports").mkdir(parents=True)
        (root / "samples" / "20251006").mkdir(parents=True)
        manifest_dir = root / "struct"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / "manifest.json"
        manifest_path.write_text("{}", encoding="utf-8")
        summary_payload = {
            "struct_features": {
                "visible_dim": 0,
                "fallback_sequences": 0,
                "sequence_length": 5,
                "cache_manifest": str(manifest_path),
                "input_files": [str(tmp_path / "data" / "counts.csv")],
            }
        }
        (root / "reports" / "summary.json").write_text(
            json.dumps(summary_payload), encoding="utf-8"
        )
        (root / "samples" / "20251006" / "sample.csv").write_text(
            "sequence,count\nAAAAA,1\n", encoding="utf-8"
        )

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


def test_pipeline_skips_logo_generation_when_script_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(pipeline_module, "LOGO_SCRIPT", tmp_path / "missing_logo_script.py")

    def _write_summary(path: Path, manifest: Path) -> None:
        payload = {
            "struct_features": {
                "visible_dim": 0,
                "fallback_sequences": 0,
                "sequence_length": 5,
                "cache_manifest": str(manifest),
                "input_files": [str(tmp_path / "data" / "counts.csv")],
            }
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    dot_summary = tmp_path / "dot_summary.json"
    msa_summary = tmp_path / "msa_summary.json"
    dot_manifest = tmp_path / "dot_manifest.json"
    msa_manifest = tmp_path / "msa_manifest.json"
    dot_manifest.write_text("{}", encoding="utf-8")
    msa_manifest.write_text("{}", encoding="utf-8")
    _write_summary(dot_summary, dot_manifest)
    _write_summary(msa_summary, msa_manifest)

    dot_samples = tmp_path / "dot_samples.csv"
    msa_samples = tmp_path / "msa_samples.csv"
    dot_samples.write_text("sequence,count\nAAAAA,1\n", encoding="utf-8")
    msa_samples.write_text("sequence,count\nAAAAA,1\n", encoding="utf-8")

    compare_output = tmp_path / "compare.json"
    args = [
        "--dot-summary",
        str(dot_summary),
        "--msa-summary",
        str(msa_summary),
        "--compare-output",
        str(compare_output),
        "--dot-samples",
        str(dot_samples),
        "--msa-samples",
        str(msa_samples),
    ]

    assert pipeline_main(args) == 0
    assert compare_output.exists()
    out = capsys.readouterr().out
    assert "logo generator not found" in out
