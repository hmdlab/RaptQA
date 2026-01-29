from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.performance import check_gpu_smoke_drift


@pytest.fixture()
def probe_root(tmp_path: Path) -> Path:
    def _write(timestamp: str, *, reserved: float, wall: float) -> None:
        dir_path = tmp_path / timestamp
        dir_path.mkdir()
        summary = {
            "timestamp": timestamp,
            "max_reserved_mib": reserved,
            "max_allocated_mib": reserved / 2,
            "wall_time_seconds": wall,
        }
        (dir_path / "probe_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    _write("20250101T000000Z", reserved=1800.0, wall=200.0)
    _write("20250102T000000Z", reserved=1791.0, wall=196.0)
    return tmp_path


def test_check_gpu_smoke_drift_within_threshold(
    probe_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(probe_root),
            "--baseline",
            "20250101T000000Z",
            "--target",
            "20250102T000000Z",
            "--max-drift",
            "5.0",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "delta=-0.50%" in out
    assert "All fields within ±5.0%" in out


def test_check_gpu_smoke_drift_exceeds_threshold(
    probe_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(probe_root),
            "--baseline",
            "20250102T000000Z",
            "--target",
            "20250101T000000Z",
            "--max-drift",
            "0.5",
        ]
    )
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "DRIFT" in out
    assert "Exceeded drift threshold" in out


def test_check_gpu_smoke_drift_allows_improvement(
    probe_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(probe_root),
            "--baseline",
            "20250101T000000Z",
            "--target",
            "20250102T000000Z",
            "--max-drift",
            "0.5",
            "--allow-improvement",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "IMPROVED" in out
    assert "All fields within +0.5% drift threshold" in out


def test_check_gpu_smoke_drift_rejects_missing_target(tmp_path: Path) -> None:
    (tmp_path / "20250101T000000Z").mkdir()
    summary_path = tmp_path / "20250101T000000Z" / "probe_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "timestamp": "20250101T000000Z",
                "max_reserved_mib": 1800.0,
                "max_allocated_mib": 900.0,
                "wall_time_seconds": 200.0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as excinfo:
        check_gpu_smoke_drift.main(
            [
                "--artifact-root",
                str(tmp_path),
                "--target",
                "20250102T000000Z",
            ]
        )
    assert excinfo.value.code == 2


def test_check_gpu_smoke_drift_allows_single_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "20250101T000000Z").mkdir()
    summary_path = tmp_path / "20250101T000000Z" / "probe_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "timestamp": "20250101T000000Z",
                "max_reserved_mib": 1800.0,
                "max_allocated_mib": 900.0,
                "wall_time_seconds": 200.0,
            }
        ),
        encoding="utf-8",
    )

    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--allow-single-run",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Only one probe summary found" in out


def test_check_gpu_smoke_drift_selects_matching_threshold_baseline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _write(timestamp: str, *, reserved: float, wall: float, threshold: float | None) -> None:
        dir_path = tmp_path / timestamp
        dir_path.mkdir()
        summary = {
            "timestamp": timestamp,
            "max_reserved_mib": reserved,
            "max_allocated_mib": reserved / 2,
            "wall_time_seconds": wall,
            "config_path": "config/tests/rapt3_gpu_ci.toml",
        }
        if threshold is not None:
            summary["max_reserved_mib_threshold"] = threshold
        (dir_path / "probe_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    _write("20250101T000000Z", reserved=1800.0, wall=200.0, threshold=None)
    _write("20250102T000000Z", reserved=2000.0, wall=190.0, threshold=2300.0)
    _write("20250103T000000Z", reserved=2050.0, wall=195.0, threshold=2300.0)

    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--max-drift",
            "50.0",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Baseline: 20250102T000000Z" in out
    assert "Target:   20250103T000000Z" in out


def test_check_gpu_smoke_drift_skips_without_matching_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _write(timestamp: str, *, reserved: float, wall: float, threshold: float | None) -> None:
        dir_path = tmp_path / timestamp
        dir_path.mkdir()
        summary = {
            "timestamp": timestamp,
            "max_reserved_mib": reserved,
            "max_allocated_mib": reserved / 2,
            "wall_time_seconds": wall,
            "config_path": "config/tests/rapt3_gpu_ci.toml",
        }
        if threshold is not None:
            summary["max_reserved_mib_threshold"] = threshold
        (dir_path / "probe_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    _write("20250101T000000Z", reserved=1800.0, wall=200.0, threshold=None)
    _write("20250102T000000Z", reserved=2050.0, wall=195.0, threshold=2300.0)

    exit_code = check_gpu_smoke_drift.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--allow-single-run",
        ]
    )
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "No baseline with matching threshold/config found" in out
