from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from scripts.ci.nightly_retention import collect_expired, main


@pytest.fixture
def nightly_root(tmp_path: Path) -> Path:
    for name in ["20250915", "20250925_extra", "notadate", "20251001"]:
        path = tmp_path / name
        path.mkdir()
        (path / "dummy.txt").write_text("ok", encoding="utf-8")
        nested_dir = path / "nested"
        nested_dir.mkdir()
        (nested_dir / "inner.txt").write_text("ok", encoding="utf-8")
    return tmp_path


def test_collect_expired_uses_retention_window(nightly_root: Path) -> None:
    today = datetime.strptime("20251002", "%Y%m%d")
    expired = collect_expired(nightly_root, retention_days=7, today=today)
    assert [path.name for path in expired] == ["20250915"]


def test_main_dry_run_outputs_json(nightly_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(
        [
            str(nightly_root),
            "--retention-days",
            "7",
            "--today",
            "20251002",
            "--json",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out.strip()
    payload = json.loads(captured)
    assert len(payload["candidates"]) == 1
    assert not payload["apply"]


def test_main_apply_removes_directories(nightly_root: Path, tmp_path: Path) -> None:
    root = nightly_root
    exit_code = main(
        [
            str(root),
            "--retention-days",
            "14",
            "--today",
            "20251002",
            "--apply",
        ]
    )
    assert exit_code == 0
    remaining = {path.name for path in root.iterdir() if path.is_dir()}
    assert remaining == {"20250925_extra", "20251001", "notadate"}
    assert not (root / "20250915").exists()
