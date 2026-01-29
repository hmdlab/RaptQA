import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.ci import run_nightly_cpu_regression as nightly


@pytest.fixture
def fake_runner(monkeypatch):
    records = []

    def _fake_run(cmd, log_path, env):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        records.append((tuple(cmd), log_path))
        if log_path.name == nightly.PYTEST_LOG:
            junit_path = log_path.parent / nightly.PYTEST_JUNIT
            junit_path.write_text("<testsuite></testsuite>\n", encoding="utf-8")
        return {
            "command": list(cmd),
            "log_path": str(log_path),
            "return_code": 0,
            "duration_seconds": 0.0,
            "started_at": "2025-09-29T00:00:00Z",
            "finished_at": "2025-09-29T00:00:01Z",
        }

    monkeypatch.setattr(nightly, "_run_command", _fake_run)
    monkeypatch.setattr(
        nightly, "_git_metadata", lambda root: {"commit": "abc123", "git_status": "clean"}
    )
    return records


def _is_run_dir(name: str) -> bool:
    head, _, tail = name.partition("-")
    if not head.isdigit():
        return False
    if not tail:
        return True
    return tail.isdigit()


def _list_run_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and _is_run_dir(p.name))


def test_creates_expected_structure(tmp_path, fake_runner):
    exit_code = nightly.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--date",
            "20251231",
            "--python",
            sys.executable,
        ]
    )
    assert exit_code == 0

    day_dir = tmp_path / "20251231"
    assert day_dir.exists()
    run_dirs = _list_run_dirs(day_dir)
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    summary_path = run_dir / nightly.SUMMARY_NAME
    assert summary_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["date"] == "20251231"
    assert len(summary["commands"]) == 2

    pytest_dir = run_dir / "pytest"
    smoke_dir = run_dir / "smoke"
    assert (pytest_dir / nightly.PYTEST_LOG).exists()
    assert (pytest_dir / nightly.PYTEST_JUNIT).exists()
    assert (smoke_dir / nightly.SMOKE_LOG).exists()


def test_run_directory_collision_generates_suffix(tmp_path, fake_runner, monkeypatch):
    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2025, 9, 30, 12, 34, 56, tzinfo=timezone.utc)

    monkeypatch.setattr(nightly, "datetime", FrozenDatetime)

    exit_code_first = nightly.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--date",
            "20250930",
            "--python",
            sys.executable,
        ]
    )
    exit_code_second = nightly.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--date",
            "20250930",
            "--python",
            sys.executable,
        ]
    )

    assert exit_code_first == 0
    assert exit_code_second == 0

    day_dir = tmp_path / "20250930"
    run_dirs = _list_run_dirs(day_dir)
    assert [p.name for p in run_dirs] == ["123456", "123456-01"]

    latest_link = day_dir / "latest"
    if latest_link.is_symlink():
        assert latest_link.readlink().name == "123456-01"
    else:
        assert not latest_link.exists()


def test_returns_non_zero_on_failure(tmp_path, monkeypatch):
    def _failing(cmd, log_path, env):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("fail\n", encoding="utf-8")
        return {
            "command": list(cmd),
            "log_path": str(log_path),
            "return_code": 1,
            "duration_seconds": 0.0,
            "started_at": "2025-09-29T00:00:00Z",
            "finished_at": "2025-09-29T00:00:01Z",
        }

    monkeypatch.setattr(nightly, "_run_command", _failing)
    monkeypatch.setattr(nightly, "_git_metadata", lambda root: {})

    exit_code = nightly.main(
        [
            "--artifact-root",
            str(tmp_path),
            "--date",
            "20251231",
        ]
    )
    assert exit_code == 1
