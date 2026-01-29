from __future__ import annotations

from pathlib import Path

import json

import pytest

from scripts.tools import check_toolchain_env as env


@pytest.fixture
def demo_toolchains(monkeypatch: pytest.MonkeyPatch):
    demo = {
        "demo": env.ToolchainDefinition(
            description="Demo toolchain",
            tools=(
                env.ToolDefinition("ToolA", ("tool-a",), notes="install me"),
                env.ToolDefinition("ToolB", ("tool-b",), optional=True),
            ),
        )
    }
    monkeypatch.setattr(env, "TOOLCHAINS", demo)
    return demo


def test_run_collects_presence_and_version(monkeypatch: pytest.MonkeyPatch, demo_toolchains):
    paths = {"tool-a": "/usr/bin/tool-a"}
    monkeypatch.setattr(env.shutil, "which", lambda cmd: paths.get(cmd))

    def fake_run(cmd, capture_output, text, check):  # type: ignore[no-untyped-def]
        class Result:
            stdout = "ToolA v1.2\n"
            stderr = ""

        return Result()

    monkeypatch.setattr(env.subprocess, "run", fake_run)

    results = env.run(["demo"])
    statuses = results["demo"]
    assert statuses[0].present is True
    assert statuses[0].version == "ToolA v1.2"
    assert statuses[1].present is False
    assert statuses[1].severity == env.STATUS_OPTIONAL_MISSING


def test_main_reports_failure_for_missing_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo_toolchains, capsys
):
    monkeypatch.setattr(env.shutil, "which", lambda cmd: None)
    # avoid running version probes when nothing is present
    monkeypatch.setattr(env, "SKIP_VERSION", True)

    json_path = tmp_path / "report.json"
    rc = env.main(["--toolchains", "demo", "--json", str(json_path)])
    captured = capsys.readouterr().out

    assert rc == 1
    assert "ToolA" in captured
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    tool = payload["demo"]["tools"][0]
    assert tool["present"] is False
    assert tool["optional"] is False


def test_main_allow_missing(monkeypatch: pytest.MonkeyPatch, demo_toolchains):
    monkeypatch.setattr(env.shutil, "which", lambda cmd: None)
    rc = env.main(["--toolchains", "demo", "--allow-missing", "--no-version"])
    assert rc == 0
