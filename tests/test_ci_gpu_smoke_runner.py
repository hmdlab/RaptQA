from __future__ import annotations

import os
from pathlib import Path

import pytest

import scripts.ci.run_gpu_smoke as ci_runner


@pytest.fixture(autouse=True)
def clear_env(monkeypatch):
    for key in list(os.environ.keys()):
        if key.startswith("GPU_SMOKE_"):
            monkeypatch.delenv(key, raising=False)


def test_env_defaults(monkeypatch):
    captured: dict[str, list[str]] = {}

    def fake_main(argv=None):
        captured["args"] = argv or []
        return 0

    monkeypatch.setattr(ci_runner.run_gpu_ci_smoke, "main", fake_main)

    exit_code = ci_runner.main([])
    assert exit_code == 0
    assert captured["args"] == ["--artifact-dir", "artifacts/gpu_smoke"]


def test_env_overrides(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GPU_SMOKE_ARTIFACT_ROOT", str(tmp_path / "ci_out"))
    monkeypatch.setenv("GPU_SMOKE_DEVICE", "cuda:1")
    monkeypatch.setenv("GPU_SMOKE_ALLOW_NO_GPU", "true")
    monkeypatch.setenv("GPU_SMOKE_EXTRA_ARGS", "--max-wall-seconds 150 --max-reserved-mib 1536")

    captured: dict[str, list[str]] = {}

    def fake_main(argv=None):
        captured["args"] = argv or []
        return 0

    monkeypatch.setattr(ci_runner.run_gpu_ci_smoke, "main", fake_main)

    exit_code = ci_runner.main(["--device", "cuda:0"])
    assert exit_code == 0
    assert captured["args"] == [
        "--artifact-dir",
        str(tmp_path / "ci_out"),
        "--device",
        "cuda:1",
        "--allow-no-gpu",
        "--max-wall-seconds",
        "150",
        "--max-reserved-mib",
        "1536",
        "--device",
        "cuda:0",
    ]


def test_cli_only(monkeypatch):
    captured: dict[str, list[str]] = {}

    def fake_main(argv=None):
        captured["args"] = argv or []
        return 0

    monkeypatch.setattr(ci_runner.run_gpu_ci_smoke, "main", fake_main)

    exit_code = ci_runner.main(["--device", "cuda:2", "--allow-no-gpu"])
    assert exit_code == 0
    assert captured["args"] == [
        "--artifact-dir",
        "artifacts/gpu_smoke",
        "--device",
        "cuda:2",
        "--allow-no-gpu",
    ]
