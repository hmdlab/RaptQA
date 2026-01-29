from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.run_gpu_ci_smoke as gpu_smoke


def test_allow_no_gpu_exits_clean(monkeypatch):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: False)

    # Ensure run_probe is never called when skipping for missing GPU.
    monkeypatch.setattr(
        gpu_smoke, "run_probe", lambda **_: pytest.fail("run_probe should not execute")
    )

    exit_code = gpu_smoke.main(["--allow-no-gpu"])
    assert exit_code == 0


def test_threshold_violation_reports_failure(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_smoke.torch.cuda, "device_count", lambda: 1)

    config_path = tmp_path / "gpu_smoke.toml"
    config_path.write_text("# dummy config", encoding="utf-8")

    fake_probe_payload = {
        "device_canonical": "cuda:0",
        "output_dir": str(tmp_path / "output"),
        "metrics_path": str(tmp_path / "output" / "metrics.jsonl"),
        "wall_time_seconds": 310.0,
        "max_memory_reserved_bytes": int(2.5 * 1024**3),
        "max_memory_allocated_bytes": int(1.8 * 1024**3),
    }
    monkeypatch.setattr(gpu_smoke, "run_probe", lambda **_: fake_probe_payload)

    artifact_dir = tmp_path / "artifacts"
    exit_code = gpu_smoke.main(
        [
            "--config",
            str(config_path),
            "--artifact-dir",
            str(artifact_dir),
            "--max-reserved-mib",
            "2000",
            "--max-wall-seconds",
            "300",
        ]
    )

    assert exit_code == 1
    summary_path = next(artifact_dir.rglob("probe_summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["config_path"] == str(config_path)
    assert summary["max_reserved_mib"] == pytest.approx(2560.0)


def test_threshold_passes(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_smoke.torch.cuda, "device_count", lambda: 1)

    config_path = tmp_path / "gpu_smoke.toml"
    config_path.write_text("# dummy config", encoding="utf-8")

    fake_probe_payload = {
        "device_canonical": "cuda:0",
        "output_dir": str(tmp_path / "output"),
        "metrics_path": str(tmp_path / "output" / "metrics.jsonl"),
        "wall_time_seconds": 180.5,
        "max_memory_reserved_bytes": int(1.2 * 1024**3),
        "max_memory_allocated_bytes": int(0.9 * 1024**3),
    }
    monkeypatch.setattr(gpu_smoke, "run_probe", lambda **_: fake_probe_payload)

    artifact_dir = tmp_path / "artifacts"
    exit_code = gpu_smoke.main(
        [
            "--config",
            str(config_path),
            "--artifact-dir",
            str(artifact_dir),
        ]
    )

    assert exit_code == 0
    summary_path = next(artifact_dir.rglob("probe_summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["max_reserved_mib"] == pytest.approx(1228.8, rel=1e-3)


def test_default_threshold_allows_current_headroom(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(gpu_smoke.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(gpu_smoke.torch.cuda, "device_count", lambda: 1)

    config_path = tmp_path / "gpu_smoke.toml"
    config_path.write_text("# dummy config", encoding="utf-8")

    fake_probe_payload = {
        "device_canonical": "cuda:0",
        "output_dir": str(tmp_path / "output"),
        "metrics_path": str(tmp_path / "output" / "metrics.jsonl"),
        "wall_time_seconds": 190.0,
        "max_memory_reserved_bytes": int(2130 * 1024**2),
        "max_memory_allocated_bytes": int(1.7 * 1024**3),
    }
    monkeypatch.setattr(gpu_smoke, "run_probe", lambda **_: fake_probe_payload)

    artifact_dir = tmp_path / "artifacts"
    exit_code = gpu_smoke.main(
        [
            "--config",
            str(config_path),
            "--artifact-dir",
            str(artifact_dir),
        ]
    )

    assert exit_code == 0
    summary_path = next(artifact_dir.rglob("probe_summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["max_reserved_mib"] == pytest.approx(2130.0)
