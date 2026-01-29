from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.resource_guard import VRAMDecision


def test_diagnostics_temperature_logging(tmp_path: Path) -> None:
    service = DiagnosticsService(output_dir=tmp_path)
    service.log_temperature(step=0, temperature=1.0)
    service.log_temperature(step=1, temperature=0.5)

    log_path = tmp_path / "telemetry" / "temperature_history.jsonl"
    assert log_path.exists()

    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").strip().splitlines()]
    assert lines[0]["temperature"] == 1.0
    assert lines[1]["step"] == 1
    assert len(service.temperature_history) == 2


def test_diagnostics_persists_run_metadata_epoch_summary(tmp_path: Path) -> None:
    service = DiagnosticsService(output_dir=tmp_path)
    run_ctx = SimpleNamespace(snapshot=lambda: {"device": "cpu"})
    dataset_artifacts = SimpleNamespace(
        train_indices=[0, 1],
        test_indices=[2],
        round_list=[6, 7, 8],
    )
    sampler_artifacts = SimpleNamespace(
        use_gpu_sampling=False,
        subset_recycling=True,
        sampling_resources=SimpleNamespace(fallback_reason="cpu-fallback"),
    )

    service.start_run(run_ctx, dataset_artifacts, sampler_artifacts)
    service.log_epoch(0, {"loss_estimate": 0.1})

    decision = VRAMDecision(
        status="ok",
        chunk_size=None,
        reason="within-threshold",
        telemetry={"free_mib": 4096, "requested_mib": 128},
    )
    service.record_vram_decision(decision, metadata={"stage": "unit-test"})

    summary = {"epochs_completed": 1, "vram_status": decision.status}
    service.finish_run(summary)

    telemetry_dir = tmp_path / "telemetry"
    run_metadata = json.loads((telemetry_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert run_metadata["train_size"] == 2
    assert run_metadata["context"]["device"] == "cpu"
    assert run_metadata["sampler"]["subset_recycling"] is True
    assert run_metadata["sampler"]["fallback_reason"] == "cpu-fallback"

    epoch_history_path = telemetry_dir / "epoch_history.jsonl"
    assert epoch_history_path.exists()
    epoch_lines = [
        json.loads(line)
        for line in epoch_history_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert epoch_lines[0]["metrics"]["loss_estimate"] == 0.1

    vram_path = telemetry_dir / "vram_decisions.jsonl"
    vram_records = [
        json.loads(line) for line in vram_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(vram_records) == 1
    assert vram_records[0]["telemetry"]["requested_mib"] == 128

    summary_payload = json.loads((telemetry_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_payload["epochs_completed"] == 1
    assert summary_payload["sampler"]["use_gpu_sampling"] is False
    assert summary_payload["vram"]["total"] == 1
    assert summary_payload["vram"]["status_counts"] == {"ok": 1}
    assert summary_payload["vram"]["last"]["status"] == "ok"
