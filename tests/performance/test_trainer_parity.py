from __future__ import annotations

import json
from pathlib import Path

from scripts.performance.trainer_parity import (
    build_dashboard_record,
    build_summary,
    update_dashboard_store,
)


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for record in records:
            json.dump(record, fp, ensure_ascii=False)
            fp.write("\n")


def test_build_summary_computes_differences(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy"
    service_dir = tmp_path / "service"
    legacy_dir.mkdir(parents=True)
    telemetry_dir = service_dir / "telemetry"
    telemetry_dir.mkdir(parents=True)

    _write_jsonl(
        legacy_dir / "metrics.jsonl",
        [
            {"phase": "main", "epoch": 0, "split": "train", "metrics": {"loss": -0.2}},
            {"phase": "main", "epoch": 0, "split": "test", "metrics": {"loss": -0.1}},
            {"phase": "main", "epoch": 1, "split": "train", "metrics": {"loss": -0.4}},
            {"phase": "main", "epoch": 1, "split": "test", "metrics": {"loss": -0.3}},
            {
                "phase": "main",
                "epoch": 2,
                "split": "train",
                "metrics": {"loss": -0.5, "recon": 1.0},
            },
        ],
    )
    (legacy_dir / "run_metadata.json").write_text(json.dumps({"device": "cpu"}), encoding="utf-8")

    summary_payload = {
        "epochs_requested": 3,
        "epochs_completed": 3,
        "epoch_metrics": [
            {"epoch_index": 0, "loss_estimate": 0.1, "batch_size": 32},
            {"epoch_index": 1, "loss_estimate": 0.2, "batch_size": 32},
            {"epoch_index": 2, "loss_estimate": 0.3, "batch_size": 32},
        ],
    }
    (telemetry_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    _write_jsonl(telemetry_dir / "epoch_history.jsonl", summary_payload["epoch_metrics"])
    (telemetry_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "train_size": 10,
                "test_size": 4,
                "num_rounds": 3,
                "use_gpu_sampling": True,
                "context": {"device": "cpu"},
            }
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        telemetry_dir / "vram_decisions.jsonl",
        [
            {
                "status": "ok",
                "chunk_size": None,
                "telemetry": {"requested_mib": 128, "free_mib": 2048},
            }
        ],
    )

    summary = build_summary(legacy_dir, service_dir)

    assert summary["legacy_run"]["final_epoch"] == 2
    assert summary["service_run"]["epochs_completed"] == 3
    assert summary["diff"]["epoch_gap"] == -1
    assert summary["diff"]["train_loss_delta"] == 0.3 - (-0.5)
    assert summary["service_run"]["telemetry_root"] == str(telemetry_dir)
    assert summary["service_run"]["train_size"] == 10
    assert summary["service_run"]["use_gpu_sampling"] is True


def test_dashboard_outputs(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy"
    service_dir = tmp_path / "service"
    legacy_dir.mkdir(parents=True)
    telemetry_dir = service_dir / "telemetry"
    telemetry_dir.mkdir(parents=True)

    _write_jsonl(
        legacy_dir / "metrics.jsonl",
        [
            {"phase": "main", "epoch": 0, "split": "train", "metrics": {"loss": -0.5}},
            {"phase": "main", "epoch": 1, "split": "train", "metrics": {"loss": -0.6}},
        ],
    )
    summary_payload = {
        "epochs_requested": 2,
        "epochs_completed": 2,
        "epoch_metrics": [
            {"epoch_index": 0, "loss_estimate": 0.2, "batch_size": 64},
            {"epoch_index": 1, "loss_estimate": 0.3, "batch_size": 64},
        ],
    }
    (telemetry_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    _write_jsonl(telemetry_dir / "epoch_history.jsonl", summary_payload["epoch_metrics"])
    (telemetry_dir / "run_metadata.json").write_text(
        json.dumps({"train_size": 20, "test_size": 5, "num_rounds": 3, "use_gpu_sampling": False}),
        encoding="utf-8",
    )
    _write_jsonl(
        telemetry_dir / "vram_decisions.jsonl",
        [{"status": "chunked", "chunk_size": 256, "telemetry": {"requested_mib": 512}}],
    )

    summary = build_summary(legacy_dir, service_dir)
    record = build_dashboard_record("toy", summary)
    assert record["case"] == "toy"
    assert record["legacy_final_epoch"] == 1
    assert record["train_size"] == 20
    assert record["use_gpu_sampling"] is False
    dashboard_json = tmp_path / "dashboard.json"
    dashboard_md = tmp_path / "dashboard.md"

    update_dashboard_store(record, dashboard_json=dashboard_json, dashboard_markdown=dashboard_md)

    payload = json.loads(dashboard_json.read_text(encoding="utf-8"))
    assert set(payload["cases"].keys()) == {"toy"}
    markdown = dashboard_md.read_text(encoding="utf-8")
    assert "| toy |" in markdown
    assert "GPU Sampling" in markdown

    record_b = build_dashboard_record("rapt3", summary)
    update_dashboard_store(record_b, dashboard_json=dashboard_json, dashboard_markdown=dashboard_md)

    payload = json.loads(dashboard_json.read_text(encoding="utf-8"))
    assert set(payload["cases"].keys()) == {"rapt3", "toy"}
    markdown = dashboard_md.read_text(encoding="utf-8")
    assert "| rapt3 |" in markdown


def test_service_metrics_handles_legacy_layout(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir(parents=True)
    _write_jsonl(
        legacy_dir / "metrics.jsonl",
        [{"phase": "main", "epoch": 0, "split": "train", "metrics": {"loss": -0.1}}],
    )

    service_dir = tmp_path / "service"
    service_dir.mkdir(parents=True)
    summary_payload = {
        "epochs_requested": 1,
        "epochs_completed": 1,
        "epoch_metrics": [{"epoch_index": 0, "loss_estimate": 0.5}],
    }
    (service_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    _write_jsonl(service_dir / "epoch_history.jsonl", summary_payload["epoch_metrics"])
    summary = build_summary(legacy_dir, service_dir)
    assert summary["service_run"]["epochs_completed"] == 1
