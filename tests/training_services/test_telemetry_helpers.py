from __future__ import annotations

import json
from pathlib import Path

from selex_rbm.training.services.resource_guard import (
    VRAMDecision,
    append_vram_decision_record,
)
from scripts.performance.update_performance_notes import append_summary_to_notes


def test_append_vram_decision_record_writes_jsonl(tmp_path: Path) -> None:
    base_dir = tmp_path / "Result_unit"
    base_dir.mkdir()

    decision = VRAMDecision(
        status="ok",
        chunk_size=None,
        reason="within limits",
        telemetry={"free_mib": 2048, "required_mib": 1024},
    )

    path = append_vram_decision_record(base_dir, decision)
    assert path.exists()

    second = VRAMDecision(
        status="chunked",
        chunk_size=4096,
        reason="soft margin",
        telemetry={"free_mib": 1200, "required_mib": 1400},
    )
    append_vram_decision_record(base_dir, second)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    payloads = [json.loads(line) for line in lines]
    assert payloads[0]["status"] == "ok"
    assert payloads[1]["status"] == "chunked"
    assert payloads[1]["chunk_size"] == 4096


def test_append_summary_to_notes(tmp_path: Path) -> None:
    doc_path = tmp_path / "performance_notes.md"
    doc_path.write_text("# Performance Notes\n\nExisting content.\n", encoding="utf-8")

    summary_md = tmp_path / "summary.md"
    summary_md.write_text("Run summary details", encoding="utf-8")

    append_summary_to_notes(
        doc_path=doc_path,
        summary_path=summary_md,
        heading="2025-09-27 SingleBeta Summary",
    )

    updated = doc_path.read_text(encoding="utf-8")
    assert "2025-09-27 SingleBeta Summary" in updated
    assert "Run summary details" in updated

    # Appending again should not duplicate heading back-to-back without spacing
    append_summary_to_notes(
        doc_path=doc_path,
        summary_path=summary_md,
        heading="2025-09-27 SingleBeta Summary",
    )

    updated_second = doc_path.read_text(encoding="utf-8")
    assert updated_second.count("2025-09-27 SingleBeta Summary") == 2
