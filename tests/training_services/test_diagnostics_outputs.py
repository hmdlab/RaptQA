from __future__ import annotations

import json
from pathlib import Path

from selex_rbm.training.services.diagnostics import DiagnosticsService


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
