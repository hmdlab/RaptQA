from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from selex_rbm.training.services.annealing import AnnealingSampler, TemperatureScheduleSpec
from selex_rbm.training.services.resource_guard import (
    VRAMDecision,
    VRAMGuardConfig,
    VRAMResourceGuard,
)


class _StubGuard(VRAMResourceGuard):
    def __init__(self) -> None:
        super().__init__(
            config=VRAMGuardConfig(threshold_mib=512, soft_margin_mib=256, retry=1, fallback="cpu"),
            device=torch.device("cpu"),
            probe=lambda: (1024 * 1024 * 1024, 1024 * 1024 * 1024),
        )
        self.calls: List[int] = []

    def evaluate(
        self,
        *,
        requested_mib: int,
        chunk_candidates: Optional[List[int]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> VRAMDecision:
        self.calls.append(requested_mib)
        return VRAMDecision(
            status="ok",
            chunk_size=None,
            reason="annealing",
            telemetry={"free_mib": 1024, "requested_mib": requested_mib},
        )


class _StubDiagnostics:
    def __init__(self) -> None:
        self.decisions: List[VRAMDecision] = []
        self.temperatures: List[Dict[str, Any]] = []

    def record_vram_decision(
        self, decision: VRAMDecision, *, metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        self.decisions.append(decision)

    def log_temperature(self, *, step: int, temperature: float) -> None:
        self.temperatures.append({"step": step, "temperature": temperature})


def test_annealing_sampler_applies_schedule(tmp_path: Path) -> None:
    schedule = TemperatureScheduleSpec(
        mode="list", start=None, end=None, steps=3, values=(1.0, 0.5, 0.25), clamp=False
    )
    guard = _StubGuard()
    diagnostics = _StubDiagnostics()
    sampler = AnnealingSampler(schedule=schedule, vram_guard=guard, diagnostics=diagnostics)

    class _Model:
        def __init__(self) -> None:
            self.temperature = None

    model = _Model()
    history: List[Dict[str, Any]] = []

    def step_fn(*, model: _Model, temperature: float) -> Dict[str, Any]:
        assert model.temperature == temperature
        payload = {"temperature": temperature}
        history.append(payload)
        return payload

    result = sampler.run(model=model, step_fn=step_fn)

    assert [entry["temperature"] for entry in result] == [1.0, 0.5, 0.25]
    assert len(guard.calls) == 3
    assert len(diagnostics.decisions) == 3
    assert [record["temperature"] for record in diagnostics.temperatures] == [1.0, 0.5, 0.25]
