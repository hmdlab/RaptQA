from __future__ import annotations

from typing import List, Tuple

import pytest
import torch

from selex_rbm.training.services.resource_guard import (
    ChunkedCountsBuilder,
    VRAMDecision,
    VRAMGuardConfig,
    VRAMResourceGuard,
)


def _probe_factory(values: List[Tuple[int, int]]):
    state = {"idx": 0}

    def _probe() -> Tuple[int, int]:
        idx = state["idx"]
        state["idx"] = min(idx + 1, len(values) - 1)
        return values[idx]

    return _probe


def test_resource_guard_ok_status() -> None:
    guard = VRAMResourceGuard(
        config=VRAMGuardConfig(threshold_mib=512, soft_margin_mib=256, retry=1, fallback="cpu"),
        device=torch.device("cuda"),
        probe=_probe_factory([(800 * 1024 * 1024, 4096 * 1024 * 1024)]),
    )
    decision = guard.evaluate(requested_mib=300)
    assert decision.status == "ok"
    assert decision.telemetry["free_mib"] >= 800


def test_resource_guard_chunk_fallback() -> None:
    guard = VRAMResourceGuard(
        config=VRAMGuardConfig(threshold_mib=1024, soft_margin_mib=512, retry=1, fallback="cpu"),
        device=torch.device("cuda"),
        probe=_probe_factory([(600 * 1024 * 1024, 4096 * 1024 * 1024)]),
    )
    decision = guard.evaluate(requested_mib=900, chunk_candidates=[256, 128])
    assert decision.status == "chunked"
    assert decision.chunk_size == 128


def test_resource_guard_cpu_policy() -> None:
    guard = VRAMResourceGuard(
        config=VRAMGuardConfig(threshold_mib=1024, soft_margin_mib=512, retry=1, fallback="cpu"),
        device=torch.device("cuda"),
        probe=_probe_factory([(200 * 1024 * 1024, 4096 * 1024 * 1024)]),
    )
    decision = guard.evaluate(requested_mib=700)
    assert decision.status == "cpu"


def test_resource_guard_error_policy() -> None:
    guard = VRAMResourceGuard(
        config=VRAMGuardConfig(threshold_mib=1024, soft_margin_mib=512, retry=0, fallback="error"),
        device=torch.device("cuda"),
        probe=_probe_factory([(200 * 1024 * 1024, 4096 * 1024 * 1024)]),
    )
    decision = guard.evaluate(requested_mib=700)
    assert decision.status == "abort"
    assert "fallback" in decision.reason


def test_chunked_counts_builder_accumulates(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Dataset:
        num_seqs = 5

    builder = ChunkedCountsBuilder(_Dataset(), [0, 1], torch.device("cpu"))

    def _fake_counts(dataset, round_list, indices, device):  # pragma: no cover - helper
        tensor = torch.zeros(
            (len(round_list), dataset.num_seqs), dtype=torch.float32, device=device
        )
        for idx in indices:
            tensor[:, idx] = float(len(indices))
        return tensor

    monkeypatch.setattr(
        "selex_rbm.training.services.resource_guard.build_data_counts_map_gpu",
        _fake_counts,
    )

    decision = VRAMDecision(status="chunked", chunk_size=2, reason="chunk", telemetry={})
    result = builder.build([0, 1, 2], decision)

    assert result.metadata["chunks"] == 2
    assert result.metadata["chunk_size"] == 2
    assert torch.allclose(result.counts[:, :3], torch.tensor([[2.0, 2.0, 1.0], [2.0, 2.0, 1.0]]))
    assert result.index_map == {0: 0, 1: 1, 2: 2}
