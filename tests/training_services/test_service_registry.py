from __future__ import annotations

from selex_rbm.config import TrainingConfig
from selex_rbm.training.services.dataset import DatasetService
from selex_rbm.training.services.diagnostics import DiagnosticsService
from selex_rbm.training.services.main_loop import MainLoopService
from selex_rbm.training.services.pretrain import PretrainService
from selex_rbm.training.services.registry import ServiceRegistry
from selex_rbm.training.services.resource_guard import VRAMDecision, VRAMGuardConfig
from selex_rbm.training.services.sampler import SamplerService


class _StubGuard:
    def __init__(self) -> None:
        self.config = VRAMGuardConfig(
            threshold_mib=1024,
            soft_margin_mib=256,
            retry=0,
            fallback="cpu",
        )

    def evaluate(self, **_: object) -> VRAMDecision:
        return VRAMDecision(status="ok", chunk_size=None, reason="stub", telemetry={})


class _StubBuilder:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs

    def build(self, *args: object, **kwargs: object) -> dict[str, object]:
        return {"metadata": {"source": "stub"}}


def test_service_registry_snapshot_contains_class_names() -> None:
    cfg = TrainingConfig()
    dataset = DatasetService(cfg)
    sampler = SamplerService(cfg)
    diagnostics = DiagnosticsService(output_dir=None)

    class DummyMainLoop(MainLoopService):  # pragma: no cover - trivial override
        def __init__(self, **kwargs: object) -> None:
            super().__init__(**kwargs)

    main_loop = DummyMainLoop(
        config=cfg,
        diagnostics=diagnostics,
        vram_guard=_StubGuard(),
        chunk_builder=_StubBuilder(),
    )
    pretrain = PretrainService(cfg)

    registry = ServiceRegistry(
        dataset=dataset,
        sampler=sampler,
        main_loop=main_loop,
        diagnostics=diagnostics,
        pretrain=pretrain,
    )

    snapshot = registry.snapshot()
    assert snapshot["dataset"] == "DatasetService"
    assert snapshot["sampler"] == "SamplerService"
    assert snapshot["main_loop"] == "DummyMainLoop"
    assert snapshot["diagnostics"] == "DiagnosticsService"
    assert snapshot["pretrain"] == "PretrainService"
