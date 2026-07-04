from __future__ import annotations

from selex_rbm.config import TrainingConfig


def test_training_config_parses_sampler_memory_policy() -> None:
    payload = {
        "runtime": {
            "sampler_memory": {
                "min_free_mib": 512,
                "safety_ratio": 0.2,
                "absolute_safety_mib": 64,
            }
        }
    }
    cfg = TrainingConfig.from_dict(payload)
    assert cfg.runtime.sampler_memory is not None
    policy = cfg.runtime.sampler_memory
    assert policy.min_free_mib == 512
    assert policy.safety_ratio == 0.2
    assert policy.absolute_safety_mib == 64


def test_training_config_parses_vram_guard_chunk_candidates() -> None:
    payload = {
        "runtime": {
            "vram_guard": {
                "threshold_mib": 2048,
                "soft_margin_mib": 1024,
                "retry": 1,
                "fallback": "cpu",
                "chunk_candidates": [256, 128, 64],
            }
        }
    }
    cfg = TrainingConfig.from_dict(payload)
    guard = cfg.runtime.vram_guard
    assert guard is not None
    assert guard.chunk_candidates == [256, 128, 64]
