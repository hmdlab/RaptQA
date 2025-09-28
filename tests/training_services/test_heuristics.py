from __future__ import annotations

import torch

from selex_rbm.config import SamplerMemoryPolicyConfig
from selex_rbm.training.heuristics import (
    MemoryDecision,
    SamplerMemoryPolicy,
    default_policy,
    estimate_sampling_bytes,
    evaluate_policy,
    policy_from_config,
    should_fallback_to_cpu,
)


def test_estimate_sampling_bytes_matches_expected() -> None:
    required = estimate_sampling_bytes(
        train_size=10,
        test_size=5,
        feature_dim=20,
        onehot_element_size=4,
        index_element_size=2,
    )
    # (train+test)=15 -> 15*20*4 + 15*2 = 1200 + 30 = 1230 bytes
    assert required == 1230


def test_evaluate_policy_computes_margin() -> None:
    policy = SamplerMemoryPolicy(min_free_bytes=100, safety_ratio=0.2, absolute_safety_bytes=50)
    decision = evaluate_policy(
        free_bytes=280,
        required_bytes=200,
        policy=policy,
    )
    assert decision.should_fallback is False
    assert decision.safety_margin == max(int(200 * 0.2), 50)


def test_should_fallback_to_cpu_respects_policy(monkeypatch) -> None:
    policy = SamplerMemoryPolicy(min_free_bytes=256, safety_ratio=0.1, absolute_safety_bytes=64)
    # Simulate CUDA available with controlled response
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 0))
    decision = should_fallback_to_cpu(
        device=torch.device("cuda:0"),
        required_bytes=200,
        policy=policy,
    )
    assert decision.should_fallback is True
    assert "Insufficient" in decision.reason


def test_should_fallback_to_cpu_cpu_device() -> None:
    decision = should_fallback_to_cpu(
        device=torch.device("cpu"),
        required_bytes=1024,
    )
    assert decision.should_fallback is False
    assert decision.reason == "Running on CPU device"


def test_memory_decision_log_message_contains_bytes() -> None:
    decision = MemoryDecision(
        should_fallback=True,
        required_bytes=1024,
        free_bytes=512,
        safety_margin=128,
        reason="Insufficient",
    )
    message = decision.as_log_message()
    assert "Insufficient" in message
    assert "free=" in message and "required=" in message


def test_policy_from_config_converts_units() -> None:
    cfg = SamplerMemoryPolicyConfig(
        min_free_mib=512,
        safety_ratio=0.2,
        absolute_safety_mib=64,
    )
    policy = policy_from_config(cfg)
    assert policy.min_free_bytes == 512 * 1024 * 1024
    assert policy.absolute_safety_bytes == 64 * 1024 * 1024
    assert policy.safety_ratio == 0.2
