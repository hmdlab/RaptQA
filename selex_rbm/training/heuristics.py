"""VRAM heuristics for training sampler resources."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from selex_rbm.config import SamplerMemoryPolicyConfig
from selex_rbm.utils import format_bytes


@dataclass(frozen=True)
class SamplerMemoryPolicy:
    """Configuration governing GPU sampling fallback decisions."""

    min_free_bytes: int = 256 * 1024 * 1024  # default 256 MiB headroom
    safety_ratio: float = 0.1  # require +10% slack relative to required bytes
    absolute_safety_bytes: int = 128 * 1024 * 1024  # but at least 128 MiB margin

    def safety_margin(self, required_bytes: int) -> int:
        ratio_margin = int(required_bytes * self.safety_ratio)
        return max(ratio_margin, self.absolute_safety_bytes)


@dataclass(frozen=True)
class MemoryDecision:
    """Outcome of evaluating a memory policy for GPU sampling."""

    should_fallback: bool
    required_bytes: int
    free_bytes: int
    safety_margin: int
    reason: str

    def as_log_message(self) -> str:
        return (
            f"free={format_bytes(self.free_bytes)}, required={format_bytes(self.required_bytes)}, "
            f"safety={format_bytes(self.safety_margin)} -> {self.reason}"
        )


def estimate_sampling_bytes(
    *,
    train_size: int,
    test_size: int,
    feature_dim: int,
    onehot_element_size: int,
    index_element_size: int,
) -> int:
    """Return the estimated VRAM required for sampling tensors in bytes."""

    total_subset = train_size + test_size
    onehot_bytes = total_subset * feature_dim * onehot_element_size
    bidx_bytes = total_subset * index_element_size
    return onehot_bytes + bidx_bytes


def evaluate_policy(
    *,
    free_bytes: int,
    required_bytes: int,
    policy: SamplerMemoryPolicy,
) -> MemoryDecision:
    """Determine whether to fall back to CPU sampling under the given policy."""

    safety_margin = policy.safety_margin(required_bytes)
    threshold = max(policy.min_free_bytes, safety_margin)
    should_fallback = free_bytes < required_bytes + safety_margin or free_bytes < threshold
    if should_fallback:
        reason = (
            "Insufficient free GPU memory for sampling shards (policy)"
        )
    else:
        reason = "Sufficient GPU memory detected"
    return MemoryDecision(
        should_fallback=should_fallback,
        required_bytes=required_bytes,
        free_bytes=free_bytes,
        safety_margin=safety_margin,
        reason=reason,
    )


def default_policy() -> SamplerMemoryPolicy:
    """Return the default sampler memory policy."""

    return SamplerMemoryPolicy()


def should_fallback_to_cpu(
    *,
    device: torch.device,
    required_bytes: int,
    policy: SamplerMemoryPolicy | None = None,
) -> MemoryDecision:
    """Inspect GPU memory availability and decide if CPU fallback is required."""

    if policy is None:
        policy = default_policy()

    if device.type != "cuda" or not torch.cuda.is_available():
        return MemoryDecision(
            should_fallback=False,
            required_bytes=required_bytes,
            free_bytes=0,
            safety_margin=policy.safety_margin(required_bytes),
            reason="Running on CPU device",
        )

    try:
        free_mem, _ = torch.cuda.mem_get_info(device)
    except RuntimeError:
        return MemoryDecision(
            should_fallback=False,
            required_bytes=required_bytes,
            free_bytes=0,
            safety_margin=policy.safety_margin(required_bytes),
            reason="Unable to query CUDA memory; assuming available",
        )

    decision = evaluate_policy(
        free_bytes=free_mem,
        required_bytes=required_bytes,
        policy=policy,
    )
    return decision


def policy_from_config(
    config: SamplerMemoryPolicyConfig | None,
) -> SamplerMemoryPolicy:
    """Build a sampler memory policy from runtime configuration."""

    if config is None:
        return default_policy()
    min_free_bytes = int(config.min_free_mib * 1024 * 1024)
    absolute_safety_bytes = int(config.absolute_safety_mib * 1024 * 1024)
    return SamplerMemoryPolicy(
        min_free_bytes=max(min_free_bytes, 0),
        safety_ratio=float(config.safety_ratio),
        absolute_safety_bytes=max(absolute_safety_bytes, 0),
    )


__all__ = [
    "SamplerMemoryPolicy",
    "MemoryDecision",
    "estimate_sampling_bytes",
    "evaluate_policy",
    "default_policy",
    "should_fallback_to_cpu",
    "policy_from_config",
]
