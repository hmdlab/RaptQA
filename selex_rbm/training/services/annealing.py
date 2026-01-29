"""Temperature schedule specifications for annealing-based samplers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import math

from selex_rbm.training.services.resource_guard import VRAMDecision, VRAMResourceGuard


_ALLOWED_MODES = {"linear", "exponential", "list"}


@dataclass(slots=True, frozen=True)
class TemperatureScheduleSpec:
    """Describe how sampler temperature changes throughout a run."""

    mode: str
    start: float | None
    end: float | None
    steps: int
    values: Optional[Tuple[float, ...]] = None
    clamp: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _ALLOWED_MODES:
            raise ValueError(f"Unsupported temperature schedule mode: {self.mode!r}")
        if self.steps <= 0:
            raise ValueError("Temperature schedule steps must be positive")

        if self.mode in {"linear", "exponential"}:
            if self.start is None:
                raise ValueError("Temperature schedule requires a start value")
            if self.end is None:
                raise ValueError("Temperature schedule requires an end value")
            if self.values is not None:
                raise ValueError("Explicit values are not allowed for linear/exponential modes")
            if self.mode == "exponential":
                if self.start <= 0 or self.end <= 0:
                    raise ValueError("Exponential temperature schedule expects positive start/end")
        else:  # list mode
            if not self.values:
                raise ValueError("list mode requires a non-empty sequence of values")
            if self.steps != len(self.values):
                raise ValueError("list mode requires steps to match the values length")

        if self.values is not None:
            object.__setattr__(self, "values", tuple(float(v) for v in self.values))

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any] | Sequence[Tuple[str, Any]] | "TemperatureScheduleSpec"
    ) -> "TemperatureScheduleSpec":
        """Create a schedule specification from mapping-like configuration data."""

        if isinstance(config, TemperatureScheduleSpec):
            return config

        if isinstance(config, Sequence) and not isinstance(config, Mapping):
            config_dict = dict(config)  # type: ignore[arg-type]
        elif isinstance(config, Mapping):
            config_dict = dict(config)
        else:
            raise TypeError("Temperature schedule config must be a mapping or sequence of pairs")

        mode = config_dict.get("mode", "linear")
        start = config_dict.get("start")
        end = config_dict.get("end")
        steps = config_dict.get("steps")
        if steps is None:
            raise ValueError("Temperature schedule configuration must specify steps")

        clamp = bool(config_dict.get("clamp", False))
        values = config_dict.get("values")
        if values is not None and not isinstance(values, Iterable):
            raise TypeError("Temperature schedule values must be an iterable of floats")

        coerced_values = tuple(float(v) for v in values) if values is not None else None

        return cls(
            mode=str(mode),
            start=float(start) if start is not None else None,
            end=float(end) if end is not None else None,
            steps=int(steps),
            values=coerced_values,
            clamp=clamp,
        )

    def values_sequence(self) -> Tuple[float, ...]:
        """Return the concrete temperature sequence for this schedule."""

        if self.mode == "list":
            assert self.values is not None
            return self.values

        assert self.start is not None and self.end is not None

        if self.steps == 1:
            return (float(self.start),)

        if self.mode == "linear":
            span = self.end - self.start
            increment = span / (self.steps - 1)
            return tuple(self.start + i * increment for i in range(self.steps))

        # exponential mode
        ratio = math.pow(self.end / self.start, 1 / (self.steps - 1))
        return tuple(self.start * math.pow(ratio, i) for i in range(self.steps))

    def as_dict(self) -> Dict[str, Any]:
        """Return a serialisable representation of the schedule."""

        payload: Dict[str, Any] = {
            "mode": self.mode,
            "start": self.start,
            "end": self.end,
            "steps": self.steps,
            "clamp": self.clamp,
        }
        if self.values is not None:
            payload["values"] = list(self.values)
        return payload


class AnnealingSampler:
    """Apply a temperature schedule while coordinating VRAM checks."""

    def __init__(
        self,
        *,
        schedule: TemperatureScheduleSpec,
        vram_guard: Optional[VRAMResourceGuard] = None,
        diagnostics: Optional[Any] = None,
        requested_mib: int = 128,
    ) -> None:
        self.schedule = schedule
        self.vram_guard = vram_guard
        self.diagnostics = diagnostics
        self.requested_mib = requested_mib

    def _apply_temperature(self, model: Any, temperature: float) -> None:
        if hasattr(model, "set_temperature") and callable(model.set_temperature):
            model.set_temperature(temperature)
            return
        setattr(model, "temperature", temperature)

    def _record_decision(self, decision: VRAMDecision, *, step: int) -> None:
        if self.diagnostics is None:
            return
        if hasattr(self.diagnostics, "record_vram_decision"):
            payload = {"stage": "annealing", "step": step, "status": decision.status}
            self.diagnostics.record_vram_decision(decision, metadata=payload)

    def run(
        self,
        *,
        model: Any,
        step_fn: Callable[..., Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        history: List[Dict[str, Any]] = []
        for idx, temperature in enumerate(self.schedule.values_sequence()):
            self._apply_temperature(model, temperature)
            decision: Optional[VRAMDecision] = None
            if self.vram_guard is not None:
                decision = self.vram_guard.evaluate(
                    requested_mib=self.requested_mib,
                    metadata={"stage": "annealing", "step": idx, "temperature": temperature},
                )
                self._record_decision(decision, step=idx)
            if self.diagnostics is not None and hasattr(self.diagnostics, "log_temperature"):
                self.diagnostics.log_temperature(step=idx, temperature=temperature)

            step_result = step_fn(model=model, temperature=temperature)
            payload = dict(step_result)
            payload.setdefault("temperature", temperature)
            if decision is not None:
                payload.setdefault("vram_status", decision.status)
            history.append(payload)
        return history


__all__ = [
    "TemperatureScheduleSpec",
    "AnnealingSampler",
]
