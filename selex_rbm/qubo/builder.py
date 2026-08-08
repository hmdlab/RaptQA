"""Helpers for constructing QUBO problems from RBM checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from selex_rbm.models import SingleTemperatureRBM
from selex_rbm.serialization import load_tensor_payload


@dataclass
class RbmParameters:
    """Minimal RBM parameter bundle for QUBO conversion."""

    weights: np.ndarray  # (D, Q, H)
    visible_bias: np.ndarray  # (D, Q)
    hidden_bias: np.ndarray  # (H,)

    @property
    def sequence_length(self) -> int:
        return int(self.visible_bias.shape[0])

    @property
    def alphabet_size(self) -> int:
        return int(self.visible_bias.shape[1])

    @property
    def hidden_units(self) -> int:
        return int(self.hidden_bias.shape[0])


@dataclass
class QuboProblem:
    rbm: RbmParameters
    weight_constraint: float
    max_hiddens: int


def load_rbm_parameters(checkpoint_path: Path) -> RbmParameters:
    """Extract (W, b_v, b_h) tensors from a checkpoint as ``numpy`` arrays."""

    raw_state = load_tensor_payload(checkpoint_path, map_location="cpu")
    state_dict = raw_state.get("model_state_dict", raw_state)

    weight = None
    visible_bias = None
    hidden_bias = None
    for key, value in state_dict.items():
        if key.endswith("W") and weight is None:
            weight = value.detach().cpu().numpy()
        elif key.endswith("b_v") and visible_bias is None:
            visible_bias = value.detach().cpu().numpy()
        elif key.endswith("b_h") and hidden_bias is None:
            hidden_bias = value.detach().cpu().numpy()

    if weight is None or visible_bias is None or hidden_bias is None:
        missing = []
        if weight is None:
            missing.append("W")
        if visible_bias is None:
            missing.append("b_v")
        if hidden_bias is None:
            missing.append("b_h")
        raise KeyError(
            f"Checkpoint {checkpoint_path} missing required parameters: {', '.join(missing)}"
        )

    return RbmParameters(
        weights=weight.astype(np.float64, copy=True),
        visible_bias=visible_bias.astype(np.float64, copy=True),
        hidden_bias=hidden_bias.astype(np.float64, copy=True),
    )


def build_qubo_problem(
    params: RbmParameters,
    *,
    weight_constraint: float,
    max_hiddens: int,
) -> QuboProblem:
    """Wrap ``params`` into a :class:`QuboProblem` with constraint metadata."""

    return QuboProblem(
        rbm=params,
        weight_constraint=float(weight_constraint),
        max_hiddens=int(max_hiddens),
    )


def initialise_single_rbm(params: RbmParameters) -> SingleTemperatureRBM:
    """Return a :class:`SingleTemperatureRBM` initialised with ``params`` (CPU)."""

    D, Q, H = params.weights.shape
    model = SingleTemperatureRBM(D, Q, H)
    with torch.no_grad():
        model.W.copy_(torch.from_numpy(params.weights))
        model.b_v.copy_(torch.from_numpy(params.visible_bias))
        model.b_h.copy_(torch.from_numpy(params.hidden_bias))
    model.eval()
    return model


def default_output_dir(
    base_dir: Path,
    *,
    epoch: int,
    top_k: int,
    timeout_ms: int,
    weight_constraint: float,
    max_hiddens: int,
    num_solves: int,
    solver_mode: str,
) -> Path:
    """Mirror legacy directory naming for QUBO runs."""

    tag = (
        f"ep{epoch}_k{top_k}_wc{weight_constraint}_mh{max_hiddens}_"
        f"to{timeout_ms}_ns{num_solves}_{solver_mode}"
    )
    out_dir = base_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


__all__ = [
    "RbmParameters",
    "QuboProblem",
    "load_rbm_parameters",
    "build_qubo_problem",
    "initialise_single_rbm",
    "default_output_dir",
]
