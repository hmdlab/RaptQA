"""Hidden-unit diagnostics built on the modular SELEX RBM stack."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import tomllib

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from logomaker import Logo
from scipy.special import expit

from selex_rbm.data import RnaSeqBetaDataset
from selex_rbm.models import AugmentedVisibleLayout, MultiTemperatureRBM, SingleTemperatureRBM

LOGGER = logging.getLogger(__name__)

__all__ = [
    "HiddenUnitPlotConfig",
    "HiddenUnitStats",
    "HiddenUnitDiagnostics",
    "load_hidden_unit_config",
    "run_from_config",
    "run_hidden_unit_plots",
]


@dataclass
class HiddenUnitPlotConfig:
    """Configuration payload for hidden-unit diagnostics."""

    data_dir: Path
    checkpoint_dir: Path
    epoch: int
    beta_index: int = -1
    bin_hist: int = 20
    out_dpi: int = 600
    csv_encoding: str = "utf-8-sig"
    output_dir: Optional[Path] = None
    max_units: Optional[int] = None  # Optional cap for smoke/unit tests
    emit_dot_logo: bool = False


@dataclass
class HiddenUnitStats:
    """Aggregated metrics for a single hidden unit."""

    unit_index: int
    beta_index: int
    weight_norm: float
    weight_mean: float
    weight_std: float
    bias: float
    mean_activation: float
    delta_energy: float
    information_content: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "unit_index": self.unit_index,
            "beta_index": self.beta_index,
            "weight_norm": self.weight_norm,
            "weight_mean": self.weight_mean,
            "weight_std": self.weight_std,
            "bias": self.bias,
            "mean_activation": self.mean_activation,
            "delta_energy": self.delta_energy,
            "information_content": self.information_content,
        }


@dataclass
class HiddenUnitDiagnostics:
    """Structured outputs emitted by the diagnostics pipeline."""

    output_dir: Path
    stats_csv: Path
    figure_paths: List[Path]
    summary_json: Path
    stats: List[HiddenUnitStats]


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------


def load_hidden_unit_config(path: str | Path) -> HiddenUnitPlotConfig:
    with Path(path).open("rb") as fh:
        payload = tomllib.load(fh)

    def _required_path(key: str) -> Path:
        if key not in payload:
            raise KeyError(f"Missing required key: {key}")
        return Path(payload[key])

    def _optional_path(key: str) -> Optional[Path]:
        return Path(payload[key]) if key in payload else None

    return HiddenUnitPlotConfig(
        data_dir=_required_path("data_dir"),
        checkpoint_dir=_required_path("checkpoint_dir"),
        epoch=int(payload.get("epoch", 0)),
        beta_index=int(payload.get("beta_index", -1)),
        bin_hist=int(payload.get("bin_hist", 20)),
        out_dpi=int(payload.get("out_dpi", 600)),
        csv_encoding=str(payload.get("csv_encoding", "utf-8-sig")),
        output_dir=_optional_path("output_dir"),
        max_units=(int(payload["max_units"]) if "max_units" in payload else None),
        emit_dot_logo=bool(payload.get("emit_dot_logo", False)),
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_output_dir(cfg: HiddenUnitPlotConfig) -> Path:
    if cfg.output_dir is not None:
        base = Path(cfg.output_dir)
        base.mkdir(parents=True, exist_ok=True)
        return base
    inferred = Path(cfg.checkpoint_dir) / f"epoch_{cfg.epoch}" / "hidden_units"
    inferred.mkdir(parents=True, exist_ok=True)
    return inferred


def _infer_num_betas(state_dict: dict) -> int:
    if "beta_schedule.fixed_betas" in state_dict:
        return int(state_dict["beta_schedule.fixed_betas"].shape[0])
    if "beta_schedule.diff_params" in state_dict:
        return int(state_dict["beta_schedule.diff_params"].shape[0] + 2)
    return 1


def _load_scaled_parameters(
    ckpt_path: Path,
    beta_index: int,
) -> Tuple[
    str,
    Optional[np.ndarray],
    Optional[np.ndarray],
    int,
    float,
    Optional[np.ndarray],
    Optional[np.ndarray],
    AugmentedVisibleLayout,
]:
    payload = torch.load(ckpt_path, map_location="cpu")
    state = payload.get("model_state_dict", payload)
    if isinstance(state, dict):
        if any(str(key).startswith("rbm.") for key in state):
            state = {str(key).replace("rbm.", "", 1): value for key, value in state.items()}

    weight_param = state.get("W")
    dot_param = state.get("W_dot")
    has_base = isinstance(weight_param, torch.Tensor)
    if has_base:
        D, Q, hidden_e = weight_param.shape
    elif isinstance(dot_param, torch.Tensor):
        D, _, hidden_e = dot_param.shape
        Q = 4
    else:
        raise ValueError("Unable to infer visible dimensions from checkpoint.")

    dot_tokens = dot_param.shape[1] if isinstance(dot_param, torch.Tensor) else 0

    schedule_keys = [k for k in state if k.startswith("beta_schedule")]
    if schedule_keys:
        u_param = next((v for k, v in state.items() if k.endswith("U")), None)
        if isinstance(u_param, torch.Tensor):
            hidden_g = u_param.shape[2]
        elif isinstance(state.get("U_dot"), torch.Tensor):
            hidden_g = state["U_dot"].shape[2]
        else:
            hidden_g = hidden_e
        num_betas = _infer_num_betas(state)
        visible_layout = AugmentedVisibleLayout(
            sequence_length=D,
            base_states=Q,
            include_base=has_base,
            dot_tokens=dot_tokens,
        )
        potts_model = MultiTemperatureRBM(
            D,
            Q,
            hidden_units=hidden_e,
            num_betas=num_betas,
            hidden_units_g=hidden_g,
            l1_square_lambda=0.0,
            beta_reg_lambda=0.0,
            l1_lambda=0.0,
            diversity_lambda=0.0,
            use_non_negative=False,
            visible_layout=visible_layout,
        ).to(torch.device("cpu"))
        potts_model.load_state_dict(state, strict=False)
        betas = potts_model.beta_schedule().detach().cpu().numpy()
        idx = beta_index % len(betas) if len(betas) else 0
        beta = float(betas[idx])
        weight = (
            (potts_model.W.detach().cpu().numpy()) * beta
            if potts_model.W is not None
            else None
        )
        bias = (
            (potts_model.b_h.detach().cpu().numpy()) * beta
            if potts_model.b_h is not None
            else None
        )
        dot_weight = (
            (potts_model.W_dot.detach().cpu().numpy()) * beta
            if potts_model.W_dot is not None
            else None
        )
        dot_bias = (
            (potts_model.b_dot.detach().cpu().numpy()) * beta
            if potts_model.b_dot is not None
            else None
        )
        return "MultiTemperatureRBM", weight, bias, idx, beta, dot_weight, dot_bias, visible_layout

    single_model = SingleTemperatureRBM(D, Q, hidden_e).to(torch.device("cpu"))
    single_model.load_state_dict(state, strict=False)
    weight = single_model.W.detach().cpu().numpy()
    bias = single_model.b_h.detach().cpu().numpy()
    layout = AugmentedVisibleLayout.base_only(D, Q)
    return "SingleTemperatureRBM", weight, bias, 0, 1.0, None, None, layout


def _information_content(weight_matrix: np.ndarray) -> float:
    pwm = np.exp(weight_matrix - weight_matrix.max(axis=1, keepdims=True))
    pwm /= pwm.sum(axis=1, keepdims=True) + 1e-12
    ic = (pwm * np.log2((pwm + 1e-12) / 0.25)).sum()
    return float(ic)


def _draw_unit_figure(
    w_unit: np.ndarray,
    sequences: np.ndarray,
    logits: np.ndarray,
    cfg: HiddenUnitPlotConfig,
    title: str,
    output_path: Path,
) -> None:
    fig = plt.figure(figsize=(9, 3), dpi=cfg.out_dpi, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[3, 2, 1], wspace=0.35)

    ax_logo = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1])
    ax_text = fig.add_subplot(gs[0, 2])
    ax_text.axis("off")

    seq_len = w_unit.shape[0]
    Logo(
        pd.DataFrame(w_unit, columns=list("ACGU")),
        ax=ax_logo,
        color_scheme={"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"},
        shade_below=0.0,
        vpad=0.05,
    )
    tick_positions = [i - 0.5 for i in range(5, seq_len + 1, 5)]
    tick_labels = [str(i) for i in range(5, seq_len + 1, 5)]
    for pos in tick_positions:
        ax_logo.axvline(x=pos, color="gray", linestyle="--", linewidth=0.7, alpha=0.8)
    ax_logo.set_xticks(tick_positions)
    ax_logo.set_xticklabels(tick_labels, fontsize=8)
    ax_logo.set_ylabel("Weight")
    ax_logo.set_xlabel("Position")

    inputs = (sequences * w_unit[None, :, :]).sum(axis=(1, 2))
    ax_hist.hist(inputs, bins=cfg.bin_hist, density=True, color="lightgray", edgecolor="black")
    xs = np.linspace(inputs.min() if inputs.size else -1, inputs.max() if inputs.size else 1, 300)
    sig_ax = ax_hist.twinx()
    sig_ax.plot(xs, expit(xs), "r-", linewidth=1.4)
    ax_hist.set_title("Input distribution")
    ax_hist.set_xlabel("⟨W, v⟩")
    ax_hist.set_ylabel("Density")
    sig_ax.set_ylabel("σ(x)")

    ax_text.text(0.02, 0.98, title, fontsize=11, va="top", ha="left", transform=ax_text.transAxes)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.9))
    fig.savefig(output_path, dpi=cfg.out_dpi)
    plt.close(fig)


def _draw_dot_logo(
    w_unit_dot: np.ndarray,
    cfg: HiddenUnitPlotConfig,
    title: str,
    output_path: Path,
    tokens: Sequence[str],
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(9, 2.5), dpi=cfg.out_dpi, constrained_layout=True)
    columns = list(tokens)
    if len(columns) != w_unit_dot.shape[1]:
        columns = [str(i) for i in range(w_unit_dot.shape[1])]
    color_scheme = {
        ".": "#2ca02c",
        "(": "#1f77b4",
        ")": "#ff7f0e",
    }
    Logo(
        pd.DataFrame(w_unit_dot, columns=columns),
        ax=ax,
        color_scheme=color_scheme,
        shade_below=0.0,
        vpad=0.05,
    )
    seq_len = w_unit_dot.shape[0]
    tick_positions = [i - 0.5 for i in range(5, seq_len + 1, 5)]
    tick_labels = [str(i) for i in range(5, seq_len + 1, 5)]
    for pos in tick_positions:
        ax.axvline(x=pos, color="gray", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_ylabel("Weight")
    ax.set_xlabel("Position")
    ax.set_title(title)
    fig.savefig(output_path, dpi=cfg.out_dpi)
    plt.close(fig)


def _infer_dot_alphabet(checkpoint_dir: Path, expected: int) -> List[str]:
    if expected <= 0:
        return []
    default = [".", "(", ")"][:expected]
    config_path = checkpoint_dir / "config_resolved.toml"
    if config_path.exists():
        try:
            payload = tomllib.load(config_path.open("rb"))
        except (OSError, tomllib.TOMLDecodeError):
            return default
        dot_cfg = (
            payload.get("runtime", {})
            .get("struct_features", {})
            .get("dot_bracket", {})
        )
        if isinstance(dot_cfg, dict):
            alphabet = dot_cfg.get("alphabet")
            if isinstance(alphabet, list) and len(alphabet) == expected:
                return [str(sym) for sym in alphabet]
    return default


def _compute_stats_for_unit(
    w_unit: np.ndarray,
    bias: float,
    logits: np.ndarray,
    unit_index: int,
    beta_index: int,
) -> HiddenUnitStats:
    probs = expit(logits)
    log_term = np.log1p(np.exp(logits))
    mean_activation = float(probs.mean())
    if np.any(probs > 0.5):
        delta_energy = float(log_term[probs > 0.5].mean() - log_term.mean())
    else:
        delta_energy = 0.0
    return HiddenUnitStats(
        unit_index=unit_index,
        beta_index=beta_index,
        weight_norm=float(np.linalg.norm(w_unit)),
        weight_mean=float(w_unit.mean()),
        weight_std=float(w_unit.std()),
        bias=float(bias),
        mean_activation=mean_activation,
        delta_energy=delta_energy,
        information_content=_information_content(w_unit),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_from_config(cfg: HiddenUnitPlotConfig) -> HiddenUnitDiagnostics:
    ckpt_path = Path(cfg.checkpoint_dir) / f"checkpoint_epoch_{cfg.epoch}.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    output_dir = _resolve_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        model_kind,
        weight,
        bias,
        beta_idx,
        beta_value,
        dot_weight,
        _dot_bias,
        _visible_layout,
    ) = _load_scaled_parameters(ckpt_path, cfg.beta_index)
    LOGGER.info(
        "Loaded %s checkpoint for hidden-unit diagnostics (beta_idx=%d, beta=%.3f)",
        model_kind,
        beta_idx,
        beta_value,
    )

    if weight is None or bias is None:
        raise ValueError("Base weight matrix is required for hidden-unit diagnostics.")

    dataset = RnaSeqBetaDataset(str(cfg.data_dir))
    onehot = dataset.onehot_cpu.numpy()
    D = dataset.get_mode_length()
    sequences = onehot.reshape(-1, D, 4)
    X_flat = onehot
    dot_tokens = dot_weight.shape[1] if dot_weight is not None else 0
    dot_alphabet = _infer_dot_alphabet(Path(cfg.checkpoint_dir), dot_tokens)

    stats: List[HiddenUnitStats] = []
    figure_paths: List[Path] = []

    units = weight.shape[2]
    if cfg.max_units is not None:
        units = min(units, cfg.max_units)

    for unit_idx in range(units):
        w_unit = weight[:, :, unit_idx]
        b_unit = bias[unit_idx]
        logits = X_flat @ w_unit.reshape(-1) + b_unit
        unit_stats = _compute_stats_for_unit(w_unit, b_unit, logits, unit_idx, beta_idx)
        stats.append(unit_stats)

        title = (
            f"Unit {unit_idx} | β idx {beta_idx} | ‖W‖={unit_stats.weight_norm:.2f} | "
            f"⟨h⟩={unit_stats.mean_activation:.3f} | ΔE={unit_stats.delta_energy:.3f}"
        )
        fig_path = output_dir / f"rbm_hidden_unit{unit_idx:03d}_beta{beta_idx}.png"
        _draw_unit_figure(w_unit, sequences, logits, cfg, title, fig_path)
        figure_paths.append(fig_path)

        if cfg.emit_dot_logo and dot_weight is not None and dot_tokens > 0:
            w_unit_dot = dot_weight[:, :, unit_idx]
            dot_title = f"Unit {unit_idx} dot-weights | β idx {beta_idx}"
            dot_path = (
                output_dir
                / f"rbm_hidden_unit{unit_idx:03d}_beta{beta_idx}_dot.png"
            )
            _draw_dot_logo(w_unit_dot, cfg, dot_title, dot_path, dot_alphabet)
            figure_paths.append(dot_path)

    stats_records = [s.as_dict() for s in stats]
    stats_csv = output_dir / f"rbm_hidden_stats_beta{beta_idx}.csv"
    pd.DataFrame(stats_records).to_csv(stats_csv, index=False, encoding=cfg.csv_encoding)

    summary_json = output_dir / "hidden_unit_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "model_kind": model_kind,
                "epoch": cfg.epoch,
                "beta_index": beta_idx,
                "beta_value": beta_value,
                "unit_count": len(stats),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return HiddenUnitDiagnostics(
        output_dir=output_dir,
        stats_csv=stats_csv,
        figure_paths=figure_paths,
        summary_json=summary_json,
        stats=stats,
    )


def run_hidden_unit_plots(cfg: HiddenUnitPlotConfig) -> Path:
    """Compatibility shim returning the output directory path."""

    diagnostics = run_from_config(cfg)
    return diagnostics.output_dir
