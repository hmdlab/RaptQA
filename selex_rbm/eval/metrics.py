"""Metric computation and statistical utilities for SELEX RBM evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm, rankdata, t

from selex_rbm.models import (
    MultiTemperatureRBM,
    SingleTemperatureRBM,
    collapse_beta_potts_to_single,
    compute_pseudo_likelihood_incr,
    compute_pseudo_likelihood_incr_single,
    reconstruction_error,
    reconstruction_error_single,
)
from selex_rbm.utils import random_one_hot_sequences

LogFn = Callable[[str], None]


@dataclass
class _RBMEnergyParams:
    """Parameter bundle for AIS energy computations."""

    W_flat: torch.Tensor
    vbias_flat: torch.Tensor
    hbias: torch.Tensor
    D_len: int
    Q_alpha: int
    hidden_e_units: int
    hidden_g_units: int
    device: torch.device
    U_flat: Optional[torch.Tensor] = None
    cv_flat: Optional[torch.Tensor] = None
    bht: Optional[torch.Tensor] = None

    @property
    def vis_dim(self) -> int:
        return self.D_len * self.Q_alpha

    @property
    def H_total(self) -> int:
        return self.hidden_e_units + self.hidden_g_units


@dataclass
class MetricSamples:
    """Container for per-sequence metric samples."""

    reconstruction: np.ndarray
    pseudo_neg_loglik: np.ndarray
    ais_neg_loglik: Optional[np.ndarray] = None


@dataclass
class AggregatedMetrics:
    """Mean statistics for weighted and unweighted evaluation metrics."""

    recon_error_unweighted: float
    recon_error_weighted: float
    pseudo_neglog_unweighted: float
    pseudo_neglog_weighted: float
    ais_neglog_unweighted: Optional[float] = None
    ais_neglog_weighted: Optional[float] = None


def compute_single_metrics(
    model: SingleTemperatureRBM,
    sequences: torch.Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "none",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute reconstruction error and pseudo-likelihood for a single-β RBM."""

    recon = (
        reconstruction_error_single(model, sequences, reduction=reduction).detach().cpu().numpy()
    )
    pseudo = (
        compute_pseudo_likelihood_incr_single(
            model, sequences, single_random_site=False, reduction=reduction
        )
        .detach()
        .cpu()
        .numpy()
    )
    return recon, pseudo


def compute_beta_metrics(
    model: MultiTemperatureRBM,
    sequences: torch.Tensor,
    beta_indices: torch.Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "none",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute reconstruction error and pseudo-likelihood for a multi-β RBM."""

    recon = (
        reconstruction_error(model, sequences, beta_indices, reduction=reduction)
        .detach()
        .cpu()
        .numpy()
    )
    if getattr(model, "_has_base", True):
        pseudo = (
            compute_pseudo_likelihood_incr(
                model,
                sequences,
                beta_indices,
                single_random_site=False,
                reduction=reduction,
            )
            .detach()
            .cpu()
            .numpy()
        )
    else:
        pseudo = np.zeros_like(recon)
    return recon, pseudo


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Return the weighted mean, guarding against zero total weight."""

    total = float(np.sum(weights))
    if total <= 0:
        return float("nan")
    return float(np.sum(values * weights) / total)


def compute_weighted_and_unweighted_means(
    samples: np.ndarray,
    weights: np.ndarray,
) -> Tuple[float, float]:
    """Return (unweighted_mean, weighted_mean)."""

    return float(np.nanmean(samples)), weighted_mean(samples, weights)


collapse_potts_to_single = collapse_beta_potts_to_single


def d_cohen_z(diff_array: np.ndarray) -> float:
    std_dev = diff_array.std(ddof=1)
    return diff_array.mean() / std_dev if std_dev > 1e-9 else np.nan


def rank_biserial(diff_array: np.ndarray) -> float:
    """Return the signed rank-biserial correlation for paired differences."""

    differences = np.asarray(diff_array, dtype=float)
    differences = differences[np.isfinite(differences) & (differences != 0)]
    if differences.size == 0:
        return np.nan

    ranks = rankdata(np.abs(differences), method="average")
    positive_rank_sum = float(ranks[differences > 0].sum())
    negative_rank_sum = float(ranks[differences < 0].sum())
    total_rank_sum = positive_rank_sum + negative_rank_sum
    return (positive_rank_sum - negative_rank_sum) / total_rank_sum


def get_magnitude_description(value: float, metric_type: str) -> str:
    if np.isnan(value):
        return ""
    abs_value = abs(value)
    if metric_type == "d":
        if abs_value < 0.20:
            return "trivial"
        if abs_value < 0.50:
            return "small"
        if abs_value < 0.80:
            return "medium"
        return "large"
    if metric_type == "r":
        if abs_value < 0.10:
            return "trivial"
        if abs_value < 0.30:
            return "small"
        if abs_value < 0.50:
            return "medium"
        return "large"
    return ""


def format_p_value(p_value: float) -> str:
    if np.isnan(p_value):
        return "N/A"
    return f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.3f}"


def weighted_paired_ttest(
    diff_array: np.ndarray, weights_raw: np.ndarray
) -> Tuple[float, float, float]:
    if diff_array.size < 2 or (weights_raw <= 0).all() or weights_raw.sum() == 0:
        return np.nan, np.nan, 0.0
    weights_normalized = weights_raw / weights_raw.sum()
    mean_diff_weighted = (weights_normalized * diff_array).sum()
    sum_weights_sq = (weights_normalized**2).sum()
    if np.isclose(sum_weights_sq, 1.0):
        return np.nan, np.nan, 0.0
    variance_weighted = (weights_normalized * (diff_array - mean_diff_weighted) ** 2).sum() / (
        1 - sum_weights_sq
    )
    effective_sample_size = 1.0 / sum_weights_sq
    if variance_weighted <= 1e-12 or effective_sample_size <= 1:
        return np.nan, np.nan, max(0.0, effective_sample_size - 1.0)
    t_statistic = mean_diff_weighted / np.sqrt(variance_weighted / effective_sample_size)
    df_effective = effective_sample_size - 1.0
    p_value_ttest = 2 * t.sf(abs(t_statistic), df=df_effective)
    return t_statistic, p_value_ttest, df_effective


def weighted_cohens_d(diff_array: np.ndarray, weights_raw: np.ndarray) -> float:
    if diff_array.size < 2 or (weights_raw <= 0).all() or weights_raw.sum() == 0:
        return np.nan
    weights_normalized = weights_raw / weights_raw.sum()
    mean_diff_weighted = (weights_normalized * diff_array).sum()
    sum_weights_sq = (weights_normalized**2).sum()
    if np.isclose(sum_weights_sq, 1.0):
        return np.nan
    variance_weighted = (weights_normalized * (diff_array - mean_diff_weighted) ** 2).sum() / (
        1 - sum_weights_sq
    )
    return mean_diff_weighted / np.sqrt(variance_weighted) if variance_weighted > 1e-12 else np.nan


def weighted_wilcoxon_signedrank_test(
    x_samples: np.ndarray, y_samples: np.ndarray, weights_raw: np.ndarray
) -> Tuple[float, float, float]:
    differences = y_samples - x_samples
    valid_data_mask = (differences != 0) & (weights_raw > 0)
    if not valid_data_mask.any():
        return 0.0, 1.0, 0.0
    effective_differences, effective_weights = (
        differences[valid_data_mask],
        weights_raw[valid_data_mask],
    )
    if effective_differences.size == 0:
        return 0.0, 1.0, 0.0
    sort_order = np.argsort(np.abs(effective_differences))
    sorted_differences, sorted_weights = (
        effective_differences[sort_order],
        effective_weights[sort_order],
    )
    cumulative_weights = np.cumsum(sorted_weights)
    ranks_population = cumulative_weights - sorted_weights / 2.0
    signed_ranks_values = ranks_population * np.sign(sorted_differences)
    T_statistic_wilcoxon = np.sum(sorted_weights * signed_ranks_values)
    variance_T = np.sum((sorted_weights * ranks_population) ** 2)
    z_statistic_wilcoxon = (
        T_statistic_wilcoxon / np.sqrt(variance_T) if variance_T > 1e-12 else np.nan
    )
    p_value_wilcoxon = (
        2 * norm.sf(abs(z_statistic_wilcoxon))
        if variance_T > 1e-12 and not np.isnan(z_statistic_wilcoxon)
        else np.nan
    )
    sum_weighted_ranks = np.sum(sorted_weights * ranks_population)
    rank_biserial_corr = (
        T_statistic_wilcoxon / sum_weighted_ranks if sum_weighted_ranks != 0 else np.nan
    )
    return z_statistic_wilcoxon, p_value_wilcoxon, rank_biserial_corr


def calculate_overlap_ratio(set1: set[str], set2: set[str]) -> float:
    if not set1:
        return 0.0
    return len(set1 & set2) / float(len(set1))


def recommend_statistical_test(p_value_normality: float, metric_description: str) -> str:
    if np.isnan(p_value_normality):
        return f"{metric_description}: Normality test failed or data insufficient."
    test_to_recommend = "Wilcoxon signed-rank test" if p_value_normality < 0.05 else "Paired t-test"
    return f"{metric_description}: Recommend {test_to_recommend}."


def _rbm_joint_energy(
    vis_flat_batch: torch.Tensor,
    hid_batch: torch.Tensor,
    energy_params: _RBMEnergyParams,
) -> torch.Tensor:
    """Calculate E(v,h) = -v^T b_v - h^T b_h - v^T W h."""

    h_E = hid_batch[:, : energy_params.hidden_e_units]
    term_E_vWh = -(vis_flat_batch @ energy_params.W_flat * h_E).sum(dim=1)
    term_E_hb = -(h_E @ energy_params.hbias)
    term_E_vb = -(vis_flat_batch @ energy_params.vbias_flat)
    energy = term_E_vWh + term_E_hb + term_E_vb

    if (
        energy_params.hidden_g_units > 0
        and energy_params.U_flat is not None
        and energy_params.bht is not None
        and energy_params.cv_flat is not None
    ):
        h_G = hid_batch[:, energy_params.hidden_e_units :]
        term_G_vUh = -(vis_flat_batch @ energy_params.U_flat * h_G).sum(dim=1)
        term_G_hb = -(h_G @ energy_params.bht)
        term_G_vb = -(vis_flat_batch @ energy_params.cv_flat)
        energy = energy + term_G_vUh + term_G_hb + term_G_vb

    return energy


def _rbm_free_energy_for_beta_scaled_model(
    vis_flat_batch: torch.Tensor,
    base_energy_params: _RBMEnergyParams,
    current_beta_scaling: float,
) -> torch.Tensor:
    with torch.no_grad():
        lin_E = (vis_flat_batch @ base_energy_params.W_flat) + base_energy_params.hbias.unsqueeze(0)

        lin_G = None
        if (
            base_energy_params.hidden_g_units > 0
            and base_energy_params.U_flat is not None
            and base_energy_params.bht is not None
        ):
            lin_G = (vis_flat_batch @ base_energy_params.U_flat) + base_energy_params.bht.unsqueeze(
                0
            )

        energy_bias = -current_beta_scaling * torch.matmul(
            vis_flat_batch, base_energy_params.vbias_flat
        )
        if base_energy_params.hidden_g_units > 0 and base_energy_params.cv_flat is not None:
            energy_bias = energy_bias - current_beta_scaling * torch.matmul(
                vis_flat_batch, base_energy_params.cv_flat
            )

        free_term_E = -torch.sum(F.softplus(current_beta_scaling * lin_E), dim=1)
        free_term_G = (
            -torch.sum(F.softplus(current_beta_scaling * lin_G), dim=1)
            if lin_G is not None
            else torch.zeros_like(free_term_E)
        )
        return energy_bias + free_term_E + free_term_G


def _make_power_beta_schedule(
    num_steps_K: int, exponent_alpha: float, device: torch.device
) -> torch.Tensor:
    if num_steps_K == 0:
        return torch.tensor([0.0, 1.0], device=device, dtype=torch.float32)
    k_values = torch.arange(num_steps_K + 1, device=device, dtype=torch.float32)
    return (k_values / num_steps_K).pow(exponent_alpha)


def _estimate_log_Z_ais_tempering(
    base_energy_params: _RBMEnergyParams,
    num_ais_chains: int,
    num_intermediate_betas_K: int,
    num_gibbs_steps_S: int,
    beta_schedule_exponent_alpha: float,
    device: torch.device,
    *,
    log_fn: Optional[LogFn] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    log = log_fn or (lambda msg: None)
    with torch.no_grad():
        D_len = base_energy_params.D_len
        Q_alpha = base_energy_params.Q_alpha
        H_E_units = base_energy_params.hidden_e_units
        H_G_units = base_energy_params.hidden_g_units
        H_total = H_E_units + H_G_units

        vis_dim_flat = D_len * Q_alpha
        log_Z0_value = D_len * torch.log(
            torch.tensor(Q_alpha, device=device, dtype=torch.float32)
        ) + H_total * torch.log(torch.tensor(2.0, device=device, dtype=torch.float32))
        ais_beta_schedule_values = _make_power_beta_schedule(
            num_intermediate_betas_K, beta_schedule_exponent_alpha, device
        )

        log_importance_ratios_sum = torch.zeros(num_ais_chains, device=device)
        current_vis_chains_one_hot = random_one_hot_sequences(
            num_ais_chains,
            D_len,
            Q_alpha,
            device=device,
            dtype=torch.float32,
            flatten=False,
        )
        current_vis_chains_flat = current_vis_chains_one_hot.view(num_ais_chains, vis_dim_flat)
        current_hid_chains = torch.randint(
            0, 2, (num_ais_chains, H_total), device=device, dtype=torch.float32
        )
        energy_total_prev = _rbm_joint_energy(
            current_vis_chains_flat, current_hid_chains, base_energy_params
        )
        for k_schedule_idx in range(1, num_intermediate_betas_K + 1):
            beta_ais_prev = ais_beta_schedule_values[k_schedule_idx - 1]
            beta_ais_curr = ais_beta_schedule_values[k_schedule_idx]
            log_importance_ratios_sum += -(beta_ais_curr - beta_ais_prev) * energy_total_prev

            for _ in range(num_gibbs_steps_S):
                h_E_field = (
                    current_vis_chains_flat @ base_energy_params.W_flat
                ) + base_energy_params.hbias.unsqueeze(0)
                prob_h_E = torch.sigmoid(beta_ais_curr * h_E_field)
                h_E = torch.bernoulli(prob_h_E)

                if (
                    H_G_units > 0
                    and base_energy_params.U_flat is not None
                    and base_energy_params.bht is not None
                ):
                    h_G_field = (
                        current_vis_chains_flat @ base_energy_params.U_flat
                    ) + base_energy_params.bht.unsqueeze(0)
                    prob_h_G = torch.sigmoid(beta_ais_curr * h_G_field)
                    h_G = torch.bernoulli(prob_h_G)
                    current_hid_chains = torch.cat([h_E, h_G], dim=1)
                else:
                    current_hid_chains = h_E

                vis_logits_E = (
                    h_E @ base_energy_params.W_flat.T
                ) + base_energy_params.vbias_flat.unsqueeze(0)

                if (
                    H_G_units > 0
                    and base_energy_params.U_flat is not None
                    and base_energy_params.cv_flat is not None
                ):
                    vis_logits_G = (
                        current_hid_chains[:, H_E_units:] @ base_energy_params.U_flat.T
                    ) + base_energy_params.cv_flat.unsqueeze(0)
                else:
                    vis_logits_G = torch.zeros_like(vis_logits_E)

                vis_logits_flat = beta_ais_curr * (vis_logits_E + vis_logits_G)
                vis_logits_structured = vis_logits_flat.view(num_ais_chains, D_len, Q_alpha)
                vis_probs_structured = F.softmax(vis_logits_structured, dim=-1)
                vis_probs_reshaped = vis_probs_structured.reshape(-1, Q_alpha)
                sampled_indices_vis = torch.multinomial(vis_probs_reshaped, num_samples=1)
                vis_one_hot_flat_new = torch.zeros_like(vis_probs_reshaped, device=device).scatter_(
                    1, sampled_indices_vis, 1.0
                )
                current_vis_chains_flat = vis_one_hot_flat_new.view(num_ais_chains, vis_dim_flat)
            energy_total_prev = _rbm_joint_energy(
                current_vis_chains_flat, current_hid_chains, base_energy_params
            )

        shift = log_importance_ratios_sum.max()
        exp_w_shifted = torch.exp(log_importance_ratios_sum - shift)
        mean_exp = exp_w_shifted.mean()
        log_Z_inc = torch.log(mean_exp) + shift

        log_ZK_final_estimated = log_Z0_value + log_Z_inc

        if num_ais_chains > 1:
            var_exp = (
                (exp_w_shifted.pow(2).mean() - mean_exp.pow(2))
                * num_ais_chains
                / (num_ais_chains - 1)
            )
            std_err_log_ratio = torch.sqrt(var_exp / num_ais_chains) / mean_exp
        else:
            std_err_log_ratio = torch.tensor(float("nan"), device=device)
            log("[WARNING] AIS SEM_logZ cannot be reliably computed with M=1 chain.")

        return log_ZK_final_estimated, std_err_log_ratio


def _get_rbm_base_params_and_final_beta(
    rbm_model_instance: SingleTemperatureRBM | MultiTemperatureRBM,
    beta_idx_for_potts_model: Optional[int],
    target_device: torch.device,
) -> Tuple[_RBMEnergyParams, float]:
    D_len, Q_alpha = rbm_model_instance.D, rbm_model_instance.Q
    if isinstance(rbm_model_instance, SingleTemperatureRBM):
        hidden_e_units = rbm_model_instance.hidden_units
        hidden_g_units = 0
    else:
        hidden_e_units = rbm_model_instance.hidden_units
        hidden_g_units = int(rbm_model_instance.hidden_units_g or 0)

    vis_dim_flat = D_len * Q_alpha
    W_base_flat = rbm_model_instance.W.view(vis_dim_flat, hidden_e_units)
    vbias_flat = rbm_model_instance.b_v.view(vis_dim_flat)
    hbias = rbm_model_instance.b_h

    if isinstance(rbm_model_instance, MultiTemperatureRBM):
        if hidden_g_units > 0:
            U_flat = rbm_model_instance.U.view(vis_dim_flat, hidden_g_units)
            cv_flat = rbm_model_instance.c_v.view(vis_dim_flat)
            bht = rbm_model_instance.b_ht
        else:
            U_flat = None
            cv_flat = None
            bht = None
        beta_schedule_all_values = rbm_model_instance.beta_schedule()
        if beta_idx_for_potts_model is None:
            raise ValueError("beta_idx_for_potts_model must be provided for MultiTemperatureRBM")
        beta_E_final = beta_schedule_all_values[beta_idx_for_potts_model].item()
        W_base_flat = W_base_flat * beta_E_final
        vbias_flat = vbias_flat * beta_E_final
        hbias = hbias * beta_E_final
        final_beta_target_scaling = 1.0
    else:
        U_flat = None
        cv_flat = None
        bht = None
        final_beta_target_scaling = 1.0

    base_energy_parameters = _RBMEnergyParams(
        W_flat=W_base_flat,
        vbias_flat=vbias_flat,
        hbias=hbias,
        D_len=D_len,
        Q_alpha=Q_alpha,
        hidden_e_units=hidden_e_units,
        hidden_g_units=hidden_g_units,
        device=target_device,
        U_flat=U_flat,
        cv_flat=cv_flat,
        bht=bht,
    )
    return base_energy_parameters, final_beta_target_scaling


def compute_ais_log_likelihood_temperature_annealing(
    rbm_model_instance: SingleTemperatureRBM | MultiTemperatureRBM,
    v_data_batch_input: torch.Tensor,
    b_data_batch_for_potts_model: Optional[torch.Tensor],
    num_ais_chains: int,
    K_intermediate_betas_ais: int,
    S_gibbs_steps_ais: int,
    ais_beta_exponent_alpha: float,
    target_device: torch.device,
    *,
    log_fn: Optional[LogFn] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    log = log_fn or (lambda msg: None)
    potts_beta_idx_for_data: Optional[int] = None
    if isinstance(rbm_model_instance, MultiTemperatureRBM):
        if b_data_batch_for_potts_model is None:
            raise ValueError("b_data_batch_for_potts_model is required for MultiTemperatureRBM.")
        if not (b_data_batch_for_potts_model[0] == b_data_batch_for_potts_model).all():
            log(
                "[WARN] AIS called with varying beta indices; using first sample's beta_idx for all."
            )
        potts_beta_idx_for_data = int(b_data_batch_for_potts_model[0].item())
    base_params, final_beta_for_target = _get_rbm_base_params_and_final_beta(
        rbm_model_instance, potts_beta_idx_for_data, target_device
    )
    log_Z_estimated_value, std_err_log_Z_value = _estimate_log_Z_ais_tempering(
        base_energy_params=base_params,
        num_ais_chains=num_ais_chains,
        num_intermediate_betas_K=K_intermediate_betas_ais,
        num_gibbs_steps_S=S_gibbs_steps_ais,
        beta_schedule_exponent_alpha=ais_beta_exponent_alpha,
        device=target_device,
        log_fn=log_fn,
    )
    with torch.no_grad():
        v_data_flat_input = v_data_batch_input.view(v_data_batch_input.shape[0], -1)
        free_energy_for_data_batch = _rbm_free_energy_for_beta_scaled_model(
            v_data_flat_input, base_params, final_beta_for_target
        )
    ais_log_likelihood_batch = -free_energy_for_data_batch - log_Z_estimated_value
    return ais_log_likelihood_batch, std_err_log_Z_value
