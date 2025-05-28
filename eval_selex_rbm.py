#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_selex_rbm.py
==========================
SELEX 用 Potts型 RBM (SingleBetaRBM / BetaPottsRBM) の性能評価スクリプト

このスクリプトは、SELEXデータで学習されたSingleBetaRBMおよびBetaPottsRBMの
性能を評価します。read count (RC) を重みとした汎化性能評価に加え、
Annealed Importance Sampling (AIS) を用いた対数尤度の近似値（標準誤差付き）も算出します。
依存ライブラリ:
  - selex_rbm_core.py (同ディレクトリにあるRBM実装)
  - numpy, torch, matplotlib, scipy, statsmodels
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import (
    norm,
    pearsonr,
    probplot,
    shapiro,
    spearmanr,
    t,
    ttest_rel,
    wilcoxon,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from selex_rbm_core import (
    BetaPottsRBM,
    RnaSeqBetaDataset,
    SingleBetaRBM,
    compute_pseudo_likelihood_incr,
    compute_pseudo_likelihood_incr_single,
    onehot_to_rna_seq,
    pick_free_gpu,
    reconstruction_error,
    reconstruction_error_single,
    sample_from_rbm,
    sample_from_single_rbm,
)

# ======================= CLI & ユーザ設定 ===========================
DO_W = True  # 重み付き統計を出力
DO_UW = True  # 等重み統計を出力

COMPUTE_AIS = True
N_AIS_CHAINS = 50
K_AIS_INTERMEDIATE_DISTRIBUTIONS = 1000
S_AIS_GIBBS_STEPS = 2
AIS_BETA_SCHEDULE_ALPHA = 4.0

# ----------------------- パス関連 -----------------------
# DATA_DIR = Path("./rna_csv")
# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8"
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8"
# )
# EPOCH: int = 19999
# EPOCH: int = 18850
# EPOCH: int = 5000


# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4"
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
# )
# EPOCH: int = 19999
# EPOCH: int = 18850
# EPOCH: int = 5000


# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8"
# )
# EPOCH: int = 19999
# EPOCH: int = 3600


# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4"
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
# )
# EPOCH: int = 19999
# EPOCH: int = 3600


DATA_DIR = Path("./rna_csv_log")

# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8"
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8"
# )
# EPOCH: int = 19999


CKPT_DIR_SINGLE = DATA_DIR / Path(
    "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4"
)
CKPT_DIR = DATA_DIR / Path(
    "Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
)
EPOCH: int = 19999


# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8"
# )
# EPOCH: int = 19999
# EPOCH: int = 3600


# CKPT_DIR_SINGLE = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4"
# )
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4"
# )
# EPOCH: int = 19999
# EPOCH: int = 3600


# DATA_DIR = Path("./toy_data_10")  # CSV & split_info.json
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_100_epochsPre_100_cd_2_usePCD_True_NHU_8"
# )
# CKPT_DIR_SINGLE = CKPT_DIR
# EPOCH: int = 50

# TOP_N: int = 1000000
TOP_N: int = 50
MAX_N: int = 100  # Overlap@N の最大 N
NUM_SAMPLES: int = 100_000  # 生成サンプル数
# NUM_SAMPLES: int = 1_000  # 生成サンプル数
BURN_IN: int = 50
SEED: int = 1234

primary_ckpt_dir_for_nhu = (
    CKPT_DIR_SINGLE
    if CKPT_DIR_SINGLE.exists() and "NHU_" in str(CKPT_DIR_SINGLE)
    else CKPT_DIR
)
match_nhu = re.search(r"NHU_(\d+)$", str(primary_ckpt_dir_for_nhu))
if not match_nhu:
    FAC_HIDDEN_UNIT = 4
    print(
        f"[WARNING] NHU not found in '{primary_ckpt_dir_for_nhu}', FAC_HIDDEN_UNIT defaulting to {FAC_HIDDEN_UNIT}"
    )
else:
    FAC_HIDDEN_UNIT = int(match_nhu.group(1))
    print(f"[INFO] Extracted FAC_HIDDEN_UNIT = {FAC_HIDDEN_UNIT} from CKPT_DIR name.")

SINGLE_CKPT = CKPT_DIR_SINGLE / "pretrained_single_rbm.pth"
POTTS_CKPT = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"
SPLIT_JSON = DATA_DIR / "split_info.json"
RESULT_DIR_SUFFIX = (
    f"_AIS_K{K_AIS_INTERMEDIATE_DISTRIBUTIONS}_M{N_AIS_CHAINS}_S{S_AIS_GIBBS_STEPS}_alpha{AIS_BETA_SCHEDULE_ALPHA}"
    if COMPUTE_AIS
    else ""
)
RESULT_DIR = (
    CKPT_DIR
    / f"eval_epoch_{EPOCH}_topN_{TOP_N}_samples_{NUM_SAMPLES}{RESULT_DIR_SUFFIX}"
)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_TXT = RESULT_DIR / "evaluation_summary.txt"

REQUIRED_FILES_DICT = {
    "SingleBetaRBM Ckpt": SINGLE_CKPT,
    "BetaPottsRBM Ckpt": POTTS_CKPT,
    "Split JSON": SPLIT_JSON,
}
missing_files = [
    name for name, path in REQUIRED_FILES_DICT.items() if not path.is_file()
]
if missing_files:
    error_message = "[ERROR] Missing files:\n"
    [
        error_message := error_message + f"  - {name}: '{REQUIRED_FILES_DICT[name]}'\n"
        for name in missing_files
    ]
    sys.stderr.write(error_message)
    sys.exit(1)

_summary_messages: list[str] = []


def log_message(message: str = ""):
    print(message)
    _summary_messages.append(message)


log_message("=== Evaluation Script Start ===")
log_message(f"Results dir: {RESULT_DIR}")
for name, path in REQUIRED_FILES_DICT.items():
    log_message(f"[INFO] Using - {name}: {path}")
FREQ_ALREADY_LOG: bool = DATA_DIR.name.lower().endswith("log")
log_message(f"[INFO] RC already log-transformed (FREQ_ALREADY_LOG): {FREQ_ALREADY_LOG}")
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
log_message(f"[INFO] Random seeds set to {SEED}.")


def d_cohen_z(diff_array: np.ndarray) -> float:
    std_dev = diff_array.std(ddof=1)
    return diff_array.mean() / std_dev if std_dev > 1e-9 else np.nan


def rank_biserial(diff_array: np.ndarray) -> float:
    n_positive = (diff_array > 0).sum()
    n_negative = (diff_array < 0).sum()
    N_total_signed = n_positive + n_negative
    return (n_positive - n_negative) / N_total_signed if N_total_signed > 0 else np.nan


def get_magnitude_description(value: float, metric_type: str) -> str:
    """効果量の大きさの目安を文字列で返す"""
    if np.isnan(value):
        return ""
    abs_value = abs(value)
    if metric_type == "d":  # Cohen's d
        if abs_value < 0.20:
            return "trivial"
        elif abs_value < 0.50:
            return "small"
        elif abs_value < 0.80:
            return "medium"
        else:
            return "large"
    elif metric_type == "r":  # Correlation coefficient like rank-biserial
        if abs_value < 0.10:
            return "trivial"
        elif abs_value < 0.30:
            return "small"
        elif abs_value < 0.50:
            return "medium"
        else:
            return "large"
    return ""  # Unknown metric type


def format_p_value(p_value: float) -> str:
    if np.isnan(p_value):
        return "N/A"
    return f"{p_value:.2e}" if p_value < 0.001 else f"{p_value:.3f}"


def log_table(
    table_title: str, column_headers: list[str], table_rows_data: list[list[str]]
):
    log_message("")
    log_message(table_title)
    log_message("-" * len(table_title))
    col_widths = [
        max(
            len(h),
            *(
                len(str(row_data[i]))
                for row_data in table_rows_data
                if i < len(row_data)
            ),
        )
        for i, h in enumerate(column_headers)
    ]
    header_line_str = " | ".join(h.ljust(w) for h, w in zip(column_headers, col_widths))
    separator_line_str = "-+-".join("-" * w for w in col_widths)
    log_message(header_line_str)
    log_message(separator_line_str)
    for r_idx, r_content in enumerate(table_rows_data):
        try:
            log_message(
                " | ".join(
                    (
                        str(r_content[i]).ljust(col_widths[i])
                        if i < len(r_content)
                        else "".ljust(col_widths[i])
                    )
                    for i in range(len(column_headers))
                )
            )
        except IndexError:
            log_message(
                f"[ERROR] Table formatting IndexError at row {r_idx}, data: {r_content}"
            )
            continue
    log_message("")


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
    variance_weighted = (
        weights_normalized * (diff_array - mean_diff_weighted) ** 2
    ).sum() / (1 - sum_weights_sq)
    effective_sample_size = 1.0 / sum_weights_sq
    if variance_weighted <= 1e-12 or effective_sample_size <= 1:
        return np.nan, np.nan, max(0.0, effective_sample_size - 1.0)
    t_statistic = mean_diff_weighted / np.sqrt(
        variance_weighted / effective_sample_size
    )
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
    variance_weighted = (
        weights_normalized * (diff_array - mean_diff_weighted) ** 2
    ).sum() / (1 - sum_weights_sq)
    return (
        mean_diff_weighted / np.sqrt(variance_weighted)
        if variance_weighted > 1e-12
        else np.nan
    )


def weighted_wilcoxon_signedrank_test(
    x_samples: np.ndarray, y_samples: np.ndarray, weights_raw: np.ndarray
):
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


def scatter_plot_metrics_vs_rc(
    read_counts_for_x: np.ndarray,
    recon_err_s: Optional[np.ndarray],
    pseudo_neg_logpl_s: Optional[np.ndarray],
    ais_neg_logll_s: Optional[np.ndarray],
    recon_err_p: Optional[np.ndarray],
    pseudo_neg_logpl_p: Optional[np.ndarray],
    ais_neg_logll_p: Optional[np.ndarray],
    base_output_filename: Path | str,
    *,
    total_rc_for_baseline: Optional[float] = None,
    is_rc_log_transformed_input: bool = False,
    marker_plot_size: int = 7,
    seq_len_for_norm: int = 40,
    plot_title_prefix: str = "",
) -> None:
    base_out_path = Path(base_output_filename)
    x_axis_rc_data = (
        read_counts_for_x
        if is_rc_log_transformed_input
        else np.log1p(read_counts_for_x)
    )
    x_axis_label = (
        "log10(Read Count+1)"
        if not is_rc_log_transformed_input
        else "RC (log10-transformed)"
    )
    if total_rc_for_baseline is None:
        sum_rc_val_for_baseline = (
            np.sum(np.power(10, read_counts_for_x))
            if is_rc_log_transformed_input and read_counts_for_x.size > 0
            else (read_counts_for_x.sum() if read_counts_for_x.size > 0 else 0.0)
        )
    else:
        sum_rc_val_for_baseline = total_rc_for_baseline
    safe_freq_rc = (
        read_counts_for_x
        if not is_rc_log_transformed_input
        else np.power(10, read_counts_for_x)
    ) + 1e-12
    safe_total_rc_baseline = sum_rc_val_for_baseline + 1e-12
    rc_baseline_neg_logp_per_site = np.zeros_like(read_counts_for_x)
    if safe_total_rc_baseline > 0 and seq_len_for_norm > 0:
        probabilities = np.maximum(safe_freq_rc / safe_total_rc_baseline, 1e-12)
        rc_baseline_neg_logp_per_site = -np.log(probabilities) / seq_len_for_norm

    def _draw_metric_subplot(
        ax_target,
        x_data,
        y_data_s,
        y_data_p,
        y_data_ais_s,
        y_data_ais_p,
        y_label_str,
        model1_label,
        model2_label,
        show_baseline_flag,
        baseline_data,
    ):
        if y_data_s is not None:
            ax_target.scatter(
                x_data, y_data_s, s=marker_plot_size, alpha=0.65, label=model1_label
            )
        if y_data_p is not None:
            ax_target.scatter(
                x_data,
                y_data_p,
                s=marker_plot_size,
                alpha=0.65,
                marker="s",
                label=model2_label,
            )
        if y_data_ais_s is not None:
            y_data_ais_s_per_site = (
                y_data_ais_s / seq_len_for_norm
                if seq_len_for_norm > 0
                else y_data_ais_s
            )
            ax_target.scatter(
                x_data,
                y_data_ais_s_per_site,
                s=marker_plot_size,
                alpha=0.65,
                marker="^",
                label=f"{model1_label} AIS",
            )
        if y_data_ais_p is not None:
            y_data_ais_p_per_site = (
                y_data_ais_p / seq_len_for_norm
                if seq_len_for_norm > 0
                else y_data_ais_p
            )
            ax_target.scatter(
                x_data,
                y_data_ais_p_per_site,
                s=marker_plot_size,
                alpha=0.65,
                marker="v",
                label=f"{model2_label} AIS",
            )
        if show_baseline_flag and baseline_data is not None:
            ax_target.plot(
                x_data,
                baseline_data,
                linestyle="--",
                color=(0.85, 0.15, 0.15, 0.8),
                linewidth=1.3,
                label="RC Baseline (-logP/L)",
            )
        ax_target.set_xlabel(x_axis_label)
        ax_target.set_ylabel(y_label_str)
        ax_target.grid(True, linestyle=":", alpha=0.6)
        ax_target.legend(frameon=True, fontsize="small", loc="best")

    fig_comb, axes_comb = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    _draw_metric_subplot(
        axes_comb[0],
        x_axis_rc_data,
        recon_err_s,
        recon_err_p,
        None,
        None,
        "Recon Error / site",
        "SingleRBM",
        "PottsRBM",
        False,
        None,
    )
    _draw_metric_subplot(
        axes_comb[1],
        x_axis_rc_data,
        pseudo_neg_logpl_s,
        pseudo_neg_logpl_p,
        ais_neg_logll_s,
        ais_neg_logll_p,
        "neg-logLikelihood / site",
        "SingleRBM",
        "PottsRBM",
        True,
        rc_baseline_neg_logp_per_site,
    )
    fig_comb.suptitle(
        f"{plot_title_prefix}Metrics vs. RC (Top {read_counts_for_x.shape[0]} seqs) - Combined",
        fontsize=14,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig_comb.savefig(base_out_path)
    plt.close(fig_comb)
    log_message(f"[INFO] Scatter plot (Combined) saved: {base_out_path}")
    if (
        recon_err_s is not None
        or pseudo_neg_logpl_s is not None
        or ais_neg_logll_s is not None
    ):
        fig_s, axes_s = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
        _draw_metric_subplot(
            axes_s[0],
            x_axis_rc_data,
            recon_err_s,
            None,
            None,
            None,
            "Recon Error / site",
            "SingleRBM",
            "",
            False,
            None,
        )
        _draw_metric_subplot(
            axes_s[1],
            x_axis_rc_data,
            pseudo_neg_logpl_s,
            None,
            ais_neg_logll_s,
            None,
            "neg-logLikelihood / site",
            "SingleRBM",
            "",
            True,
            rc_baseline_neg_logp_per_site,
        )
        fig_s.suptitle(
            f"{plot_title_prefix}Metrics vs. RC (Top {read_counts_for_x.shape[0]} seqs) - SingleRBM Only",
            fontsize=14,
            y=0.99,
        )
        single_output_path = base_out_path.with_name(
            base_out_path.stem + "_single" + base_out_path.suffix
        )
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig_s.savefig(single_output_path)
        plt.close(fig_s)
        log_message(f"[INFO] Scatter plot (SingleRBM) saved: {single_output_path}")
    if (
        recon_err_p is not None
        or pseudo_neg_logpl_p is not None
        or ais_neg_logll_p is not None
    ):
        fig_p, axes_p = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
        _draw_metric_subplot(
            axes_p[0],
            x_axis_rc_data,
            None,
            recon_err_p,
            None,
            None,
            "Recon Error / site",
            "",
            "PottsRBM",
            False,
            None,
        )
        _draw_metric_subplot(
            axes_p[1],
            x_axis_rc_data,
            None,
            pseudo_neg_logpl_p,
            None,
            ais_neg_logll_p,
            "neg-logLikelihood / site",
            "",
            "PottsRBM",
            True,
            rc_baseline_neg_logp_per_site,
        )
        fig_p.suptitle(
            f"{plot_title_prefix}Metrics vs. RC (Top {read_counts_for_x.shape[0]} seqs) - PottsRBM Only",
            fontsize=14,
            y=0.99,
        )
        potts_output_path = base_out_path.with_name(
            base_out_path.stem + "_potts" + base_out_path.suffix
        )
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        fig_p.savefig(potts_output_path)
        plt.close(fig_p)
        log_message(f"[INFO] Scatter plot (PottsRBM) saved: {potts_output_path}")


def load_split_indices_and_seqs(
    dataset: RnaSeqBetaDataset, split_json_path: Path
) -> Tuple[List[int], List[int], Set[str], Set[str]]:
    """データ分割情報JSONを読み込み、train/testのインデックスリストとシーケンスセットを返す"""
    with split_json_path.open("r", encoding="utf-8") as f_json:
        split_data_info = json.load(f_json)

    train_sequences_set = set(split_data_info["train_seqs"])
    test_sequences_set = set(split_data_info["test_seqs"])

    train_data_indices: List[int] = []
    test_data_indices: List[int] = []

    for i in range(len(dataset)):
        # get_full_recordは (onehot_vis, beta_idx, read_count, sequence_string) を返すと仮定
        _, _, _, sequence_string = dataset.get_full_record(i)

        if sequence_string in test_sequences_set:
            test_data_indices.append(i)
        elif sequence_string in train_sequences_set:  # testでなく、trainに含まれる場合
            train_data_indices.append(i)
        else:
            # シーケンスがtest_sequences_setにもtrain_sequences_setにも含まれない場合の処理
            raise ValueError(
                f"Sequence '{sequence_string}' at index {i} not found in either train or test sets."
            )

    return (
        train_data_indices,
        test_data_indices,
        train_sequences_set,
        test_sequences_set,
    )


def get_top_n_sequences_from_indices(
    dataset: RnaSeqBetaDataset, data_indices: Sequence[int], n_top_sequences: int
) -> List[Tuple[int, str, float]]:
    candidate_sequences_list = []
    for original_idx in data_indices:
        _onehot_vis, _beta_idx, read_count_val, sequence_str = dataset.get_full_record(
            original_idx
        )
        candidate_sequences_list.append((original_idx, read_count_val, sequence_str))
    candidate_sequences_list.sort(key=lambda item_tuple: item_tuple[1], reverse=True)
    return [
        (idx, seq, rc_val)
        for idx, rc_val, seq in candidate_sequences_list[:n_top_sequences]
    ]


def get_tensors_from_indices(
    dataset: RnaSeqBetaDataset, data_indices: Sequence[int], target_device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    visible_tensors_list, beta_indices_list = [], []
    for original_idx in data_indices:
        onehot_visible_tensor, beta_idx_val, *_ = dataset.get_full_record(original_idx)
        visible_tensors_list.append(onehot_visible_tensor.unsqueeze(0))
        beta_indices_list.append(beta_idx_val)
    v_batch_tensor = torch.cat(visible_tensors_list).to(target_device)
    b_batch_tensor = torch.tensor(
        beta_indices_list, device=target_device, dtype=torch.long
    )
    return v_batch_tensor, b_batch_tensor


def weighted_mean(data_array: np.ndarray, weights_array: np.ndarray) -> float:
    if weights_array.sum() == 0:
        return np.nan
    return (weights_array * data_array).sum() / weights_array.sum()


def calculate_overlap_ratio(set1: Set, set2: Set) -> float:
    if not set1:
        return 0.0
    return len(set1 & set2) / float(len(set1))


def recommend_statistical_test(
    p_value_normality: float, metric_description: str
) -> str:
    if np.isnan(p_value_normality):
        return f"{metric_description}: Normality test failed or data insufficient."
    test_to_recommend = (
        "Wilcoxon signed-rank test" if p_value_normality < 0.05 else "Paired t-test"
    )
    weighting_applied = " (weighted)" if DO_W else " (unweighted)"
    return f"{metric_description}: Recommend {test_to_recommend}{weighting_applied}."


@dataclass
class _RBMEnergyParams:
    W_flat: torch.Tensor
    vbias_flat: torch.Tensor
    hbias: torch.Tensor
    D_len: int
    Q_alpha: int
    H_units: int
    device: torch.device

    @property
    def vis_dim(self) -> int:
        return self.D_len * self.Q_alpha


def _rbm_joint_energy(
    vis_flat_batch: torch.Tensor,
    hid_batch: torch.Tensor,
    energy_params: _RBMEnergyParams,
) -> torch.Tensor:
    """Calculates E(v,h) = -vT*b_v - hT*b_h - vT*W*h. P(v,h) ~ exp(-E(v,h))."""
    term_vWh = -torch.sum((vis_flat_batch @ energy_params.W_flat) * hid_batch, dim=1)
    term_vbv = -torch.matmul(vis_flat_batch, energy_params.vbias_flat)
    term_hbh = -torch.matmul(hid_batch, energy_params.hbias)
    return term_vWh + term_vbv + term_hbh


def _rbm_free_energy_for_beta_scaled_model(
    vis_flat_batch: torch.Tensor,
    base_energy_params: _RBMEnergyParams,
    current_beta_scaling: float,
) -> torch.Tensor:
    with torch.no_grad():
        scaled_vbias_term = -current_beta_scaling * torch.matmul(
            vis_flat_batch, base_energy_params.vbias_flat
        )
        hidden_field_unscaled = (
            vis_flat_batch @ base_energy_params.W_flat
        ) + base_energy_params.hbias.unsqueeze(0)
        scaled_hidden_field = current_beta_scaling * hidden_field_unscaled
        softplus_sum_term = -torch.sum(F.softplus(scaled_hidden_field), dim=1)
        return scaled_vbias_term + softplus_sum_term


def _make_power_beta_schedule(
    num_steps_K: int, exponent_alpha: float, device: torch.device
) -> torch.Tensor:
    if num_steps_K == 0:
        return torch.tensor([0.0, 1.0], device=device, dtype=torch.float32)
    k_values = torch.arange(num_steps_K + 1, device=device, dtype=torch.float32)
    return (k_values / num_steps_K).pow(exponent_alpha)


def _estimate_log_Z_ais_tempering(
    base_energy_params: _RBMEnergyParams,
    final_beta_for_target_model: float,
    num_ais_chains: int,
    num_intermediate_betas_K: int,
    num_gibbs_steps_S: int,
    beta_schedule_exponent_alpha: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        D_len, Q_alpha, H_units = (
            base_energy_params.D_len,
            base_energy_params.Q_alpha,
            base_energy_params.H_units,
        )
        vis_dim_flat = D_len * Q_alpha
        log_Z0_value = D_len * torch.log(
            torch.tensor(Q_alpha, dtype=torch.float32, device=device)
        ) + H_units * torch.log(torch.tensor(2.0, dtype=torch.float32, device=device))
        _power_betas_0_to_1 = _make_power_beta_schedule(
            num_intermediate_betas_K, beta_schedule_exponent_alpha, device
        )
        ais_beta_schedule_values = _power_betas_0_to_1 * final_beta_for_target_model
        log_importance_ratios_sum = torch.zeros(num_ais_chains, device=device)
        cat_idx_vis_init = torch.randint(
            0, Q_alpha, (num_ais_chains, D_len), device=device
        )
        current_vis_chains_one_hot = F.one_hot(
            cat_idx_vis_init, num_classes=Q_alpha
        ).to(torch.float32)
        current_vis_chains_flat = current_vis_chains_one_hot.view(
            num_ais_chains, vis_dim_flat
        )
        current_hid_chains = torch.randint(
            0, 2, (num_ais_chains, H_units), device=device, dtype=torch.float32
        )
        energy_at_prev_step = _rbm_joint_energy(
            current_vis_chains_flat, current_hid_chains, base_energy_params
        )
        for k_schedule_idx in range(1, num_intermediate_betas_K + 1):
            beta_ais_prev = ais_beta_schedule_values[k_schedule_idx - 1]
            beta_ais_curr = ais_beta_schedule_values[k_schedule_idx]
            log_importance_ratios_sum += (
                -(beta_ais_curr - beta_ais_prev) * energy_at_prev_step
            )
            for _ in range(num_gibbs_steps_S):
                hidden_field_unscaled_at_v = (
                    current_vis_chains_flat @ base_energy_params.W_flat
                ) + base_energy_params.hbias.unsqueeze(0)
                prob_h_given_v = torch.sigmoid(
                    beta_ais_curr * hidden_field_unscaled_at_v
                )
                current_hid_chains = torch.bernoulli(prob_h_given_v)
                vis_logits_flat_unscaled_at_h = (
                    current_hid_chains @ base_energy_params.W_flat.T
                ) + base_energy_params.vbias_flat.unsqueeze(0)
                vis_logits_structured_unscaled_at_h = (
                    vis_logits_flat_unscaled_at_h.view(num_ais_chains, D_len, Q_alpha)
                )
                vis_probs_structured = F.softmax(
                    beta_ais_curr * vis_logits_structured_unscaled_at_h, dim=-1
                )
                N_chains_local, _, Q_choices_local = vis_probs_structured.shape
                vis_probs_reshaped = vis_probs_structured.reshape(-1, Q_choices_local)
                sampled_indices_vis = torch.multinomial(
                    vis_probs_reshaped, num_samples=1
                )
                vis_one_hot_flat_new = torch.zeros_like(
                    vis_probs_reshaped, device=device
                ).scatter_(1, sampled_indices_vis, 1.0)
                current_vis_chains_flat = vis_one_hot_flat_new.view(N_chains_local, -1)
            energy_at_prev_step = _rbm_joint_energy(
                current_vis_chains_flat, current_hid_chains, base_energy_params
            )

        shift = log_importance_ratios_sum.max()  # 数値安定化用シフト
        exp_w_shifted = torch.exp(log_importance_ratios_sum - shift)

        mean_exp = exp_w_shifted.mean()  # E[e^{w}]
        log_Z_inc = torch.log(mean_exp) + shift  # log( Σ e^{w} / M )

        log_ZK_final_estimated = log_Z0_value + log_Z_inc  # ← ここが本体

        if num_ais_chains > 1:
            var_exp = (
                (exp_w_shifted.pow(2).mean() - mean_exp.pow(2))
                * num_ais_chains
                / (num_ais_chains - 1)
            )
            std_err_log_ratio = torch.sqrt(var_exp / num_ais_chains) / mean_exp

        else:
            std_err_log_ratio = torch.tensor(float("nan"), device=device)
        if num_ais_chains == 1:
            log_message(
                "[WARNING] AIS SEM_logZ cannot be reliably computed with M=1 chain."
            )

        return log_ZK_final_estimated, std_err_log_ratio


def _get_rbm_base_params_and_final_beta(
    rbm_model_instance: SingleBetaRBM | BetaPottsRBM,
    beta_idx_for_potts_model: int | None,
    target_device: torch.device,
) -> Tuple[_RBMEnergyParams, float]:
    D_len, Q_alpha = rbm_model_instance.D, rbm_model_instance.Q
    H_units = rbm_model_instance.hidden_units
    vis_dim_flat = D_len * Q_alpha
    if isinstance(rbm_model_instance, SingleBetaRBM):
        W_base_flat = rbm_model_instance.W.reshape(vis_dim_flat, H_units)
        vbias_base_flat = rbm_model_instance.b_v.reshape(vis_dim_flat)
        hbias_base = rbm_model_instance.b_h
        final_beta_target_scaling = 1.0
    elif isinstance(rbm_model_instance, BetaPottsRBM):
        if beta_idx_for_potts_model is None:
            raise ValueError(
                "beta_idx_for_potts_model must be provided for BetaPottsRBM."
            )
        if not (
            hasattr(rbm_model_instance, "W")
            and hasattr(rbm_model_instance, "b_v")
            and hasattr(rbm_model_instance, "b_h")
            and hasattr(rbm_model_instance, "beta_schedule")
            and callable(rbm_model_instance.beta_schedule)
        ):
            log_message(
                "[FATAL ERROR] BetaPottsRBM does not match expected structure for AIS v3."
            )
            raise AttributeError("BetaPottsRBM structure mismatch.")
        W_base_flat = rbm_model_instance.W.reshape(vis_dim_flat, H_units)
        vbias_base_flat = rbm_model_instance.b_v.reshape(vis_dim_flat)
        hbias_base = rbm_model_instance.b_h
        beta_schedule_all_values = rbm_model_instance.beta_schedule()
        final_beta_target_scaling = beta_schedule_all_values[
            beta_idx_for_potts_model
        ].item()
    else:
        raise TypeError(
            f"Unsupported RBM model type for AIS: {type(rbm_model_instance)}"
        )
    base_energy_parameters = _RBMEnergyParams(
        W_flat=W_base_flat,
        vbias_flat=vbias_base_flat,
        hbias=hbias_base,
        D_len=D_len,
        Q_alpha=Q_alpha,
        H_units=H_units,
        device=target_device,
    )
    return base_energy_parameters, final_beta_target_scaling


def compute_ais_log_likelihood_temperature_annealing(
    rbm_model_instance: SingleBetaRBM | BetaPottsRBM,
    v_data_batch_input: torch.Tensor,
    b_data_batch_for_potts_model: torch.Tensor | None,
    num_ais_chains: int,
    K_intermediate_betas_ais: int,
    S_gibbs_steps_ais: int,
    ais_beta_exponent_alpha: float,
    target_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    potts_beta_idx_for_data = None
    if isinstance(rbm_model_instance, BetaPottsRBM):
        if b_data_batch_for_potts_model is None:
            raise ValueError(
                "b_data_batch_for_potts_model is required for BetaPottsRBM."
            )
        if not (b_data_batch_for_potts_model[0] == b_data_batch_for_potts_model).all():
            log_message(
                "[WARN] AIS for PottsRBM (TempAnneal) called with varying beta_idx in batch. Using first sample's beta_idx for all."
            )
        potts_beta_idx_for_data = b_data_batch_for_potts_model[0].item()
    base_rbm_energy_params, final_beta_for_target = _get_rbm_base_params_and_final_beta(
        rbm_model_instance, potts_beta_idx_for_data, target_device
    )
    log_Z_estimated_value, std_err_log_Z_value = _estimate_log_Z_ais_tempering(
        base_energy_params=base_rbm_energy_params,
        final_beta_for_target_model=final_beta_for_target,
        num_ais_chains=num_ais_chains,
        num_intermediate_betas_K=K_intermediate_betas_ais,
        num_gibbs_steps_S=S_gibbs_steps_ais,
        beta_schedule_exponent_alpha=ais_beta_exponent_alpha,
        device=target_device,
    )
    with torch.no_grad():
        v_data_flat_input = v_data_batch_input.view(v_data_batch_input.shape[0], -1)
        free_energy_for_data_batch = _rbm_free_energy_for_beta_scaled_model(
            v_data_flat_input, base_rbm_energy_params, final_beta_for_target
        )
    ais_log_likelihood_batch = -free_energy_for_data_batch - log_Z_estimated_value
    return ais_log_likelihood_batch, std_err_log_Z_value


def main():
    ds = RnaSeqBetaDataset(DATA_DIR)
    tr_idx, te_idx, train_seqs_set, _ = load_split_indices_and_seqs(ds, SPLIT_JSON)
    dev = pick_free_gpu()
    log_message(f"[INFO] Using device: {dev}")
    D_len, Q_alpha = ds.get_mode_length(), 4
    H_units = D_len * FAC_HIDDEN_UNIT
    num_betas = ds.get_num_betas()
    log_message(
        f"[INFO] Model dimensions: D_len={D_len}, Q_alpha={Q_alpha}, H_units={H_units}, Num_Betas={num_betas}"
    )
    rc_sum_final_round = 0.0
    count_final_round = 0
    for i in range(len(ds)):
        _, beta_idx, rc_val, _ = ds.get_full_record(i)
        if beta_idx == num_betas - 1:
            rc_sum_final_round += (
                np.power(10, rc_val)
                if FREQ_ALREADY_LOG and rc_val > -np.inf
                else rc_val
            )
            count_final_round += 1
    log_message(
        f"[INFO] Total raw read count (final round, for {count_final_round} entries): {rc_sum_final_round:.2f}"
    )
    s_rbm = SingleBetaRBM(D_len, Q_alpha, H_units).to(dev)
    s_rbm.load_state_dict(torch.load(SINGLE_CKPT, map_location=dev)["model_state_dict"])
    s_rbm.eval()
    log_message(f"[INFO] Loaded SingleBetaRBM from {SINGLE_CKPT}")
    p_rbm = BetaPottsRBM(D_len, Q_alpha, H_units, num_betas).to(dev)
    p_rbm.load_state_dict(torch.load(POTTS_CKPT, map_location=dev)["model_state_dict"])
    p_rbm.eval()
    log_message(f"[INFO] Loaded BetaPottsRBM from {POTTS_CKPT} (Epoch {EPOCH})")
    if COMPUTE_AIS and isinstance(p_rbm, BetaPottsRBM):
        if not (
            hasattr(p_rbm, "W")
            and hasattr(p_rbm, "b_v")
            and hasattr(p_rbm, "b_h")
            and hasattr(p_rbm, "beta_schedule")
            and callable(p_rbm.beta_schedule)
        ):
            log_message(
                "[FATAL ERROR] AIS v3.x requires BetaPottsRBM structure. Check selex_rbm_core.py."
            )
            sys.exit(1)
        log_message("[INFO] BetaPottsRBM structure appears compatible with AIS v3.x.")

    final_round_test_indices = [
        i for i in te_idx if ds.get_full_record(i)[1] == num_betas - 1
    ]
    if not final_round_test_indices:
        log_message("[ERROR] No test data for final round.")
        sys.exit(1)
    topN_test_data_tuples = get_top_n_sequences_from_indices(
        ds, final_round_test_indices, TOP_N
    )
    if not topN_test_data_tuples:
        log_message(f"[ERROR] No Top-{TOP_N} data.")
        sys.exit(1)
    topN_original_indices = [t[0] for t in topN_test_data_tuples]
    v_batch_test, b_batch_test = get_tensors_from_indices(
        ds, topN_original_indices, dev
    )
    log_message("\n[INFO] Calculating Reconstruction Error and Pseudo-LogLikelihood...")
    re_s = (
        reconstruction_error_single(s_rbm, v_batch_test, reduction="none").cpu().numpy()
    )
    pl_s = (
        compute_pseudo_likelihood_incr_single(
            s_rbm, v_batch_test, single_random_site=False, reduction="none"
        )
        .cpu()
        .numpy()
    )
    re_p = (
        reconstruction_error(p_rbm, v_batch_test, b_batch_test, reduction="none")
        .cpu()
        .numpy()
    )
    pl_p = (
        compute_pseudo_likelihood_incr(
            p_rbm,
            v_batch_test,
            b_batch_test,
            single_random_site=False,
            reduction="none",
        )
        .cpu()
        .numpy()
    )
    ais_neg_ll_s_mean, ais_neg_ll_p_mean = np.nan, np.nan
    ais_sem_s, ais_sem_p = np.nan, np.nan
    ais_neg_ll_s_wmean, ais_neg_ll_p_wmean = np.nan, np.nan
    ais_ll_s_all_samples, ais_ll_p_all_samples = None, None
    if COMPUTE_AIS:
        log_message(
            f"\n[INFO] Computing AIS log-likelihood (M={N_AIS_CHAINS}, K={K_AIS_INTERMEDIATE_DISTRIBUTIONS}, S={S_AIS_GIBBS_STEPS}, β-α={AIS_BETA_SCHEDULE_ALPHA})"
        )
        log_message("[INFO] This may take a significant amount of time...")
        ais_ll_s_raw, std_err_logZ_s_raw = (
            compute_ais_log_likelihood_temperature_annealing(
                s_rbm,
                v_batch_test,
                None,
                N_AIS_CHAINS,
                K_AIS_INTERMEDIATE_DISTRIBUTIONS,
                S_AIS_GIBBS_STEPS,
                AIS_BETA_SCHEDULE_ALPHA,
                dev,
            )
        )
        ais_ll_s_all_samples = ais_ll_s_raw.cpu().numpy()
        ais_neg_ll_s_mean = -ais_ll_s_all_samples.mean() / D_len
        ais_sem_s = std_err_logZ_s_raw.item() / D_len
        log_message(
            f"[INFO] Mean AIS neg-logLL (SingleRBM): {ais_neg_ll_s_mean:.4f} ± {ais_sem_s:.4f} (SEM for logZ)"
        )
        try:
            ais_ll_p_raw, std_err_logZ_p_raw = (
                compute_ais_log_likelihood_temperature_annealing(
                    p_rbm,
                    v_batch_test,
                    b_batch_test,
                    N_AIS_CHAINS,
                    K_AIS_INTERMEDIATE_DISTRIBUTIONS,
                    S_AIS_GIBBS_STEPS,
                    AIS_BETA_SCHEDULE_ALPHA,
                    dev,
                )
            )
            ais_ll_p_all_samples = ais_ll_p_raw.cpu().numpy()
            ais_neg_ll_p_mean = -ais_ll_p_all_samples.mean() / D_len
            ais_sem_p = std_err_logZ_p_raw.item() / D_len
            log_message(
                f"[INFO] Mean AIS neg-logLL (PottsRBM): {ais_neg_ll_p_mean:.4f} ± {ais_sem_p:.4f} (SEM for logZ)"
            )
        except AttributeError as e:
            log_message(
                f"[ERROR] AIS for PottsRBM failed: {e}\n        Skipping PottsRBM AIS metrics."
            )
    rc_weights = np.asarray([t[2] for t in topN_test_data_tuples], dtype=float)
    if COMPUTE_AIS and ais_ll_s_all_samples is not None:
        ais_neg_ll_s_wmean = -weighted_mean(ais_ll_s_all_samples, rc_weights) / D_len
    if COMPUTE_AIS and ais_ll_p_all_samples is not None:
        ais_neg_ll_p_wmean = -weighted_mean(ais_ll_p_all_samples, rc_weights) / D_len
    if DO_UW or DO_W:
        table_headers_main = ["Model", "Weighting", "Recon Error", "Pseudo neg-logPL"]
        if COMPUTE_AIS:
            table_headers_main.append("AIS neg-logLL (±SEM_logZ)")

        table_rows_main = [
            ["SingleRBM", "Unweighted", f"{re_s.mean():.4f}", f"{pl_s.mean():.4f}"],
            ["PottsRBM ", "Unweighted", f"{re_p.mean():.4f}", f"{pl_p.mean():.4f}"],
            [
                "SingleRBM",
                "RC-Weighted",
                f"{weighted_mean(re_s,rc_weights):.4f}",
                f"{weighted_mean(pl_s,rc_weights):.4f}",
            ],
            [
                "PottsRBM ",
                "RC-Weighted",
                f"{weighted_mean(re_p,rc_weights):.4f}",
                f"{weighted_mean(pl_p,rc_weights):.4f}",
            ],
        ]
        if COMPUTE_AIS:
            s_ais_unw_str = (
                f"{ais_neg_ll_s_mean:.4f} ± {ais_sem_s:.4f}"
                if not np.isnan(ais_neg_ll_s_mean)
                else "N/A"
            )
            p_ais_unw_str = (
                f"{ais_neg_ll_p_mean:.4f} ± {ais_sem_p:.4f}"
                if not np.isnan(ais_neg_ll_p_mean)
                else "N/A(Failed?)"
            )
            s_ais_w_str = (
                f"{ais_neg_ll_s_wmean:.4f}"
                if not np.isnan(ais_neg_ll_s_wmean)
                else "N/A"
            )
            p_ais_w_str = (
                f"{ais_neg_ll_p_wmean:.4f}"
                if not np.isnan(ais_neg_ll_p_wmean)
                else "N/A(Failed?)"
            )
            table_rows_main[0].append(s_ais_unw_str)
            table_rows_main[1].append(p_ais_unw_str)
            table_rows_main[2].append(s_ais_w_str)
            table_rows_main[3].append(p_ais_w_str)
        log_table(
            f"Top-{TOP_N} Sequences: Mean Performance Metrics",
            table_headers_main,
            table_rows_main,
        )
    log_rc_for_corr = np.log10(rc_weights + 1) if not FREQ_ALREADY_LOG else rc_weights
    correlation_rows_data = []
    metrics_for_correlation_list = [
        (re_s, "Single ReconErr"),
        (re_p, "Potts ReconErr"),
        (pl_s, "Single PseudoNegLogPL"),
        (pl_p, "Potts PseudoNegLogPL"),
    ]
    if COMPUTE_AIS and ais_ll_s_all_samples is not None:
        metrics_for_correlation_list.append(
            (-ais_ll_s_all_samples / D_len, "Single AIS neg-logLL")
        )
    if COMPUTE_AIS and ais_ll_p_all_samples is not None:
        metrics_for_correlation_list.append(
            (-ais_ll_p_all_samples / D_len, "Potts AIS neg-logLL")
        )
    for y_metric_values, metric_tag_corr in metrics_for_correlation_list:
        if y_metric_values is None:
            continue
        valid_indices_corr = ~np.isnan(y_metric_values) & ~np.isnan(log_rc_for_corr)
        if np.sum(valid_indices_corr) < 3:
            pearson_r_val, pearson_p_val, spearman_rho_val, spearman_p_val = (
                np.nan,
                np.nan,
                np.nan,
                np.nan,
            )
        else:
            pearson_r_val, pearson_p_val = pearsonr(
                log_rc_for_corr[valid_indices_corr], y_metric_values[valid_indices_corr]
            )
            spearman_rho_val, spearman_p_val = spearmanr(
                log_rc_for_corr[valid_indices_corr], y_metric_values[valid_indices_corr]
            )
        correlation_rows_data.append(
            [
                metric_tag_corr,
                f"{pearson_r_val:+.3f}" if not np.isnan(pearson_r_val) else "N/A",
                format_p_value(pearson_p_val),
                f"{spearman_rho_val:+.3f}" if not np.isnan(spearman_rho_val) else "N/A",
                format_p_value(spearman_p_val),
            ]
        )
    x_axis_label_for_corr = (
        "log10(RC+1)" if not FREQ_ALREADY_LOG else "RC (log10-transformed)"
    )
    log_table(
        f"Correlation: Metrics vs. Read Count ({x_axis_label_for_corr})",
        ["Metric", "Pearson r", "p-value", "Spearman ρ", "p-value"],
        correlation_rows_data,
    )
    scatter_ais_neg_ll_s_data = (
        -ais_ll_s_all_samples
        if COMPUTE_AIS and ais_ll_s_all_samples is not None
        else None
    )
    scatter_ais_neg_ll_p_data = (
        -ais_ll_p_all_samples
        if COMPUTE_AIS and ais_ll_p_all_samples is not None
        else None
    )
    scatter_plot_metrics_vs_rc(
        read_counts_for_x=rc_weights,
        recon_err_s=re_s,
        pseudo_neg_logpl_s=pl_s,
        ais_neg_logll_s=scatter_ais_neg_ll_s_data,
        recon_err_p=re_p,
        pseudo_neg_logpl_p=pl_p,
        ais_neg_logll_p=scatter_ais_neg_ll_p_data,
        base_output_filename=RESULT_DIR / "scatter_freq_vs_metrics.png",
        total_rc_for_baseline=rc_sum_final_round,
        is_rc_log_transformed_input=FREQ_ALREADY_LOG,
        seq_len_for_norm=D_len,
        plot_title_prefix=f"Epoch {EPOCH} ",
    )
    diff_re_values = re_p - re_s
    diff_pl_values = pl_p - pl_s
    _, p_shapiro_re_diff = (
        shapiro(diff_re_values) if len(diff_re_values) >= 3 else (np.nan, np.nan)
    )
    _, p_shapiro_pl_diff = (
        shapiro(diff_pl_values) if len(diff_pl_values) >= 3 else (np.nan, np.nan)
    )
    log_message(
        "\n=== Shapiro-Wilk Test for Normality of Differences (Potts - Single) ==="
    )
    log_message(
        f" Recon Error diff: p={format_p_value(p_shapiro_re_diff)}  => "
        + (
            "Reject normality (p<0.05)"
            if p_shapiro_re_diff < 0.05
            else "No evidence to reject normality (p>=0.05)"
        )
    )
    log_message(
        f" Pseudo neg-logPL diff: p={format_p_value(p_shapiro_pl_diff)} => "
        + (
            "Reject normality (p<0.05)"
            if p_shapiro_pl_diff < 0.05
            else "No evidence to reject normality (p>=0.05)"
        )
    )
    p_shapiro_ais_neg_ll_diff = np.nan
    diff_ais_neg_ll_metric_values = None
    if (
        COMPUTE_AIS
        and ais_ll_s_all_samples is not None
        and ais_ll_p_all_samples is not None
    ):
        diff_ais_neg_ll_metric_values = (
            -ais_ll_p_all_samples + ais_ll_s_all_samples
        ) / D_len
    if (
        diff_ais_neg_ll_metric_values is not None
        and len(diff_ais_neg_ll_metric_values) >= 3
    ):
        _, p_shapiro_ais_neg_ll_diff = shapiro(diff_ais_neg_ll_metric_values)
    log_message(
        f" AIS neg-logLL diff: p={format_p_value(p_shapiro_ais_neg_ll_diff)} => "
        + (
            "Reject normality (p<0.05)"
            if p_shapiro_ais_neg_ll_diff < 0.05
            else "No evidence to reject normality (p>=0.05)"
        )
    )
    log_message("")
    log_message(
        "=== Recommended Statistical Test (based on normality of differences) ==="
    )
    log_message(
        " "
        + recommend_statistical_test(
            p_shapiro_re_diff, "Reconstruction Error difference"
        )
    )
    log_message(
        " "
        + recommend_statistical_test(p_shapiro_pl_diff, "Pseudo neg-logPL difference")
    )
    if COMPUTE_AIS and diff_ais_neg_ll_metric_values is not None:
        log_message(
            " "
            + recommend_statistical_test(
                p_shapiro_ais_neg_ll_diff, "AIS neg-logLL difference"
            )
        )
    log_message("")
    test_rows_unweighted_t_data, test_rows_unweighted_wilcoxon_data = [], []
    test_rows_weighted_t_data, test_rows_weighted_wilcoxon_data = [], []
    metrics_to_perform_tests_on = [
        ("Recon Error", diff_re_values, re_s, re_p),
        ("Pseudo neg-logPL", diff_pl_values, pl_s, pl_p),
    ]
    if COMPUTE_AIS and diff_ais_neg_ll_metric_values is not None:
        metrics_to_perform_tests_on.append(
            (
                "AIS neg-logLL",
                diff_ais_neg_ll_metric_values,
                -ais_ll_s_all_samples,
                -ais_ll_p_all_samples,
            )
        )
    for (
        metric_name_test,
        diff_values_test,
        x_values_test,
        y_values_test,
    ) in metrics_to_perform_tests_on:
        if diff_values_test is None or len(diff_values_test) < 2:
            continue
        if DO_UW:
            _t_stat_uw_val, _p_t_uw_val = ttest_rel(
                y_values_test, x_values_test, nan_policy="omit"
            )
            _d_z_uw_val = d_cohen_z(diff_values_test)
            test_rows_unweighted_t_data.append(
                [
                    metric_name_test,
                    f"{_t_stat_uw_val:+.3f}",
                    format_p_value(_p_t_uw_val),
                    f"{_d_z_uw_val:+.3f}",
                    get_magnitude_description(_d_z_uw_val, "d"),
                ]
            )
        try:
            _w_stat_uw_val, _p_w_uw_val = (
                wilcoxon(diff_values_test, nan_policy="propagate", zero_method="wilcox")
                if len(diff_values_test) > 0
                else (np.nan, np.nan)
            )
        except ValueError:
            _w_stat_uw_val, _p_w_uw_val = np.nan, np.nan
        _rb_uw_val = rank_biserial(diff_values_test)
        test_rows_unweighted_wilcoxon_data.append(
            [
                metric_name_test,
                f"{_w_stat_uw_val:.1f}" if not np.isnan(_w_stat_uw_val) else "N/A",
                format_p_value(_p_w_uw_val),
                f"{_rb_uw_val:+.3f}",
                get_magnitude_description(_rb_uw_val, "r"),
            ]
        )
        if DO_W:
            _t_stat_w_val, _p_t_w_val, _df_w_val = weighted_paired_ttest(
                diff_values_test, rc_weights
            )
            _d_z_w_val = weighted_cohens_d(diff_values_test, rc_weights)
            test_rows_weighted_t_data.append(
                [
                    metric_name_test,
                    f"{_t_stat_w_val:+.3f} (df≈{_df_w_val:.1f})",
                    format_p_value(_p_t_w_val),
                    f"{_d_z_w_val:+.3f}",
                    get_magnitude_description(_d_z_w_val, "d"),
                ]
            )
        _z_stat_ww_val, _p_w_ww_val, _rb_ww_val = weighted_wilcoxon_signedrank_test(
            x_values_test, y_values_test, rc_weights
        )
        test_rows_weighted_wilcoxon_data.append(
            [
                metric_name_test,
                f"{_z_stat_ww_val:+.3f}",
                format_p_value(_p_w_ww_val),
                f"{_rb_ww_val:+.3f}",
                get_magnitude_description(_rb_ww_val, "r"),
            ]
        )
    if test_rows_unweighted_t_data:
        log_table(
            "Paired t-test (Unweighted) — Cohen's d_z",
            ["Metric", "t-statistic", "p-value", "Cohen's d_z", "Magnitude"],
            test_rows_unweighted_t_data,
        )
    if test_rows_unweighted_wilcoxon_data:
        log_table(
            "Wilcoxon Signed-Rank Test (Unweighted) — Rank-Biserial r",
            ["Metric", "W-statistic", "p-value", "Rank-Biserial r", "Magnitude"],
            test_rows_unweighted_wilcoxon_data,
        )
    if test_rows_weighted_t_data:
        log_table(
            "Paired t-test (RC-Weighted) — Cohen's d_w",
            ["Metric", "t-statistic (eff. df)", "p-value", "Cohen's d_w", "Magnitude"],
            test_rows_weighted_t_data,
        )
    if test_rows_weighted_wilcoxon_data:
        log_table(
            "Wilcoxon Signed-Rank Test (RC-Weighted, Lumley & Scott) — Rank-Biserial r_w",
            ["Metric", "z-statistic", "p-value", "Rank-Biserial r_w", "Magnitude"],
            test_rows_weighted_wilcoxon_data,
        )
    log_message(
        dedent(
            """Effect Size Magnitude Guidelines:\n  Cohen's d: <0.2=trivial, <0.5=small, <0.8=medium, >=0.8=large\n  Rank-Biserial r: <0.1=trivial, <0.3=small, <0.5=medium, >=0.5=large"""
        )
    )

    def plot_hist_qq_differences(
        data_array_diffs: np.ndarray | None,
        plot_title_suffix_str: str,
        base_image_filename: str,
    ):
        if data_array_diffs is None or len(data_array_diffs) < 3:
            log_message(
                f"[INFO] Skipping hist/qq for {plot_title_suffix_str} (len={len(data_array_diffs)if data_array_diffs is not None else 0})."
            )
            return
        fig_hist_qq, axes_hist_qq = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)
        fig_hist_qq.suptitle(
            f"Distribution of Differences: {plot_title_suffix_str} (Potts - Single)",
            fontsize=12,
        )
        axes_hist_qq[0].hist(data_array_diffs, bins="auto", edgecolor="k", alpha=0.7)
        axes_hist_qq[0].set_title("Histogram of Differences")
        axes_hist_qq[0].set_xlabel("Difference Value")
        axes_hist_qq[0].set_ylabel("Frequency")
        axes_hist_qq[0].grid(True, linestyle=":", alpha=0.5)
        (osm_qq, osr_qq), (slope_qq, intercept_qq, r_sq_qq) = probplot(
            data_array_diffs, dist="norm"
        )
        axes_hist_qq[1].scatter(osm_qq, osr_qq, s=20, alpha=0.7)
        axes_hist_qq[1].plot(
            osm_qq,
            slope_qq * osm_qq + intercept_qq,
            color="r",
            lw=2,
            label=f"$R^2={r_sq_qq:.3f}$",
        )
        axes_hist_qq[1].set_title("Normal Q-Q Plot of Differences")
        axes_hist_qq[1].set_xlabel("Theoretical Quantiles")
        axes_hist_qq[1].set_ylabel("Sample Quantiles")
        axes_hist_qq[1].legend(loc="upper left", fontsize="small")
        axes_hist_qq[1].grid(True, linestyle=":", alpha=0.5)
        fig_hist_qq.tight_layout(rect=[0, 0, 1, 0.95])
        fig_hist_qq.savefig(RESULT_DIR / base_image_filename)
        plt.close(fig_hist_qq)

    plot_hist_qq_differences(
        diff_re_values, "Reconstruction Error", "recon_error_diff_dist.png"
    )
    plot_hist_qq_differences(
        diff_pl_values, "Pseudo neg-logPL", "pseudo_pl_diff_dist.png"
    )
    if COMPUTE_AIS and diff_ais_neg_ll_metric_values is not None:
        plot_hist_qq_differences(
            diff_ais_neg_ll_metric_values, "AIS neg-logLL", "ais_neg_ll_diff_dist.png"
        )
    log_message(
        "\n[INFO] Starting sequence generation and overlap analysis (novelty)..."
    )
    v_samples_s_rbm_gen = sample_from_single_rbm(s_rbm, NUM_SAMPLES, BURN_IN, dev)
    generated_seqs_s_list = [
        onehot_to_rna_seq(v_samples_s_rbm_gen[i].cpu())
        for i in range(v_samples_s_rbm_gen.size(0))
    ]
    novel_generated_seqs_s_list = [
        s for s in generated_seqs_s_list if s not in train_seqs_set
    ]
    generated_seqs_p_combined_list: List[str] = []
    if num_betas > 0:
        samples_per_beta_val = NUM_SAMPLES // num_betas + (
            1 if NUM_SAMPLES % num_betas > 0 else 0
        )
        for b_idx_gen in range(num_betas):
            v_samples_p_tmp_gen = sample_from_rbm(
                p_rbm, b_idx_gen, samples_per_beta_val, BURN_IN, dev
            )
            generated_seqs_p_combined_list.extend(
                onehot_to_rna_seq(v_samples_p_tmp_gen[i].cpu())
                for i in range(v_samples_p_tmp_gen.size(0))
            )
        novel_generated_seqs_p_list = [
            s
            for s in generated_seqs_p_combined_list[:NUM_SAMPLES]
            if s not in train_seqs_set
        ]
    else:
        log_message(
            "[WARN] Num_betas not positive. Skipping Potts sampling for novelty."
        )
        novel_generated_seqs_p_list = []

    def get_uniqueness_statistics(sequence_list: List[str]) -> Tuple[int, float, int]:
        if not sequence_list:
            return 0, 0.0, 0
        num_unique_seqs = len(set(sequence_list))
        total_seqs_generated = len(sequence_list)
        uniqueness_ratio_val = (
            num_unique_seqs / total_seqs_generated if total_seqs_generated > 0 else 0.0
        )
        return num_unique_seqs, uniqueness_ratio_val, total_seqs_generated

    unique_s_count, ratio_s_uniqueness, total_s_generated = get_uniqueness_statistics(
        novel_generated_seqs_s_list
    )
    unique_p_count, ratio_p_uniqueness, total_p_generated = get_uniqueness_statistics(
        novel_generated_seqs_p_list
    )
    log_message(
        f"Uniqueness of Novel Generated Sequences (excluded from training set):\n  SingleBetaRBM: {unique_s_count} unique / {total_s_generated} generated ({ratio_s_uniqueness:.3f} ratio)\n  BetaPottsRBM:  {unique_p_count} unique / {total_p_generated} generated ({ratio_p_uniqueness:.3f} ratio)"
    )
    freq_counter_s_novel_gen = Counter(novel_generated_seqs_s_list)
    freq_counter_p_novel_gen = Counter(novel_generated_seqs_p_list)
    final_round_test_seq_rc_counts = Counter()
    for test_original_idx in final_round_test_indices:
        _, _, rc_val_test, seq_str_test = ds.get_full_record(test_original_idx)
        final_round_test_seq_rc_counts[seq_str_test] += rc_val_test
    reference_top_N_test_sequences_list = [
        s for s, _ in final_round_test_seq_rc_counts.most_common(MAX_N)
    ]
    overlap_s_at_N_values, overlap_p_at_N_values = [], []
    n_values_for_overlap_plot = list(range(1, MAX_N + 1))
    for n_overlap_val in n_values_for_overlap_plot:
        gen_s_top_n_set = set(
            s for s, _ in freq_counter_s_novel_gen.most_common(n_overlap_val)
        )
        gen_p_top_n_set = set(
            s for s, _ in freq_counter_p_novel_gen.most_common(n_overlap_val)
        )
        ref_test_current_n_set = set(
            reference_top_N_test_sequences_list[:n_overlap_val]
        )
        overlap_s_at_N_values.append(
            calculate_overlap_ratio(ref_test_current_n_set, gen_s_top_n_set)
            if n_overlap_val > 0
            else 0
        )
        overlap_p_at_N_values.append(
            calculate_overlap_ratio(ref_test_current_n_set, gen_p_top_n_set)
            if n_overlap_val > 0
            else 0
        )
    plt.figure(figsize=(7, 5), dpi=150)
    plt.plot(
        n_values_for_overlap_plot,
        overlap_s_at_N_values,
        label="SingleRBM (Novel Generated)",
        marker="o",
        markersize=3,
        alpha=0.7,
    )
    plt.plot(
        n_values_for_overlap_plot,
        overlap_p_at_N_values,
        label="BetaPottsRBM (Novel Generated)",
        marker="s",
        markersize=3,
        alpha=0.7,
    )
    plt.xlabel("N (Number of Top Sequences Considered)")
    plt.ylabel(f"Overlap@N with Test Set Top-N (Proportion)")
    plt.title(f"Overlap@N: Generated Novel Sequences vs. Test Set (N ≤{MAX_N})")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend(fontsize="small")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "overlap_at_N_novel_vs_test.png")
    plt.close()
    log_message(
        f"[INFO] Saved Overlap@N plot to {RESULT_DIR/'overlap_at_N_novel_vs_test.png'}"
    )

    SUMMARY_TXT.write_text("\n".join(_summary_messages), encoding="utf-8")
    log_message(f"\n[INFO] Evaluation summary written to {SUMMARY_TXT}")
    log_message("[INFO] Evaluation script finished successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        error_logger = (
            log_message
            if "log_message" in globals() and callable(log_message)
            else lambda msg: print(msg, file=sys.stderr)
        )
        error_logger(f"\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        error_logger(f"[FATAL ERROR in main execution] {type(e).__name__}: {e}")
        error_logger(f"!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
        tb_str = traceback.format_exc()
        error_logger(f"Full Traceback:\n{tb_str}")
        if (
            "SUMMARY_TXT" in globals()
            and "log_message" in globals()
            and callable(log_message)
        ):
            try:
                summary_file_path = (
                    Path(SUMMARY_TXT)
                    if not isinstance(SUMMARY_TXT, Path)
                    else SUMMARY_TXT
                )
                summary_file_path.parent.mkdir(parents=True, exist_ok=True)
                with summary_file_path.open("a", encoding="utf-8") as f_summary:
                    f_summary.write(
                        f"\n\n[FATAL ERROR during main execution]\nError Type: {type(e).__name__}\nError Message: {e}\nTraceback:\n{tb_str}\n"
                    )
                error_logger(
                    f"[INFO] Fatal error information also appended to summary file: {summary_file_path}"
                )
            except Exception as e_sum_write:
                error_logger(
                    f"[ERROR] Could not write fatal error to summary file '{SUMMARY_TXT}': {e_sum_write}"
                )
        sys.exit(1)
