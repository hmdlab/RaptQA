#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_rbm_hidden.py
==================
SingleTemperatureRBM／MultiTemperatureRBM の **全隠れユニット** を
  1 PNG / ユニットで可視化 + 主要指標を CSV 出力。

表示・保存する統計（小数 2 桁）：
  ‖W‖     … Frobenius ノルム
  μ_w, σ_w … 重み平均・標準偏差
  b        … バイアス (β 倍込み)
  ⟨h⟩      … 平均発火確率
  ΔE       … 活性配列での free-energy 低下量
  IC       … Information Content (PWM 情報量, bit)

CSV は CKPT と同じフォルダに
  `rbm_hidden_stats_YYYYMMDD_HHMMSS.csv`
PNG は
  `rbm_hidden_unit###_YYYYMMDD_HHMMSS.png`
で保存。
"""

from __future__ import annotations

from selex_rbm.legacy._compat import warn_legacy_module

import re
from datetime import datetime
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from logomaker import Logo
from matplotlib import gridspec
from scipy.special import expit

from selex_rbm import RnaSeqBetaDataset
from selex_rbm.models import MultiTemperatureRBM, SingleTemperatureRBM

warn_legacy_module(__name__)
from selex_rbm.utils import pick_free_gpu

# ──────────────────────────── 設定 ────────────────────────────


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre10000_epE1000_epG_1000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.002_lrBeta0.0002_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.05_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 197000
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 199999
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor20.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor10.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor20.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.2_divFactor50.0_finalDiv100.0_threePhaseTrue"
# )
# EPOCH: int = 199999
#
#
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999

# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.005_lrBeta0.0005_lrE0.01_lrG0.0001reg0.01_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3_log")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT4")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.0001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGFalse_Npre1000000_epE100000_epG_10000_epMain0_cdPre10_usePCDTrue_hE8_hG4_batch1024_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain200000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 199999


# DATA_DIR = Path("./RAPT4")
# CKPT_DIR_SINGLE = (
#     DATA_DIR
#     / Path(
#         "Result_lrMain0.001_lrBeta0.0001_lrE0.0001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGFalse_Npre1000000_epE100000_epG_10000_epMain0_cdPre10_usePCDTrue_hE8_hG4_batch1024_pctStart0.1_divFactor10.0_finalDiv100.0"
#     )
#     / Path("pretrainE_beta8_frozenG")
# )
#
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.0001_betaReg1e-06_useETrue_useGTrue_Npre1000000_epE100000_epG_10000_epMain500000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0"
# )
# EPOCH: int = 499999


##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_posFuse_True_regFuse0.001_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_posFuse_False_regFuse0.001_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_lrE0.001_lrG0.0001reg0.01_betaReg1e-06_posFuse_False_regFuse0.0_useETrue_useGTrue_Npre1000000_epE10000_epG_10000_epMain100000_cdPre2_usePCDTrue_hE8_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 99999


# DATA_DIR = Path("./RAPT3")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 199999


DATA_DIR = Path("./CDga7")
CKPT_DIR = DATA_DIR / Path(
    "Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
)
EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.001_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path(
#     "Result_lrMain0.001_lrBeta0.0001_reg0.0005_l1_0.0_betaReg1e-06_div0.0_nonNegTrue_actSparse0.0_actTarget0_epMain100000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse"
# )
# EPOCH: int = 99999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.002_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################
# DATA_DIR = Path("./CDga7")
# CKPT_DIR = DATA_DIR / Path("Result_lrMain0.001_lrBeta0.0001_reg0.0005_betaReg1e-06_lrE0.001_lrG0.0001_useETrue_useGFalse_Npre100000000000_epE100000_epG_10000_cdPre2_epMain200000_usePCDTrue_hE4_hG4_batch65536_pctStart0.1_divFactor10.0_finalDiv100.0_threePhaseFalse")
# EPOCH: int = 199999
##############################


CKPT_PATH = CKPT_DIR / f"checkpoint_epoch_{EPOCH}.pth"

BETA_IDX = -1  # MultiTemperatureRBM 用 β index（巡回）
BIN_HIST = 20
OUT_DPI = 600
CSV_ENCODING = "utf-8-sig"


# ──────────────────────────── 出力ディレクトリ ────────────────────────────
def get_out_dir(ckpt: Path) -> Path:
    """
    ckpt 名に epoch 番号 (epoch123, checkpoint_epoch_0123 等) が
    含まれていれば <ckpt_dir>/epoch_#### を返す。
    無ければ ckpt.parent を返す。
    """
    m = re.search(r"epoch[_\-]?(\d+)", ckpt.stem, re.IGNORECASE)
    out = ckpt.parent / f"epoch_{m.group(1)}" if m else ckpt.parent
    out.mkdir(exist_ok=True)
    return out


OUT_DIR = get_out_dir(CKPT_PATH)


# ──────────────────────────── モデルロード ────────────────────────────
def _infer_num_betas(state_dict: dict) -> int:
    if "beta_schedule.fixed_betas" in state_dict:  # K <= 2
        return state_dict["beta_schedule.fixed_betas"].shape[0]
    if "beta_schedule.diff_params" in state_dict:  # K > 2
        return state_dict["beta_schedule.diff_params"].shape[0] + 2
    return 1  # フォールバック


def load_rbm(ckpt: Path, device) -> Tuple[str, torch.nn.Module]:
    """
    Checkpoint をロードし **E 系パラメータのみ** を可視化対象とする。
    G 系 (U, c_v, b_ht) は無視。ただしロード自体は行い、strict=False で破棄する。
    """
    st_raw = torch.load(ckpt, map_location=device)
    st = st_raw["model_state_dict"] if "model_state_dict" in st_raw else st_raw

    # ---------- E 系 W から基本次元を推定 ----------
    W_E = next(v for k, v in st.items() if k.endswith("W"))  # E 系
    D, Q, H_E = W_E.shape
    assert Q == 4, "Q must be 4 (A,C,G,U)"

    # ---------- モデル種別 ----------
    if any(k.startswith("beta_schedule") for k in st):
        mdl = "MultiTemperatureRBM"

        # G 系ユニット数を推定（無い場合は H_E と同じに揃える）
        U_param = next((v for k, v in st.items() if k.endswith("U")), None)
        H_G = U_param.shape[2] if U_param is not None else H_E

        K = _infer_num_betas(st)

        # 新 API: hidden_units (E) と hidden_units_g (G) を明示
        model = MultiTemperatureRBM(
            D,
            Q,
            hidden_units=H_E,  # --- E 系 ---
            num_betas=K,
            hidden_units_g=H_G,  # --- G 系（ロード用のダミーでも可）
            reg_lambda=0.0,
            beta_reg_lambda=0.0,
        ).to(device)
    else:
        mdl, model = "SingleTemperatureRBM", SingleTemperatureRBM(D, Q, H_E).to(device)

    # ---------- strict=False でロードし、G 系パラメータの欠落を許容 ----------
    model.load_state_dict(st, strict=False)
    model.eval()
    return mdl, model


# ──────────────────────────── データセット ────────────────────────────
def load_sequences(dir_: Path, target_len: int) -> np.ndarray:
    """
    指定ディレクトリの CSV 群から RnaSeqBetaDataset を生成し、
    全シーケンスの one-hot 表現を (N,D,4) の NumPy 配列で返す。

    Parameters
    ----------
    dir_ : Path
        データディレクトリ
    target_len : int
        シーケンス長 D (mode length)。reshape 用に使うだけで、
        RnaSeqBetaDataset は既にこの長さでフィルタ済み。
    """
    ds = RnaSeqBetaDataset(str(dir_))
    # すべてモード長なのでそのまま reshape
    oh_np = ds.onehot_cpu.numpy()  # shape = (N, D*4)
    return oh_np.reshape(-1, target_len, 4)  # shape = (N, D, 4)


# ──────────────────────────── 情報量 (bit) ────────────────────────────
def information_content(w: np.ndarray) -> float:
    pwm = np.exp(w - w.max(axis=1, keepdims=True))
    pwm /= pwm.sum(axis=1, keepdims=True) + 1e-12
    ic = (pwm * np.log2((pwm + 1e-12) / 0.25)).sum()
    return float(ic)


# ──────────────────────────── 描画 ────────────────────────────
def draw_unit(fig, w: np.ndarray, X: np.ndarray, b: float, stats: dict) -> None:
    gs = gridspec.GridSpec(1, 3, width_ratios=[3, 2, 1], wspace=0.35)
    ax_logo, ax_hist, ax_txt = (fig.add_subplot(gs[0, i]) for i in range(3))

    # 1) ロゴ
    logo_obj = Logo(
        pd.DataFrame(w, columns=list("ACGU")),
        ax=ax_logo,
        color_scheme={"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"},
        shade_below=0,
        vpad=0.05,
    )
    seq_len = w.shape[0]  # モチーフの長さを取得
    for i in range(5, seq_len, 5):
        # 5番目、10番目... の文字の右側に線を引く (x座標は0から始まるため i - 0.5)
        ax_logo.axvline(x=i - 0.5, color="gray", linestyle="--", linewidth=0.7, alpha=0.8)
    # モチーフの長さを取得
    seq_len = w.shape[0]

    # 目盛りの「位置」を計算 (4.5, 9.5, 14.5, ...)
    tick_positions = [i - 0.5 for i in range(5, seq_len + 1, 5)]

    # 目盛りの「ラベル」を計算 ('5', '10', '15', ...)
    tick_labels = [str(i) for i in range(5, seq_len + 1, 5)]

    # 計算した位置とラベルをプロットに設定
    ax_logo.set_xticks(tick_positions)
    ax_logo.set_xticklabels(tick_labels, fontsize=8)

    # 2) 入力ヒスト & sigmoid
    I = (X * w).sum(axis=(1, 2))
    ax_hist.hist(I, bins=BIN_HIST, density=True, color="lightgray", alpha=0.6, edgecolor="k")
    xs = np.linspace(I.min(), I.max(), 300)
    ax_sig = ax_hist.twinx()
    ax_sig.plot(xs, expit(xs + b), "r-", lw=1.4)
    ax_hist.set_xlabel("input")
    ax_hist.set_ylabel("density")
    ax_sig.set_ylabel("P(h=1)", color="r")
    ax_sig.tick_params(axis="y", colors="r")
    ax_hist.grid(alpha=0.3)

    # 3) テキスト
    txt = "\n".join(
        f"{k:6s}: {v:8.2f}" if isinstance(v, float) else f"{k:6s}: {v}" for k, v in stats.items()
    )
    ax_txt.axis("off")
    ax_txt.text(0, 1, txt, va="top", fontsize=9)


# ──────────────────────────── main ────────────────────────────
def main() -> None:
    device = pick_free_gpu()
    mdl_type, rbm = load_rbm(CKPT_PATH, device)

    # β 反映
    if mdl_type == "MultiTemperatureRBM":
        beta_idx = BETA_IDX % rbm.beta_schedule().shape[0]
        beta = float(rbm.beta_schedule()[beta_idx])
        W = rbm.W.detach().cpu().numpy() * beta
        b_h = rbm.b_h.detach().cpu().numpy() * beta
    else:
        beta = 1.0
        W = rbm.W.detach().cpu().numpy()
        b_h = rbm.b_h.detach().cpu().numpy()

    D, _, H = W.shape
    X = load_sequences(DATA_DIR, D)  # (N,D,4)
    X_flat = X.reshape(len(X), -1)  # (N,D*4)
    norms = np.linalg.norm(W.reshape(D * 4, H), axis=0)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []

    for u in range(H):
        w_u = W[:, :, u]
        b_u = float(b_h[u])

        logits = X_flat @ w_u.flatten() + b_u
        p_h = expit(logits)
        mean_h = p_h.mean()

        log_term = np.log1p(np.exp(logits))
        delta_E = log_term[p_h > 0.5].mean() - log_term.mean() if (p_h > 0.5).any() else 0.0
        ic_val = information_content(w_u)

        stats = {
            "unit": u,
            "fro_N": norms[u],
            "mu_w": w_u.mean(),
            "sd_w": w_u.std(),
            "bias": b_u,
            "mean_h": mean_h,
            "delta_E": delta_E,
            "IC": ic_val,
        }

        # -------- plot --------
        fig = plt.figure(figsize=(9, 3), dpi=OUT_DPI, constrained_layout=True)
        draw_unit(fig, w_u, X, b_u, stats)
        fig.suptitle(f"{mdl_type}  β={beta:.2f}  unit {u}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.9])
        fig.subplots_adjust(bottom=0.17)

        out_img = OUT_DIR / f"rbm_hidden_unit{u:03d}_{ts}.png"
        fig.savefig(out_img, dpi=OUT_DPI)
        plt.close(fig)
        print(f"[INFO] saved {out_img.name}")

        rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()})

    # -------- CSV --------
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / f"rbm_hidden_stats_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding=CSV_ENCODING)
    print(f"[INFO] stats CSV saved → {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
