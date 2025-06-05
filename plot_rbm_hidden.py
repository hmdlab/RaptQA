#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_rbm_hidden.py
==================
SingleBetaRBM／BetaPottsRBM の **全隠れユニット** を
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
from scipy.special import expit, logit

from selex_rbm_core import BetaPottsRBM, RnaSeqBetaDataset, SingleBetaRBM, pick_free_gpu

# ──────────────────────────── 設定 ────────────────────────────
# DATA_DIR = Path("./toy_data_10")
# CKPT_PATH = Path(
#     "./toy_data_10/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_2000_epochsPre_2000_cd_10_usePCD_True_NHU_8/checkpoint_epoch_1999.pth"
# )


# DATA_DIR = Path("./rna_csv")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./rna_csv/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
#     "./rna_csv/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )


# DATA_DIR = Path("./rna_csv_log")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     # "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./rna_csv_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_4/checkpoint_epoch_19999.pth"
#     "./rna_csv_log/Result_lrMain_0.001_lrBeta_0.001_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_0_epochsPre_20000_cd_2_usePCD_True_NHU_4/pretrained_single_rbm.pth"
# )


# DATA_DIR = Path("./RAPT20")  # SELEX CSV 保存ディレクトリ
# CKPT_PATH = Path(
#     # "./RAPT20/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
#     # "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
#     "./RAPT20/Result_lrMain_0.0002_lrBeta_0.0002_reg_0.1_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
# )

DATA_DIR = Path("./RAPT20_log")  # SELEX CSV 保存ディレクトリ
CKPT_PATH = Path(
    # "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_1000_cd_2_usePCD_True_NHU_8/pretrained_single_rbm.pth"
    "./RAPT20_log/Result_lrMain_0.0005_lrBeta_0.0005_reg_0.001_betaReg_1e-06_distReg_0.0_epochsMain_20000_epochsPre_0_cd_2_usePCD_True_NHU_8/checkpoint_epoch_19999.pth"
)


BETA_IDX = -1  # BetaPottsRBM 用 β index（巡回）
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
def load_rbm(ckpt: Path, device) -> Tuple[str, torch.nn.Module]:
    st = torch.load(ckpt, map_location=device)
    st = st["model_state_dict"] if "model_state_dict" in st else st
    W = next(v for k, v in st.items() if k.endswith("W"))
    D, Q, H = W.shape
    assert Q == 4, "Q must be 4 (A,C,G,U)"

    if any(k.startswith("beta_schedule") for k in st):
        mdl = "BetaPottsRBM"
        K = (
            st["beta_schedule.diff_params"].shape[0] + 1
            if "beta_schedule.diff_params" in st
            else 1
        )
        model = BetaPottsRBM(D, Q, H, K).to(device)
    else:
        mdl, model = "SingleBetaRBM", SingleBetaRBM(D, Q, H).to(device)

    model.load_state_dict(st, strict=False)
    model.eval()
    return mdl, model


# ──────────────────────────── データセット ────────────────────────────
def load_sequences(dir_: Path, target_len: int) -> np.ndarray:
    ds = RnaSeqBetaDataset(str(dir_))
    oh = [oh.numpy() for oh, *_ in ds.data_list if oh.shape[0] == target_len * 4]
    return np.stack(oh).reshape(-1, target_len, 4)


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
    Logo(
        pd.DataFrame(w, columns=list("ACGU")),
        ax=ax_logo,
        color_scheme={"A": "#1f77b4", "C": "#ff7f0e", "G": "#2ca02c", "U": "#d62728"},
        shade_below=0,
        vpad=0.05,
    )
    ax_logo.set_xticks([])

    # 2) 入力ヒスト & sigmoid
    I = (X * w).sum(axis=(1, 2))
    ax_hist.hist(
        I, bins=BIN_HIST, density=True, color="lightgray", alpha=0.6, edgecolor="k"
    )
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
        f"{k:6s}: {v:8.2f}" if isinstance(v, float) else f"{k:6s}: {v}"
        for k, v in stats.items()
    )
    ax_txt.axis("off")
    ax_txt.text(0, 1, txt, va="top", fontsize=9)


# ──────────────────────────── main ────────────────────────────
def main() -> None:
    device = pick_free_gpu()
    mdl_type, rbm = load_rbm(CKPT_PATH, device)

    # β 反映
    if mdl_type == "BetaPottsRBM":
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
        delta_E = (
            log_term[p_h > 0.5].mean() - log_term.mean() if (p_h > 0.5).any() else 0.0
        )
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

        rows.append(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()}
        )

    # -------- CSV --------
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / f"rbm_hidden_stats_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding=CSV_ENCODING)
    print(f"[INFO] stats CSV saved → {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
